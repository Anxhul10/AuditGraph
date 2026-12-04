from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import pytest

from src.audit.models import EntityType, Finding, Severity, SourceTable
from src.audit.rules import three_way_mismatch
from src.audit.rules.three_way_mismatch import (
    INVOICE_EXCEEDS_PO,
    PAYMENT_EXCEEDS_INVOICE,
    RULE_ID,
    detect_three_way_mismatches,
)
from src.config import RulesConfig, load_rules
from src.storage.analytical_db import AnalyticalDatabase
from tests.unit.rule_fixtures import build_tables, invoice, load_database, payment


def rules_with(enabled: bool) -> RulesConfig:
    settings = load_rules().model_dump()
    settings["rules"]["three_way_mismatch"]["enabled"] = enabled
    return RulesConfig.model_validate(settings)


def with_approved_amounts(tables: dict[str, Any], approved: dict[str, float]) -> dict[str, Any]:
    purchase_orders = tables["purchase_orders"].copy()
    for po_id, amount in approved.items():
        purchase_orders.loc[purchase_orders["po_id"] == po_id, "approved_amount"] = amount
    return {**tables, "purchase_orders": purchase_orders}


def detect(
    invoices: list[dict[str, Any]],
    payments: list[dict[str, Any]] | None = None,
    approved: dict[str, float] | None = None,
    rules: RulesConfig | None = None,
) -> list[Finding]:
    tables = with_approved_amounts(build_tables(invoices, payments), approved or {})
    with AnalyticalDatabase.in_memory() as database:
        database.load_tables(tables)
        return detect_three_way_mismatches(database, rules or load_rules())


def of_type(findings: list[Finding], mismatch_type: str) -> list[Finding]:
    return [f for f in findings if f.metric("mismatch_type") == mismatch_type]


def ids(finding: Finding, entity_type: EntityType) -> list[str]:
    return [e.entity_id for e in finding.entities if e.entity_type is entity_type]


# --- Matching records: no findings ----------------------------------------------------


def test_fully_matching_chain_has_no_findings() -> None:
    invoices = [invoice("INV1", "N-1", amount=1_000.0, po_id="PO-A")]
    payments = [payment("PAY1", "INV1", amount=1_000.0)]

    assert detect(invoices, payments, approved={"PO-A": 1_000.0}) == []


def test_partial_billing_within_the_approved_amount_is_not_a_mismatch() -> None:
    invoices = [
        invoice("INV1", "N-1", amount=400.0, po_id="PO-A"),
        invoice("INV2", "N-2", amount=500.0, po_id="PO-A"),
    ]

    assert detect(invoices, approved={"PO-A": 1_000.0}) == []


def test_unpaid_invoice_is_an_outstanding_balance_not_a_mismatch() -> None:
    invoices = [invoice("INV1", "N-1", amount=1_000.0)]

    assert detect(invoices, payments=[]) == []


def test_partly_paid_invoice_is_not_a_mismatch() -> None:
    invoices = [invoice("INV1", "N-1", amount=1_000.0)]
    payments = [payment("PAY1", "INV1", amount=300.0), payment("PAY2", "INV1", amount=200.0)]

    assert detect(invoices, payments) == []


def test_invoice_without_purchase_order_cannot_be_stored() -> None:
    tables = build_tables([invoice("INV1", "N-1")])
    invoices = tables["invoices"].astype({"po_id": object})
    invoices.loc[0, "po_id"] = None

    with AnalyticalDatabase.in_memory() as database, pytest.raises(duckdb.ConstraintException):
        database.load_tables({**tables, "invoices": invoices})


# --- Invoices exceeding the purchase order --------------------------------------------


def test_single_invoice_above_the_approved_amount_is_flagged() -> None:
    invoices = [invoice("INV1", "N-1", amount=1_200.0, po_id="PO-A")]

    (finding,) = detect(invoices, approved={"PO-A": 1_000.0})

    assert finding.rule_id == RULE_ID
    assert finding.metric("mismatch_type") == INVOICE_EXCEEDS_PO
    assert ids(finding, EntityType.PURCHASE_ORDER) == ["PO-A"]
    assert ids(finding, EntityType.INVOICE) == ["INV1"]
    assert ids(finding, EntityType.VENDOR) == ["V000001"]
    assert finding.metric("approved_amount") == Decimal("1000.00")
    assert finding.metric("invoiced_total") == Decimal("1200.00")
    assert finding.metric("excess_amount") == Decimal("200.00")
    assert finding.metric("excess_ratio") == Decimal("0.2000")
    assert (finding.severity, finding.risk_score) == (Severity.HIGH, 0.8)


def test_several_invoices_that_together_exceed_the_po_are_one_finding() -> None:
    invoices = [
        invoice("INV1", "N-1", amount=600.0, po_id="PO-A"),
        invoice("INV2", "N-2", amount=450.0, po_id="PO-A"),
    ]

    (finding,) = detect(invoices, approved={"PO-A": 1_000.0})

    assert ids(finding, EntityType.INVOICE) == ["INV1", "INV2"]
    assert finding.metric("invoice_count") == 2
    assert finding.metric("excess_amount") == Decimal("50.00")
    assert (finding.severity, finding.risk_score) == (Severity.MEDIUM, 0.55)


def test_po_evidence_and_invoice_evidence_quote_ids_and_amounts() -> None:
    invoices = [invoice("INV1", "N-1", amount=1_500.0, po_id="PO-A")]

    (finding,) = detect(invoices, approved={"PO-A": 1_000.0})

    po_evidence, invoice_evidence = finding.evidence
    assert po_evidence.source_table is SourceTable.PURCHASE_ORDERS
    assert po_evidence.source_record_id == "PO-A"
    assert po_evidence.value_of("approved_amount") == Decimal("1000.00")
    assert invoice_evidence.source_table is SourceTable.INVOICES
    assert invoice_evidence.source_record_id == "INV1"
    assert invoice_evidence.value_of("po_id") == "PO-A"
    assert invoice_evidence.value_of("amount") == Decimal("1500.00")
    assert invoice_evidence.value_of("invoice_number") == "N-1"


def test_exceeding_by_one_paisa_is_flagged() -> None:
    invoices = [invoice("INV1", "N-1", amount=1_000.01, po_id="PO-A")]

    (finding,) = detect(invoices, approved={"PO-A": 1_000.0})

    assert finding.metric("excess_amount") == Decimal("0.01")


def test_duplicate_invoice_pushing_po_over_is_reported_as_over_billing() -> None:
    invoices = [
        invoice("INV1", "N-1", amount=950.0, po_id="PO-A"),
        invoice("INV2", "N-1", amount=950.0, po_id="PO-A"),
    ]

    (finding,) = detect(invoices, approved={"PO-A": 1_000.0})

    assert finding.metric("mismatch_type") == INVOICE_EXCEEDS_PO
    assert ids(finding, EntityType.INVOICE) == ["INV1", "INV2"]


# --- Payments exceeding the invoice ---------------------------------------------------


def test_payment_above_the_invoice_amount_is_flagged() -> None:
    invoices = [invoice("INV1", "N-1", amount=1_000.0)]
    payments = [payment("PAY1", "INV1", amount=1_150.0)]

    (finding,) = detect(invoices, payments)

    assert finding.metric("mismatch_type") == PAYMENT_EXCEEDS_INVOICE
    assert ids(finding, EntityType.INVOICE) == ["INV1"]
    assert ids(finding, EntityType.PAYMENT) == ["PAY1"]
    assert finding.metric("paid_total") == Decimal("1150.00")
    assert finding.metric("excess_amount") == Decimal("150.00")
    assert (finding.severity, finding.risk_score) == (Severity.HIGH, 0.8)


def test_several_payments_that_together_overpay_are_one_finding() -> None:
    invoices = [invoice("INV1", "N-1", amount=1_000.0)]
    payments = [
        payment("PAY1", "INV1", amount=600.0, paid_at=datetime(2025, 6, 2, 10)),
        payment("PAY2", "INV1", amount=450.0, paid_at=datetime(2025, 6, 9, 10)),
    ]

    (finding,) = detect(invoices, payments)

    assert ids(finding, EntityType.PAYMENT) == ["PAY1", "PAY2"]
    assert finding.metric("payment_count") == 2
    assert (finding.severity, finding.risk_score) == (Severity.MEDIUM, 0.55)


def test_payment_evidence_quotes_ids_and_amounts() -> None:
    invoices = [invoice("INV1", "N-1", amount=1_000.0)]
    payments = [payment("PAY1", "INV1", amount=1_100.0)]

    (finding,) = detect(invoices, payments)

    invoice_evidence, payment_evidence = finding.evidence
    assert invoice_evidence.source_record_id == "INV1"
    assert invoice_evidence.value_of("amount") == Decimal("1000.00")
    assert payment_evidence.source_table is SourceTable.PAYMENTS
    assert payment_evidence.source_record_id == "PAY1"
    assert payment_evidence.value_of("invoice_id") == "INV1"
    assert payment_evidence.value_of("amount") == Decimal("1100.00")


def test_evidence_values_match_stored_records() -> None:
    invoices = [invoice("INV1", "N-1", amount=1_000.0, po_id="PO-A")]
    payments = [payment("PAY1", "INV1", amount=1_234.56)]

    with load_database(invoices, payments) as database:
        findings = detect_three_way_mismatches(database, load_rules())
        for finding in findings:
            for evidence in finding.evidence:
                key = {"invoices": "invoice_id", "payments": "payment_id"}.get(
                    evidence.source_table.value, "po_id"
                )
                (stored,) = database.fetch_records(
                    f"SELECT * FROM {evidence.source_table.value} WHERE {key} = ?",
                    [evidence.source_record_id],
                )
                for field in evidence.fields:
                    assert field.value == stored[field.field]


# --- Both kinds together, ordering, configuration -------------------------------------


def test_both_mismatch_types_are_reported_in_a_fixed_order() -> None:
    invoices = [
        invoice("INV1", "N-1", amount=1_300.0, po_id="PO-B"),
        invoice("INV2", "N-2", amount=1_000.0, po_id="PO-A", vendor_id="V000002"),
    ]
    payments = [
        payment("PAY1", "INV1", amount=1_300.0),
        payment("PAY2", "INV2", vendor_id="V000002", amount=1_200.0),
    ]

    findings = detect(invoices, payments, approved={"PO-B": 1_000.0, "PO-A": 1_000.0})

    assert [f.metric("mismatch_type") for f in findings] == [
        INVOICE_EXCEEDS_PO,
        PAYMENT_EXCEEDS_INVOICE,
    ]
    assert ids(of_type(findings, INVOICE_EXCEEDS_PO)[0], EntityType.PURCHASE_ORDER) == ["PO-B"]
    assert ids(of_type(findings, PAYMENT_EXCEEDS_INVOICE)[0], EntityType.INVOICE) == ["INV2"]


def test_finding_ids_are_distinct_and_deterministic() -> None:
    invoices = [invoice("INV1", "N-1", amount=1_300.0, po_id="PO-A")]
    payments = [payment("PAY1", "INV1", amount=1_400.0)]

    first = detect(invoices, payments, approved={"PO-A": 1_000.0})
    second = detect(invoices, payments, approved={"PO-A": 1_000.0})

    assert first == second
    assert len({f.finding_id for f in first}) == 2


def test_disabled_rule_returns_no_findings() -> None:
    invoices = [invoice("INV1", "N-1", amount=1_300.0, po_id="PO-A")]

    assert detect(invoices, approved={"PO-A": 1_000.0}, rules=rules_with(False)) == []
    assert len(detect(invoices, approved={"PO-A": 1_000.0}, rules=rules_with(True))) == 1


def test_rule_module_does_not_touch_ground_truth() -> None:
    source = Path(three_way_mismatch.__file__).read_text(encoding="utf-8").lower()
    source = source.replace("never contains ground\ntruth", "")

    for forbidden in ("ground_truth", "src.evaluation", "src.generate", "injected"):
        assert forbidden not in source, forbidden


def test_findings_use_neutral_wording() -> None:
    invoices = [invoice("INV1", "N-1", amount=1_000.0)]
    payments = [payment("PAY1", "INV1", amount=1_100.0)]

    (finding,) = detect(invoices, payments)

    assert "fraud" not in finding.description.lower()
    assert "reviewed" in finding.description
