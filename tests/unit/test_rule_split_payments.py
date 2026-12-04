import re
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from src.audit.models import EntityType, Finding, Severity, SourceTable
from src.audit.rules import split_payments
from src.audit.rules.split_payments import (
    DEFAULT_WINDOW_DAYS,
    RULE_ID,
    detect_split_payments,
)
from src.config import RulesConfig, load_rules
from src.ingestion.validation import validate_detector_tables
from tests.unit.rule_fixtures import build_tables, invoice, load_database, payment

LIMIT = load_rules().settings.approval_limit
START = datetime(2025, 6, 2, 10, 0)


def rules_with(limit: Decimal | None = None, enabled: bool = True) -> RulesConfig:
    settings = load_rules().model_dump()
    if limit is not None:
        settings["settings"]["approval_limit"] = limit
    settings["rules"]["split_payments"]["enabled"] = enabled
    return RulesConfig.model_validate(settings)


def fraction_of_limit(fraction: str) -> float:
    return float(LIMIT * Decimal(fraction))


def scenario(
    amounts: list[float],
    day_offsets: list[int] | None = None,
    approvers: list[str] | None = None,
    invoice_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Payments to V000001; by default all on invoice INV1, same approver, same day."""
    day_offsets = day_offsets or [0] * len(amounts)
    approvers = approvers or ["E000001"] * len(amounts)
    invoice_ids = invoice_ids or ["INV1"] * len(amounts)
    invoice_totals: dict[str, float] = {}
    for invoice_id, amount in zip(invoice_ids, amounts, strict=True):
        invoice_totals[invoice_id] = round(invoice_totals.get(invoice_id, 0.0) + amount, 2)
    invoices = [
        invoice(invoice_id, f"N-{invoice_id}", amount=total)
        for invoice_id, total in invoice_totals.items()
    ]
    payments = [
        payment(
            f"PAY{n}",
            invoice_id,
            amount=amount,
            approver_id=approver,
            creator_id="E000003",
            paid_at=START + timedelta(days=offset, hours=n),
        )
        for n, (amount, offset, approver, invoice_id) in enumerate(
            zip(amounts, day_offsets, approvers, invoice_ids, strict=True), start=1
        )
    ]
    return invoices, payments


def detect(
    invoices: list[dict[str, Any]],
    payments: list[dict[str, Any]],
    rules: RulesConfig | None = None,
    **kwargs: Any,
) -> list[Finding]:
    with load_database(invoices, payments) as database:
        return detect_split_payments(database, rules or load_rules(), **kwargs)


def payment_ids(finding: Finding) -> list[str]:
    return [e.entity_id for e in finding.entities if e.entity_type is EntityType.PAYMENT]


def test_fixture_scenario_is_valid_detector_input() -> None:
    invoices, payments = scenario([60_000.0, 50_000.0])

    assert validate_detector_tables(build_tables(invoices, payments)).is_valid


# --- Positive cases -------------------------------------------------------------------


def test_two_below_limit_payments_on_one_invoice_reaching_the_limit_are_flagged() -> None:
    amounts = [fraction_of_limit("0.6"), fraction_of_limit("0.5")]

    (finding,) = detect(*scenario(amounts, day_offsets=[0, 2]))

    assert finding.rule_id == RULE_ID
    assert payment_ids(finding) == ["PAY1", "PAY2"]
    assert [e.entity_id for e in finding.entities if e.entity_type is EntityType.VENDOR] == [
        "V000001"
    ]
    assert finding.metric("combined_amount") == LIMIT * Decimal("1.1")
    assert finding.metric("approval_limit") == LIMIT
    assert finding.metric("payment_count") == 2
    assert finding.metric("span_days") == 2
    assert (finding.severity, finding.risk_score) == (Severity.HIGH, 0.85)


def test_evidence_lists_every_payment_id_and_amount_and_the_linking_invoice() -> None:
    amounts = [fraction_of_limit("0.7"), fraction_of_limit("0.4")]

    (finding,) = detect(*scenario(amounts))

    invoice_evidence, *payment_evidence = finding.evidence
    assert invoice_evidence.source_table is SourceTable.INVOICES
    assert invoice_evidence.source_record_id == "INV1"
    assert [e.source_record_id for e in payment_evidence] == ["PAY1", "PAY2"]
    assert [e.value_of("amount") for e in payment_evidence] == [
        LIMIT * Decimal("0.7"),
        LIMIT * Decimal("0.4"),
    ]
    for evidence in payment_evidence:
        assert evidence.source_table is SourceTable.PAYMENTS
        assert evidence.value_of("vendor_id") == "V000001"
        assert evidence.value_of("invoice_id") == "INV1"
        assert evidence.value_of("amount") < LIMIT


def test_several_approvers_are_listed_and_score_lower() -> None:
    amounts = [fraction_of_limit("0.6")] * 2

    (finding,) = detect(*scenario(amounts, approvers=["E000001", "E000002"]))

    approvers = [e.entity_id for e in finding.entities if e.entity_type is EntityType.EMPLOYEE]
    assert approvers == ["E000001", "E000002"]
    assert (finding.severity, finding.risk_score) == (Severity.MEDIUM, 0.65)
    assert finding.metric("approver_count") == 2


def test_three_payments_form_one_finding() -> None:
    amounts = [fraction_of_limit("0.4")] * 3

    (finding,) = detect(*scenario(amounts, day_offsets=[0, 1, 3]))

    assert payment_ids(finding) == ["PAY1", "PAY2", "PAY3"]


def test_total_exactly_at_the_limit_is_flagged() -> None:
    amounts = [fraction_of_limit("0.5"), fraction_of_limit("0.5")]

    (finding,) = detect(*scenario(amounts))

    assert finding.metric("combined_amount") == LIMIT


def test_payments_at_the_window_edge_are_grouped() -> None:
    amounts = [fraction_of_limit("0.6")] * 2

    assert len(detect(*scenario(amounts, day_offsets=[0, DEFAULT_WINDOW_DAYS]))) == 1


def test_overlapping_windows_merge_into_one_finding() -> None:
    amounts = [fraction_of_limit("0.6")] * 3

    (finding,) = detect(*scenario(amounts, day_offsets=[0, 6, 12]))

    assert payment_ids(finding) == ["PAY1", "PAY2", "PAY3"]
    assert finding.metric("span_days") == 12


def test_separate_bursts_on_one_invoice_are_separate_findings() -> None:
    amounts = [fraction_of_limit("0.6")] * 4

    findings = detect(*scenario(amounts, day_offsets=[0, 1, 30, 31]))

    assert [payment_ids(f) for f in findings] == [["PAY1", "PAY2"], ["PAY3", "PAY4"]]


# --- Threshold from shared configuration ----------------------------------------------


def test_threshold_comes_from_the_rules_configuration() -> None:
    invoices, payments = scenario([15_000.0, 12_000.0])

    assert detect(invoices, payments) == []
    (finding,) = detect(invoices, payments, rules_with(limit=Decimal("20000")))
    assert finding.metric("approval_limit") == Decimal("20000")
    assert "20000" in finding.description


def test_threshold_value_is_not_written_in_the_rule_module() -> None:
    source = Path(split_payments.__file__).read_text(encoding="utf-8")
    digits = str(int(LIMIT))
    pattern = re.compile(r"(?<![\d_.])" + "_?".join(digits) + r"(?![\d_])")

    assert pattern.search(source) is None


# --- Negative cases -------------------------------------------------------------------


def test_payments_on_different_invoices_of_one_vendor_are_not_grouped() -> None:
    amounts = [fraction_of_limit("0.6")] * 3

    findings = detect(*scenario(amounts, invoice_ids=["INV1", "INV2", "INV3"]))

    assert findings == []


def test_total_below_the_limit_is_not_flagged() -> None:
    amounts = [fraction_of_limit("0.3"), fraction_of_limit("0.3")]

    assert detect(*scenario(amounts)) == []


def test_a_single_payment_is_never_a_split() -> None:
    assert detect(*scenario([fraction_of_limit("0.99")])) == []


def test_payments_at_or_above_the_limit_are_not_split_candidates() -> None:
    amounts = [float(LIMIT), fraction_of_limit("0.5")]

    assert detect(*scenario(amounts)) == []


def test_payments_further_apart_than_the_window_are_not_grouped() -> None:
    amounts = [fraction_of_limit("0.6")] * 2
    invoices, payments = scenario(amounts, day_offsets=[0, DEFAULT_WINDOW_DAYS + 1])

    assert detect(invoices, payments) == []
    assert len(detect(invoices, payments, window_days=DEFAULT_WINDOW_DAYS + 1)) == 1


def test_disabled_rule_returns_no_findings() -> None:
    invoices, payments = scenario([fraction_of_limit("0.6")] * 2)

    assert detect(invoices, payments, rules_with(enabled=False)) == []


def test_dataset_without_payments_has_no_findings() -> None:
    assert detect([invoice("INV1", "N-1")], []) == []


# --- Behaviour and safety -------------------------------------------------------------


def test_output_is_deterministic_and_independent_of_row_order() -> None:
    invoices, payments = scenario([fraction_of_limit("0.6")] * 4, day_offsets=[0, 1, 30, 31])

    assert detect(invoices, payments) == detect(list(reversed(invoices)), list(reversed(payments)))


@pytest.mark.parametrize(
    ("window_days", "error"),
    [(0, ValueError), (-3, ValueError), (2.5, TypeError), (True, TypeError)],
)
def test_invalid_window_is_rejected(window_days: Any, error: type) -> None:
    with pytest.raises(error, match="window_days"):
        detect(*scenario([fraction_of_limit("0.6")] * 2), window_days=window_days)


def test_rule_module_does_not_touch_ground_truth() -> None:
    source = Path(split_payments.__file__).read_text(encoding="utf-8").lower()
    source = source.replace("never contains ground\ntruth", "")

    for forbidden in ("ground_truth", "src.evaluation", "src.generate", "injected"):
        assert forbidden not in source, forbidden


def test_findings_use_neutral_wording() -> None:
    (finding,) = detect(*scenario([fraction_of_limit("0.6")] * 2))

    assert "fraud" not in finding.description.lower()
    assert "should be reviewed" in finding.description
