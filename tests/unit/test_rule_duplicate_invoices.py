from collections.abc import Iterator
from datetime import date
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from src.audit.dataset import DatasetContextError
from src.audit.models import EntityType, Finding, Severity, SourceTable
from src.audit.rules import duplicate_invoices
from src.audit.rules.duplicate_invoices import RULE_ID, detect_duplicate_invoices
from src.config import RulesConfig, load_rules
from src.generate.generator import GeneratorConfig, generate_dataset
from src.generate.scenarios import MIN_BENFORD_TRANSACTIONS_PER_VENDOR
from src.ingestion.validation import detector_tables_from, validate_detector_tables
from src.storage.analytical_db import AnalyticalDatabase
from tests.unit.rule_fixtures import DATASET_ID, build_tables, invoice, load_database


@pytest.fixture(scope="module")
def rules() -> RulesConfig:
    return load_rules()


def rules_with_duplicates_enabled(enabled: bool) -> RulesConfig:
    settings = load_rules().model_dump()
    settings["rules"]["duplicate_invoices"]["enabled"] = enabled
    return RulesConfig.model_validate(settings)


def detect(invoices: list[dict], rules: RulesConfig | None = None) -> list[Finding]:
    with load_database(invoices) as database:
        return detect_duplicate_invoices(database, rules or load_rules())


def entity_ids(finding: Finding, entity_type: EntityType) -> list[str]:
    return [e.entity_id for e in finding.entities if e.entity_type is entity_type]


# --- Fixture sanity -------------------------------------------------------------------


def test_fixture_tables_pass_ingestion_validation() -> None:
    tables = build_tables([invoice("INV1", "ABC-1"), invoice("INV2", "ABC-1")])

    assert validate_detector_tables(tables).is_valid


# --- Normal data: no findings ---------------------------------------------------------


def test_unique_invoice_numbers_produce_no_findings() -> None:
    invoices = [invoice("INV1", "ABC-1"), invoice("INV2", "ABC-2"), invoice("INV3", "ABC-3")]

    assert detect(invoices) == []


def test_same_number_at_different_vendors_is_not_a_duplicate() -> None:
    invoices = [
        invoice("INV1", "1001", vendor_id="V000001"),
        invoice("INV2", "1001", vendor_id="V000002"),
        invoice("INV3", "1001", vendor_id="V000003"),
    ]

    assert detect(invoices) == []


def test_empty_invoice_table_produces_no_findings() -> None:
    assert detect([]) == []


# --- Duplicates -----------------------------------------------------------------------


def test_duplicate_pair_produces_one_finding_with_vendor_and_both_invoices() -> None:
    invoices = [
        invoice("INV1", "ABC-7", amount=5_000.00, invoice_date=date(2025, 5, 1)),
        invoice("INV2", "ABC-8"),
        invoice("INV3", "ABC-7", amount=5_000.00, invoice_date=date(2025, 5, 11)),
    ]

    (finding,) = detect(invoices)

    assert finding.rule_id == RULE_ID
    assert finding.dataset_id == DATASET_ID
    assert entity_ids(finding, EntityType.VENDOR) == ["V000001"]
    assert entity_ids(finding, EntityType.INVOICE) == ["INV1", "INV3"]
    assert "ABC-7" in finding.title and "V000001" in finding.title
    assert finding.metric("invoice_count") == 2
    assert finding.metric("total_amount") == Decimal("10000.00")
    assert finding.metric("date_span_days") == 10


def test_evidence_identifies_each_invoice_with_vendor_and_number() -> None:
    invoices = [
        invoice("INV1", "ABC-7", amount=5_000.00, invoice_date=date(2025, 5, 1)),
        invoice("INV2", "ABC-7", amount=5_000.00, invoice_date=date(2025, 5, 3)),
    ]

    (finding,) = detect(invoices)

    assert [e.source_record_id for e in finding.evidence] == ["INV1", "INV2"]
    for evidence in finding.evidence:
        assert evidence.source_table is SourceTable.INVOICES
        assert evidence.value_of("vendor_id") == "V000001"
        assert evidence.value_of("invoice_number") == "ABC-7"
        assert evidence.value_of("amount") == Decimal("5000.00")
        assert isinstance(evidence.value_of("invoice_date"), date)
        assert evidence.value_of("po_id") == "PO-V000001"
    assert "INV2" in finding.evidence[0].explanation
    assert "INV1" in finding.evidence[1].explanation


def test_evidence_values_match_the_stored_records() -> None:
    invoices = [invoice("INV1", "X-1", amount=1234.56), invoice("INV2", "X-1", amount=99.99)]

    with load_database(invoices) as database:
        (finding,) = detect_duplicate_invoices(database, load_rules())
        for evidence in finding.evidence:
            (stored,) = database.fetch_records(
                "SELECT * FROM invoices WHERE invoice_id = ?", [evidence.source_record_id]
            )
            for field in evidence.fields:
                assert field.value == stored[field.field], field.field


def test_identical_amounts_score_higher_than_different_amounts() -> None:
    (same,) = detect([invoice("INV1", "A-1", amount=500.0), invoice("INV2", "A-1", amount=500.0)])
    (different,) = detect(
        [invoice("INV1", "A-1", amount=500.0), invoice("INV2", "A-1", amount=650.0)]
    )

    assert (same.severity, same.risk_score) == (Severity.HIGH, 0.9)
    assert (different.severity, different.risk_score) == (Severity.MEDIUM, 0.6)
    assert same.metric("distinct_amount_count") == 1
    assert different.metric("distinct_amount_count") == 2
    assert "same amount" in same.description
    assert "amounts differ" in different.description


def test_three_invoices_with_one_number_form_a_single_finding() -> None:
    invoices = [invoice(f"INV{n}", "T-9", invoice_date=date(2025, 5, n)) for n in (1, 2, 3)]

    (finding,) = detect(invoices)

    assert entity_ids(finding, EntityType.INVOICE) == ["INV1", "INV2", "INV3"]
    assert finding.metric("invoice_count") == 3
    assert len(finding.evidence) == 3
    assert "All 3 invoices" in finding.description


def test_each_duplicate_group_is_a_separate_finding_in_stable_order() -> None:
    invoices = [
        invoice("INV1", "B-1", vendor_id="V000002"),
        invoice("INV2", "A-1", vendor_id="V000001"),
        invoice("INV3", "B-1", vendor_id="V000002"),
        invoice("INV4", "A-1", vendor_id="V000001"),
        invoice("INV5", "C-1", vendor_id="V000001"),
    ]

    findings = detect(invoices)

    assert [entity_ids(f, EntityType.VENDOR) for f in findings] == [["V000001"], ["V000002"]]
    assert [entity_ids(f, EntityType.INVOICE) for f in findings] == [
        ["INV2", "INV4"],
        ["INV1", "INV3"],
    ]


def test_numbers_differing_only_in_spacing_or_case_are_grouped() -> None:
    invoices = [
        invoice("INV1", "abc-7"),
        invoice("INV2", " ABC-7 "),
        invoice("INV3", "ABC-8"),
    ]

    (finding,) = detect(invoices)

    assert entity_ids(finding, EntityType.INVOICE) == ["INV1", "INV2"]
    assert [e.value_of("invoice_number") for e in finding.evidence] == ["abc-7", " ABC-7 "]


def test_duplicates_on_different_purchase_orders_are_still_reported() -> None:
    invoices = [invoice("INV1", "P-1", po_id="PO-A"), invoice("INV2", "P-1", po_id="PO-B")]

    (finding,) = detect(invoices)

    assert [e.value_of("po_id") for e in finding.evidence] == ["PO-A", "PO-B"]


# --- Determinism, configuration and context -------------------------------------------


def test_output_is_deterministic_and_independent_of_row_order() -> None:
    invoices = [
        invoice("INV1", "D-1"),
        invoice("INV2", "D-1"),
        invoice("INV3", "E-1"),
        invoice("INV4", "E-1"),
    ]

    first = detect(invoices)
    second = detect(list(reversed(invoices)))

    assert first == second
    assert [f.finding_id for f in first] == [f.finding_id for f in second]


def test_disabled_rule_returns_no_findings() -> None:
    invoices = [invoice("INV1", "A-1"), invoice("INV2", "A-1")]

    assert detect(invoices, rules_with_duplicates_enabled(False)) == []
    assert len(detect(invoices, rules_with_duplicates_enabled(True))) == 1


def test_missing_dataset_metadata_is_an_error() -> None:
    tables = build_tables([invoice("INV1", "A-1"), invoice("INV2", "A-1")])
    with AnalyticalDatabase.in_memory() as database:
        database.load_tables(tables)
        database.connection.execute("DELETE FROM dataset_metadata")

        with pytest.raises(DatasetContextError, match="exactly one dataset"):
            detect_duplicate_invoices(database, load_rules())


def test_findings_are_neutral_and_never_claim_fraud() -> None:
    (finding,) = detect([invoice("INV1", "A-1"), invoice("INV2", "A-1")])

    assert "fraud" not in finding.description.lower()
    assert "review" in finding.description


# --- Ground truth stays out -----------------------------------------------------------


def test_rule_module_does_not_touch_ground_truth_or_evaluation() -> None:
    source = Path(duplicate_invoices.__file__).read_text(encoding="utf-8").lower()

    for forbidden in ("ground_truth", "src.evaluation", "src.generate", "injected"):
        assert forbidden not in source.replace("never contains ground truth", ""), forbidden


@pytest.fixture(scope="module")
def generated_database() -> Iterator[tuple[AnalyticalDatabase, pd.DataFrame]]:
    dataset = generate_dataset(
        GeneratorConfig(
            seed=5,
            vendor_count=40,
            employee_count=10,
            purchase_order_count=250,
            similar_name_related_count=2,
            similar_name_decoy_count=1,
            duplicate_invoice_count=7,
            benford_vendor_count=1,
            benford_transactions_per_vendor=MIN_BENFORD_TRANSACTIONS_PER_VENDOR,
            split_payment_count=2,
            invoice_exceeds_po_count=2,
            payment_differs_count=2,
            segregation_of_duties_count=2,
            shared_bank_account_group_count=1,
            vendor_outlier_count=1,
        )
    )
    tables = detector_tables_from(dataset.financial)
    with AnalyticalDatabase.in_memory() as database:
        database.load_tables(tables)
        yield database, tables["invoices"]


def test_matches_an_independent_pandas_count_on_generated_data(
    generated_database: tuple[AnalyticalDatabase, pd.DataFrame], rules: RulesConfig
) -> None:
    """Cross-checks the SQL against a pandas group-by over the same detector input."""
    database, invoices = generated_database
    keyed = invoices.assign(key=invoices["invoice_number"].str.strip().str.upper())
    group_sizes = keyed.groupby(["vendor_id", "key"]).size()
    expected = {
        frozenset(keyed.loc[(keyed["vendor_id"] == v) & (keyed["key"] == k), "invoice_id"])
        for (v, k) in group_sizes[group_sizes > 1].index
    }

    findings = detect_duplicate_invoices(database, rules)

    assert {frozenset(entity_ids(f, EntityType.INVOICE)) for f in findings} == expected
    assert len(findings) >= 7
