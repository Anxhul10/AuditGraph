"""Integration tests: generated detector data -> validation -> DuckDB -> all six rules."""

import dataclasses
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.audit import engine
from src.audit.engine import (
    RULE_REGISTRY,
    AuditConsistencyError,
    AuditRunResult,
    RuleExecutionError,
    RuleStatus,
    run_audit,
    run_audit_on_tables,
)
from src.audit.models import ENTITY_TABLE, Finding
from src.config import Rules, RulesConfig, load_rules
from src.generate.generator import GeneratorConfig, generate_dataset
from src.ingestion.validation import (
    DETECTOR_TABLE_SCHEMAS,
    DatasetValidationError,
    detector_tables_from,
)
from src.storage.analytical_db import AnalyticalDatabase

RULE_IDS = [rule_id for rule_id, _ in RULE_REGISTRY]
PRIMARY_KEYS = {name: schema.primary_key for name, schema in DETECTOR_TABLE_SCHEMAS.items()}


def rules_with_disabled(*disabled: str) -> RulesConfig:
    settings = load_rules().model_dump()
    for rule_id in disabled:
        settings["rules"][rule_id]["enabled"] = False
    return RulesConfig.model_validate(settings)


@pytest.fixture(scope="module")
def tables() -> dict[str, pd.DataFrame]:
    dataset = generate_dataset(
        GeneratorConfig(
            seed=31,
            vendor_count=60,
            employee_count=15,
            purchase_order_count=500,
            similar_name_related_count=2,
            similar_name_decoy_count=1,
            duplicate_invoice_count=4,
            benford_vendor_count=1,
            benford_transactions_per_vendor=320,
            split_payment_count=3,
            invoice_exceeds_po_count=2,
            payment_differs_count=2,
            segregation_of_duties_count=3,
            shared_bank_account_group_count=1,
            vendor_outlier_count=2,
        )
    )
    return detector_tables_from(dataset.financial)


@pytest.fixture(scope="module")
def database(tables: dict[str, pd.DataFrame]) -> Iterator[AnalyticalDatabase]:
    with AnalyticalDatabase.in_memory() as database:
        database.load_tables(tables)
        yield database


@pytest.fixture(scope="module")
def result(database: AnalyticalDatabase) -> AuditRunResult:
    return run_audit(database, load_rules())


def without_runtime(result: AuditRunResult) -> tuple[Any, ...]:
    summaries = tuple(dataclasses.replace(s, runtime_seconds=0.0) for s in result.rule_summaries)
    return result.dataset_id, summaries, result.findings


# --- All six rules --------------------------------------------------------------------


def test_registry_covers_every_configured_rule_in_a_fixed_order() -> None:
    assert list(Rules.model_fields) == RULE_IDS
    assert RULE_IDS == [
        "duplicate_invoices",
        "split_payments",
        "three_way_mismatch",
        "vendor_outliers",
        "segregation_of_duties",
        "benford",
    ]


def test_every_rule_runs_and_produces_findings(result: AuditRunResult) -> None:
    assert [s.rule_id for s in result.rule_summaries] == RULE_IDS
    for summary in result.rule_summaries:
        assert summary.enabled
        assert summary.status is RuleStatus.COMPLETED
        assert summary.finding_count >= 1, summary.rule_id
        assert summary.finding_count == len(result.findings_for(summary.rule_id))


def test_findings_are_grouped_by_rule_in_registry_order(result: AuditRunResult) -> None:
    order = [f.rule_id for f in result.findings]

    assert order == sorted(order, key=RULE_IDS.index)
    assert len(result.findings) == sum(s.finding_count for s in result.rule_summaries)


def test_runtime_is_recorded_for_each_rule(result: AuditRunResult) -> None:
    for summary in result.rule_summaries:
        assert math.isfinite(summary.runtime_seconds)
        assert summary.runtime_seconds > 0
    assert result.total_runtime_seconds == pytest.approx(
        sum(s.runtime_seconds for s in result.rule_summaries)
    )


# --- Identifiers and dataset context --------------------------------------------------


def test_finding_ids_are_unique_and_tied_to_rule_and_dataset(
    result: AuditRunResult, tables: dict[str, pd.DataFrame]
) -> None:
    ids = [f.finding_id for f in result.findings]

    assert len(ids) == len(set(ids))
    assert result.dataset_id == tables["dataset_metadata"].at[0, "dataset_id"]
    for finding in result.findings:
        assert finding.dataset_id == result.dataset_id
        assert finding.finding_id.startswith(f"F-{finding.rule_id}-")


def test_identifiers_and_findings_are_reproducible(database: AnalyticalDatabase) -> None:
    first = run_audit(database, load_rules())
    second = run_audit(database, load_rules())

    assert without_runtime(first) == without_runtime(second)


def test_table_entry_point_gives_the_same_result_as_the_database(
    result: AuditRunResult, tables: dict[str, pd.DataFrame]
) -> None:
    from_tables = run_audit_on_tables(tables, load_rules())

    assert without_runtime(from_tables) == without_runtime(result)


# --- Evidence integrity ---------------------------------------------------------------


def test_every_evidence_item_matches_a_stored_record(
    result: AuditRunResult, database: AnalyticalDatabase
) -> None:
    checked = 0
    for finding in result.findings:
        for evidence in finding.evidence:
            table = evidence.source_table.value
            (stored,) = database.fetch_records(
                f"SELECT * FROM {table} WHERE {PRIMARY_KEYS[table]} = ?",
                [evidence.source_record_id],
            )
            for field in evidence.fields:
                assert field.value == stored[field.field], (finding.finding_id, field.field)
            checked += 1

    assert checked >= len(result.findings)


def test_every_affected_entity_exists_in_the_detector_tables(
    result: AuditRunResult, tables: dict[str, pd.DataFrame]
) -> None:
    for finding in result.findings:
        for entity in finding.entities:
            table = ENTITY_TABLE[entity.entity_type].value
            assert entity.entity_id in set(tables[table][PRIMARY_KEYS[table]]), entity


def test_findings_never_assert_fraud(result: AuditRunResult) -> None:
    for finding in result.findings:
        text = f"{finding.title} {finding.description}".lower()
        assert "confirmed fraud" not in text and "is fraudulent" not in text


# --- Configuration --------------------------------------------------------------------


def test_disabled_rules_are_skipped_and_reported(
    result: AuditRunResult, database: AnalyticalDatabase
) -> None:
    partial = run_audit(database, rules_with_disabled("split_payments", "benford"))

    for rule_id in ("split_payments", "benford"):
        summary = partial.summary_for(rule_id)
        assert summary.status is RuleStatus.DISABLED
        assert not summary.enabled
        assert summary.finding_count == 0
        assert summary.runtime_seconds == 0.0
        assert partial.findings_for(rule_id) == ()
    for rule_id in ("duplicate_invoices", "three_way_mismatch", "vendor_outliers"):
        assert partial.findings_for(rule_id) == result.findings_for(rule_id)


def test_all_rules_disabled_gives_an_empty_run(database: AnalyticalDatabase) -> None:
    empty = run_audit(database, rules_with_disabled(*RULE_IDS))

    assert empty.findings == ()
    assert all(s.status is RuleStatus.DISABLED for s in empty.rule_summaries)


def test_summary_for_unknown_rule_raises(result: AuditRunResult) -> None:
    with pytest.raises(KeyError, match="no rule"):
        result.summary_for("not_a_rule")


# --- Ground truth and invalid input stay out ------------------------------------------


def test_ground_truth_table_is_refused(tables: dict[str, pd.DataFrame]) -> None:
    ground_truth = pd.DataFrame(
        {
            "scenario_id": ["x"],
            "entity_type": ["payment"],
            "entity_id": ["PAY000001"],
            "anomaly_type": ["split_payment"],
            "injected": [True],
        }
    )

    with pytest.raises(DatasetValidationError, match="label_leak"):
        run_audit_on_tables({**tables, "ground_truth": ground_truth}, load_rules())


def test_label_column_in_detector_input_is_refused(tables: dict[str, pd.DataFrame]) -> None:
    labelled = {**tables, "payments": tables["payments"].assign(injected=False)}

    with pytest.raises(DatasetValidationError, match="label_leak"):
        run_audit_on_tables(labelled, load_rules())


def test_invalid_tables_are_refused_before_any_rule_runs(tables: dict[str, pd.DataFrame]) -> None:
    payments = tables["payments"].copy()
    payments.loc[payments.index[0], "amount"] = -1.0

    with pytest.raises(DatasetValidationError, match="non_positive_amount"):
        run_audit_on_tables({**tables, "payments": payments}, load_rules())


def test_engine_module_reads_no_ground_truth_and_calls_no_language_model() -> None:
    source = Path(engine.__file__).read_text(encoding="utf-8").lower()
    source = source.replace("never reads ground truth", "").replace("ground-truth table", "")

    for forbidden in (
        "ground_truth",
        "src.evaluation",
        "src.generate",
        "src.agents",
        "openai",
        "anthropic",
        "groq",
        "genai",
        "gemini",
    ):
        assert forbidden not in source, forbidden


# --- Error handling and invariants ----------------------------------------------------


def failing_rule(database: AnalyticalDatabase, rules: RulesConfig) -> list[Finding]:
    raise ZeroDivisionError("boom")


def test_rule_failure_is_raised_with_the_rule_name(database: AnalyticalDatabase) -> None:
    registry = (("duplicate_invoices", failing_rule),)

    with pytest.raises(RuleExecutionError, match="duplicate_invoices") as excinfo:
        run_audit(database, load_rules(), registry=registry)

    assert isinstance(excinfo.value.__cause__, ZeroDivisionError)
    assert excinfo.value.rule_id == "duplicate_invoices"


def returning(findings: list[Any]):  # noqa: ANN201 - returns a rule function
    def rule(database: AnalyticalDatabase, rules: RulesConfig) -> list[Finding]:
        return findings

    return rule


def test_finding_with_the_wrong_rule_id_is_rejected(
    result: AuditRunResult, database: AnalyticalDatabase
) -> None:
    (duplicate_finding, *_) = result.findings_for("duplicate_invoices")
    registry = (("split_payments", returning([duplicate_finding])),)

    with pytest.raises(AuditConsistencyError, match="labelled 'duplicate_invoices'"):
        run_audit(database, load_rules(), registry=registry)


def test_finding_for_another_dataset_is_rejected(
    result: AuditRunResult, database: AnalyticalDatabase
) -> None:
    other = result.findings[0].model_copy(update={"dataset_id": "another-dataset"})
    registry = ((other.rule_id, returning([other])),)

    with pytest.raises(AuditConsistencyError, match="another-dataset"):
        run_audit(database, load_rules(), registry=registry)


def test_repeated_finding_ids_are_rejected(
    result: AuditRunResult, database: AnalyticalDatabase
) -> None:
    finding = result.findings[0]
    registry = ((finding.rule_id, returning([finding, finding])),)

    with pytest.raises(AuditConsistencyError, match="produced by both"):
        run_audit(database, load_rules(), registry=registry)


def test_non_finding_output_is_rejected(database: AnalyticalDatabase) -> None:
    registry = (("benford", returning([{"finding_id": "F-1"}])),)

    with pytest.raises(AuditConsistencyError, match="not a Finding"):
        run_audit(database, load_rules(), registry=registry)


def test_arguments_are_type_checked(database: AnalyticalDatabase) -> None:
    with pytest.raises(TypeError, match="AnalyticalDatabase"):
        run_audit("database.duckdb", load_rules())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="RulesConfig"):
        run_audit(database, {"rules": {}})  # type: ignore[arg-type]
