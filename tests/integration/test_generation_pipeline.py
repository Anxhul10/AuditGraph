"""End-to-end test of synthetic dataset generation: generate, inject, validate.

Uses a small configuration so the whole pipeline runs in a few seconds.
"""

import dataclasses
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.config import DEFAULT_RULES_PATH, PROJECT_ROOT, load_rules
from src.generate.generator import GeneratedDataset, GeneratorConfig, generate_dataset
from src.generate.scenarios import MIN_BENFORD_TRANSACTIONS_PER_VENDOR
from src.ingestion.validation import (
    DETECTOR_TABLE_SCHEMAS,
    LABEL_COLUMNS,
    detector_tables_from,
    validate_dataset,
    validate_detector_tables,
    validate_ground_truth,
)

ANOMALY_SCENARIOS = {
    "duplicate_invoice",
    "split_payment",
    "three_way_mismatch",
    "vendor_outlier",
    "segregation_of_duties",
    "benford_deviation",
}
RELATIONSHIP_PATTERNS = {"shared_bank_account", "similar_vendor_name"}
PRIMARY_KEYS = {
    "vendors": "vendor_id",
    "employees": "employee_id",
    "purchase_orders": "po_id",
    "invoices": "invoice_id",
    "payments": "payment_id",
    "dataset_metadata": "dataset_id",
}
ENTITY_TABLES = {
    "vendor": ("vendors", "vendor_id"),
    "employee": ("employees", "employee_id"),
    "purchase_order": ("purchase_orders", "po_id"),
    "invoice": ("invoices", "invoice_id"),
    "payment": ("payments", "payment_id"),
}
SEED = 2026


def small_config(**overrides: Any) -> GeneratorConfig:
    settings: dict[str, Any] = {
        "seed": SEED,
        "vendor_count": 50,
        "employee_count": 12,
        "purchase_order_count": 300,
        "similar_name_related_count": 4,
        "similar_name_decoy_count": 2,
        "duplicate_invoice_count": 5,
        "benford_vendor_count": 1,
        "benford_transactions_per_vendor": MIN_BENFORD_TRANSACTIONS_PER_VENDOR,
        "split_payment_count": 5,
        "invoice_exceeds_po_count": 3,
        "payment_differs_count": 3,
        "segregation_of_duties_count": 5,
        "shared_bank_account_group_count": 2,
        "vendor_outlier_count": 2,
    }
    settings.update(overrides)
    return GeneratorConfig(**settings)


@pytest.fixture(scope="module")
def dataset() -> GeneratedDataset:
    return generate_dataset(small_config())


@pytest.fixture(scope="module")
def tables(dataset: GeneratedDataset) -> dict[str, pd.DataFrame]:
    return detector_tables_from(dataset.financial)


def labelled_ids(dataset: GeneratedDataset, anomaly_type: str, entity_type: str) -> pd.Series:
    ground_truth = dataset.evaluation.ground_truth
    rows = ground_truth[
        (ground_truth["anomaly_type"] == anomaly_type)
        & (ground_truth["entity_type"] == entity_type)
    ]
    return rows["entity_id"]


# 1-3. Complete dataset with every scenario and pattern ----------------------------------


def test_complete_dataset_has_every_table_with_rows(tables: dict[str, pd.DataFrame]) -> None:
    assert set(tables) == set(DETECTOR_TABLE_SCHEMAS)
    for name, frame in tables.items():
        assert not frame.empty, name


def test_all_six_anomaly_scenarios_are_injected(dataset: GeneratedDataset) -> None:
    config = small_config()
    counts = dataset.evaluation.generation_metadata.scenario_counts

    assert set(dataset.evaluation.ground_truth["anomaly_type"]) >= ANOMALY_SCENARIOS
    assert counts["duplicate_invoice"] == config.duplicate_invoice_count
    assert counts["split_payment"] == config.split_payment_count
    assert counts["three_way_mismatch"] == (
        config.invoice_exceeds_po_count + config.payment_differs_count
    )
    assert counts["vendor_outlier"] == config.vendor_outlier_count
    assert counts["segregation_of_duties"] == config.segregation_of_duties_count
    assert counts["benford_deviation"] == config.benford_vendor_count


def test_both_vendor_relationship_patterns_are_injected(dataset: GeneratedDataset) -> None:
    config = small_config()
    counts = dataset.evaluation.generation_metadata.scenario_counts
    vendors = dataset.financial.vendors

    assert set(dataset.evaluation.ground_truth["anomaly_type"]) >= RELATIONSHIP_PATTERNS
    assert counts["shared_bank_account"] == config.shared_bank_account_group_count
    assert counts["similar_vendor_name"] == config.similar_name_related_count
    shared_accounts = vendors["bank_account"].value_counts()
    assert (shared_accounts > 1).sum() == config.shared_bank_account_group_count


def test_ground_truth_covers_exactly_the_eight_types(dataset: GeneratedDataset) -> None:
    assert set(dataset.evaluation.ground_truth["anomaly_type"]) == (
        ANOMALY_SCENARIOS | RELATIONSHIP_PATTERNS
    )


# 4-5. Validation of financial tables and ground truth ---------------------------------


def test_all_financial_tables_pass_validation(tables: dict[str, pd.DataFrame]) -> None:
    report = validate_detector_tables(tables)

    assert report.is_valid, [str(issue) for issue in report.issues]


def test_ground_truth_references_pass_validation(
    dataset: GeneratedDataset, tables: dict[str, pd.DataFrame]
) -> None:
    report = validate_ground_truth(dataset.evaluation.ground_truth, tables)

    assert report.is_valid, [str(issue) for issue in report.issues]


def test_every_ground_truth_row_points_to_an_existing_record(
    dataset: GeneratedDataset, tables: dict[str, pd.DataFrame]
) -> None:
    ground_truth = dataset.evaluation.ground_truth

    assert set(ground_truth["entity_type"]) <= set(ENTITY_TABLES)
    for entity_type, (table, id_column) in ENTITY_TABLES.items():
        ids = ground_truth.loc[ground_truth["entity_type"] == entity_type, "entity_id"]
        assert ids.isin(tables[table][id_column]).all(), entity_type


def test_full_dataset_validation_raises_nothing(
    dataset: GeneratedDataset, tables: dict[str, pd.DataFrame]
) -> None:
    validate_dataset(tables, dataset.evaluation.ground_truth).raise_if_invalid()


# 6-7. Unique IDs and foreign keys -----------------------------------------------------


@pytest.mark.parametrize(("table", "key"), list(PRIMARY_KEYS.items()))
def test_primary_ids_are_unique(tables: dict[str, pd.DataFrame], table: str, key: str) -> None:
    assert tables[table][key].notna().all()
    assert tables[table][key].is_unique


def test_foreign_keys_are_valid(tables: dict[str, pd.DataFrame]) -> None:
    vendor_ids = tables["vendors"]["vendor_id"]
    employee_ids = tables["employees"]["employee_id"]

    assert tables["purchase_orders"]["vendor_id"].isin(vendor_ids).all()
    assert tables["invoices"]["vendor_id"].isin(vendor_ids).all()
    assert tables["invoices"]["po_id"].isin(tables["purchase_orders"]["po_id"]).all()
    assert tables["payments"]["vendor_id"].isin(vendor_ids).all()
    assert tables["payments"]["invoice_id"].isin(tables["invoices"]["invoice_id"]).all()
    assert tables["payments"]["approver_id"].isin(employee_ids).all()
    assert tables["payments"]["creator_id"].isin(employee_ids).all()


def test_vendor_is_consistent_along_every_po_invoice_payment_chain(
    tables: dict[str, pd.DataFrame],
) -> None:
    chain = (
        tables["payments"]
        .merge(tables["invoices"], on="invoice_id", suffixes=("", "_invoice"), validate="m:1")
        .merge(tables["purchase_orders"], on="po_id", suffixes=("", "_po"), validate="m:1")
    )

    assert len(chain) == len(tables["payments"])
    assert (chain["vendor_id"] == chain["vendor_id_invoice"]).all()
    assert (chain["vendor_id"] == chain["vendor_id_po"]).all()


# 8. Approval threshold from shared configuration --------------------------------------


def test_split_payments_are_structured_around_the_configured_limit(
    dataset: GeneratedDataset,
) -> None:
    limit = float(load_rules().settings.approval_limit)
    payments = dataset.financial.payments.set_index("payment_id")
    split_ids = labelled_ids(dataset, "split_payment", "payment")
    split = payments.loc[split_ids]
    ground_truth = dataset.evaluation.ground_truth
    scenario_of = ground_truth[ground_truth["entity_type"] == "payment"].set_index("entity_id")
    totals = split["amount"].groupby(scenario_of.loc[split.index, "scenario_id"]).sum()

    assert dataset.evaluation.generation_metadata.approval_limit == str(
        load_rules().settings.approval_limit
    )
    assert (split["amount"] < limit).all()
    assert (totals > limit).all()


def test_changing_the_shared_rules_file_changes_the_generated_threshold(
    tmp_path: Path, dataset: GeneratedDataset
) -> None:
    current_limit = load_rules().settings.approval_limit
    new_limit = int(current_limit) // 4
    rules_path = tmp_path / "rules.yaml"
    rules_path.write_text(
        DEFAULT_RULES_PATH.read_text(encoding="utf-8").replace(
            f"approval_limit: {current_limit}", f"approval_limit: {new_limit}"
        ),
        encoding="utf-8",
    )
    assert load_rules(rules_path).settings.approval_limit == new_limit

    result = generate_dataset(small_config(rules_path=rules_path))
    split = result.financial.payments.set_index("payment_id").loc[
        labelled_ids(result, "split_payment", "payment")
    ]

    assert result.evaluation.generation_metadata.approval_limit == str(new_limit)
    assert (split["amount"] < new_limit).all()
    assert result.evaluation.generation_metadata.dataset_id != (
        dataset.evaluation.generation_metadata.dataset_id
    )


def test_threshold_value_is_not_hardcoded_in_source() -> None:
    limit = int(load_rules().settings.approval_limit)
    digits = str(limit)
    pattern = re.compile(r"(?<![\d_.])" + "_?".join(digits) + r"(?![\d_])")
    offenders = [
        str(path.relative_to(PROJECT_ROOT))
        for path in (PROJECT_ROOT / "src").rglob("*.py")
        if pattern.search(path.read_text(encoding="utf-8"))
    ]

    assert offenders == []


# 9. Deterministic output --------------------------------------------------------------


def test_same_seed_and_config_reproduce_the_dataset_exactly(dataset: GeneratedDataset) -> None:
    again = generate_dataset(small_config())

    for table in PRIMARY_KEYS:
        pd.testing.assert_frame_equal(
            getattr(dataset.financial, table), getattr(again.financial, table)
        )
    pd.testing.assert_frame_equal(dataset.evaluation.ground_truth, again.evaluation.ground_truth)
    assert dataset.evaluation.generation_metadata == again.evaluation.generation_metadata
    assert dataset.evaluation.scenario_metadata == again.evaluation.scenario_metadata


def test_a_different_seed_gives_a_different_dataset(dataset: GeneratedDataset) -> None:
    other = generate_dataset(small_config(seed=SEED + 1))

    assert not other.financial.payments.equals(dataset.financial.payments)
    assert other.evaluation.generation_metadata.dataset_id != (
        dataset.evaluation.generation_metadata.dataset_id
    )


# 10. Ground truth is not part of detector input ---------------------------------------


def test_detector_input_has_no_ground_truth_table_or_label_columns(
    dataset: GeneratedDataset, tables: dict[str, pd.DataFrame]
) -> None:
    financial_fields = {field.name for field in dataclasses.fields(dataset.financial)}

    assert "ground_truth" not in financial_fields
    assert "ground_truth" not in tables
    for name, frame in tables.items():
        assert not LABEL_COLUMNS & set(frame.columns), name
        assert list(frame.columns) == list(DETECTOR_TABLE_SCHEMAS[name].columns), name


def test_seed_is_only_in_evaluation_metadata(dataset: GeneratedDataset) -> None:
    assert dataset.evaluation.generation_metadata.seed == SEED
    assert "seed" not in dataset.financial.dataset_metadata.columns
    assert dataset.financial.dataset_metadata.at[0, "dataset_id"] == (
        dataset.evaluation.generation_metadata.dataset_id
    )


def test_injected_ground_truth_cannot_be_recovered_from_any_detector_column(
    dataset: GeneratedDataset, tables: dict[str, pd.DataFrame]
) -> None:
    scenario_ids = set(dataset.evaluation.ground_truth["scenario_id"])
    anomaly_types = set(dataset.evaluation.ground_truth["anomaly_type"])

    for name, frame in tables.items():
        for column in frame.columns:
            values = set(frame[column].astype(str))
            assert not values & scenario_ids, (name, column)
            assert not values & anomaly_types, (name, column)
