import dataclasses
import os
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config import DEFAULT_RULES_PATH, RulesConfigError, load_rules
from src.generate.entities import EMPLOYEE_DTYPES, PURCHASE_ORDER_DTYPES, VENDOR_DTYPES
from src.generate.generator import (
    DATASET_METADATA_DTYPES,
    RANDOM_STREAMS,
    FinancialTables,
    GeneratedDataset,
    GeneratorConfig,
    generate_dataset,
    make_dataset_id,
)
from src.generate.scenarios import (
    GROUND_TRUTH_DTYPES,
    MIN_BENFORD_TRANSACTIONS_PER_VENDOR,
    InsufficientDataError,
)
from src.generate.transactions import INVOICE_DTYPES, PAYMENT_DTYPES

ALL_ANOMALY_TYPES = {
    "duplicate_invoice",
    "split_payment",
    "three_way_mismatch",
    "vendor_outlier",
    "segregation_of_duties",
    "benford_deviation",
    "shared_bank_account",
    "similar_vendor_name",
}
FINANCIAL_TABLES = ("vendors", "employees", "purchase_orders", "invoices", "payments")
LABEL_COLUMNS = {"scenario_id", "anomaly_type", "injected", "entity_type", "seed"}


def small_config(**overrides: Any) -> GeneratorConfig:
    settings: dict[str, Any] = {
        "seed": 7,
        "vendor_count": 60,
        "employee_count": 15,
        "purchase_order_count": 500,
        "similar_name_related_count": 4,
        "similar_name_decoy_count": 3,
        "duplicate_invoice_count": 8,
        "benford_vendor_count": 1,
        "benford_transactions_per_vendor": MIN_BENFORD_TRANSACTIONS_PER_VENDOR,
        "split_payment_count": 6,
        "invoice_exceeds_po_count": 4,
        "payment_differs_count": 4,
        "segregation_of_duties_count": 6,
        "shared_bank_account_group_count": 3,
        "vendor_outlier_count": 3,
    }
    settings.update(overrides)
    return GeneratorConfig(**settings)


ZERO_SCENARIOS: dict[str, int] = {
    "similar_name_related_count": 0,
    "similar_name_decoy_count": 0,
    "duplicate_invoice_count": 0,
    "benford_vendor_count": 0,
    "split_payment_count": 0,
    "invoice_exceeds_po_count": 0,
    "payment_differs_count": 0,
    "segregation_of_duties_count": 0,
    "shared_bank_account_group_count": 0,
    "vendor_outlier_count": 0,
}


@pytest.fixture(scope="module")
def dataset() -> GeneratedDataset:
    return generate_dataset(small_config())


def assert_frames_equal(first: FinancialTables, second: FinancialTables) -> None:
    for table in (*FINANCIAL_TABLES, "dataset_metadata"):
        pd.testing.assert_frame_equal(getattr(first, table), getattr(second, table))


# --- Result structure -----------------------------------------------------------------


def test_result_separates_detector_input_from_evaluation_data(dataset: GeneratedDataset) -> None:
    financial_fields = {f.name for f in dataclasses.fields(dataset.financial)}

    assert financial_fields == {*FINANCIAL_TABLES, "dataset_metadata"}
    assert "ground_truth" not in financial_fields
    assert isinstance(dataset.evaluation.ground_truth, pd.DataFrame)


@pytest.mark.parametrize(
    ("table", "dtypes"),
    [
        ("vendors", VENDOR_DTYPES),
        ("employees", EMPLOYEE_DTYPES),
        ("purchase_orders", PURCHASE_ORDER_DTYPES),
        ("invoices", INVOICE_DTYPES),
        ("payments", PAYMENT_DTYPES),
        ("dataset_metadata", DATASET_METADATA_DTYPES),
    ],
)
def test_financial_tables_have_exact_schemas(
    dataset: GeneratedDataset, table: str, dtypes: dict[str, str]
) -> None:
    frame = getattr(dataset.financial, table)

    assert list(frame.columns) == list(dtypes)
    for column, dtype in dtypes.items():
        if dtype == "str":
            assert pd.api.types.is_string_dtype(frame[column]), (table, column)
        else:
            assert frame[column].dtype == np.dtype(dtype), (table, column)


def test_no_label_columns_leak_into_detector_input(dataset: GeneratedDataset) -> None:
    for table in (*FINANCIAL_TABLES, "dataset_metadata"):
        assert not LABEL_COLUMNS & set(getattr(dataset.financial, table).columns), table


def test_detector_metadata_has_dataset_id_but_not_the_seed(dataset: GeneratedDataset) -> None:
    metadata = dataset.financial.dataset_metadata

    assert len(metadata) == 1
    assert metadata.at[0, "dataset_id"] == dataset.evaluation.generation_metadata.dataset_id
    assert metadata.at[0, "source"] == "synthetic"
    assert "seed" not in metadata.columns


def test_generation_metadata_records_dataset_id_and_seed(dataset: GeneratedDataset) -> None:
    metadata = dataset.evaluation.generation_metadata
    config = small_config()

    assert metadata.dataset_id == make_dataset_id(config, metadata.rules_config_sha256)
    assert metadata.seed == config.seed
    assert metadata.config_sha256 == config.fingerprint()
    assert metadata.approval_limit == str(load_rules().settings.approval_limit)
    assert len(metadata.rules_config_sha256) == 64


def test_generation_metadata_row_counts_match_the_tables(dataset: GeneratedDataset) -> None:
    row_counts = dataset.evaluation.generation_metadata.row_counts

    assert row_counts == {t: len(getattr(dataset.financial, t)) for t in FINANCIAL_TABLES}


# --- All scenarios injected -----------------------------------------------------------


def test_all_eight_anomaly_types_are_present_with_configured_counts(
    dataset: GeneratedDataset,
) -> None:
    config = small_config()
    expected = {
        "similar_vendor_name": config.similar_name_related_count,
        "duplicate_invoice": config.duplicate_invoice_count,
        "benford_deviation": config.benford_vendor_count,
        "split_payment": config.split_payment_count,
        "three_way_mismatch": config.invoice_exceeds_po_count + config.payment_differs_count,
        "segregation_of_duties": config.segregation_of_duties_count,
        "shared_bank_account": config.shared_bank_account_group_count,
        "vendor_outlier": config.vendor_outlier_count,
    }
    ground_truth = dataset.evaluation.ground_truth

    assert dataset.evaluation.generation_metadata.scenario_counts == expected
    assert set(ground_truth["anomaly_type"]) == ALL_ANOMALY_TYPES
    assert ground_truth.groupby("anomaly_type")["scenario_id"].nunique().to_dict() == expected
    assert {m.anomaly_type for m in dataset.evaluation.scenario_metadata} == ALL_ANOMALY_TYPES


def test_ground_truth_schema_and_unique_rows(dataset: GeneratedDataset) -> None:
    ground_truth = dataset.evaluation.ground_truth

    assert list(ground_truth.columns) == list(GROUND_TRUTH_DTYPES)
    assert not ground_truth.duplicated(["scenario_id", "entity_type", "entity_id"]).any()
    assert ground_truth["scenario_id"].str.split("-").str[0].isin(ALL_ANOMALY_TYPES).all()


@pytest.mark.parametrize(
    ("entity_type", "table", "id_column"),
    [
        ("vendor", "vendors", "vendor_id"),
        ("employee", "employees", "employee_id"),
        ("purchase_order", "purchase_orders", "po_id"),
        ("invoice", "invoices", "invoice_id"),
        ("payment", "payments", "payment_id"),
    ],
)
def test_ground_truth_references_existing_records(
    dataset: GeneratedDataset, entity_type: str, table: str, id_column: str
) -> None:
    ground_truth = dataset.evaluation.ground_truth
    referenced = ground_truth.loc[ground_truth["entity_type"] == entity_type, "entity_id"]

    assert referenced.isin(getattr(dataset.financial, table)[id_column]).all()


# --- Integrity of the combined dataset ------------------------------------------------


@pytest.mark.parametrize(
    ("table", "id_column"),
    [
        ("vendors", "vendor_id"),
        ("employees", "employee_id"),
        ("purchase_orders", "po_id"),
        ("invoices", "invoice_id"),
        ("payments", "payment_id"),
    ],
)
def test_ids_are_unique_across_the_dataset(
    dataset: GeneratedDataset, table: str, id_column: str
) -> None:
    assert getattr(dataset.financial, table)[id_column].is_unique


def test_all_foreign_keys_are_valid(dataset: GeneratedDataset) -> None:
    financial = dataset.financial
    vendor_ids = financial.vendors["vendor_id"]
    employee_ids = financial.employees["employee_id"]

    assert financial.purchase_orders["vendor_id"].isin(vendor_ids).all()
    assert financial.invoices["vendor_id"].isin(vendor_ids).all()
    assert financial.invoices["po_id"].isin(financial.purchase_orders["po_id"]).all()
    assert financial.payments["vendor_id"].isin(vendor_ids).all()
    assert financial.payments["invoice_id"].isin(financial.invoices["invoice_id"]).all()
    assert financial.payments["approver_id"].isin(employee_ids).all()
    assert financial.payments["creator_id"].isin(employee_ids).all()


def test_every_invoice_number_is_present(dataset: GeneratedDataset) -> None:
    assert dataset.financial.invoices["invoice_number"].notna().all()


def test_amounts_are_positive(dataset: GeneratedDataset) -> None:
    financial = dataset.financial

    assert (financial.purchase_orders["approved_amount"] > 0).all()
    assert (financial.invoices["amount"] > 0).all()
    assert (financial.payments["amount"] > 0).all()


# --- Reproducibility and independence of random streams -------------------------------


def test_same_seed_and_config_reproduce_the_same_dataset(dataset: GeneratedDataset) -> None:
    again = generate_dataset(small_config())

    assert_frames_equal(dataset.financial, again.financial)
    pd.testing.assert_frame_equal(dataset.evaluation.ground_truth, again.evaluation.ground_truth)
    assert dataset.evaluation.generation_metadata == again.evaluation.generation_metadata
    assert dataset.evaluation.scenario_metadata == again.evaluation.scenario_metadata


def test_different_seeds_give_different_datasets(dataset: GeneratedDataset) -> None:
    other = generate_dataset(small_config(seed=8))

    assert not dataset.financial.payments.equals(other.financial.payments)
    assert other.evaluation.generation_metadata.dataset_id != (
        dataset.evaluation.generation_metadata.dataset_id
    )


def test_dataset_id_depends_on_seed_and_configuration() -> None:
    base, rules = small_config(), "a" * 64

    assert make_dataset_id(base, rules) == make_dataset_id(small_config(), rules)
    assert make_dataset_id(base, rules) != make_dataset_id(small_config(seed=8), rules)
    assert make_dataset_id(base, rules) != make_dataset_id(
        small_config(split_payment_count=7), rules
    )
    assert make_dataset_id(base, rules) != make_dataset_id(base, "b" * 64)
    assert make_dataset_id(base, rules).startswith("synthetic-7-")


def test_changing_a_scenario_count_leaves_normal_entities_unchanged(
    dataset: GeneratedDataset,
) -> None:
    changed = generate_dataset(small_config(split_payment_count=2))
    normal_vendor_count = small_config().vendor_count

    pd.testing.assert_frame_equal(dataset.financial.employees, changed.financial.employees)
    pd.testing.assert_frame_equal(
        dataset.financial.vendors.head(normal_vendor_count),
        changed.financial.vendors.head(normal_vendor_count),
    )
    duplicates = dataset.evaluation.ground_truth.query("anomaly_type == 'duplicate_invoice'")
    changed_duplicates = changed.evaluation.ground_truth.query(
        "anomaly_type == 'duplicate_invoice'"
    )
    pd.testing.assert_series_equal(
        duplicates.loc[~duplicates["injected"], "entity_id"].reset_index(drop=True),
        changed_duplicates.loc[~changed_duplicates["injected"], "entity_id"].reset_index(drop=True),
    )


def test_random_streams_are_distinct_and_named_once() -> None:
    assert len(RANDOM_STREAMS) == len(set(RANDOM_STREAMS))


# --- Configurable size ----------------------------------------------------------------


def test_dataset_size_follows_configuration() -> None:
    config = small_config(vendor_count=40, employee_count=10, purchase_order_count=300)
    result = generate_dataset(config)
    added_vendors = len(result.financial.vendors) - config.vendor_count

    assert len(result.financial.employees) == 10
    assert result.financial.vendors["vendor_id"].head(40).tolist() == [
        f"V{i:06d}" for i in range(1, 41)
    ]
    assert added_vendors > 0
    assert len(result.financial.purchase_orders) > 300


def test_zero_scenario_counts_give_clean_normal_data() -> None:
    config = small_config(**ZERO_SCENARIOS)
    result = generate_dataset(config)
    payments = result.financial.payments

    assert result.evaluation.ground_truth.empty
    assert len(result.financial.purchase_orders) == config.purchase_order_count
    assert len(result.financial.vendors) == config.vendor_count
    assert payments["invoice_id"].is_unique
    assert (payments["creator_id"] != payments["approver_id"]).all()
    assert set(result.evaluation.generation_metadata.scenario_counts.values()) == {0}


def test_too_small_dataset_for_requested_scenarios_raises() -> None:
    with pytest.raises(InsufficientDataError):
        generate_dataset(small_config(vendor_count=5, purchase_order_count=20))


# --- Side effects and configuration errors --------------------------------------------


def test_generation_writes_no_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    generate_dataset(small_config(**ZERO_SCENARIOS))

    assert list(tmp_path.iterdir()) == []
    assert os.getcwd() == str(tmp_path)


def test_uses_the_configured_rules_file(tmp_path: Path) -> None:
    rules_path = tmp_path / "rules.yaml"
    rules_path.write_text(
        DEFAULT_RULES_PATH.read_text(encoding="utf-8").replace(
            f"approval_limit: {load_rules().settings.approval_limit}", "approval_limit: 50000"
        ),
        encoding="utf-8",
    )

    result = generate_dataset(small_config(rules_path=rules_path))
    split_payments = result.evaluation.ground_truth.query(
        "anomaly_type == 'split_payment' and entity_type == 'payment'"
    )
    amounts = result.financial.payments.set_index("payment_id").loc[
        split_payments["entity_id"], "amount"
    ]

    assert result.evaluation.generation_metadata.approval_limit == "50000"
    assert (amounts < 50_000).all()


def test_invalid_rules_file_raises(tmp_path: Path) -> None:
    rules_path = tmp_path / "rules.yaml"
    rules_path.write_text("settings: {}\n", encoding="utf-8")

    with pytest.raises(RulesConfigError):
        generate_dataset(small_config(rules_path=rules_path))


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"seed": -1}, ValueError, "seed"),
        ({"seed": 1.5}, TypeError, "seed"),
        ({"vendor_count": -3}, ValueError, "vendor_count"),
        ({"split_payment_count": "4"}, TypeError, "split_payment_count"),
        ({"period_start": "2025-04-01"}, TypeError, "period_start"),
        ({"period_start": date(2026, 4, 1)}, ValueError, "after period_end"),
        ({"po_amounts": None}, TypeError, "po_amounts"),
        ({"rules_path": "config/rules.yaml"}, TypeError, "rules_path"),
        ({"benford_transactions_per_vendor": -1}, ValueError, "benford_transactions"),
    ],
)
def test_invalid_configuration_is_rejected(
    overrides: dict[str, Any], error: type, message: str
) -> None:
    with pytest.raises(error, match=message):
        small_config(**overrides)


def test_generate_dataset_requires_a_config() -> None:
    with pytest.raises(TypeError, match="GeneratorConfig"):
        generate_dataset({"seed": 1})  # type: ignore[arg-type]
