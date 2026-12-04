from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.generate.generator import GeneratedDataset, GeneratorConfig, generate_dataset
from src.generate.scenarios import MIN_BENFORD_TRANSACTIONS_PER_VENDOR
from src.ingestion.validation import DETECTOR_TABLE_SCHEMAS, LABEL_COLUMNS, detector_tables_from
from src.storage.analytical_db import (
    FINANCIAL_TABLES,
    IN_MEMORY,
    AnalyticalDatabase,
    AnalyticalSchemaError,
)

Tables = dict[str, pd.DataFrame]


def small_dataset(seed: int) -> GeneratedDataset:
    return generate_dataset(
        GeneratorConfig(
            seed=seed,
            vendor_count=40,
            employee_count=10,
            purchase_order_count=200,
            similar_name_related_count=2,
            similar_name_decoy_count=1,
            duplicate_invoice_count=3,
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


@pytest.fixture(scope="module")
def dataset() -> GeneratedDataset:
    return small_dataset(11)


@pytest.fixture
def tables(dataset: GeneratedDataset) -> Tables:
    return {
        name: frame.copy(deep=True)
        for name, frame in detector_tables_from(dataset.financial).items()
    }


@pytest.fixture
def database() -> Iterator[AnalyticalDatabase]:
    with AnalyticalDatabase.in_memory() as database:
        yield database


@pytest.fixture
def loaded(database: AnalyticalDatabase, tables: Tables) -> AnalyticalDatabase:
    database.load_tables(tables)
    return database


def expected_counts(tables: Tables) -> dict[str, int]:
    return {name: len(frame) for name, frame in tables.items()}


# --- Schema ---------------------------------------------------------------------------


def test_schema_definition_matches_the_validator_schema() -> None:
    assert {t.name: t.column_names for t in FINANCIAL_TABLES} == {
        name: schema.columns for name, schema in DETECTOR_TABLE_SCHEMAS.items()
    }


def test_create_schema_creates_the_six_financial_tables(database: AnalyticalDatabase) -> None:
    database.create_schema()

    assert database.table_names() == sorted(DETECTOR_TABLE_SCHEMAS)
    assert database.row_counts() == {name: 0 for name in DETECTOR_TABLE_SCHEMAS}


def test_columns_use_the_data_dictionary_types(database: AnalyticalDatabase) -> None:
    database.create_schema()

    assert database.column_types("payments") == {
        "payment_id": "VARCHAR",
        "invoice_id": "VARCHAR",
        "vendor_id": "VARCHAR",
        "amount": "DECIMAL(18,2)",
        "approver_id": "VARCHAR",
        "creator_id": "VARCHAR",
        "paid_at": "TIMESTAMP",
    }
    assert database.column_types("invoices")["invoice_date"] == "DATE"
    assert database.column_types("purchase_orders")["approved_amount"] == "DECIMAL(18,2)"
    assert database.column_types("dataset_metadata")["period_start"] == "DATE"


def test_create_schema_replaces_existing_tables_and_rows(loaded: AnalyticalDatabase) -> None:
    loaded.create_schema()

    assert loaded.row_counts() == {name: 0 for name in DETECTOR_TABLE_SCHEMAS}


def test_create_schema_twice_is_safe(database: AnalyticalDatabase) -> None:
    database.create_schema()
    database.create_schema()

    assert database.table_names() == sorted(DETECTOR_TABLE_SCHEMAS)


# --- Loading --------------------------------------------------------------------------


def test_load_returns_and_stores_every_row(database: AnalyticalDatabase, tables: Tables) -> None:
    counts = database.load_tables(tables)

    assert counts == expected_counts(tables)
    assert database.row_counts() == expected_counts(tables)


@pytest.mark.parametrize(
    ("table", "key"),
    [
        ("vendors", "vendor_id"),
        ("employees", "employee_id"),
        ("purchase_orders", "po_id"),
        ("invoices", "invoice_id"),
        ("payments", "payment_id"),
    ],
)
def test_loaded_rows_round_trip(
    loaded: AnalyticalDatabase, tables: Tables, table: str, key: str
) -> None:
    stored = loaded.read_table(table).set_index(key).sort_index()
    source = tables[table].set_index(key).sort_index()

    assert list(stored.index) == list(source.index)
    for column in source.columns:
        if pd.api.types.is_float_dtype(source[column]):
            np.testing.assert_array_equal(stored[column].round(2), source[column].round(2))
        elif pd.api.types.is_datetime64_any_dtype(source[column]):
            assert (stored[column] == source[column]).all(), column
        else:
            assert stored[column].astype(str).tolist() == source[column].astype(str).tolist(), (
                column
            )


def test_money_totals_are_exact_decimals(loaded: AnalyticalDatabase, tables: Tables) -> None:
    stored_total = loaded.connection.execute("SELECT sum(amount) FROM payments").fetchone()[0]
    source_total = sum(Decimal(f"{amount:.2f}") for amount in tables["payments"]["amount"])

    assert isinstance(stored_total, Decimal)
    assert stored_total == source_total


def test_dates_are_stored_as_dates(loaded: AnalyticalDatabase) -> None:
    value = loaded.connection.execute("SELECT invoice_date FROM invoices LIMIT 1").fetchone()[0]

    assert type(value).__name__ == "date"


def test_reloading_replaces_the_previous_dataset(
    loaded: AnalyticalDatabase, tables: Tables
) -> None:
    other = detector_tables_from(small_dataset(12).financial)

    loaded.load_tables(other)

    assert loaded.row_counts() == expected_counts(other)
    stored_id = loaded.query("SELECT dataset_id FROM dataset_metadata").at[0, "dataset_id"]
    assert stored_id == other["dataset_metadata"].at[0, "dataset_id"]
    assert stored_id != tables["dataset_metadata"].at[0, "dataset_id"]


def test_load_does_not_modify_the_input(database: AnalyticalDatabase, tables: Tables) -> None:
    snapshot = {name: frame.copy(deep=True) for name, frame in tables.items()}

    database.load_tables(tables)

    for name, frame in tables.items():
        pd.testing.assert_frame_equal(frame, snapshot[name])


def test_no_temporary_views_are_left_behind(loaded: AnalyticalDatabase) -> None:
    names = loaded.connection.execute(
        "SELECT table_name FROM information_schema.tables ORDER BY table_name"
    ).fetchall()

    assert [row[0] for row in names] == sorted(DETECTOR_TABLE_SCHEMAS)


# --- Ground truth stays out -----------------------------------------------------------


def test_ground_truth_table_is_refused(
    database: AnalyticalDatabase, tables: Tables, dataset: GeneratedDataset
) -> None:
    tables["ground_truth"] = dataset.evaluation.ground_truth

    with pytest.raises(AnalyticalSchemaError, match="ground truth never belongs"):
        database.load_tables(tables)

    assert database.table_names() == []


@pytest.mark.parametrize("column", ["injected", "anomaly_type", "scenario_id", "is_fraud"])
def test_label_columns_are_refused(
    database: AnalyticalDatabase, tables: Tables, column: str
) -> None:
    tables["payments"] = tables["payments"].assign(**{column: False})

    with pytest.raises(AnalyticalSchemaError, match=f"unexpected \\['{column}'\\]"):
        database.load_tables(tables)


def test_loaded_database_contains_no_ground_truth_or_labels(loaded: AnalyticalDatabase) -> None:
    columns = loaded.connection.execute(
        "SELECT table_name, column_name FROM information_schema.columns"
    ).fetchall()

    assert "ground_truth" not in loaded.table_names()
    assert not {column for _, column in columns} & LABEL_COLUMNS


# --- Schema mismatches and constraint violations --------------------------------------


def test_missing_table_is_refused(database: AnalyticalDatabase, tables: Tables) -> None:
    del tables["employees"]

    with pytest.raises(AnalyticalSchemaError, match="missing tables to load: \\['employees'\\]"):
        database.load_tables(tables)


def test_missing_column_is_refused(database: AnalyticalDatabase, tables: Tables) -> None:
    tables["invoices"] = tables["invoices"].drop(columns="invoice_number")

    with pytest.raises(AnalyticalSchemaError, match="missing \\['invoice_number'\\]"):
        database.load_tables(tables)


def test_non_dataframe_is_refused(database: AnalyticalDatabase, tables: Tables) -> None:
    tables["vendors"] = tables["vendors"].to_dict()  # type: ignore[assignment]

    with pytest.raises(AnalyticalSchemaError, match="must be a pandas DataFrame"):
        database.load_tables(tables)


def corrupt(tables: Tables, table: str, column: str, value: Any, row: int = 0) -> None:
    frame = tables[table]
    if value is None or isinstance(value, str):
        frame[column] = frame[column].astype(object)
    frame.loc[frame.index[row], column] = value


@pytest.mark.parametrize(
    ("table", "column", "value"),
    [
        ("payments", "invoice_id", "INV999999"),
        ("invoices", "po_id", "PO999999"),
        ("payments", "approver_id", "E999999"),
        ("payments", "amount", -10.0),
        ("purchase_orders", "approved_amount", 0.0),
        ("invoices", "invoice_number", None),
        ("vendors", "vendor_id", "V000002"),
    ],
    ids=[
        "dangling-invoice",
        "dangling-po",
        "unknown-approver",
        "negative-amount",
        "zero-approved",
        "null-invoice-number",
        "duplicate-vendor-id",
    ],
)
def test_constraint_violation_rolls_back_the_whole_load(
    loaded: AnalyticalDatabase, tables: Tables, table: str, column: str, value: Any
) -> None:
    before = loaded.row_counts()
    bad = {name: frame.copy(deep=True) for name, frame in tables.items()}
    corrupt(bad, table, column, value)

    with pytest.raises(duckdb.ConstraintException):
        loaded.load_tables(bad)

    assert loaded.row_counts() == before
    assert loaded.table_names() == sorted(DETECTOR_TABLE_SCHEMAS)
    leftover = loaded.connection.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_name LIKE '\\_load\\_%' ESCAPE '\\'"
    ).fetchall()
    assert leftover == []


def test_null_tax_id_is_allowed(database: AnalyticalDatabase, tables: Tables) -> None:
    corrupt(tables, "vendors", "tax_id", None)

    database.load_tables(tables)

    assert database.query("SELECT count(*) AS n FROM vendors WHERE tax_id IS NULL").at[0, "n"] == 1


# --- Querying -------------------------------------------------------------------------


def test_parameterized_query_filters_by_value(loaded: AnalyticalDatabase, tables: Tables) -> None:
    vendor_id = tables["payments"]["vendor_id"].iloc[0]

    result = loaded.query(
        "SELECT payment_id FROM payments WHERE vendor_id = ? AND amount > ? ORDER BY payment_id",
        [vendor_id, 0],
    )
    expected = sorted(
        tables["payments"].loc[tables["payments"]["vendor_id"] == vendor_id, "payment_id"]
    )

    assert result["payment_id"].tolist() == expected


def test_parameters_are_bound_not_spliced_into_sql(loaded: AnalyticalDatabase) -> None:
    hostile = "V000001' OR '1'='1"

    result = loaded.query("SELECT count(*) AS n FROM vendors WHERE vendor_id = ?", [hostile])

    assert result.at[0, "n"] == 0
    assert "vendors" in loaded.table_names()


def test_aggregate_query_matches_pandas(loaded: AnalyticalDatabase, tables: Tables) -> None:
    stored = loaded.query(
        "SELECT vendor_id, count(*) AS payments FROM payments GROUP BY vendor_id ORDER BY vendor_id"
    ).set_index("vendor_id")["payments"]
    expected = tables["payments"].groupby("vendor_id").size().sort_index()

    assert stored.to_dict() == expected.to_dict()


def test_query_without_parameters(loaded: AnalyticalDatabase) -> None:
    assert loaded.query("SELECT count(*) AS n FROM dataset_metadata").at[0, "n"] == 1


@pytest.mark.parametrize("method", ["read_table", "column_types"])
def test_unknown_table_names_are_refused(loaded: AnalyticalDatabase, method: str) -> None:
    with pytest.raises(AnalyticalSchemaError, match="unknown analytical table"):
        getattr(loaded, method)("ground_truth; DROP TABLE vendors")


# --- Connection management ------------------------------------------------------------


def test_in_memory_databases_are_isolated(tables: Tables) -> None:
    with AnalyticalDatabase.in_memory() as first, AnalyticalDatabase.in_memory() as second:
        first.load_tables(tables)

        assert second.table_names() == []
        assert first.location == IN_MEMORY


def test_persistent_database_survives_reopening(tmp_path: Path, tables: Tables) -> None:
    path = tmp_path / "analytics.duckdb"
    with AnalyticalDatabase.open(path) as database:
        database.load_tables(tables)

    with AnalyticalDatabase.open(path, read_only=True) as reopened:
        assert reopened.row_counts() == expected_counts(tables)
        assert reopened.location == str(path)
        with pytest.raises(duckdb.Error):
            reopened.create_schema()


def test_open_requires_an_existing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="directory"):
        AnalyticalDatabase.open(tmp_path / "missing" / "analytics.duckdb")


def test_read_only_open_requires_an_existing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="read-only"):
        AnalyticalDatabase.open(tmp_path / "absent.duckdb", read_only=True)


def test_open_requires_a_path_object() -> None:
    with pytest.raises(TypeError, match="pathlib.Path"):
        AnalyticalDatabase.open("analytics.duckdb")  # type: ignore[arg-type]


def test_closed_database_cannot_be_used() -> None:
    database = AnalyticalDatabase.in_memory()
    database.close()
    database.close()

    assert database.is_closed
    with pytest.raises(RuntimeError, match="closed"):
        database.table_names()


def test_context_manager_closes_on_error() -> None:
    with pytest.raises(ValueError, match="boom"), AnalyticalDatabase.in_memory() as database:
        raise ValueError("boom")

    assert database.is_closed


def test_fetch_records_keeps_exact_decimal_and_date_types(
    loaded: AnalyticalDatabase, tables: Tables
) -> None:
    invoice_id = tables["invoices"]["invoice_id"].iloc[0]

    (record,) = loaded.fetch_records(
        "SELECT invoice_id, amount, invoice_date FROM invoices WHERE invoice_id = ?", [invoice_id]
    )

    assert set(record) == {"invoice_id", "amount", "invoice_date"}
    assert isinstance(record["amount"], Decimal)
    assert record["amount"] == Decimal(f"{tables['invoices']['amount'].iloc[0]:.2f}")
    assert type(record["invoice_date"]).__name__ == "date"


def test_fetch_records_returns_empty_list_when_nothing_matches(loaded: AnalyticalDatabase) -> None:
    assert loaded.fetch_records("SELECT * FROM vendors WHERE vendor_id = ?", ["none"]) == []


def test_named_parameters_are_bound(loaded: AnalyticalDatabase, tables: Tables) -> None:
    vendor_id = tables["payments"]["vendor_id"].iloc[0]

    named = loaded.fetch_records(
        "SELECT count(*) AS n FROM payments WHERE vendor_id = $vendor", {"vendor": vendor_id}
    )
    positional = loaded.query("SELECT count(*) AS n FROM payments WHERE vendor_id = ?", [vendor_id])

    assert named[0]["n"] == positional.at[0, "n"] > 0


def test_a_bare_string_is_not_accepted_as_parameters(loaded: AnalyticalDatabase) -> None:
    with pytest.raises(TypeError, match="not a string"):
        loaded.query("SELECT ?", "V000001")
