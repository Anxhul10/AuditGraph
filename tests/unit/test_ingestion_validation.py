from collections.abc import Callable
from typing import Any

import pandas as pd
import pytest

from src.generate.entities import EMPLOYEE_DTYPES, PURCHASE_ORDER_DTYPES, VENDOR_DTYPES
from src.generate.generator import (
    DATASET_METADATA_DTYPES,
    GeneratedDataset,
    GeneratorConfig,
    generate_dataset,
)
from src.generate.scenarios import GROUND_TRUTH_DTYPES, MIN_BENFORD_TRANSACTIONS_PER_VENDOR
from src.generate.transactions import INVOICE_DTYPES, PAYMENT_DTYPES
from src.ingestion.validation import (
    DETECTOR_TABLE_SCHEMAS,
    GROUND_TRUTH_SCHEMA,
    Constraint,
    DatasetValidationError,
    ValidationIssue,
    ValidationReport,
    detector_tables_from,
    validate_dataset,
    validate_detector_tables,
    validate_ground_truth,
)

Tables = dict[str, pd.DataFrame]


@pytest.fixture(scope="module")
def dataset() -> GeneratedDataset:
    return generate_dataset(
        GeneratorConfig(
            seed=3,
            vendor_count=50,
            employee_count=12,
            purchase_order_count=300,
            similar_name_related_count=3,
            similar_name_decoy_count=2,
            duplicate_invoice_count=5,
            benford_vendor_count=1,
            benford_transactions_per_vendor=MIN_BENFORD_TRANSACTIONS_PER_VENDOR,
            split_payment_count=4,
            invoice_exceeds_po_count=3,
            payment_differs_count=3,
            segregation_of_duties_count=4,
            shared_bank_account_group_count=2,
            vendor_outlier_count=2,
        )
    )


@pytest.fixture
def tables(dataset: GeneratedDataset) -> Tables:
    """A fresh deep copy for each test, so corruptions never leak between tests."""
    return {
        name: frame.copy(deep=True)
        for name, frame in detector_tables_from(dataset.financial).items()
    }


@pytest.fixture
def ground_truth(dataset: GeneratedDataset) -> pd.DataFrame:
    return dataset.evaluation.ground_truth.copy(deep=True)


def issues_for(
    report: ValidationReport, table: str, constraint: Constraint
) -> list[ValidationIssue]:
    return [i for i in report.issues if i.table == table and i.constraint == constraint]


def set_value(frame: pd.DataFrame, row: int, column: str, value: Any) -> None:
    if value is None or (
        isinstance(value, str) and not pd.api.types.is_string_dtype(frame[column])
    ):
        frame[column] = frame[column].astype(object)
    frame.loc[frame.index[row], column] = value


# --- Valid data -----------------------------------------------------------------------


def test_generated_dataset_passes_all_checks(tables: Tables, ground_truth: pd.DataFrame) -> None:
    report = validate_dataset(tables, ground_truth)

    assert report.is_valid, [str(issue) for issue in report.issues]
    report.raise_if_invalid()


def test_validation_does_not_modify_inputs(
    dataset: GeneratedDataset, tables: Tables, ground_truth: pd.DataFrame
) -> None:
    set_value(tables["payments"], 0, "amount", -5.0)
    snapshot = {name: frame.copy(deep=True) for name, frame in tables.items()}
    ground_truth_snapshot = ground_truth.copy(deep=True)

    validate_dataset(tables, ground_truth)

    for name, frame in tables.items():
        pd.testing.assert_frame_equal(frame, snapshot[name])
    pd.testing.assert_frame_equal(ground_truth, ground_truth_snapshot)
    assert tables["payments"].iloc[0]["amount"] == -5.0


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
def test_validator_schema_matches_generator_schema(table: str, dtypes: dict[str, str]) -> None:
    assert DETECTOR_TABLE_SCHEMAS[table].columns == tuple(dtypes)


def test_ground_truth_schema_matches_generator() -> None:
    assert GROUND_TRUTH_SCHEMA.columns == tuple(GROUND_TRUTH_DTYPES)


# --- 1. Required tables ---------------------------------------------------------------


@pytest.mark.parametrize("table", list(DETECTOR_TABLE_SCHEMAS))
def test_missing_table_is_reported(tables: Tables, table: str) -> None:
    del tables[table]

    report = validate_detector_tables(tables)

    assert issues_for(report, table, Constraint.MISSING_TABLE)


def test_non_dataframe_table_is_reported(tables: Tables) -> None:
    tables["vendors"] = tables["vendors"].to_dict()  # type: ignore[assignment]

    report = validate_detector_tables(tables)

    assert issues_for(report, "vendors", Constraint.NOT_A_DATAFRAME)


def test_unexpected_table_is_reported(tables: Tables) -> None:
    tables["notes"] = pd.DataFrame({"text": ["hello"]})

    assert issues_for(validate_detector_tables(tables), "notes", Constraint.UNEXPECTED_TABLE)


# --- 2. Required columns --------------------------------------------------------------


@pytest.mark.parametrize(
    ("table", "column"),
    [
        ("vendors", "bank_account"),
        ("employees", "department"),
        ("purchase_orders", "approved_amount"),
        ("invoices", "invoice_number"),
        ("payments", "approver_id"),
        ("dataset_metadata", "dataset_id"),
    ],
)
def test_missing_column_is_reported(tables: Tables, table: str, column: str) -> None:
    tables[table] = tables[table].drop(columns=column)

    issues = issues_for(validate_detector_tables(tables), table, Constraint.MISSING_COLUMN)

    assert [issue.column for issue in issues] == [column]


def test_missing_key_column_does_not_crash_dependent_checks(tables: Tables) -> None:
    tables["invoices"] = tables["invoices"].drop(columns="invoice_id")

    report = validate_detector_tables(tables)

    assert issues_for(report, "invoices", Constraint.MISSING_COLUMN)


def test_unexpected_column_is_reported(tables: Tables) -> None:
    tables["vendors"] = tables["vendors"].assign(region="North")

    issues = issues_for(validate_detector_tables(tables), "vendors", Constraint.UNEXPECTED_COLUMN)

    assert [issue.column for issue in issues] == ["region"]


# --- 3. Unique primary IDs ------------------------------------------------------------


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
def test_duplicate_primary_id_is_reported(tables: Tables, table: str, key: str) -> None:
    frame = tables[table]
    set_value(frame, 1, key, frame[key].iloc[0])

    issues = issues_for(validate_detector_tables(tables), table, Constraint.DUPLICATE_ID)

    assert len(issues) == 1
    assert issues[0].column == key
    assert issues[0].examples == (frame[key].iloc[0],)


def test_dataset_metadata_must_have_exactly_one_row(tables: Tables) -> None:
    metadata = tables["dataset_metadata"]
    tables["dataset_metadata"] = pd.concat([metadata, metadata.assign(dataset_id="other")])

    issues = issues_for(validate_detector_tables(tables), "dataset_metadata", Constraint.ROW_COUNT)

    assert issues and issues[0].count == 2


# --- 4. Foreign keys ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("table", "column", "bad_value"),
    [
        ("purchase_orders", "vendor_id", "V999999"),
        ("invoices", "po_id", "PO999999"),
        ("payments", "invoice_id", "INV999999"),
    ],
)
def test_dangling_foreign_key_is_reported(
    tables: Tables, table: str, column: str, bad_value: str
) -> None:
    set_value(tables[table], 0, column, bad_value)

    issues = issues_for(validate_detector_tables(tables), table, Constraint.FOREIGN_KEY)

    assert [issue.column for issue in issues] == [column]
    assert bad_value in issues[0].examples[0]


def test_deleting_a_referenced_vendor_breaks_every_reference(tables: Tables) -> None:
    vendor_id = tables["purchase_orders"]["vendor_id"].iloc[0]
    tables["vendors"] = tables["vendors"][tables["vendors"]["vendor_id"] != vendor_id]

    report = validate_detector_tables(tables)

    for table in ("purchase_orders", "invoices", "payments"):
        assert issues_for(report, table, Constraint.FOREIGN_KEY), table


# --- 5. Positive amounts --------------------------------------------------------------


@pytest.mark.parametrize(
    ("table", "column"),
    [("purchase_orders", "approved_amount"), ("invoices", "amount"), ("payments", "amount")],
)
@pytest.mark.parametrize("bad_amount", [0.0, -100.0])
def test_non_positive_amount_is_reported(
    tables: Tables, table: str, column: str, bad_amount: float
) -> None:
    set_value(tables[table], 2, column, bad_amount)

    issues = issues_for(validate_detector_tables(tables), table, Constraint.NON_POSITIVE_AMOUNT)

    assert len(issues) == 1 and issues[0].count == 1
    assert issues[0].examples == (tables[table].iloc[2][DETECTOR_TABLE_SCHEMAS[table].primary_key],)


def test_non_numeric_amount_is_reported(tables: Tables) -> None:
    tables["payments"]["amount"] = tables["payments"]["amount"].astype(str)

    issues = issues_for(validate_detector_tables(tables), "payments", Constraint.NON_NUMERIC_AMOUNT)

    assert [issue.column for issue in issues] == ["amount"]


# --- 6. Required values are not null --------------------------------------------------


@pytest.mark.parametrize(
    ("table", "column"),
    [
        ("vendors", "name"),
        ("purchase_orders", "created_at"),
        ("invoices", "invoice_number"),
        ("invoices", "amount"),
        ("payments", "creator_id"),
        ("payments", "paid_at"),
    ],
)
def test_null_in_required_column_is_reported(tables: Tables, table: str, column: str) -> None:
    set_value(tables[table], 0, column, None)

    issues = issues_for(validate_detector_tables(tables), table, Constraint.NULL_VALUE)

    assert [issue.column for issue in issues] == [column]
    assert issues[0].count == 1


def test_null_tax_id_is_allowed(tables: Tables) -> None:
    set_value(tables["vendors"], 0, "tax_id", None)

    assert validate_detector_tables(tables).is_valid


def test_null_foreign_key_is_reported_as_null_not_as_dangling(tables: Tables) -> None:
    set_value(tables["payments"], 0, "invoice_id", None)

    report = validate_detector_tables(tables)

    assert issues_for(report, "payments", Constraint.NULL_VALUE)
    assert not issues_for(report, "payments", Constraint.FOREIGN_KEY)


# --- 7 and 8. Vendor consistency ------------------------------------------------------


def other_vendor(tables: Tables, vendor_id: str) -> str:
    return tables["vendors"].loc[tables["vendors"]["vendor_id"] != vendor_id, "vendor_id"].iloc[0]


def test_invoice_vendor_different_from_po_vendor_is_reported(tables: Tables) -> None:
    invoices = tables["invoices"]
    invoice_id = invoices["invoice_id"].iloc[0]
    set_value(invoices, 0, "vendor_id", other_vendor(tables, invoices["vendor_id"].iloc[0]))

    issues = issues_for(validate_detector_tables(tables), "invoices", Constraint.VENDOR_MISMATCH)

    assert issues and issues[0].examples == (invoice_id,)


def test_payment_vendor_different_from_invoice_vendor_is_reported(tables: Tables) -> None:
    payments = tables["payments"]
    payment_id = payments["payment_id"].iloc[0]
    set_value(payments, 0, "vendor_id", other_vendor(tables, payments["vendor_id"].iloc[0]))

    report = validate_detector_tables(tables)

    issues = issues_for(report, "payments", Constraint.VENDOR_MISMATCH)
    assert issues and issues[0].examples == (payment_id,)
    assert not issues_for(report, "invoices", Constraint.VENDOR_MISMATCH)


def test_vendor_consistency_can_be_disabled_for_imported_data(tables: Tables) -> None:
    payments = tables["payments"]
    set_value(payments, 0, "vendor_id", other_vendor(tables, payments["vendor_id"].iloc[0]))

    assert validate_detector_tables(tables, require_vendor_consistency=False).is_valid


# --- 9. Payments reference valid employees --------------------------------------------


@pytest.mark.parametrize("column", ["approver_id", "creator_id"])
def test_payment_with_unknown_employee_is_reported(tables: Tables, column: str) -> None:
    set_value(tables["payments"], 0, column, "E999999")

    issues = issues_for(validate_detector_tables(tables), "payments", Constraint.FOREIGN_KEY)

    assert [issue.column for issue in issues] == [column]
    assert "employees.employee_id" in issues[0].message


# --- 10. Ground truth references generated entities -----------------------------------


@pytest.mark.parametrize(
    "entity_type", ["vendor", "employee", "purchase_order", "invoice", "payment"]
)
def test_ground_truth_reference_to_missing_entity_is_reported(
    tables: Tables, ground_truth: pd.DataFrame, entity_type: str
) -> None:
    extra = ground_truth.iloc[[0]].assign(entity_type=entity_type, entity_id="MISSING-1")
    corrupted = pd.concat([ground_truth, extra], ignore_index=True)

    issues = issues_for(
        validate_ground_truth(corrupted, tables), "ground_truth", Constraint.FOREIGN_KEY
    )

    assert len(issues) == 1
    assert issues[0].examples == ("MISSING-1",)
    assert entity_type in issues[0].message


def test_ground_truth_reference_breaks_when_entity_is_removed(
    tables: Tables, ground_truth: pd.DataFrame
) -> None:
    labelled = ground_truth.loc[ground_truth["entity_type"] == "payment", "entity_id"].iloc[0]
    tables["payments"] = tables["payments"][tables["payments"]["payment_id"] != labelled]

    report = validate_ground_truth(ground_truth, tables)

    assert issues_for(report, "ground_truth", Constraint.FOREIGN_KEY)[0].examples == (labelled,)


def test_ground_truth_with_unknown_entity_type_is_reported(
    tables: Tables, ground_truth: pd.DataFrame
) -> None:
    set_value(ground_truth, 0, "entity_type", "warehouse")

    issues = issues_for(
        validate_ground_truth(ground_truth, tables), "ground_truth", Constraint.INVALID_VALUE
    )

    assert issues[0].column == "entity_type"


def test_ground_truth_structure_problems_are_reported(
    tables: Tables, ground_truth: pd.DataFrame
) -> None:
    repeated = pd.concat([ground_truth, ground_truth.iloc[[0]]], ignore_index=True)
    repeated["injected"] = repeated["injected"].astype(int)

    report = validate_ground_truth(repeated, tables)

    assert issues_for(report, "ground_truth", Constraint.DUPLICATE_ID)
    assert [i.column for i in issues_for(report, "ground_truth", Constraint.INVALID_VALUE)] == [
        "injected"
    ]


def test_ground_truth_missing_column_and_nulls_are_reported(
    tables: Tables, ground_truth: pd.DataFrame
) -> None:
    set_value(ground_truth, 0, "scenario_id", None)
    report = validate_ground_truth(ground_truth.drop(columns="anomaly_type"), tables)

    assert issues_for(report, "ground_truth", Constraint.MISSING_COLUMN)[0].column == "anomaly_type"
    assert issues_for(report, "ground_truth", Constraint.NULL_VALUE)[0].column == "scenario_id"


def test_ground_truth_must_be_a_dataframe(tables: Tables) -> None:
    report = validate_ground_truth([], tables)  # type: ignore[arg-type]

    assert issues_for(report, "ground_truth", Constraint.NOT_A_DATAFRAME)


# --- 11. Ground truth not present in detector input -----------------------------------


def test_ground_truth_table_in_detector_input_is_a_label_leak(
    tables: Tables, ground_truth: pd.DataFrame
) -> None:
    tables["ground_truth"] = ground_truth

    assert issues_for(validate_detector_tables(tables), "ground_truth", Constraint.LABEL_LEAK)


@pytest.mark.parametrize("column", ["injected", "anomaly_type", "scenario_id", "is_anomaly"])
@pytest.mark.parametrize("table", ["invoices", "payments", "vendors"])
def test_label_column_in_detector_table_is_a_label_leak(
    tables: Tables, table: str, column: str
) -> None:
    tables[table] = tables[table].assign(**{column: False})

    issues = issues_for(validate_detector_tables(tables), table, Constraint.LABEL_LEAK)

    assert [issue.column for issue in issues] == [column]


def test_seed_in_dataset_metadata_is_a_label_leak(tables: Tables) -> None:
    tables["dataset_metadata"] = tables["dataset_metadata"].assign(seed=3)

    issues = issues_for(validate_detector_tables(tables), "dataset_metadata", Constraint.LABEL_LEAK)

    assert [issue.column for issue in issues] == ["seed"]


# --- Reporting ------------------------------------------------------------------------


def test_report_collects_every_problem_instead_of_stopping_at_the_first(tables: Tables) -> None:
    set_value(tables["invoices"], 0, "amount", -1.0)
    set_value(tables["payments"], 0, "approver_id", "E999999")
    tables["vendors"] = tables["vendors"].assign(label="x")

    report = validate_detector_tables(tables)

    assert report.constraints() >= {
        ("invoices", Constraint.NON_POSITIVE_AMOUNT),
        ("payments", Constraint.FOREIGN_KEY),
        ("vendors", Constraint.LABEL_LEAK),
    }
    assert {issue.table for issue in report.for_table("payments")} == {"payments"}


def test_raise_if_invalid_lists_table_and_constraint(tables: Tables) -> None:
    set_value(tables["invoices"], 0, "amount", 0.0)
    report = validate_detector_tables(tables)

    with pytest.raises(DatasetValidationError) as excinfo:
        report.raise_if_invalid()

    message = str(excinfo.value)
    assert "[non_positive_amount] invoices.amount" in message
    assert excinfo.value.issues == report.issues
    assert isinstance(excinfo.value, ValueError)


def test_examples_are_capped_and_unique(tables: Tables) -> None:
    tables["payments"]["amount"] = -1.0

    issue = issues_for(
        validate_detector_tables(tables), "payments", Constraint.NON_POSITIVE_AMOUNT
    )[0]

    assert issue.count == len(tables["payments"])
    assert len(issue.examples) == 5
    assert len(set(issue.examples)) == 5


def test_validate_dataset_without_ground_truth_checks_detector_tables_only(
    tables: Tables,
) -> None:
    assert validate_dataset(tables).is_valid


@pytest.mark.parametrize("bad", [{"vendors": 1}, GeneratorConfig, None])
def test_detector_tables_from_requires_a_dataclass_instance(bad: Any) -> None:
    with pytest.raises(TypeError, match="dataclass instance"):
        detector_tables_from(bad)


def test_detector_tables_from_reads_every_field(dataset: GeneratedDataset) -> None:
    tables = detector_tables_from(dataset.financial)

    assert set(tables) == set(DETECTOR_TABLE_SCHEMAS)


CORRUPTIONS: list[tuple[str, Callable[[Tables], None], str, Constraint]] = [
    ("drop vendors", lambda t: t.pop("vendors"), "vendors", Constraint.MISSING_TABLE),
    (
        "invoice without number",
        lambda t: set_value(t["invoices"], 4, "invoice_number", None),
        "invoices",
        Constraint.NULL_VALUE,
    ),
    (
        "payment to unknown invoice",
        lambda t: set_value(t["payments"], 4, "invoice_id", "INV000000"),
        "payments",
        Constraint.FOREIGN_KEY,
    ),
    (
        "label column on payments",
        lambda t: t.__setitem__("payments", t["payments"].assign(is_fraud=True)),
        "payments",
        Constraint.LABEL_LEAK,
    ),
]


@pytest.mark.parametrize(
    ("corrupt", "table", "constraint"),
    [(c[1], c[2], c[3]) for c in CORRUPTIONS],
    ids=[c[0] for c in CORRUPTIONS],
)
def test_each_corruption_makes_the_dataset_invalid(
    tables: Tables, corrupt: Callable[[Tables], None], table: str, constraint: Constraint
) -> None:
    corrupt(tables)

    report = validate_detector_tables(tables)

    assert not report.is_valid
    assert (table, constraint) in report.constraints()


def test_issue_text_without_examples_names_table_and_constraint() -> None:
    issue = ValidationIssue("vendors", Constraint.MISSING_TABLE, "required table is missing")

    assert str(issue) == "[missing_table] vendors: required table is missing"


def test_ground_truth_check_skips_tables_that_are_absent(
    tables: Tables, ground_truth: pd.DataFrame
) -> None:
    del tables["employees"]

    report = validate_dataset(tables, ground_truth)

    assert issues_for(report, "employees", Constraint.MISSING_TABLE)
    assert not issues_for(report, "ground_truth", Constraint.FOREIGN_KEY)
