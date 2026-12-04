"""Validation of financial datasets before they are loaded.

Every check reports problems as ``ValidationIssue`` records naming the table, the
constraint and, where useful, the column and a few offending values. Nothing is ever
repaired: inputs are read, never modified.

Detector input and ground truth are validated separately. Ground truth is only checked
when it is passed in memory (for example straight from the generator); this module
never reads ground-truth files, which stay reserved for ``src/evaluation/evaluate.py``.

Vendor consistency (invoice vendor = PO vendor, payment vendor = invoice vendor) is
enforced by default because generated data always satisfies it. The data dictionary
treats a mismatch as evidence rather than a schema violation, so imported data can be
validated with ``require_vendor_consistency=False``.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import StrEnum
from typing import Any

import pandas as pd

SAMPLE_SIZE = 5


class Constraint(StrEnum):
    MISSING_TABLE = "missing_table"
    UNEXPECTED_TABLE = "unexpected_table"
    NOT_A_DATAFRAME = "not_a_dataframe"
    MISSING_COLUMN = "missing_column"
    UNEXPECTED_COLUMN = "unexpected_column"
    LABEL_LEAK = "label_leak"
    DUPLICATE_ID = "duplicate_id"
    NULL_VALUE = "null_value"
    NON_NUMERIC_AMOUNT = "non_numeric_amount"
    NON_POSITIVE_AMOUNT = "non_positive_amount"
    FOREIGN_KEY = "foreign_key"
    VENDOR_MISMATCH = "vendor_mismatch"
    ROW_COUNT = "row_count"
    INVALID_VALUE = "invalid_value"


@dataclass(frozen=True)
class TableSchema:
    columns: tuple[str, ...]
    primary_key: str
    nullable: frozenset[str] = frozenset()
    amount_columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class ForeignKey:
    table: str
    column: str
    referenced_table: str
    referenced_column: str


# Detector-input tables, as specified in docs/data_dictionary.md.
DETECTOR_TABLE_SCHEMAS: dict[str, TableSchema] = {
    "vendors": TableSchema(
        columns=("vendor_id", "name", "bank_account", "tax_id"),
        primary_key="vendor_id",
        nullable=frozenset({"tax_id"}),
    ),
    "employees": TableSchema(
        columns=("employee_id", "name", "department"), primary_key="employee_id"
    ),
    "purchase_orders": TableSchema(
        columns=("po_id", "vendor_id", "approved_amount", "created_at"),
        primary_key="po_id",
        amount_columns=("approved_amount",),
    ),
    "invoices": TableSchema(
        columns=("invoice_id", "invoice_number", "vendor_id", "po_id", "amount", "invoice_date"),
        primary_key="invoice_id",
        amount_columns=("amount",),
    ),
    "payments": TableSchema(
        columns=(
            "payment_id",
            "invoice_id",
            "vendor_id",
            "amount",
            "approver_id",
            "creator_id",
            "paid_at",
        ),
        primary_key="payment_id",
        amount_columns=("amount",),
    ),
    "dataset_metadata": TableSchema(
        columns=(
            "dataset_id",
            "source",
            "created_at",
            "period_start",
            "period_end",
            "schema_version",
        ),
        primary_key="dataset_id",
    ),
}

FOREIGN_KEYS: tuple[ForeignKey, ...] = (
    ForeignKey("purchase_orders", "vendor_id", "vendors", "vendor_id"),
    ForeignKey("invoices", "vendor_id", "vendors", "vendor_id"),
    ForeignKey("invoices", "po_id", "purchase_orders", "po_id"),
    ForeignKey("payments", "vendor_id", "vendors", "vendor_id"),
    ForeignKey("payments", "invoice_id", "invoices", "invoice_id"),
    ForeignKey("payments", "approver_id", "employees", "employee_id"),
    ForeignKey("payments", "creator_id", "employees", "employee_id"),
)

GROUND_TRUTH_TABLE = "ground_truth"
GROUND_TRUTH_SCHEMA = TableSchema(
    columns=("scenario_id", "entity_type", "entity_id", "anomaly_type", "injected"),
    primary_key="scenario_id",
)
GROUND_TRUTH_ENTITY_TABLES: dict[str, tuple[str, str]] = {
    "vendor": ("vendors", "vendor_id"),
    "employee": ("employees", "employee_id"),
    "purchase_order": ("purchase_orders", "po_id"),
    "invoice": ("invoices", "invoice_id"),
    "payment": ("payments", "payment_id"),
}

# Columns that would expose labels or generation details to detectors.
LABEL_COLUMNS: frozenset[str] = frozenset(GROUND_TRUTH_SCHEMA.columns) | {
    "seed",
    "label",
    "is_anomaly",
    "is_fraud",
    "is_injected",
}


@dataclass(frozen=True)
class ValidationIssue:
    table: str
    constraint: Constraint
    message: str
    column: str | None = None
    count: int = 0
    examples: tuple[str, ...] = ()

    def __str__(self) -> str:
        location = f"{self.table}.{self.column}" if self.column else self.table
        text = f"[{self.constraint}] {location}: {self.message}"
        if self.examples:
            text += f" (e.g. {', '.join(self.examples)})"
        return text


class DatasetValidationError(ValueError):
    """Raised by ``ValidationReport.raise_if_invalid`` with every issue listed."""

    def __init__(self, issues: tuple[ValidationIssue, ...]) -> None:
        self.issues = issues
        lines = "\n".join(f"  - {issue}" for issue in issues)
        super().__init__(f"dataset failed validation with {len(issues)} issue(s):\n{lines}")


@dataclass(frozen=True)
class ValidationReport:
    issues: tuple[ValidationIssue, ...]

    @property
    def is_valid(self) -> bool:
        return not self.issues

    def for_table(self, table: str) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.table == table)

    def constraints(self) -> set[tuple[str, Constraint]]:
        return {(issue.table, issue.constraint) for issue in self.issues}

    def raise_if_invalid(self) -> None:
        if self.issues:
            raise DatasetValidationError(self.issues)


# --- Helpers --------------------------------------------------------------------------


def _examples(values: Iterable[Any]) -> tuple[str, ...]:
    unique = list(dict.fromkeys(str(value) for value in values))
    return tuple(unique[:SAMPLE_SIZE])


def _usable(frame: pd.DataFrame | None, *columns: str) -> bool:
    return frame is not None and all(column in frame.columns for column in columns)


# --- Table-level checks ---------------------------------------------------------------


def _check_table_presence(tables: Mapping[str, Any]) -> list[ValidationIssue]:
    issues = []
    for name in DETECTOR_TABLE_SCHEMAS:
        if name not in tables:
            issues.append(
                ValidationIssue(name, Constraint.MISSING_TABLE, "required table is missing")
            )
        elif not isinstance(tables[name], pd.DataFrame):
            issues.append(
                ValidationIssue(
                    name,
                    Constraint.NOT_A_DATAFRAME,
                    f"expected a pandas DataFrame, got {type(tables[name]).__name__}",
                )
            )
    for name in tables:
        if name in DETECTOR_TABLE_SCHEMAS:
            continue
        constraint = (
            Constraint.LABEL_LEAK if name == GROUND_TRUTH_TABLE else Constraint.UNEXPECTED_TABLE
        )
        issues.append(ValidationIssue(name, constraint, "table must not be part of detector input"))
    return issues


def _check_columns(table: str, frame: pd.DataFrame, schema: TableSchema) -> list[ValidationIssue]:
    issues = []
    for column in schema.columns:
        if column not in frame.columns:
            issues.append(
                ValidationIssue(
                    table, Constraint.MISSING_COLUMN, "required column is missing", column
                )
            )
    for column in frame.columns:
        if column in schema.columns:
            continue
        if column in LABEL_COLUMNS:
            issues.append(
                ValidationIssue(
                    table,
                    Constraint.LABEL_LEAK,
                    "ground-truth or generation column found in detector input",
                    str(column),
                )
            )
        else:
            issues.append(
                ValidationIssue(
                    table, Constraint.UNEXPECTED_COLUMN, "column is not in the schema", str(column)
                )
            )
    return issues


def _check_primary_key(
    table: str, frame: pd.DataFrame, schema: TableSchema
) -> list[ValidationIssue]:
    key = schema.primary_key
    if key not in frame.columns:
        return []
    duplicated = frame.loc[frame[key].duplicated(keep=False) & frame[key].notna(), key]
    if duplicated.empty:
        return []
    return [
        ValidationIssue(
            table,
            Constraint.DUPLICATE_ID,
            f"{duplicated.nunique()} {key} value(s) appear more than once",
            key,
            count=len(duplicated),
            examples=_examples(duplicated),
        )
    ]


def _check_nulls(table: str, frame: pd.DataFrame, schema: TableSchema) -> list[ValidationIssue]:
    issues = []
    for column in schema.columns:
        if column in schema.nullable or column not in frame.columns:
            continue
        null_rows = frame[frame[column].isna()]
        if null_rows.empty:
            continue
        identifiers = (
            null_rows[schema.primary_key]
            if schema.primary_key in frame.columns
            else null_rows.index
        )
        issues.append(
            ValidationIssue(
                table,
                Constraint.NULL_VALUE,
                f"{len(null_rows)} row(s) have no value in a required column",
                column,
                count=len(null_rows),
                examples=_examples(identifiers),
            )
        )
    return issues


def _check_amounts(table: str, frame: pd.DataFrame, schema: TableSchema) -> list[ValidationIssue]:
    issues = []
    for column in schema.amount_columns:
        if column not in frame.columns:
            continue
        if not pd.api.types.is_numeric_dtype(frame[column]) or pd.api.types.is_bool_dtype(
            frame[column]
        ):
            issues.append(
                ValidationIssue(
                    table,
                    Constraint.NON_NUMERIC_AMOUNT,
                    f"amounts must be numeric, got dtype {frame[column].dtype}",
                    column,
                )
            )
            continue
        bad = frame[frame[column].notna() & (frame[column] <= 0)]
        if not bad.empty:
            issues.append(
                ValidationIssue(
                    table,
                    Constraint.NON_POSITIVE_AMOUNT,
                    f"{len(bad)} amount(s) are zero or negative",
                    column,
                    count=len(bad),
                    examples=_examples(bad[schema.primary_key])
                    if schema.primary_key in frame.columns
                    else (),
                )
            )
    return issues


def _check_dataset_metadata(frame: pd.DataFrame) -> list[ValidationIssue]:
    if len(frame) == 1:
        return []
    return [
        ValidationIssue(
            "dataset_metadata",
            Constraint.ROW_COUNT,
            f"must contain exactly one row describing the dataset, got {len(frame)}",
            count=len(frame),
        )
    ]


# --- Relationship checks --------------------------------------------------------------


def _check_foreign_key(
    foreign_key: ForeignKey, tables: Mapping[str, pd.DataFrame]
) -> list[ValidationIssue]:
    child = tables.get(foreign_key.table)
    parent = tables.get(foreign_key.referenced_table)
    child_key = DETECTOR_TABLE_SCHEMAS[foreign_key.table].primary_key
    if not _usable(child, foreign_key.column, child_key) or not _usable(
        parent, foreign_key.referenced_column
    ):
        return []
    values = child[foreign_key.column]
    dangling = child[values.notna() & ~values.isin(parent[foreign_key.referenced_column])]
    if dangling.empty:
        return []
    return [
        ValidationIssue(
            foreign_key.table,
            Constraint.FOREIGN_KEY,
            f"{len(dangling)} row(s) reference a missing "
            f"{foreign_key.referenced_table}.{foreign_key.referenced_column}",
            foreign_key.column,
            count=len(dangling),
            examples=_examples(
                f"{row_id}->{ref}"
                for row_id, ref in zip(
                    dangling[child_key], dangling[foreign_key.column], strict=True
                )
            ),
        )
    ]


def _check_vendor_match(
    table: str,
    key: str,
    parent_table: str,
    parent_key: str,
    tables: Mapping[str, pd.DataFrame],
) -> list[ValidationIssue]:
    child = tables.get(table)
    parent = tables.get(parent_table)
    child_id = DETECTOR_TABLE_SCHEMAS[table].primary_key
    if not _usable(child, child_id, key, "vendor_id") or not _usable(
        parent, parent_key, "vendor_id"
    ):
        return []
    parent_vendors = parent.drop_duplicates(parent_key).set_index(parent_key)["vendor_id"]
    linked = child[child[key].isin(parent_vendors.index)]
    expected = linked[key].map(parent_vendors)
    mismatched = linked[(linked["vendor_id"] != expected) & expected.notna()]
    if mismatched.empty:
        return []
    return [
        ValidationIssue(
            table,
            Constraint.VENDOR_MISMATCH,
            f"{len(mismatched)} row(s) have a vendor_id different from their {parent_table} record",
            "vendor_id",
            count=len(mismatched),
            examples=_examples(mismatched[child_id]),
        )
    ]


# --- Ground truth ---------------------------------------------------------------------


def validate_ground_truth(
    ground_truth: pd.DataFrame, tables: Mapping[str, pd.DataFrame]
) -> ValidationReport:
    """Check ground-truth structure and that every row references an existing entity."""
    if not isinstance(ground_truth, pd.DataFrame):
        return ValidationReport(
            (
                ValidationIssue(
                    GROUND_TRUTH_TABLE,
                    Constraint.NOT_A_DATAFRAME,
                    f"expected a pandas DataFrame, got {type(ground_truth).__name__}",
                ),
            )
        )
    issues = _check_columns(GROUND_TRUTH_TABLE, ground_truth, GROUND_TRUTH_SCHEMA)
    issues = [issue for issue in issues if issue.constraint != Constraint.LABEL_LEAK]
    issues += _check_nulls(GROUND_TRUTH_TABLE, ground_truth, GROUND_TRUTH_SCHEMA)
    if not _usable(ground_truth, *GROUND_TRUTH_SCHEMA.columns):
        return ValidationReport(tuple(issues))

    key_columns = ["scenario_id", "entity_type", "entity_id"]
    repeated = ground_truth[ground_truth.duplicated(key_columns, keep=False)]
    if not repeated.empty:
        issues.append(
            ValidationIssue(
                GROUND_TRUTH_TABLE,
                Constraint.DUPLICATE_ID,
                f"{len(repeated)} row(s) repeat a (scenario_id, entity_type, entity_id)",
                count=len(repeated),
                examples=_examples(
                    repeated["scenario_id"] + ":" + repeated["entity_id"].astype(str)
                ),
            )
        )
    if not pd.api.types.is_bool_dtype(ground_truth["injected"]):
        issues.append(
            ValidationIssue(
                GROUND_TRUTH_TABLE,
                Constraint.INVALID_VALUE,
                f"injected must be boolean, got dtype {ground_truth['injected'].dtype}",
                "injected",
            )
        )

    known_types = ground_truth["entity_type"].isin(GROUND_TRUTH_ENTITY_TABLES)
    unknown = ground_truth[~known_types & ground_truth["entity_type"].notna()]
    if not unknown.empty:
        issues.append(
            ValidationIssue(
                GROUND_TRUTH_TABLE,
                Constraint.INVALID_VALUE,
                f"{len(unknown)} row(s) have an unknown entity_type",
                "entity_type",
                count=len(unknown),
                examples=_examples(unknown["entity_type"]),
            )
        )

    for entity_type, (table, id_column) in GROUND_TRUTH_ENTITY_TABLES.items():
        rows = ground_truth[ground_truth["entity_type"] == entity_type]
        frame = tables.get(table)
        if rows.empty or not _usable(frame, id_column):
            continue
        missing = rows[~rows["entity_id"].isin(frame[id_column])]
        if not missing.empty:
            issues.append(
                ValidationIssue(
                    GROUND_TRUTH_TABLE,
                    Constraint.FOREIGN_KEY,
                    f"{len(missing)} {entity_type} reference(s) do not exist in {table}",
                    "entity_id",
                    count=len(missing),
                    examples=_examples(missing["entity_id"]),
                )
            )
    return ValidationReport(tuple(issues))


# --- Entry points ---------------------------------------------------------------------


def validate_detector_tables(
    tables: Mapping[str, pd.DataFrame], *, require_vendor_consistency: bool = True
) -> ValidationReport:
    """Validate the detector-input tables. Never modifies them."""
    issues = _check_table_presence(tables)
    frames = {
        name: frame
        for name, frame in tables.items()
        if name in DETECTOR_TABLE_SCHEMAS and isinstance(frame, pd.DataFrame)
    }
    for name, frame in frames.items():
        schema = DETECTOR_TABLE_SCHEMAS[name]
        issues += _check_columns(name, frame, schema)
        issues += _check_primary_key(name, frame, schema)
        issues += _check_nulls(name, frame, schema)
        issues += _check_amounts(name, frame, schema)
    if "dataset_metadata" in frames:
        issues += _check_dataset_metadata(frames["dataset_metadata"])
    for foreign_key in FOREIGN_KEYS:
        issues += _check_foreign_key(foreign_key, frames)
    if require_vendor_consistency:
        issues += _check_vendor_match("invoices", "po_id", "purchase_orders", "po_id", frames)
        issues += _check_vendor_match("payments", "invoice_id", "invoices", "invoice_id", frames)
    return ValidationReport(tuple(issues))


def validate_dataset(
    tables: Mapping[str, pd.DataFrame],
    ground_truth: pd.DataFrame | None = None,
    *,
    require_vendor_consistency: bool = True,
) -> ValidationReport:
    """Validate detector input and, if given, the in-memory ground truth against it."""
    report = validate_detector_tables(tables, require_vendor_consistency=require_vendor_consistency)
    if ground_truth is None:
        return report
    frames = {name: frame for name, frame in tables.items() if isinstance(frame, pd.DataFrame)}
    return ValidationReport(report.issues + validate_ground_truth(ground_truth, frames).issues)


def detector_tables_from(financial: Any) -> dict[str, pd.DataFrame]:
    """Turn a dataclass of DataFrames (e.g. ``FinancialTables``) into a table mapping."""
    if not is_dataclass(financial) or isinstance(financial, type):
        raise TypeError(f"expected a dataclass instance, got {type(financial).__name__}")
    return {item.name: getattr(financial, item.name) for item in fields(financial)}
