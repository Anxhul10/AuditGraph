"""DuckDB storage for financial analytical data (detector input only).

``AnalyticalDatabase`` owns one DuckDB connection, either in memory (tests) or at an
explicit file path (local runs). It creates the financial tables from
``docs/data_dictionary.md``, loads DataFrames into them inside a single transaction,
and runs read queries with bound parameters.

Only the six detector-input tables are accepted. Ground truth, or any table or column
outside the schema, is rejected before anything is written. Data validation belongs to
``src.ingestion.validation``; here the database's own constraints (primary keys, foreign
keys, NOT NULL, positive amounts) are the last line of defence.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import duckdb
import pandas as pd

IN_MEMORY = ":memory:"

# Positional values for ``?`` placeholders, or named values for ``$name`` placeholders.
Parameters = Sequence[Any] | Mapping[str, Any] | None


def _bind(parameters: Parameters) -> list[Any] | dict[str, Any]:
    if parameters is None:
        return []
    if isinstance(parameters, Mapping):
        return dict(parameters)
    if isinstance(parameters, str | bytes):
        raise TypeError("parameters must be a sequence or mapping of values, not a string")
    return list(parameters)


@dataclass(frozen=True)
class ColumnDefinition:
    name: str
    sql_type: str
    constraints: str = "NOT NULL"

    def ddl(self) -> str:
        return f"{self.name} {self.sql_type} {self.constraints}".rstrip()


@dataclass(frozen=True)
class TableDefinition:
    name: str
    columns: tuple[ColumnDefinition, ...]
    table_constraints: tuple[str, ...] = ()

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    def create_sql(self) -> str:
        parts = [column.ddl() for column in self.columns] + list(self.table_constraints)
        body = ",\n    ".join(parts)
        return f"CREATE TABLE {self.name} (\n    {body}\n)"

    def insert_sql(self, source_view: str) -> str:
        selected = ", ".join(
            f"CAST({column.name} AS {column.sql_type}) AS {column.name}" for column in self.columns
        )
        target_columns = ", ".join(self.column_names)
        return f"INSERT INTO {self.name} ({target_columns}) SELECT {selected} FROM {source_view}"


MONEY = "DECIMAL(18, 2)"

# Ordered so that every referenced table comes before the tables that reference it.
FINANCIAL_TABLES: tuple[TableDefinition, ...] = (
    TableDefinition(
        "dataset_metadata",
        (
            ColumnDefinition("dataset_id", "VARCHAR", "PRIMARY KEY"),
            ColumnDefinition("source", "VARCHAR"),
            ColumnDefinition("created_at", "TIMESTAMP"),
            ColumnDefinition("period_start", "DATE"),
            ColumnDefinition("period_end", "DATE"),
            ColumnDefinition("schema_version", "VARCHAR"),
        ),
    ),
    TableDefinition(
        "vendors",
        (
            ColumnDefinition("vendor_id", "VARCHAR", "PRIMARY KEY"),
            ColumnDefinition("name", "VARCHAR"),
            ColumnDefinition("bank_account", "VARCHAR"),
            ColumnDefinition("tax_id", "VARCHAR", ""),
        ),
    ),
    TableDefinition(
        "employees",
        (
            ColumnDefinition("employee_id", "VARCHAR", "PRIMARY KEY"),
            ColumnDefinition("name", "VARCHAR"),
            ColumnDefinition("department", "VARCHAR"),
        ),
    ),
    TableDefinition(
        "purchase_orders",
        (
            ColumnDefinition("po_id", "VARCHAR", "PRIMARY KEY"),
            ColumnDefinition("vendor_id", "VARCHAR", "NOT NULL REFERENCES vendors (vendor_id)"),
            ColumnDefinition("approved_amount", MONEY, "NOT NULL CHECK (approved_amount > 0)"),
            ColumnDefinition("created_at", "TIMESTAMP"),
        ),
    ),
    TableDefinition(
        "invoices",
        (
            ColumnDefinition("invoice_id", "VARCHAR", "PRIMARY KEY"),
            ColumnDefinition("invoice_number", "VARCHAR"),
            ColumnDefinition("vendor_id", "VARCHAR", "NOT NULL REFERENCES vendors (vendor_id)"),
            ColumnDefinition("po_id", "VARCHAR", "NOT NULL REFERENCES purchase_orders (po_id)"),
            ColumnDefinition("amount", MONEY, "NOT NULL CHECK (amount > 0)"),
            ColumnDefinition("invoice_date", "DATE"),
        ),
    ),
    TableDefinition(
        "payments",
        (
            ColumnDefinition("payment_id", "VARCHAR", "PRIMARY KEY"),
            ColumnDefinition("invoice_id", "VARCHAR", "NOT NULL REFERENCES invoices (invoice_id)"),
            ColumnDefinition("vendor_id", "VARCHAR", "NOT NULL REFERENCES vendors (vendor_id)"),
            ColumnDefinition("amount", MONEY, "NOT NULL CHECK (amount > 0)"),
            ColumnDefinition(
                "approver_id", "VARCHAR", "NOT NULL REFERENCES employees (employee_id)"
            ),
            ColumnDefinition(
                "creator_id", "VARCHAR", "NOT NULL REFERENCES employees (employee_id)"
            ),
            ColumnDefinition("paid_at", "TIMESTAMP"),
        ),
    ),
)
TABLES_BY_NAME: dict[str, TableDefinition] = {table.name: table for table in FINANCIAL_TABLES}


class AnalyticalSchemaError(ValueError):
    """Raised when tables offered for loading do not match the analytical schema."""


def _check_tables_to_load(tables: Mapping[str, pd.DataFrame]) -> None:
    unexpected = sorted(set(tables) - set(TABLES_BY_NAME))
    if unexpected:
        raise AnalyticalSchemaError(
            f"only detector-input tables can be loaded; refusing {unexpected} "
            "(ground truth never belongs in the analytical database)"
        )
    missing = sorted(set(TABLES_BY_NAME) - set(tables))
    if missing:
        raise AnalyticalSchemaError(f"missing tables to load: {missing}")
    for name, frame in tables.items():
        if not isinstance(frame, pd.DataFrame):
            raise AnalyticalSchemaError(
                f"{name} must be a pandas DataFrame, got {type(frame).__name__}"
            )
        expected = set(TABLES_BY_NAME[name].column_names)
        actual = set(frame.columns)
        if actual != expected:
            raise AnalyticalSchemaError(
                f"{name} columns do not match the schema: missing {sorted(expected - actual)}, "
                f"unexpected {sorted(map(str, actual - expected))}"
            )


class AnalyticalDatabase:
    """A DuckDB connection holding the financial analytical tables.

    Use as a context manager, or call ``close()`` when done::

        with AnalyticalDatabase.in_memory() as database:
            database.load_tables(tables)
            totals = database.query("SELECT vendor_id, sum(amount) FROM payments GROUP BY 1")
    """

    def __init__(self, connection: duckdb.DuckDBPyConnection, location: str) -> None:
        self._connection: duckdb.DuckDBPyConnection | None = connection
        self.location = location

    # --- Connection management ---------------------------------------------------------

    @classmethod
    def in_memory(cls) -> Self:
        """A private, temporary database that disappears when closed."""
        return cls(duckdb.connect(IN_MEMORY), IN_MEMORY)

    @classmethod
    def open(cls, path: Path, *, read_only: bool = False) -> Self:
        """Open (or create) a database file at an explicit path.

        Raises:
            TypeError: if ``path`` is not a ``pathlib.Path``.
            FileNotFoundError: if the parent directory does not exist, or ``read_only``
                is requested for a file that does not exist.
        """
        if not isinstance(path, Path):
            raise TypeError(f"path must be a pathlib.Path, got {type(path).__name__}")
        if not path.parent.is_dir():
            raise FileNotFoundError(
                f"directory for analytical database does not exist: {path.parent}"
            )
        if read_only and not path.exists():
            raise FileNotFoundError(f"cannot open missing database read-only: {path}")
        return cls(duckdb.connect(str(path), read_only=read_only), str(path))

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        if self._connection is None:
            raise RuntimeError(f"analytical database {self.location} is closed")
        return self._connection

    @property
    def is_closed(self) -> bool:
        return self._connection is None

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    # --- Schema ------------------------------------------------------------------------

    def _drop_tables(self) -> None:
        for table in reversed(FINANCIAL_TABLES):
            self.connection.execute(f"DROP TABLE IF EXISTS {table.name}")

    def _create_tables(self) -> None:
        for table in FINANCIAL_TABLES:
            self.connection.execute(table.create_sql())

    def create_schema(self) -> None:
        """Create the financial tables, replacing any existing ones (and their rows)."""
        with self._transaction():
            self._drop_tables()
            self._create_tables()

    def table_names(self) -> list[str]:
        rows = self.connection.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main' AND table_type = 'BASE TABLE' ORDER BY table_name"
        ).fetchall()
        return [row[0] for row in rows]

    def column_types(self, table: str) -> dict[str, str]:
        self._require_known_table(table)
        rows = self.connection.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_name = ? ORDER BY ordinal_position",
            [table],
        ).fetchall()
        return dict(rows)

    # --- Loading -----------------------------------------------------------------------

    def load_tables(self, tables: Mapping[str, pd.DataFrame]) -> dict[str, int]:
        """Replace all financial tables with ``tables`` in one transaction.

        Either every table is loaded or none is: on any error (schema mismatch,
        constraint violation, failed cast) the database is left as it was.

        Returns:
            Row counts per table, as stored.

        Raises:
            AnalyticalSchemaError: if tables or columns do not match the schema, including
                any attempt to load ground truth.
            duckdb.Error: if the data violates a database constraint.
        """
        _check_tables_to_load(tables)
        registered_views: list[str] = []
        try:
            with self._transaction():
                self._drop_tables()
                self._create_tables()
                for table in FINANCIAL_TABLES:
                    source_view = f"_load_{table.name}"
                    self.connection.register(source_view, tables[table.name])
                    registered_views.append(source_view)
                    self.connection.execute(table.insert_sql(source_view))
        finally:
            # Unregister only once the transaction has committed or rolled back: inside
            # an aborted transaction DuckDB rejects every statement, which would hide
            # the original error.
            for source_view in registered_views:
                self.connection.unregister(source_view)
        return self.row_counts()

    # --- Reading -----------------------------------------------------------------------

    def row_counts(self) -> dict[str, int]:
        return {
            table.name: self.connection.execute(f"SELECT count(*) FROM {table.name}").fetchone()[0]
            for table in FINANCIAL_TABLES
            if table.name in self.table_names()
        }

    def query(self, sql: str, parameters: Parameters = None) -> pd.DataFrame:
        """Run a read query; pass values through ``parameters`` (``?`` placeholders).

        DECIMAL columns arrive as float64 in the DataFrame; use ``fetch_records`` when
        exact amounts matter.
        """
        return self.connection.execute(sql, _bind(parameters)).df()

    def fetch_records(self, sql: str, parameters: Parameters = None) -> list[dict[str, Any]]:
        """Run a read query and return rows as dicts with DuckDB's Python types.

        DECIMAL values stay ``decimal.Decimal`` and DATE values stay ``datetime.date``.
        """
        cursor = self.connection.execute(sql, _bind(parameters))
        columns = [description[0] for description in cursor.description]
        return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]

    def read_table(self, table: str) -> pd.DataFrame:
        self._require_known_table(table)
        definition = TABLES_BY_NAME[table]
        return self.query(f"SELECT * FROM {definition.name} ORDER BY {definition.column_names[0]}")

    # --- Internals ---------------------------------------------------------------------

    @staticmethod
    def _require_known_table(table: str) -> None:
        if table not in TABLES_BY_NAME:
            raise AnalyticalSchemaError(f"unknown analytical table {table!r}")

    class _Transaction:
        def __init__(self, connection: duckdb.DuckDBPyConnection) -> None:
            self._connection = connection

        def __enter__(self) -> None:
            self._connection.begin()

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            traceback: TracebackType | None,
        ) -> None:
            if exc_type is None:
                self._connection.commit()
            else:
                self._connection.rollback()

    def _transaction(self) -> "_Transaction":
        return self._Transaction(self.connection)
