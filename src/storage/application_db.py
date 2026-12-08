"""SQLite storage for application workflow data: cases, their findings, reviews and the
audit history of what people and the system did.

Financial analytical data stays in DuckDB (``src.storage.analytical_db``). A case stores a
JSON snapshot of each finding it contains - rule, severity, description and evidence
references - so it records what reviewers saw; it never copies financial tables.

Schema management - numbered migrations in ``MIGRATIONS``, tracked with SQLite's
``PRAGMA user_version``. Each migration runs in its own transaction; a database newer
than this code is refused.

Integrity:

* foreign keys are switched on for every connection (and checked);
* every operation that touches several tables runs in one ``BEGIN IMMEDIATE``
  transaction and writes its ``audit_history`` entry in the same transaction;
* ``audit_history`` is append-only: this module has no way to change or remove entries,
  and database triggers abort any ``UPDATE`` or ``DELETE`` on it as a backstop.

Review decisions describe the reviewer's conclusion about a *concern*; nothing here labels
anything as fraud.
"""

import json
import sqlite3
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from src.audit.models import Finding

IN_MEMORY = ":memory:"


class CaseStatus(StrEnum):
    OPEN = "open"
    IN_REVIEW = "in_review"
    CLOSED = "closed"


class ReviewDecision(StrEnum):
    CONCERN_UPHELD = "concern_upheld"
    DISMISSED = "dismissed"
    NEEDS_INFORMATION = "needs_information"
    ESCALATED = "escalated"


class HistoryAction(StrEnum):
    CASE_CREATED = "case_created"
    FINDING_ADDED = "finding_added"
    REVIEW_RECORDED = "review_recorded"
    STATUS_CHANGED = "status_changed"


def _sql_values(values: type[StrEnum]) -> str:
    return ", ".join(f"'{member.value}'" for member in values)


_CASE_STATUSES = _sql_values(CaseStatus)
_REVIEW_DECISIONS = _sql_values(ReviewDecision)
_HISTORY_ACTIONS = _sql_values(HistoryAction)

MIGRATIONS: tuple[tuple[int, str], ...] = (
    (
        1,
        f"""
        CREATE TABLE cases (
            case_id     TEXT PRIMARY KEY,
            dataset_id  TEXT NOT NULL CHECK (length(dataset_id) > 0),
            title       TEXT NOT NULL CHECK (length(title) > 0),
            status      TEXT NOT NULL CHECK (status IN ({_CASE_STATUSES})),
            created_by  TEXT NOT NULL CHECK (length(created_by) > 0),
            created_at  TEXT NOT NULL,
            updated_at  TEXT NOT NULL
        );

        CREATE TABLE case_findings (
            case_id       TEXT NOT NULL REFERENCES cases (case_id) ON DELETE RESTRICT,
            finding_id    TEXT NOT NULL,
            rule_id       TEXT NOT NULL,
            dataset_id    TEXT NOT NULL,
            severity      TEXT NOT NULL CHECK (severity IN ('low', 'medium', 'high')),
            risk_score    REAL NOT NULL CHECK (risk_score >= 0 AND risk_score <= 1),
            title         TEXT NOT NULL,
            finding_json  TEXT NOT NULL CHECK (json_valid(finding_json)),
            added_by      TEXT NOT NULL,
            added_at      TEXT NOT NULL,
            PRIMARY KEY (case_id, finding_id)
        );

        CREATE TABLE reviews (
            review_id   INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id     TEXT NOT NULL REFERENCES cases (case_id) ON DELETE RESTRICT,
            finding_id  TEXT,
            reviewer    TEXT NOT NULL CHECK (length(reviewer) > 0),
            decision    TEXT NOT NULL CHECK (decision IN ({_REVIEW_DECISIONS})),
            comment     TEXT NOT NULL,
            reviewed_at TEXT NOT NULL,
            FOREIGN KEY (case_id, finding_id)
                REFERENCES case_findings (case_id, finding_id) ON DELETE RESTRICT
        );

        CREATE TABLE audit_history (
            history_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id       TEXT REFERENCES cases (case_id) ON DELETE RESTRICT,
            action        TEXT NOT NULL CHECK (action IN ({_HISTORY_ACTIONS})),
            actor         TEXT NOT NULL CHECK (length(actor) > 0),
            entity_type   TEXT NOT NULL,
            entity_id     TEXT NOT NULL,
            details_json  TEXT NOT NULL CHECK (json_valid(details_json)),
            occurred_at   TEXT NOT NULL
        );

        CREATE INDEX audit_history_by_case ON audit_history (case_id, history_id);
        CREATE INDEX reviews_by_case ON reviews (case_id, review_id);

        CREATE TRIGGER audit_history_no_update BEFORE UPDATE ON audit_history
        BEGIN SELECT RAISE(ABORT, 'audit_history is append-only'); END;

        CREATE TRIGGER audit_history_no_delete BEFORE DELETE ON audit_history
        BEGIN SELECT RAISE(ABORT, 'audit_history is append-only'); END;
        """,
    ),
)
SCHEMA_VERSION = MIGRATIONS[-1][0]
APPLICATION_TABLES: frozenset[str] = frozenset(
    {"cases", "case_findings", "reviews", "audit_history"}
)


class SchemaVersionError(RuntimeError):
    """The database was created by a newer version of this code."""


class CaseNotFoundError(LookupError):
    pass


class CaseClosedError(ValueError):
    pass


@dataclass(frozen=True)
class CaseRecord:
    case_id: str
    dataset_id: str
    title: str
    status: CaseStatus
    created_by: str
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class CaseFindingRecord:
    case_id: str
    finding: Finding
    added_by: str
    added_at: datetime


@dataclass(frozen=True)
class ReviewRecord:
    review_id: int
    case_id: str
    finding_id: str | None
    reviewer: str
    decision: ReviewDecision
    comment: str
    reviewed_at: datetime


@dataclass(frozen=True)
class HistoryEntry:
    history_id: int
    case_id: str | None
    action: HistoryAction
    actor: str
    entity_type: str
    entity_id: str
    details: dict[str, Any]
    occurred_at: datetime


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    return value.strip()


class ApplicationDatabase:
    """A SQLite connection holding cases, reviews and audit history."""

    def __init__(
        self,
        connection: sqlite3.Connection,
        location: str,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._connection: sqlite3.Connection | None = connection
        self.location = location
        self._clock = clock
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        if connection.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
            raise RuntimeError("SQLite foreign-key enforcement could not be enabled")
        self._migrate()

    # --- Connection management ---------------------------------------------------------

    @classmethod
    def in_memory(cls, clock: Callable[[], datetime] = _utc_now) -> Self:
        return cls(sqlite3.connect(IN_MEMORY, isolation_level=None), IN_MEMORY, clock)

    @classmethod
    def open(cls, path: Path, clock: Callable[[], datetime] = _utc_now) -> Self:
        """Open (or create) the application database at an explicit path.

        Raises:
            TypeError: if ``path`` is not a ``pathlib.Path``.
            FileNotFoundError: if the parent directory does not exist.
        """
        if not isinstance(path, Path):
            raise TypeError(f"path must be a pathlib.Path, got {type(path).__name__}")
        if not path.parent.is_dir():
            raise FileNotFoundError(
                f"directory for application database does not exist: {path.parent}"
            )
        return cls(sqlite3.connect(path, isolation_level=None), str(path), clock)

    @property
    def connection(self) -> sqlite3.Connection:
        if self._connection is None:
            raise RuntimeError(f"application database {self.location} is closed")
        return self._connection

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

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self.connection
        connection.execute("BEGIN IMMEDIATE")
        try:
            yield connection
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        connection.execute("COMMIT")

    # --- Schema ------------------------------------------------------------------------

    @property
    def schema_version(self) -> int:
        return int(self.connection.execute("PRAGMA user_version").fetchone()[0])

    def _migrate(self) -> None:
        current = self.schema_version
        if current > SCHEMA_VERSION:
            raise SchemaVersionError(
                f"database schema version {current} is newer than this code ({SCHEMA_VERSION})"
            )
        for version, script in MIGRATIONS:
            if version <= current:
                continue
            with self._transaction() as connection:
                for statement in _split_statements(script):
                    connection.execute(statement)
                connection.execute(f"PRAGMA user_version = {version}")

    def table_names(self) -> set[str]:
        rows = self.connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return {row["name"] for row in rows}

    # --- Internals ---------------------------------------------------------------------

    def _now(self) -> str:
        moment = self._clock()
        if moment.utcoffset() is None:
            raise ValueError("clock must return timezone-aware datetimes")
        return moment.astimezone(UTC).isoformat()

    def _history(
        self,
        connection: sqlite3.Connection,
        *,
        case_id: str | None,
        action: HistoryAction,
        actor: str,
        entity_type: str,
        entity_id: str,
        details: dict[str, Any],
        occurred_at: str,
    ) -> None:
        connection.execute(
            "INSERT INTO audit_history (case_id, action, actor, entity_type, entity_id, "
            "details_json, occurred_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                case_id,
                action.value,
                actor,
                entity_type,
                entity_id,
                json.dumps(details, sort_keys=True),
                occurred_at,
            ),
        )

    def _case_row(self, connection: sqlite3.Connection, case_id: str) -> sqlite3.Row:
        row = connection.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        if row is None:
            raise CaseNotFoundError(f"case {case_id} does not exist")
        return row

    def _insert_findings(
        self,
        connection: sqlite3.Connection,
        case: sqlite3.Row,
        findings: Sequence[Finding],
        actor: str,
        now: str,
    ) -> None:
        for finding in findings:
            if not isinstance(finding, Finding):
                raise TypeError(f"findings must be Finding objects, got {type(finding).__name__}")
            if finding.dataset_id != case["dataset_id"]:
                raise ValueError(
                    f"finding {finding.finding_id} belongs to dataset {finding.dataset_id}, "
                    f"not the case's dataset {case['dataset_id']}"
                )
            connection.execute(
                "INSERT INTO case_findings (case_id, finding_id, rule_id, dataset_id, severity, "
                "risk_score, title, finding_json, added_by, added_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    case["case_id"],
                    finding.finding_id,
                    finding.rule_id,
                    finding.dataset_id,
                    finding.severity.value,
                    finding.risk_score,
                    finding.title,
                    finding.model_dump_json(),
                    actor,
                    now,
                ),
            )
            self._history(
                connection,
                case_id=case["case_id"],
                action=HistoryAction.FINDING_ADDED,
                actor=actor,
                entity_type="case_finding",
                entity_id=finding.finding_id,
                details={"rule_id": finding.rule_id},
                occurred_at=now,
            )

    def _set_status(
        self,
        connection: sqlite3.Connection,
        case: sqlite3.Row,
        status: CaseStatus,
        actor: str,
        now: str,
        reason: str,
    ) -> None:
        connection.execute(
            "UPDATE cases SET status = ?, updated_at = ? WHERE case_id = ?",
            (status.value, now, case["case_id"]),
        )
        self._history(
            connection,
            case_id=case["case_id"],
            action=HistoryAction.STATUS_CHANGED,
            actor=actor,
            entity_type="case",
            entity_id=case["case_id"],
            details={"from": case["status"], "to": status.value, "reason": reason},
            occurred_at=now,
        )

    # --- Operations --------------------------------------------------------------------

    def create_case(
        self, *, title: str, dataset_id: str, created_by: str, findings: Sequence[Finding] = ()
    ) -> str:
        """Create an open case with its initial findings, all in one transaction.

        Raises:
            ValueError: for blank text, or a finding from a different dataset.
            sqlite3.IntegrityError: if the same finding is added twice.
        """
        title = _require_text("title", title)
        dataset_id = _require_text("dataset_id", dataset_id)
        actor = _require_text("created_by", created_by)
        case_id = f"CASE-{uuid.uuid4().hex[:12]}"
        now = self._now()
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO cases (case_id, dataset_id, title, status, created_by, created_at, "
                "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (case_id, dataset_id, title, CaseStatus.OPEN.value, actor, now, now),
            )
            self._history(
                connection,
                case_id=case_id,
                action=HistoryAction.CASE_CREATED,
                actor=actor,
                entity_type="case",
                entity_id=case_id,
                details={"title": title, "dataset_id": dataset_id},
                occurred_at=now,
            )
            self._insert_findings(
                connection, self._case_row(connection, case_id), findings, actor, now
            )
        return case_id

    def add_findings(self, case_id: str, findings: Sequence[Finding], *, actor: str) -> None:
        """Attach more findings to an existing, not closed case."""
        actor = _require_text("actor", actor)
        now = self._now()
        with self._transaction() as connection:
            case = self._case_row(connection, case_id)
            if case["status"] == CaseStatus.CLOSED.value:
                raise CaseClosedError(f"case {case_id} is closed")
            self._insert_findings(connection, case, findings, actor, now)
            connection.execute("UPDATE cases SET updated_at = ? WHERE case_id = ?", (now, case_id))

    def record_review(
        self,
        case_id: str,
        *,
        reviewer: str,
        decision: ReviewDecision,
        comment: str = "",
        finding_id: str | None = None,
    ) -> int:
        """Record a human review of a case (or one of its findings).

        An open case moves to ``in_review``. Raises ``CaseClosedError`` for a closed case
        and ``sqlite3.IntegrityError`` if ``finding_id`` is not part of the case.
        """
        reviewer = _require_text("reviewer", reviewer)
        decision = ReviewDecision(decision)
        if not isinstance(comment, str):
            raise TypeError("comment must be text")
        now = self._now()
        with self._transaction() as connection:
            case = self._case_row(connection, case_id)
            if case["status"] == CaseStatus.CLOSED.value:
                raise CaseClosedError(f"case {case_id} is closed")
            cursor = connection.execute(
                "INSERT INTO reviews (case_id, finding_id, reviewer, decision, comment, "
                "reviewed_at) VALUES (?, ?, ?, ?, ?, ?)",
                (case_id, finding_id, reviewer, decision.value, comment, now),
            )
            review_id = int(cursor.lastrowid or 0)
            self._history(
                connection,
                case_id=case_id,
                action=HistoryAction.REVIEW_RECORDED,
                actor=reviewer,
                entity_type="review",
                entity_id=str(review_id),
                details={"decision": decision.value, "finding_id": finding_id},
                occurred_at=now,
            )
            if case["status"] == CaseStatus.OPEN.value:
                self._set_status(
                    connection, case, CaseStatus.IN_REVIEW, reviewer, now, "first review"
                )
        return review_id

    def close_case(self, case_id: str, *, actor: str, reason: str) -> None:
        actor = _require_text("actor", actor)
        reason = _require_text("reason", reason)
        now = self._now()
        with self._transaction() as connection:
            case = self._case_row(connection, case_id)
            if case["status"] == CaseStatus.CLOSED.value:
                raise CaseClosedError(f"case {case_id} is already closed")
            self._set_status(connection, case, CaseStatus.CLOSED, actor, now, reason)

    # --- Reads -------------------------------------------------------------------------

    def get_case(self, case_id: str) -> CaseRecord:
        row = self._case_row(self.connection, case_id)
        return CaseRecord(
            case_id=row["case_id"],
            dataset_id=row["dataset_id"],
            title=row["title"],
            status=CaseStatus(row["status"]),
            created_by=row["created_by"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def list_cases(self) -> list[CaseRecord]:
        rows = self.connection.execute("SELECT case_id FROM cases ORDER BY created_at, case_id")
        return [self.get_case(row["case_id"]) for row in rows.fetchall()]

    def case_findings(self, case_id: str) -> list[CaseFindingRecord]:
        self._case_row(self.connection, case_id)
        rows = self.connection.execute(
            "SELECT * FROM case_findings WHERE case_id = ? ORDER BY added_at, finding_id",
            (case_id,),
        ).fetchall()
        return [
            CaseFindingRecord(
                case_id=row["case_id"],
                finding=Finding.model_validate_json(row["finding_json"]),
                added_by=row["added_by"],
                added_at=datetime.fromisoformat(row["added_at"]),
            )
            for row in rows
        ]

    def reviews(self, case_id: str) -> list[ReviewRecord]:
        self._case_row(self.connection, case_id)
        rows = self.connection.execute(
            "SELECT * FROM reviews WHERE case_id = ? ORDER BY review_id", (case_id,)
        ).fetchall()
        return [
            ReviewRecord(
                review_id=row["review_id"],
                case_id=row["case_id"],
                finding_id=row["finding_id"],
                reviewer=row["reviewer"],
                decision=ReviewDecision(row["decision"]),
                comment=row["comment"],
                reviewed_at=datetime.fromisoformat(row["reviewed_at"]),
            )
            for row in rows
        ]

    def audit_history(self, case_id: str | None = None) -> list[HistoryEntry]:
        if case_id is None:
            rows = self.connection.execute("SELECT * FROM audit_history ORDER BY history_id")
        else:
            rows = self.connection.execute(
                "SELECT * FROM audit_history WHERE case_id = ? ORDER BY history_id", (case_id,)
            )
        return [
            HistoryEntry(
                history_id=row["history_id"],
                case_id=row["case_id"],
                action=HistoryAction(row["action"]),
                actor=row["actor"],
                entity_type=row["entity_type"],
                entity_id=row["entity_id"],
                details=json.loads(row["details_json"]),
                occurred_at=datetime.fromisoformat(row["occurred_at"]),
            )
            for row in rows.fetchall()
        ]


def _split_statements(script: str) -> list[str]:
    """Split a migration script into statements, keeping trigger bodies intact."""
    statements: list[str] = []
    current: list[str] = []
    for line in script.splitlines():
        current.append(line)
        candidate = "\n".join(current).strip()
        if candidate.endswith(";") and sqlite3.complete_statement(candidate):
            statements.append(candidate)
            current = []
    remainder = "\n".join(current).strip()
    if remainder:
        raise ValueError(f"incomplete SQL statement in migration: {remainder[:60]}")
    return statements
