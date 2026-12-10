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

Human review - every finding in a case has a review status, starting at ``open``. A
reviewer changes it by recording a review: a new, append-only row in ``reviews`` naming the
reviewer, the previous and new status, a comment and the time. The current status is the
latest review's; earlier reviews are never changed (triggers abort ``UPDATE``/``DELETE`` on
``reviews`` as on ``audit_history``). Only the moves in ``ALLOWED_TRANSITIONS`` are
accepted, and a review must name the status the reviewer saw, so concurrent reviewers
cannot silently overwrite each other's decisions.

Nothing here changes a review status automatically, and no status means fraud:
``confirmed_concern`` records that a person confirmed the control concern a finding
raised, which is a matter for further investigation, not a fraud determination.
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


class ReviewStatus(StrEnum):
    """Review status of one finding within a case, set only by human reviewers."""

    OPEN = "open"
    UNDER_REVIEW = "under_review"
    CONFIRMED_CONCERN = "confirmed_concern"
    FALSE_POSITIVE = "false_positive"
    CLOSED = "closed"


ALLOWED_TRANSITIONS: dict[ReviewStatus, frozenset[ReviewStatus]] = {
    ReviewStatus.OPEN: frozenset({ReviewStatus.UNDER_REVIEW}),
    ReviewStatus.UNDER_REVIEW: frozenset(
        {ReviewStatus.OPEN, ReviewStatus.CONFIRMED_CONCERN, ReviewStatus.FALSE_POSITIVE}
    ),
    ReviewStatus.CONFIRMED_CONCERN: frozenset({ReviewStatus.UNDER_REVIEW, ReviewStatus.CLOSED}),
    ReviewStatus.FALSE_POSITIVE: frozenset({ReviewStatus.UNDER_REVIEW, ReviewStatus.CLOSED}),
    ReviewStatus.CLOSED: frozenset({ReviewStatus.UNDER_REVIEW}),
}


class HistoryAction(StrEnum):
    CASE_CREATED = "case_created"
    FINDING_ADDED = "finding_added"
    REVIEW_RECORDED = "review_recorded"
    STATUS_CHANGED = "status_changed"
    INVESTIGATION_RECORDED = "investigation_recorded"


def _sql_values(values: type[StrEnum]) -> str:
    return ", ".join(f"'{member.value}'" for member in values)


_REVIEW_STATUSES = _sql_values(ReviewStatus)
_HISTORY_ACTIONS = _sql_values(HistoryAction)
# Value lists exactly as migration 1 created them; a migration never changes once released.
_V1_CASE_STATUSES = "'open', 'in_review', 'closed'"
_V1_HISTORY_ACTIONS = "'case_created', 'finding_added', 'review_recorded', 'status_changed'"
INVESTIGATION_STATUSES: frozenset[str] = frozenset(
    {"completed", "provider_error", "malformed_response"}
)

MIGRATIONS: tuple[tuple[int, str], ...] = (
    (
        1,
        f"""
        CREATE TABLE cases (
            case_id     TEXT PRIMARY KEY,
            dataset_id  TEXT NOT NULL CHECK (length(dataset_id) > 0),
            title       TEXT NOT NULL CHECK (length(title) > 0),
            status      TEXT NOT NULL CHECK (status IN ({_V1_CASE_STATUSES})),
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
            decision    TEXT NOT NULL CHECK (decision IN (
                'concern_upheld', 'dismissed', 'needs_information', 'escalated'
            )),
            comment     TEXT NOT NULL,
            reviewed_at TEXT NOT NULL,
            FOREIGN KEY (case_id, finding_id)
                REFERENCES case_findings (case_id, finding_id) ON DELETE RESTRICT
        );

        CREATE TABLE audit_history (
            history_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id       TEXT REFERENCES cases (case_id) ON DELETE RESTRICT,
            action        TEXT NOT NULL CHECK (action IN ({_V1_HISTORY_ACTIONS})),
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
    (
        2,
        f"""
        DROP INDEX reviews_by_case;
        DROP TABLE reviews;

        CREATE TABLE reviews (
            review_id        INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id          TEXT NOT NULL REFERENCES cases (case_id) ON DELETE RESTRICT,
            finding_id       TEXT NOT NULL,
            reviewer         TEXT NOT NULL CHECK (length(reviewer) > 0),
            previous_status  TEXT NOT NULL CHECK (previous_status IN ({_REVIEW_STATUSES})),
            decision         TEXT NOT NULL CHECK (decision IN ({_REVIEW_STATUSES})),
            comment          TEXT NOT NULL CHECK (length(comment) > 0),
            reviewed_at      TEXT NOT NULL,
            CHECK (decision <> previous_status),
            FOREIGN KEY (case_id, finding_id)
                REFERENCES case_findings (case_id, finding_id) ON DELETE RESTRICT
        );

        CREATE INDEX reviews_by_finding ON reviews (case_id, finding_id, review_id);

        CREATE TRIGGER reviews_no_update BEFORE UPDATE ON reviews
        BEGIN SELECT RAISE(ABORT, 'reviews are append-only'); END;

        CREATE TRIGGER reviews_no_delete BEFORE DELETE ON reviews
        BEGIN SELECT RAISE(ABORT, 'reviews are append-only'); END;
        """,
    ),
    (
        3,
        f"""
        CREATE TABLE investigations (
            investigation_id  TEXT PRIMARY KEY,
            case_id           TEXT NOT NULL REFERENCES cases (case_id) ON DELETE RESTRICT,
            finding_id        TEXT NOT NULL,
            requested_by      TEXT NOT NULL CHECK (length(requested_by) > 0),
            status            TEXT NOT NULL CHECK (status IN (
                'completed', 'provider_error', 'malformed_response'
            )),
            provider          TEXT NOT NULL,
            model             TEXT NOT NULL,
            prompt_version    TEXT NOT NULL,
            error             TEXT,
            result_json       TEXT NOT NULL CHECK (json_valid(result_json)),
            created_at        TEXT NOT NULL,
            CHECK ((status = 'completed') = (error IS NULL)),
            FOREIGN KEY (case_id, finding_id)
                REFERENCES case_findings (case_id, finding_id) ON DELETE RESTRICT
        );

        CREATE INDEX investigations_by_case ON investigations (case_id, created_at);

        CREATE TRIGGER investigations_no_update BEFORE UPDATE ON investigations
        BEGIN SELECT RAISE(ABORT, 'investigations are append-only'); END;

        CREATE TRIGGER investigations_no_delete BEFORE DELETE ON investigations
        BEGIN SELECT RAISE(ABORT, 'investigations are append-only'); END;

        -- SQLite cannot change a CHECK constraint, so audit_history is rebuilt to accept
        -- the new action. Every row is copied with its history_id; nothing is deleted
        -- (DROP TABLE does not fire the append-only DELETE trigger).
        CREATE TABLE audit_history_v3 (
            history_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id       TEXT REFERENCES cases (case_id) ON DELETE RESTRICT,
            action        TEXT NOT NULL CHECK (action IN ({_HISTORY_ACTIONS})),
            actor         TEXT NOT NULL CHECK (length(actor) > 0),
            entity_type   TEXT NOT NULL,
            entity_id     TEXT NOT NULL,
            details_json  TEXT NOT NULL CHECK (json_valid(details_json)),
            occurred_at   TEXT NOT NULL
        );

        INSERT INTO audit_history_v3 SELECT * FROM audit_history ORDER BY history_id;

        DROP TABLE audit_history;

        ALTER TABLE audit_history_v3 RENAME TO audit_history;

        CREATE INDEX audit_history_by_case ON audit_history (case_id, history_id);

        CREATE TRIGGER audit_history_no_update BEFORE UPDATE ON audit_history
        BEGIN SELECT RAISE(ABORT, 'audit_history is append-only'); END;

        CREATE TRIGGER audit_history_no_delete BEFORE DELETE ON audit_history
        BEGIN SELECT RAISE(ABORT, 'audit_history is append-only'); END;
        """,
    ),
)
SCHEMA_VERSION = MIGRATIONS[-1][0]
APPLICATION_TABLES: frozenset[str] = frozenset(
    {"cases", "case_findings", "reviews", "audit_history", "investigations"}
)


class SchemaVersionError(RuntimeError):
    """The database was created by a newer version of this code."""


class MigrationError(RuntimeError):
    """An existing database holds data that a migration cannot carry over safely."""


class CaseNotFoundError(LookupError):
    pass


class CaseClosedError(ValueError):
    pass


class FindingNotInCaseError(LookupError):
    pass


class InvestigationNotFoundError(LookupError):
    pass


class ReviewTransitionError(ValueError):
    """The requested review decision is not an allowed move from the current status."""


class StaleReviewStatusError(ValueError):
    """The finding's status changed since the reviewer looked at it."""


class CaseNotResolvedError(ValueError):
    """A case cannot be closed while some of its findings are not closed."""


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
    review_status: ReviewStatus


@dataclass(frozen=True)
class ReviewRecord:
    review_id: int
    case_id: str
    finding_id: str
    reviewer: str
    previous_status: ReviewStatus
    decision: ReviewStatus
    comment: str
    reviewed_at: datetime


@dataclass(frozen=True)
class InvestigationRecord:
    investigation_id: str
    case_id: str
    finding_id: str
    requested_by: str
    status: str
    provider: str
    model: str
    prompt_version: str
    error: str | None
    result: dict[str, Any]
    created_at: datetime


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
        # One connection serves one caller at a time, but web frameworks may open it in
        # one worker thread and use it in another (FastAPI runs a request's dependency
        # and endpoint on different threadpool threads), so the thread check is off.
        # Never share one ApplicationDatabase between concurrent requests.
        connection = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        return cls(connection, str(path), clock)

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
                precondition = MIGRATION_PRECONDITIONS.get(version)
                if precondition is not None:
                    precondition(connection)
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

    def _case_finding_row(
        self, connection: sqlite3.Connection, case_id: str, finding_id: str
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM case_findings WHERE case_id = ? AND finding_id = ?",
            (case_id, finding_id),
        ).fetchone()
        if row is None:
            raise FindingNotInCaseError(f"finding {finding_id} is not part of case {case_id}")
        return row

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

    def _review_status(
        self, connection: sqlite3.Connection, case_id: str, finding_id: str
    ) -> ReviewStatus:
        row = connection.execute(
            "SELECT decision FROM reviews WHERE case_id = ? AND finding_id = ? "
            "ORDER BY review_id DESC LIMIT 1",
            (case_id, finding_id),
        ).fetchone()
        return ReviewStatus.OPEN if row is None else ReviewStatus(row["decision"])

    def record_review(
        self,
        case_id: str,
        finding_id: str,
        *,
        reviewer: str,
        decision: ReviewStatus,
        comment: str,
        expected_status: ReviewStatus,
    ) -> int:
        """Record a reviewer's decision on one finding of a case; return the review ID.

        ``expected_status`` is the status the reviewer saw. The first review of an open
        case moves the case to ``in_review``.

        Raises:
            CaseNotFoundError, FindingNotInCaseError: for unknown records.
            CaseClosedError: if the case is closed.
            StaleReviewStatusError: if the finding's status is no longer ``expected_status``.
            ReviewTransitionError: if ``decision`` is not allowed from the current status.
            ValueError: for blank reviewer or comment, or an unknown status.
        """
        reviewer = _require_text("reviewer", reviewer)
        comment = _require_text("comment", comment)
        decision = ReviewStatus(decision)
        expected_status = ReviewStatus(expected_status)
        now = self._now()
        with self._transaction() as connection:
            case = self._case_row(connection, case_id)
            if case["status"] == CaseStatus.CLOSED.value:
                raise CaseClosedError(f"case {case_id} is closed")
            self._case_finding_row(connection, case_id, finding_id)
            current = self._review_status(connection, case_id, finding_id)
            if current is not expected_status:
                raise StaleReviewStatusError(
                    f"finding {finding_id} is {current.value}, not {expected_status.value}; "
                    "reload it before recording a decision"
                )
            if decision not in ALLOWED_TRANSITIONS[current]:
                allowed = sorted(status.value for status in ALLOWED_TRANSITIONS[current])
                raise ReviewTransitionError(
                    f"finding {finding_id} cannot move from {current.value} to "
                    f"{decision.value}; allowed: {allowed}"
                )
            cursor = connection.execute(
                "INSERT INTO reviews (case_id, finding_id, reviewer, previous_status, decision, "
                "comment, reviewed_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (case_id, finding_id, reviewer, current.value, decision.value, comment, now),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not report the new review's ID")
            review_id = int(cursor.lastrowid)
            self._history(
                connection,
                case_id=case_id,
                action=HistoryAction.REVIEW_RECORDED,
                actor=reviewer,
                entity_type="review",
                entity_id=str(review_id),
                details={
                    "finding_id": finding_id,
                    "from": current.value,
                    "to": decision.value,
                },
                occurred_at=now,
            )
            connection.execute("UPDATE cases SET updated_at = ? WHERE case_id = ?", (now, case_id))
            if case["status"] == CaseStatus.OPEN.value:
                self._set_status(
                    connection, case, CaseStatus.IN_REVIEW, reviewer, now, "first review"
                )
        return review_id

    def close_case(self, case_id: str, *, actor: str, reason: str) -> None:
        """Close a case once a reviewer has closed every one of its findings.

        Raises ``CaseNotResolvedError`` while any finding is not ``closed``.
        """
        actor = _require_text("actor", actor)
        reason = _require_text("reason", reason)
        now = self._now()
        with self._transaction() as connection:
            case = self._case_row(connection, case_id)
            if case["status"] == CaseStatus.CLOSED.value:
                raise CaseClosedError(f"case {case_id} is already closed")
            unresolved = [
                row["finding_id"]
                for row in connection.execute(
                    "SELECT finding_id FROM case_findings WHERE case_id = ? ORDER BY finding_id",
                    (case_id,),
                ).fetchall()
                if self._review_status(connection, case_id, row["finding_id"])
                is not ReviewStatus.CLOSED
            ]
            if unresolved:
                raise CaseNotResolvedError(
                    f"case {case_id} has findings that are not closed: {unresolved}"
                )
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

    def list_cases(self, finding_id: str | None = None) -> list[CaseRecord]:
        """All cases, oldest first; with ``finding_id``, only cases containing it."""
        if finding_id is None:
            rows = self.connection.execute("SELECT case_id FROM cases ORDER BY created_at, case_id")
        else:
            rows = self.connection.execute(
                "SELECT cases.case_id FROM cases JOIN case_findings USING (case_id) "
                "WHERE case_findings.finding_id = ? ORDER BY cases.created_at, cases.case_id",
                (finding_id,),
            )
        return [self.get_case(row["case_id"]) for row in rows.fetchall()]

    def review_status_counts(self) -> dict[ReviewStatus, int]:
        """How many case findings are in each review status, across all cases."""
        counts = dict.fromkeys(ReviewStatus, 0)
        rows = self.connection.execute(
            "SELECT case_id, finding_id FROM case_findings ORDER BY case_id, finding_id"
        ).fetchall()
        for row in rows:
            counts[self._review_status(self.connection, row["case_id"], row["finding_id"])] += 1
        return counts

    def recent_history(self, limit: int) -> list[HistoryEntry]:
        """The newest ``limit`` audit-history entries across all cases, newest first."""
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 500:
            raise ValueError("limit must be an integer between 1 and 500")
        rows = self.connection.execute(
            "SELECT * FROM audit_history ORDER BY history_id DESC LIMIT ?", (limit,)
        )
        return [_history_entry(row) for row in rows.fetchall()]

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
                review_status=self._review_status(
                    self.connection, row["case_id"], row["finding_id"]
                ),
            )
            for row in rows
        ]

    def review_status(self, case_id: str, finding_id: str) -> ReviewStatus:
        self._case_row(self.connection, case_id)
        self._case_finding_row(self.connection, case_id, finding_id)
        return self._review_status(self.connection, case_id, finding_id)

    def reviews(self, case_id: str, finding_id: str | None = None) -> list[ReviewRecord]:
        """Every review of a case (or of one of its findings), oldest first."""
        self._case_row(self.connection, case_id)
        if finding_id is None:
            rows = self.connection.execute(
                "SELECT * FROM reviews WHERE case_id = ? ORDER BY review_id", (case_id,)
            ).fetchall()
        else:
            self._case_finding_row(self.connection, case_id, finding_id)
            rows = self.connection.execute(
                "SELECT * FROM reviews WHERE case_id = ? AND finding_id = ? ORDER BY review_id",
                (case_id, finding_id),
            ).fetchall()
        return [
            ReviewRecord(
                review_id=row["review_id"],
                case_id=row["case_id"],
                finding_id=row["finding_id"],
                reviewer=row["reviewer"],
                previous_status=ReviewStatus(row["previous_status"]),
                decision=ReviewStatus(row["decision"]),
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
        return [_history_entry(row) for row in rows.fetchall()]

    # --- Investigations -----------------------------------------------------------------

    def record_investigation(
        self,
        case_id: str,
        finding_id: str,
        *,
        requested_by: str,
        status: str,
        provider: str,
        model: str,
        prompt_version: str,
        error: str | None,
        result: dict[str, Any],
    ) -> str:
        """Store one AI investigation run (append-only) and return its ID.

        Recording an investigation never changes a review status or the case.
        """
        requested_by = _require_text("requested_by", requested_by)
        if status not in INVESTIGATION_STATUSES:
            raise ValueError(f"unknown investigation status {status!r}")
        if (status == "completed") != (error is None):
            raise ValueError("only failed investigations carry an error, and they must")
        investigation_id = f"IR-{uuid.uuid4().hex[:12]}"
        now = self._now()
        with self._transaction() as connection:
            case = self._case_row(connection, case_id)
            if case["status"] == CaseStatus.CLOSED.value:
                raise CaseClosedError(f"case {case_id} is closed")
            self._case_finding_row(connection, case_id, finding_id)
            connection.execute(
                "INSERT INTO investigations (investigation_id, case_id, finding_id, "
                "requested_by, status, provider, model, prompt_version, error, result_json, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    investigation_id,
                    case_id,
                    finding_id,
                    requested_by,
                    status,
                    _require_text("provider", provider),
                    _require_text("model", model),
                    _require_text("prompt_version", prompt_version),
                    error,
                    json.dumps(result, sort_keys=True),
                    now,
                ),
            )
            self._history(
                connection,
                case_id=case_id,
                action=HistoryAction.INVESTIGATION_RECORDED,
                actor=requested_by,
                entity_type="investigation",
                entity_id=investigation_id,
                details={"finding_id": finding_id, "status": status, "model": model},
                occurred_at=now,
            )
        return investigation_id

    def investigations(
        self, case_id: str, finding_id: str | None = None
    ) -> list[InvestigationRecord]:
        """A case's investigations (optionally for one finding), newest first."""
        self._case_row(self.connection, case_id)
        if finding_id is None:
            rows = self.connection.execute(
                "SELECT * FROM investigations WHERE case_id = ? "
                "ORDER BY created_at DESC, investigation_id",
                (case_id,),
            )
        else:
            self._case_finding_row(self.connection, case_id, finding_id)
            rows = self.connection.execute(
                "SELECT * FROM investigations WHERE case_id = ? AND finding_id = ? "
                "ORDER BY created_at DESC, investigation_id",
                (case_id, finding_id),
            )
        return [_investigation(row) for row in rows.fetchall()]

    def get_investigation(self, case_id: str, investigation_id: str) -> InvestigationRecord:
        self._case_row(self.connection, case_id)
        row = self.connection.execute(
            "SELECT * FROM investigations WHERE case_id = ? AND investigation_id = ?",
            (case_id, investigation_id),
        ).fetchone()
        if row is None:
            raise InvestigationNotFoundError(
                f"investigation {investigation_id} does not exist in case {case_id}"
            )
        return _investigation(row)


def _history_entry(row: sqlite3.Row) -> HistoryEntry:
    return HistoryEntry(
        history_id=row["history_id"],
        case_id=row["case_id"],
        action=HistoryAction(row["action"]),
        actor=row["actor"],
        entity_type=row["entity_type"],
        entity_id=row["entity_id"],
        details=json.loads(row["details_json"]),
        occurred_at=datetime.fromisoformat(row["occurred_at"]),
    )


def _investigation(row: sqlite3.Row) -> InvestigationRecord:
    return InvestigationRecord(
        investigation_id=row["investigation_id"],
        case_id=row["case_id"],
        finding_id=row["finding_id"],
        requested_by=row["requested_by"],
        status=row["status"],
        provider=row["provider"],
        model=row["model"],
        prompt_version=row["prompt_version"],
        error=row["error"],
        result=json.loads(row["result_json"]),
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def _no_version_1_reviews(connection: sqlite3.Connection) -> None:
    """Migration 2 rebuilds ``reviews``; refuse rather than drop version-1 reviews."""
    count = connection.execute("SELECT count(*) FROM reviews").fetchone()[0]
    if count:
        raise MigrationError(
            f"the database holds {count} version-1 reviews, whose decisions have no "
            "equivalent review status; export them before upgrading"
        )


MIGRATION_PRECONDITIONS: dict[int, Callable[[sqlite3.Connection], None]] = {
    2: _no_version_1_reviews,
}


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
