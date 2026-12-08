import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from src.audit.models import Finding
from src.audit.rules.duplicate_invoices import detect_duplicate_invoices
from src.config import load_rules
from src.storage import application_db
from src.storage.application_db import (
    APPLICATION_TABLES,
    SCHEMA_VERSION,
    ApplicationDatabase,
    CaseClosedError,
    CaseNotFoundError,
    CaseStatus,
    HistoryAction,
    ReviewDecision,
    SchemaVersionError,
)
from tests.unit.rule_fixtures import invoice, load_database


class StepClock:
    """Deterministic clock: each call is one second after the previous one."""

    def __init__(self) -> None:
        self.current = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.current += timedelta(seconds=1)
        return self.current


@pytest.fixture(scope="module")
def findings() -> tuple[Finding, ...]:
    """Real findings from the duplicate-invoice rule on a tiny dataset."""
    invoices = [
        invoice("INV1", "A-1", amount=500.0),
        invoice("INV2", "A-1", amount=500.0),
        invoice("INV3", "B-7", vendor_id="V000002", amount=80.0),
        invoice("INV4", "B-7", vendor_id="V000002", amount=95.0),
    ]
    with load_database(invoices) as database:
        result = tuple(detect_duplicate_invoices(database, load_rules()))
    assert len(result) == 2
    return result


@pytest.fixture
def db() -> Iterator[ApplicationDatabase]:
    with ApplicationDatabase.in_memory(clock=StepClock()) as database:
        yield database


def new_case(db: ApplicationDatabase, findings: tuple[Finding, ...] = ()) -> str:
    return db.create_case(
        title="Duplicate invoices at two vendors",
        dataset_id="test-dataset",
        created_by="auditor.a",
        findings=findings,
    )


def row_count(db: ApplicationDatabase, table: str) -> int:
    return db.connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


# --- Schema initialisation ------------------------------------------------------------


def test_schema_creates_exactly_the_application_tables(db: ApplicationDatabase) -> None:
    assert db.table_names() == APPLICATION_TABLES
    assert db.schema_version == SCHEMA_VERSION == 1


def test_foreign_key_enforcement_is_on(db: ApplicationDatabase) -> None:
    assert db.connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_no_financial_tables_are_created(db: ApplicationDatabase) -> None:
    assert not db.table_names() & {
        "vendors",
        "employees",
        "purchase_orders",
        "invoices",
        "payments",
    }


def test_reopening_a_file_keeps_data_and_does_not_rerun_migrations(
    tmp_path: Path, findings: tuple[Finding, ...]
) -> None:
    path = tmp_path / "application.sqlite"
    with ApplicationDatabase.open(path, clock=StepClock()) as first:
        case_id = new_case(first, findings)

    with ApplicationDatabase.open(path, clock=StepClock()) as reopened:
        assert reopened.schema_version == SCHEMA_VERSION
        assert reopened.get_case(case_id).title == "Duplicate invoices at two vendors"
        assert [r.finding for r in reopened.case_findings(case_id)] == sorted(
            findings, key=lambda f: f.finding_id
        )
        assert len(reopened.audit_history(case_id)) == 1 + len(findings)


def test_newer_schema_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "future.sqlite"
    connection = sqlite3.connect(path)
    connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    connection.close()

    with pytest.raises(SchemaVersionError, match="newer than this code"):
        ApplicationDatabase.open(path)


def test_open_requires_an_existing_directory_and_a_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="directory"):
        ApplicationDatabase.open(tmp_path / "missing" / "app.sqlite")
    with pytest.raises(TypeError, match="pathlib.Path"):
        ApplicationDatabase.open("app.sqlite")  # type: ignore[arg-type]


def test_closed_database_cannot_be_used() -> None:
    database = ApplicationDatabase.in_memory()
    database.close()
    database.close()

    with pytest.raises(RuntimeError, match="closed"):
        database.table_names()


def test_migration_splitter_rejects_incomplete_sql() -> None:
    with pytest.raises(ValueError, match="incomplete SQL"):
        application_db._split_statements("CREATE TABLE x (a INTEGER);\nCREATE TABLE y (")


# --- Cases and findings ---------------------------------------------------------------


def test_case_is_created_open_with_its_findings(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings)

    case = db.get_case(case_id)
    assert case.status is CaseStatus.OPEN
    assert case.dataset_id == "test-dataset"
    assert case.created_by == "auditor.a"
    stored = db.case_findings(case_id)
    assert {record.finding.finding_id for record in stored} == {f.finding_id for f in findings}
    assert all(record.added_by == "auditor.a" for record in stored)


def test_finding_snapshot_round_trips_with_exact_evidence(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])

    (record,) = db.case_findings(case_id)

    assert record.finding == findings[0]
    assert record.finding.evidence[0].value_of("amount") == findings[0].evidence[0].value_of(
        "amount"
    )


def test_findings_can_be_added_later(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])

    db.add_findings(case_id, findings[1:], actor="auditor.b")

    assert len(db.case_findings(case_id)) == 2
    assert db.audit_history(case_id)[-1].actor == "auditor.b"


def test_list_cases_returns_cases_in_creation_order(db: ApplicationDatabase) -> None:
    first, second = new_case(db), new_case(db)

    assert [case.case_id for case in db.list_cases()] == [first, second]


@pytest.mark.parametrize("field", ["title", "dataset_id", "created_by"])
def test_case_text_must_not_be_blank(db: ApplicationDatabase, field: str) -> None:
    arguments: dict[str, Any] = {"title": "t", "dataset_id": "d", "created_by": "a"}
    arguments[field] = "  "

    with pytest.raises(ValueError, match=field):
        db.create_case(**arguments)


def test_unknown_case_raises(db: ApplicationDatabase) -> None:
    for read in (db.get_case, db.case_findings, db.reviews):
        with pytest.raises(CaseNotFoundError, match="does not exist"):
            read("CASE-missing")


# --- Transactions ---------------------------------------------------------------------


def test_finding_from_another_dataset_rolls_back_the_whole_case(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    foreign = findings[1].model_copy(update={"dataset_id": "another-dataset"})

    with pytest.raises(ValueError, match="not the case's dataset"):
        new_case(db, (findings[0], foreign))

    for table in APPLICATION_TABLES:
        assert row_count(db, table) == 0, table


def test_duplicate_finding_rolls_back_the_whole_case(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        new_case(db, (findings[0], findings[0]))

    assert row_count(db, "cases") == 0
    assert row_count(db, "audit_history") == 0


def test_failed_add_leaves_earlier_findings_and_history_unchanged(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])
    history_before = db.audit_history(case_id)

    with pytest.raises(sqlite3.IntegrityError):
        db.add_findings(case_id, (findings[1], findings[0]), actor="auditor.b")

    assert len(db.case_findings(case_id)) == 1
    assert db.audit_history(case_id) == history_before


def test_non_finding_objects_are_rejected(db: ApplicationDatabase) -> None:
    with pytest.raises(TypeError, match="Finding objects"):
        new_case(db, ({"finding_id": "F-1"},))  # type: ignore[arg-type]
    assert row_count(db, "cases") == 0


# --- Reviews and status ---------------------------------------------------------------


def test_first_review_moves_case_into_review(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings)

    review_id = db.record_review(
        case_id,
        reviewer="reviewer.r",
        decision=ReviewDecision.NEEDS_INFORMATION,
        comment="Ask AP for both invoice copies.",
        finding_id=findings[0].finding_id,
    )

    (review,) = db.reviews(case_id)
    assert review.review_id == review_id
    assert review.finding_id == findings[0].finding_id
    assert review.decision is ReviewDecision.NEEDS_INFORMATION
    assert db.get_case(case_id).status is CaseStatus.IN_REVIEW


def test_case_level_review_needs_no_finding(db: ApplicationDatabase) -> None:
    case_id = new_case(db)

    db.record_review(case_id, reviewer="reviewer.r", decision="dismissed")  # type: ignore[arg-type]

    assert db.reviews(case_id)[0].finding_id is None


def test_review_of_a_finding_outside_the_case_violates_a_foreign_key(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])

    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        db.record_review(
            case_id,
            reviewer="r",
            decision=ReviewDecision.DISMISSED,
            finding_id=findings[1].finding_id,
        )

    assert db.reviews(case_id) == []
    assert db.get_case(case_id).status is CaseStatus.OPEN


def test_invalid_review_decision_is_rejected(db: ApplicationDatabase) -> None:
    case_id = new_case(db)

    with pytest.raises(ValueError, match="fraud"):
        db.record_review(case_id, reviewer="r", decision="fraud")  # type: ignore[arg-type]


def test_closed_case_accepts_no_more_reviews_or_findings(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])
    db.record_review(case_id, reviewer="r", decision=ReviewDecision.CONCERN_UPHELD)
    db.close_case(case_id, actor="manager.m", reason="Duplicate payment recovered.")

    assert db.get_case(case_id).status is CaseStatus.CLOSED
    with pytest.raises(CaseClosedError):
        db.record_review(case_id, reviewer="r", decision=ReviewDecision.DISMISSED)
    with pytest.raises(CaseClosedError):
        db.add_findings(case_id, findings[1:], actor="a")
    with pytest.raises(CaseClosedError, match="already closed"):
        db.close_case(case_id, actor="manager.m", reason="again")


# --- Audit history --------------------------------------------------------------------


def test_every_operation_is_recorded_in_order(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])
    db.add_findings(case_id, findings[1:], actor="auditor.b")
    db.record_review(case_id, reviewer="reviewer.r", decision=ReviewDecision.ESCALATED)
    db.close_case(case_id, actor="manager.m", reason="Escalated to internal audit.")

    history = db.audit_history(case_id)

    assert [entry.action for entry in history] == [
        HistoryAction.CASE_CREATED,
        HistoryAction.FINDING_ADDED,
        HistoryAction.FINDING_ADDED,
        HistoryAction.REVIEW_RECORDED,
        HistoryAction.STATUS_CHANGED,
        HistoryAction.STATUS_CHANGED,
    ]
    assert [e.actor for e in history] == [
        "auditor.a",
        "auditor.a",
        "auditor.b",
        "reviewer.r",
        "reviewer.r",
        "manager.m",
    ]
    assert history[4].details == {"from": "open", "to": "in_review", "reason": "first review"}
    assert history[5].details["reason"] == "Escalated to internal audit."
    times = [entry.occurred_at for entry in history]
    assert times == sorted(times)
    assert all(t.tzinfo is not None for t in times)


def test_audit_history_cannot_be_updated_or_deleted(db: ApplicationDatabase) -> None:
    new_case(db)

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db.connection.execute("UPDATE audit_history SET actor = 'someone else'")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db.connection.execute("DELETE FROM audit_history")
    assert row_count(db, "audit_history") == 1


def test_application_api_offers_no_way_to_change_history() -> None:
    public = {name for name in dir(ApplicationDatabase) if not name.startswith("_")}

    assert not {name for name in public if "history" in name} - {"audit_history"}
    assert not {name for name in public if name.startswith(("delete", "update", "remove"))}


def test_history_can_be_read_across_all_cases(db: ApplicationDatabase) -> None:
    new_case(db)
    new_case(db)

    assert len(db.audit_history()) == 2


# --- Database-level integrity ---------------------------------------------------------


def test_finding_for_unknown_case_violates_a_foreign_key(db: ApplicationDatabase) -> None:
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        db.connection.execute(
            "INSERT INTO case_findings VALUES ('CASE-x', 'F-1', 'r', 'd', 'low', 0.5, 't', "
            "'{}', 'a', '2026-01-01')"
        )


def test_case_with_dependants_cannot_be_deleted(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])

    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        db.connection.execute("DELETE FROM cases WHERE case_id = ?", (case_id,))


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE cases SET status = 'fraudulent'",
        "UPDATE case_findings SET risk_score = 1.5",
        "UPDATE case_findings SET finding_json = 'not json'",
        "UPDATE cases SET title = ''",
    ],
)
def test_check_constraints_reject_invalid_values(
    db: ApplicationDatabase, findings: tuple[Finding, ...], statement: str
) -> None:
    new_case(db, findings[:1])

    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        db.connection.execute(statement)


def test_clock_must_be_timezone_aware() -> None:
    with (
        ApplicationDatabase.in_memory(clock=lambda: datetime(2026, 1, 1)) as database,
        pytest.raises(ValueError, match="timezone-aware"),
    ):
        new_case(database)


def test_default_clock_records_utc_times() -> None:
    before = datetime.now(UTC)
    with ApplicationDatabase.in_memory() as database:
        created = database.get_case(new_case(database)).created_at

    assert created.tzinfo is not None
    assert before - timedelta(seconds=5) <= created <= datetime.now(UTC)


def test_comment_must_be_text(db: ApplicationDatabase) -> None:
    case_id = new_case(db)

    with pytest.raises(TypeError, match="comment must be text"):
        db.record_review(case_id, reviewer="r", decision=ReviewDecision.DISMISSED, comment=None)  # type: ignore[arg-type]


def test_later_reviews_keep_the_case_in_review_without_new_status_entries(
    db: ApplicationDatabase,
) -> None:
    case_id = new_case(db)
    db.record_review(case_id, reviewer="r1", decision=ReviewDecision.NEEDS_INFORMATION)
    db.record_review(case_id, reviewer="r2", decision=ReviewDecision.CONCERN_UPHELD)

    assert db.get_case(case_id).status is CaseStatus.IN_REVIEW
    actions = [entry.action for entry in db.audit_history(case_id)]
    assert actions.count(HistoryAction.STATUS_CHANGED) == 1
    assert actions.count(HistoryAction.REVIEW_RECORDED) == 2


def test_foreign_keys_must_be_enforceable(monkeypatch: pytest.MonkeyPatch) -> None:
    class NoForeignKeys:
        row_factory: Any = None

        def execute(self, sql: str, *args: Any) -> Any:
            class Result:
                def fetchone(self) -> tuple[int]:
                    return (0,)

            return Result()

    with pytest.raises(RuntimeError, match="foreign-key enforcement"):
        ApplicationDatabase(NoForeignKeys(), "fake")  # type: ignore[arg-type]
