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
    ALLOWED_TRANSITIONS,
    APPLICATION_TABLES,
    SCHEMA_VERSION,
    ApplicationDatabase,
    CaseClosedError,
    CaseNotFoundError,
    CaseNotResolvedError,
    CaseStatus,
    FindingNotInCaseError,
    HistoryAction,
    InvestigationNotFoundError,
    MigrationError,
    ReviewStatus,
    ReviewTransitionError,
    SchemaVersionError,
    StaleReviewStatusError,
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


# The reviews that take a finding from ``open`` to each status.
PATH_TO: dict[ReviewStatus, list[ReviewStatus]] = {
    ReviewStatus.OPEN: [],
    ReviewStatus.UNDER_REVIEW: [ReviewStatus.UNDER_REVIEW],
    ReviewStatus.CONFIRMED_CONCERN: [ReviewStatus.UNDER_REVIEW, ReviewStatus.CONFIRMED_CONCERN],
    ReviewStatus.FALSE_POSITIVE: [ReviewStatus.UNDER_REVIEW, ReviewStatus.FALSE_POSITIVE],
    ReviewStatus.CLOSED: [
        ReviewStatus.UNDER_REVIEW,
        ReviewStatus.CONFIRMED_CONCERN,
        ReviewStatus.CLOSED,
    ],
}


def review(
    db: ApplicationDatabase,
    case_id: str,
    finding_id: str,
    decision: ReviewStatus,
    *,
    reviewer: str = "reviewer.r",
    comment: str = "Checked the invoice copies.",
) -> int:
    return db.record_review(
        case_id,
        finding_id,
        reviewer=reviewer,
        decision=decision,
        comment=comment,
        expected_status=db.review_status(case_id, finding_id),
    )


def walk(db: ApplicationDatabase, case_id: str, finding_id: str, target: ReviewStatus) -> None:
    for decision in PATH_TO[target]:
        review(db, case_id, finding_id, decision)


# --- Schema initialisation ------------------------------------------------------------


def test_schema_creates_exactly_the_application_tables(db: ApplicationDatabase) -> None:
    assert db.table_names() == APPLICATION_TABLES
    assert db.schema_version == SCHEMA_VERSION == 3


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


# --- Human review -------------------------------------------------------------------


def test_findings_start_open_without_any_review(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings)

    assert [r.review_status for r in db.case_findings(case_id)] == [ReviewStatus.OPEN] * 2
    assert db.reviews(case_id) == []


def test_review_records_reviewer_decision_comment_time_finding_and_case(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings)
    finding_id = findings[0].finding_id

    review_id = db.record_review(
        case_id,
        finding_id,
        reviewer="  reviewer.r ",
        decision=ReviewStatus.UNDER_REVIEW,
        comment=" Requested both invoice copies from AP. ",
        expected_status=ReviewStatus.OPEN,
    )

    (record,) = db.reviews(case_id)
    assert record.review_id == review_id
    assert record.case_id == case_id
    assert record.finding_id == finding_id
    assert record.reviewer == "reviewer.r"
    assert record.previous_status is ReviewStatus.OPEN
    assert record.decision is ReviewStatus.UNDER_REVIEW
    assert record.comment == "Requested both invoice copies from AP."
    assert record.reviewed_at.tzinfo is not None
    assert db.review_status(case_id, finding_id) is ReviewStatus.UNDER_REVIEW
    assert db.review_status(case_id, findings[1].finding_id) is ReviewStatus.OPEN
    assert db.get_case(case_id).status is CaseStatus.IN_REVIEW


def test_full_lifecycle_keeps_every_review_in_order(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])
    finding_id = findings[0].finding_id
    decisions = [
        ReviewStatus.UNDER_REVIEW,
        ReviewStatus.FALSE_POSITIVE,
        ReviewStatus.CLOSED,
        ReviewStatus.UNDER_REVIEW,  # reopened
        ReviewStatus.CONFIRMED_CONCERN,
        ReviewStatus.CLOSED,
    ]

    for number, decision in enumerate(decisions):
        review(db, case_id, finding_id, decision, reviewer=f"reviewer.{number}")

    history = db.reviews(case_id, finding_id)
    assert [r.decision for r in history] == decisions
    assert [r.previous_status for r in history] == [ReviewStatus.OPEN, *decisions[:-1]]
    assert [r.reviewer for r in history] == [f"reviewer.{n}" for n in range(6)]
    assert db.review_status(case_id, finding_id) is ReviewStatus.CLOSED
    review_entries = [
        e for e in db.audit_history(case_id) if e.action is HistoryAction.REVIEW_RECORDED
    ]
    assert [(e.details["from"], e.details["to"]) for e in review_entries] == [
        (r.previous_status.value, r.decision.value) for r in history
    ]
    assert [e.entity_id for e in review_entries] == [str(r.review_id) for r in history]
    assert all(e.details["finding_id"] == finding_id for e in review_entries)


DISALLOWED = [
    (current, decision)
    for current in ReviewStatus
    for decision in ReviewStatus
    if decision not in ALLOWED_TRANSITIONS[current]
]


@pytest.mark.parametrize(("current", "decision"), DISALLOWED)
def test_moves_outside_the_workflow_are_refused_and_store_nothing(
    db: ApplicationDatabase,
    findings: tuple[Finding, ...],
    current: ReviewStatus,
    decision: ReviewStatus,
) -> None:
    case_id = new_case(db, findings[:1])
    finding_id = findings[0].finding_id
    walk(db, case_id, finding_id, current)
    reviews_before, history_before = db.reviews(case_id), db.audit_history(case_id)

    with pytest.raises(ReviewTransitionError, match=f"from {current.value} to {decision.value}"):
        review(db, case_id, finding_id, decision)

    assert db.reviews(case_id) == reviews_before
    assert db.audit_history(case_id) == history_before


def test_closing_a_finding_needs_a_human_conclusion_first() -> None:
    reachable_closed_from = {
        s for s, allowed in ALLOWED_TRANSITIONS.items() if ReviewStatus.CLOSED in allowed
    }

    assert reachable_closed_from == {ReviewStatus.CONFIRMED_CONCERN, ReviewStatus.FALSE_POSITIVE}


def test_no_review_status_is_a_fraud_verdict() -> None:
    assert not [status for status in ReviewStatus if "fraud" in status.value]


def test_stale_expected_status_is_refused_so_decisions_are_not_overwritten(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])
    finding_id = findings[0].finding_id
    walk(db, case_id, finding_id, ReviewStatus.UNDER_REVIEW)
    review(db, case_id, finding_id, ReviewStatus.CONFIRMED_CONCERN, reviewer="first")

    # A second reviewer, still looking at "under_review", tries to mark it a false positive.
    with pytest.raises(StaleReviewStatusError, match="is confirmed_concern, not under_review"):
        db.record_review(
            case_id,
            finding_id,
            reviewer="second",
            decision=ReviewStatus.FALSE_POSITIVE,
            comment="Looks fine to me.",
            expected_status=ReviewStatus.UNDER_REVIEW,
        )

    assert db.review_status(case_id, finding_id) is ReviewStatus.CONFIRMED_CONCERN
    assert [r.reviewer for r in db.reviews(case_id)][-1] == "first"


def test_review_of_a_finding_outside_the_case_is_not_found(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])

    with pytest.raises(FindingNotInCaseError, match=findings[1].finding_id):
        db.record_review(
            case_id,
            findings[1].finding_id,
            reviewer="r",
            decision=ReviewStatus.UNDER_REVIEW,
            comment="c",
            expected_status=ReviewStatus.OPEN,
        )
    with pytest.raises(FindingNotInCaseError):
        db.reviews(case_id, findings[1].finding_id)
    with pytest.raises(FindingNotInCaseError):
        db.review_status(case_id, findings[1].finding_id)

    assert db.get_case(case_id).status is CaseStatus.OPEN


def test_review_of_an_unknown_case_is_not_found(db: ApplicationDatabase) -> None:
    with pytest.raises(CaseNotFoundError):
        db.record_review(
            "CASE-000000000000",
            "F-1",
            reviewer="r",
            decision=ReviewStatus.UNDER_REVIEW,
            comment="c",
            expected_status=ReviewStatus.OPEN,
        )


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"reviewer": " "}, ValueError, "reviewer"),
        ({"comment": ""}, ValueError, "comment"),
        ({"comment": None}, ValueError, "comment"),
        ({"decision": "fraud"}, ValueError, "fraud"),
        ({"decision": "concern_upheld"}, ValueError, "concern_upheld"),
        ({"expected_status": "pending"}, ValueError, "pending"),
    ],
)
def test_invalid_review_input_is_rejected(
    db: ApplicationDatabase,
    findings: tuple[Finding, ...],
    overrides: dict[str, Any],
    error: type[Exception],
    message: str,
) -> None:
    case_id = new_case(db, findings[:1])
    arguments: dict[str, Any] = {
        "reviewer": "r",
        "decision": ReviewStatus.UNDER_REVIEW,
        "comment": "c",
        "expected_status": ReviewStatus.OPEN,
    } | overrides

    with pytest.raises(error, match=message):
        db.record_review(case_id, findings[0].finding_id, **arguments)

    assert db.reviews(case_id) == []


def test_reviews_cannot_be_updated_or_deleted(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])
    walk(db, case_id, findings[0].finding_id, ReviewStatus.CONFIRMED_CONCERN)

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db.connection.execute("UPDATE reviews SET decision = 'false_positive'")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db.connection.execute("DELETE FROM reviews")
    assert row_count(db, "reviews") == 2


def test_adding_findings_never_creates_a_review_decision(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])
    walk(db, case_id, findings[0].finding_id, ReviewStatus.CONFIRMED_CONCERN)

    db.add_findings(case_id, findings[1:], actor="auditor.b")

    statuses = {r.finding.finding_id: r.review_status for r in db.case_findings(case_id)}
    assert statuses == {
        findings[0].finding_id: ReviewStatus.CONFIRMED_CONCERN,
        findings[1].finding_id: ReviewStatus.OPEN,
    }
    assert {r.reviewer for r in db.reviews(case_id)} == {"reviewer.r"}


def test_reviews_can_be_read_per_finding(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings)
    walk(db, case_id, findings[0].finding_id, ReviewStatus.FALSE_POSITIVE)
    walk(db, case_id, findings[1].finding_id, ReviewStatus.UNDER_REVIEW)

    assert len(db.reviews(case_id)) == 3
    assert len(db.reviews(case_id, findings[0].finding_id)) == 2
    assert len(db.reviews(case_id, findings[1].finding_id)) == 1


# --- Closing cases --------------------------------------------------------------------


def test_case_closes_only_when_every_finding_is_closed(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings)
    walk(db, case_id, findings[0].finding_id, ReviewStatus.CLOSED)
    walk(db, case_id, findings[1].finding_id, ReviewStatus.FALSE_POSITIVE)

    with pytest.raises(CaseNotResolvedError, match=findings[1].finding_id):
        db.close_case(case_id, actor="manager.m", reason="Done.")
    assert db.get_case(case_id).status is CaseStatus.IN_REVIEW

    review(db, case_id, findings[1].finding_id, ReviewStatus.CLOSED)
    db.close_case(case_id, actor="manager.m", reason="Duplicate payment recovered.")

    assert db.get_case(case_id).status is CaseStatus.CLOSED


def test_case_without_findings_can_be_closed(db: ApplicationDatabase) -> None:
    case_id = new_case(db)

    db.close_case(case_id, actor="manager.m", reason="Opened in error.")

    assert db.get_case(case_id).status is CaseStatus.CLOSED


def test_closed_case_accepts_no_more_reviews_or_findings(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])
    walk(db, case_id, findings[0].finding_id, ReviewStatus.CLOSED)
    db.close_case(case_id, actor="manager.m", reason="Duplicate payment recovered.")

    with pytest.raises(CaseClosedError):
        review(db, case_id, findings[0].finding_id, ReviewStatus.UNDER_REVIEW)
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
    review(db, case_id, findings[0].finding_id, ReviewStatus.UNDER_REVIEW)
    review(db, case_id, findings[0].finding_id, ReviewStatus.FALSE_POSITIVE)
    review(db, case_id, findings[0].finding_id, ReviewStatus.CLOSED)
    walk(db, case_id, findings[1].finding_id, ReviewStatus.CLOSED)
    db.close_case(case_id, actor="manager.m", reason="Escalated to internal audit.")

    history = db.audit_history(case_id)

    assert [entry.action for entry in history] == [
        HistoryAction.CASE_CREATED,
        HistoryAction.FINDING_ADDED,
        HistoryAction.FINDING_ADDED,
        HistoryAction.REVIEW_RECORDED,
        HistoryAction.STATUS_CHANGED,
        *[HistoryAction.REVIEW_RECORDED] * 5,
        HistoryAction.STATUS_CHANGED,
    ]
    assert [e.actor for e in history] == [
        "auditor.a",
        "auditor.a",
        "auditor.b",
        *["reviewer.r"] * 7,
        "manager.m",
    ]
    assert history[4].details == {"from": "open", "to": "in_review", "reason": "first review"}
    assert history[-1].details["reason"] == "Escalated to internal audit."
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

    assert not {name for name in public if "history" in name} - {"audit_history", "recent_history"}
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


def test_later_reviews_keep_the_case_in_review_without_new_status_entries(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])
    walk(db, case_id, findings[0].finding_id, ReviewStatus.CONFIRMED_CONCERN)

    assert db.get_case(case_id).status is CaseStatus.IN_REVIEW
    actions = [entry.action for entry in db.audit_history(case_id)]
    assert actions.count(HistoryAction.STATUS_CHANGED) == 1
    assert actions.count(HistoryAction.REVIEW_RECORDED) == 2


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO reviews (case_id, finding_id, reviewer, previous_status, decision, comment, "
        "reviewed_at) VALUES (:case, :finding, 'r', 'open', 'fraud', 'c', 't')",
        "INSERT INTO reviews (case_id, finding_id, reviewer, previous_status, decision, comment, "
        "reviewed_at) VALUES (:case, :finding, 'r', 'open', 'open', 'c', 't')",
        "INSERT INTO reviews (case_id, finding_id, reviewer, previous_status, decision, comment, "
        "reviewed_at) VALUES (:case, :finding, 'r', 'open', 'under_review', '', 't')",
    ],
    ids=["unknown-status", "no-op", "empty-comment"],
)
def test_review_check_constraints(
    db: ApplicationDatabase, findings: tuple[Finding, ...], statement: str
) -> None:
    case_id = new_case(db, findings[:1])

    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        db.connection.execute(statement, {"case": case_id, "finding": findings[0].finding_id})


def test_review_insert_must_report_its_id(
    monkeypatch: pytest.MonkeyPatch, db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])
    real = db.connection

    class NoRowId:
        def execute(self, sql: str, *args: Any) -> Any:
            cursor = real.execute(sql, *args)
            if sql.startswith("INSERT INTO reviews"):

                class Cursor:
                    lastrowid = None

                return Cursor()
            return cursor

    monkeypatch.setattr(ApplicationDatabase, "connection", property(lambda self: NoRowId()))

    with pytest.raises(RuntimeError, match="new review's ID"):
        review(db, case_id, findings[0].finding_id, ReviewStatus.UNDER_REVIEW)
    monkeypatch.undo()
    assert db.reviews(case_id) == []


# --- Migration from schema version 1 --------------------------------------------------


def version_1_database(path: Path, *, with_review: bool) -> None:
    connection = sqlite3.connect(path, isolation_level=None)
    for statement in application_db._split_statements(application_db.MIGRATIONS[0][1]):
        connection.execute(statement)
    connection.execute("PRAGMA user_version = 1")
    connection.execute(
        "INSERT INTO cases VALUES ('CASE-aaaaaaaaaaaa', 'd', 't', 'open', 'a', "
        "'2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')"
    )
    if with_review:
        connection.execute(
            "INSERT INTO reviews (case_id, finding_id, reviewer, decision, comment, reviewed_at) "
            "VALUES ('CASE-aaaaaaaaaaaa', NULL, 'r', 'dismissed', '', 'x')"
        )
    connection.close()


def test_version_1_database_without_reviews_is_upgraded(tmp_path: Path) -> None:
    path = tmp_path / "app.sqlite"
    version_1_database(path, with_review=False)

    with ApplicationDatabase.open(path) as database:
        assert database.schema_version == SCHEMA_VERSION == 3
        assert database.get_case("CASE-aaaaaaaaaaaa").title == "t"
        columns = {row[1] for row in database.connection.execute("PRAGMA table_info(reviews)")}
        assert {"previous_status", "decision"} <= columns


def test_version_1_reviews_are_never_dropped_by_the_upgrade(tmp_path: Path) -> None:
    path = tmp_path / "app.sqlite"
    version_1_database(path, with_review=True)

    with pytest.raises(MigrationError, match="1 version-1 reviews"):
        ApplicationDatabase.open(path)

    connection = sqlite3.connect(path)
    assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
    assert connection.execute("SELECT decision FROM reviews").fetchall() == [("dismissed",)]
    connection.close()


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


# --- Investigations and summaries (schema version 3) ---------------------------------


def record(db: ApplicationDatabase, case_id: str, finding_id: str, **overrides: Any) -> str:
    arguments: dict[str, Any] = {
        "requested_by": "auditor.a",
        "status": "completed",
        "provider": "groq",
        "model": "test-model",
        "prompt_version": "investigator-v1",
        "error": None,
        "result": {"report": {"report_id": "RPT-1"}},
    } | overrides
    return db.record_investigation(case_id, finding_id, **arguments)


def test_investigations_are_stored_and_listed_newest_first(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings)
    first_id = record(db, case_id, findings[0].finding_id)
    second_id = record(
        db,
        case_id,
        findings[1].finding_id,
        status="provider_error",
        error="the groq API failed (HTTP 500)",
        result={},
    )

    listed = db.investigations(case_id)
    assert [i.investigation_id for i in listed] == [second_id, first_id]
    assert [i.investigation_id for i in db.investigations(case_id, findings[0].finding_id)] == [
        first_id
    ]
    stored = db.get_investigation(case_id, first_id)
    assert stored.result == {"report": {"report_id": "RPT-1"}}
    assert stored.error is None and stored.created_at.tzinfo is not None
    assert first_id.startswith("IR-")


def test_investigations_are_recorded_in_history_without_touching_reviews(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])

    investigation_id = record(db, case_id, findings[0].finding_id, requested_by="auditor.b")

    entry = db.audit_history(case_id)[-1]
    assert (entry.action, entry.actor, entry.entity_id) == (
        HistoryAction.INVESTIGATION_RECORDED,
        "auditor.b",
        investigation_id,
    )
    assert db.reviews(case_id) == []
    assert db.review_status(case_id, findings[0].finding_id) is ReviewStatus.OPEN
    assert db.get_case(case_id).status is CaseStatus.OPEN


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"status": "verified"}, "unknown investigation status"),
        ({"status": "completed", "error": "x"}, "only failed"),
        ({"status": "provider_error", "error": None}, "only failed"),
        ({"requested_by": " "}, "requested_by"),
        ({"model": ""}, "model"),
    ],
)
def test_invalid_investigations_are_refused(
    db: ApplicationDatabase,
    findings: tuple[Finding, ...],
    overrides: dict[str, Any],
    message: str,
) -> None:
    case_id = new_case(db, findings[:1])

    with pytest.raises(ValueError, match=message):
        record(db, case_id, findings[0].finding_id, **overrides)

    assert db.investigations(case_id) == []


def test_investigation_needs_the_finding_in_an_open_case(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])

    with pytest.raises(FindingNotInCaseError):
        record(db, case_id, findings[1].finding_id)
    with pytest.raises(InvestigationNotFoundError):
        db.get_investigation(case_id, "IR-000000000000")
    walk(db, case_id, findings[0].finding_id, ReviewStatus.CLOSED)
    db.close_case(case_id, actor="manager.m", reason="Done.")
    with pytest.raises(CaseClosedError):
        record(db, case_id, findings[0].finding_id)


def test_investigations_cannot_be_updated_or_deleted(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings[:1])
    record(db, case_id, findings[0].finding_id)

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db.connection.execute("UPDATE investigations SET status = 'completed'")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db.connection.execute("DELETE FROM investigations")


def test_cases_can_be_listed_by_finding(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    first = new_case(db, findings[:1])
    second = new_case(db, findings)

    assert [c.case_id for c in db.list_cases(findings[0].finding_id)] == [first, second]
    assert [c.case_id for c in db.list_cases(findings[1].finding_id)] == [second]
    assert db.list_cases("F-unknown") == []


def test_review_status_counts_cover_every_case_finding(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    case_id = new_case(db, findings)
    walk(db, case_id, findings[0].finding_id, ReviewStatus.FALSE_POSITIVE)

    counts = db.review_status_counts()

    assert counts[ReviewStatus.FALSE_POSITIVE] == 1
    assert counts[ReviewStatus.OPEN] == 1
    assert sum(counts.values()) == 2
    assert set(counts) == set(ReviewStatus)


def test_recent_history_is_newest_first_and_bounded(
    db: ApplicationDatabase, findings: tuple[Finding, ...]
) -> None:
    new_case(db, findings)

    recent = db.recent_history(2)

    assert [e.history_id for e in recent] == [3, 2]
    for bad in (0, 501, True, "5"):
        with pytest.raises(ValueError, match="limit"):
            db.recent_history(bad)  # type: ignore[arg-type]


def test_version_2_database_keeps_its_history_through_the_upgrade(
    tmp_path: Path, findings: tuple[Finding, ...]
) -> None:
    path = tmp_path / "app.sqlite"
    connection = sqlite3.connect(path, isolation_level=None)
    for _, script in application_db.MIGRATIONS[:2]:
        for statement in application_db._split_statements(script):
            connection.execute(statement)
    connection.execute("PRAGMA user_version = 2")
    connection.execute(
        "INSERT INTO cases VALUES ('CASE-aaaaaaaaaaaa', 'd', 't', 'open', 'a', "
        "'2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')"
    )
    for history_id in (5, 9):
        connection.execute(
            "INSERT INTO audit_history VALUES (?, 'CASE-aaaaaaaaaaaa', 'case_created', 'a', "
            "'case', 'CASE-aaaaaaaaaaaa', '{}', '2026-01-01T00:00:00+00:00')",
            (history_id,),
        )
    connection.close()

    with ApplicationDatabase.open(path) as database:
        assert database.schema_version == 3
        assert [e.history_id for e in database.audit_history()] == [5, 9]
        new_id = database.create_case(title="t", dataset_id="d", created_by="a")
        assert database.audit_history(new_id)[0].history_id == 10
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            database.connection.execute("DELETE FROM audit_history")


def test_file_database_can_be_used_from_another_thread(tmp_path: Path) -> None:
    # FastAPI opens the per-request connection in one worker thread and may run the
    # endpoint in another; that must not fail.
    from concurrent.futures import ThreadPoolExecutor

    with ApplicationDatabase.open(tmp_path / "app.sqlite") as database:
        with ThreadPoolExecutor(max_workers=1) as pool:
            case_id = pool.submit(
                database.create_case, title="t", dataset_id="d", created_by="a"
            ).result()

        assert database.get_case(case_id).title == "t"
