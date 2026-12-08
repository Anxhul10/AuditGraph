"""Integration tests for the human review workflow API (FastAPI TestClient + SQLite)."""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from src.api.app import create_app
from src.api.settings import ApiSettings
from src.audit.models import Finding
from src.storage.application_db import ApplicationDatabase
from tests.integration.api_client import TestClient

SEED = 7
GENERATED = {"source": "generated", "seed": SEED}


@pytest.fixture(scope="module")
def audit_findings() -> list[Finding]:
    client = TestClient(create_app(ApiSettings()))
    response = client.post("/audit/runs", json=GENERATED)
    assert response.status_code == 200
    return [Finding.model_validate(f) for f in response.json()["findings"]]


@pytest.fixture
def app_db_path(tmp_path: Path) -> Path:
    return tmp_path / "application.sqlite"


@pytest.fixture
def client(app_db_path: Path) -> TestClient:
    return TestClient(create_app(ApiSettings(application_database=app_db_path)))


@pytest.fixture
def case(app_db_path: Path, audit_findings: list[Finding]) -> dict[str, Any]:
    """A case holding two real audit findings (assignment itself is tested elsewhere)."""
    findings = audit_findings[:2]
    with ApplicationDatabase.open(app_db_path) as database:
        case_id = database.create_case(
            title="Duplicate invoices",
            dataset_id=findings[0].dataset_id,
            created_by="auditor.a",
            findings=findings,
        )
    return {"case_id": case_id, "finding_ids": [f.finding_id for f in findings]}


def review(
    client: TestClient,
    case_id: str,
    finding_id: str,
    decision: str,
    expected_status: str,
    **overrides: Any,
) -> Any:
    body = {
        "reviewer": "reviewer.r",
        "decision": decision,
        "expected_status": expected_status,
        "comment": "Compared both invoice copies with the PO.",
    } | overrides
    return client.post(f"/cases/{case_id}/findings/{finding_id}/reviews", json=body)


def walk(client: TestClient, case_id: str, finding_id: str, decisions: list[str]) -> None:
    current = "open"
    for decision in decisions:
        response = review(client, case_id, finding_id, decision, current)
        assert response.status_code == 201, response.text
        current = decision


def statuses(client: TestClient, case_id: str) -> dict[str, str]:
    findings = client.get(f"/cases/{case_id}/findings").json()
    return {item["finding"]["finding_id"]: item["review_status"] for item in findings}


TO_CLOSED = ["under_review", "confirmed_concern", "closed"]


# --- Recording decisions --------------------------------------------------------------


def test_assigned_findings_start_open(client: TestClient, case: dict[str, Any]) -> None:
    assert set(statuses(client, case["case_id"]).values()) == {"open"}
    assert client.get(f"/cases/{case['case_id']}/reviews").json() == []


def test_review_records_reviewer_decision_comment_time_finding_and_case(
    client: TestClient, case: dict[str, Any]
) -> None:
    case_id, finding_id = case["case_id"], case["finding_ids"][0]

    response = review(
        client,
        case_id,
        finding_id,
        "under_review",
        "open",
        reviewer=" reviewer.r ",
        comment=" Started. ",
    )

    assert response.status_code == 201
    body = response.json()
    assert body["case_id"] == case_id
    assert body["finding_id"] == finding_id
    assert body["reviewer"] == "reviewer.r"
    assert body["previous_status"] == "open"
    assert body["decision"] == "under_review"
    assert body["comment"] == "Started."
    assert datetime.fromisoformat(body["reviewed_at"]).utcoffset() == timedelta(0)
    assert statuses(client, case_id) == {finding_id: "under_review", case["finding_ids"][1]: "open"}
    assert client.get(f"/cases/{case_id}").json()["status"] == "in_review"


def test_review_history_is_preserved_through_reopening(
    client: TestClient, case: dict[str, Any]
) -> None:
    case_id, finding_id = case["case_id"], case["finding_ids"][0]
    decisions = [
        "under_review",
        "false_positive",
        "closed",
        "under_review",
        "confirmed_concern",
        "closed",
    ]

    walk(client, case_id, finding_id, decisions)

    reviews = client.get(f"/cases/{case_id}/findings/{finding_id}/reviews").json()
    assert [r["decision"] for r in reviews] == decisions
    assert [r["previous_status"] for r in reviews] == ["open", *decisions[:-1]]
    assert [r["review_id"] for r in reviews] == sorted(r["review_id"] for r in reviews)
    assert client.get(f"/cases/{case_id}/reviews").json() == reviews
    assert statuses(client, case_id)[finding_id] == "closed"


def test_case_reviews_cover_all_findings(client: TestClient, case: dict[str, Any]) -> None:
    first, second = case["finding_ids"]
    walk(client, case["case_id"], first, ["under_review"])
    walk(client, case["case_id"], second, ["under_review", "false_positive"])

    reviews = client.get(f"/cases/{case['case_id']}/reviews").json()

    assert [r["finding_id"] for r in reviews] == [first, second, second]
    assert len(client.get(f"/cases/{case['case_id']}/findings/{second}/reviews").json()) == 2


@pytest.mark.parametrize(
    ("path", "decision"),
    [
        ([], "closed"),
        ([], "confirmed_concern"),
        ([], "false_positive"),
        (["under_review"], "closed"),
        (["under_review"], "under_review"),
        (["under_review", "confirmed_concern"], "false_positive"),
        (TO_CLOSED, "open"),
    ],
)
def test_moves_outside_the_workflow_are_conflicts(
    client: TestClient, case: dict[str, Any], path: list[str], decision: str
) -> None:
    case_id, finding_id = case["case_id"], case["finding_ids"][0]
    walk(client, case_id, finding_id, path)
    current = path[-1] if path else "open"

    response = review(client, case_id, finding_id, decision, current)

    assert response.status_code == 409
    assert f"cannot move from {current} to {decision}" in response.json()["detail"]
    assert len(client.get(f"/cases/{case_id}/reviews").json()) == len(path)


def test_stale_expected_status_is_a_conflict_and_keeps_the_earlier_decision(
    client: TestClient, case: dict[str, Any]
) -> None:
    case_id, finding_id = case["case_id"], case["finding_ids"][0]
    walk(client, case_id, finding_id, ["under_review", "confirmed_concern"])

    response = review(client, case_id, finding_id, "false_positive", "under_review", reviewer="b")

    assert response.status_code == 409
    assert "is confirmed_concern, not under_review" in response.json()["detail"]
    assert statuses(client, case_id)[finding_id] == "confirmed_concern"


# --- Validation -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"comment": ""},
        {"comment": "   "},
        {"comment": "x" * 4001},
        {"reviewer": ""},
        {"reviewer": "r" * 101},
        {"decision": "fraud"},
        {"decision": "Confirmed concern"},
        {"expected_status": "unknown"},
        {"reviewed_at": "2020-01-01T00:00:00+00:00"},
        {"previous_status": "open"},
        {"comment": 5},
    ],
    ids=[
        "empty-comment",
        "blank-comment",
        "long-comment",
        "blank-reviewer",
        "long-reviewer",
        "fraud-decision",
        "label-not-value",
        "unknown-expected",
        "client-timestamp",
        "client-previous-status",
        "non-text-comment",
    ],
)
def test_invalid_reviews_are_rejected(
    client: TestClient, case: dict[str, Any], overrides: dict[str, Any]
) -> None:
    body = {
        "reviewer": "reviewer.r",
        "decision": "under_review",
        "expected_status": "open",
        "comment": "c",
    } | overrides

    response = client.post(
        f"/cases/{case['case_id']}/findings/{case['finding_ids'][0]}/reviews", json=body
    )

    assert response.status_code == 422
    assert client.get(f"/cases/{case['case_id']}/reviews").json() == []


@pytest.mark.parametrize("missing", ["reviewer", "decision", "expected_status", "comment"])
def test_review_fields_are_required(client: TestClient, case: dict[str, Any], missing: str) -> None:
    body = {
        "reviewer": "r",
        "decision": "under_review",
        "expected_status": "open",
        "comment": "c",
    }
    del body[missing]

    response = client.post(
        f"/cases/{case['case_id']}/findings/{case['finding_ids'][0]}/reviews", json=body
    )

    assert response.status_code == 422


def test_review_status_offers_no_fraud_verdict(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()["components"]["schemas"]

    assert schema["ReviewStatus"]["enum"] == [
        "open",
        "under_review",
        "confirmed_concern",
        "false_positive",
        "closed",
    ]


# --- Missing records ------------------------------------------------------------------


def test_unknown_finding_is_not_found(client: TestClient, case: dict[str, Any]) -> None:
    case_id = case["case_id"]

    posted = review(client, case_id, "F-not-in-case", "under_review", "open")
    listed = client.get(f"/cases/{case_id}/findings/F-not-in-case/reviews")

    assert posted.status_code == listed.status_code == 404
    assert "not part of case" in posted.json()["detail"]


@pytest.mark.parametrize(
    "path",
    [
        "/cases/CASE-000000000000/reviews",
        "/cases/CASE-000000000000/history",
        "/cases/CASE-000000000000/findings/F-1/reviews",
    ],
)
def test_unknown_case_is_not_found(client: TestClient, path: str) -> None:
    assert client.get(path).status_code == 404


def test_review_on_unknown_case_is_not_found(client: TestClient) -> None:
    assert review(client, "CASE-000000000000", "F-1", "under_review", "open").status_code == 404


def test_overlong_finding_id_is_rejected(client: TestClient, case: dict[str, Any]) -> None:
    response = review(client, case["case_id"], "F" * 129, "under_review", "open")

    assert response.status_code == 422


# --- Closing cases --------------------------------------------------------------------


def test_case_closes_only_after_every_finding_is_closed(
    client: TestClient, case: dict[str, Any]
) -> None:
    case_id = case["case_id"]
    first, second = case["finding_ids"]
    walk(client, case_id, first, TO_CLOSED)
    close = {"closed_by": "manager.m", "reason": "Duplicate payment recovered."}

    blocked = client.post(f"/cases/{case_id}/close", json=close)
    walk(client, case_id, second, ["under_review", "false_positive", "closed"])
    closed = client.post(f"/cases/{case_id}/close", json=close)

    assert blocked.status_code == 409
    assert second in blocked.json()["detail"]
    assert closed.status_code == 200
    assert closed.json()["status"] == "closed"


def test_closed_case_accepts_no_reviews_and_cannot_close_twice(
    client: TestClient, case: dict[str, Any]
) -> None:
    case_id = case["case_id"]
    for finding_id in case["finding_ids"]:
        walk(client, case_id, finding_id, TO_CLOSED)
    close = {"closed_by": "manager.m", "reason": "Done."}
    client.post(f"/cases/{case_id}/close", json=close)

    reopened = review(client, case_id, case["finding_ids"][0], "under_review", "closed")
    again = client.post(f"/cases/{case_id}/close", json=close)

    assert reopened.status_code == 409
    assert "closed" in reopened.json()["detail"]
    assert again.status_code == 409


@pytest.mark.parametrize(
    "body",
    [{"closed_by": "m"}, {"reason": "r"}, {"closed_by": "m", "reason": " "}, {}],
    ids=["no-reason", "no-actor", "blank-reason", "empty"],
)
def test_invalid_close_requests_are_rejected(
    client: TestClient, case: dict[str, Any], body: dict[str, Any]
) -> None:
    assert client.post(f"/cases/{case['case_id']}/close", json=body).status_code == 422
    assert client.get(f"/cases/{case['case_id']}").json()["status"] == "open"


# --- Audit history --------------------------------------------------------------------


def test_history_records_every_workflow_event_without_changing_earlier_ones(
    client: TestClient, case: dict[str, Any]
) -> None:
    case_id = case["case_id"]
    first, second = case["finding_ids"]
    walk(client, case_id, first, ["under_review"])
    earlier = client.get(f"/cases/{case_id}/history").json()

    review(client, case_id, first, "confirmed_concern", "under_review", reviewer="reviewer.s")
    walk(client, case_id, second, TO_CLOSED)
    review(client, case_id, first, "closed", "confirmed_concern", reviewer="reviewer.s")
    client.post(f"/cases/{case_id}/close", json={"closed_by": "manager.m", "reason": "Done."})
    history = client.get(f"/cases/{case_id}/history").json()

    assert history[: len(earlier)] == earlier
    assert [(e["action"], e["actor"]) for e in history] == [
        ("case_created", "auditor.a"),
        ("finding_added", "auditor.a"),
        ("finding_added", "auditor.a"),
        ("review_recorded", "reviewer.r"),
        ("status_changed", "reviewer.r"),
        ("review_recorded", "reviewer.s"),
        ("review_recorded", "reviewer.r"),
        ("review_recorded", "reviewer.r"),
        ("review_recorded", "reviewer.r"),
        ("review_recorded", "reviewer.s"),
        ("status_changed", "manager.m"),
    ]
    reviews = client.get(f"/cases/{case_id}/reviews").json()
    review_events = [e for e in history if e["action"] == "review_recorded"]
    assert [e["entity_id"] for e in review_events] == [str(r["review_id"]) for r in reviews]
    assert [(e["details"]["from"], e["details"]["to"]) for e in review_events] == [
        (r["previous_status"], r["decision"]) for r in reviews
    ]
    assert history[-1]["details"] == {"from": "in_review", "to": "closed", "reason": "Done."}


def test_new_findings_never_inherit_or_receive_a_decision(
    client: TestClient, case: dict[str, Any], audit_findings: list[Finding]
) -> None:
    case_id = case["case_id"]
    walk(client, case_id, case["finding_ids"][0], ["under_review", "confirmed_concern"])
    new_id = audit_findings[2].finding_id

    response = client.post(
        f"/cases/{case_id}/findings",
        json={"dataset": GENERATED, "finding_ids": [new_id], "assigned_by": "auditor.b"},
    )

    assert response.status_code == 201
    assert statuses(client, case_id) == {
        case["finding_ids"][0]: "confirmed_concern",
        case["finding_ids"][1]: "open",
        new_id: "open",
    }
    assert {r["reviewer"] for r in client.get(f"/cases/{case_id}/reviews").json()} == {"reviewer.r"}
