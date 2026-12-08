"""Integration tests for the case management API (FastAPI TestClient + SQLite)."""

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from src.api import app as app_module
from src.api.app import create_app
from src.api.routes.audit import SIZE_SETTINGS
from src.api.schemas.audit import DatasetSize
from src.api.settings import APPLICATION_DATABASE_ENV, ApiSettings
from src.audit.models import Finding
from src.generate.generator import GeneratorConfig, generate_dataset
from src.ingestion.validation import detector_tables_from
from src.storage.analytical_db import AnalyticalDatabase
from src.storage.application_db import (
    ApplicationDatabase,
    CaseClosedError,
    CaseStatus,
    HistoryAction,
)
from tests.integration.api_client import TestClient

SEED = 7
GENERATED = {"source": "generated", "seed": SEED}


@pytest.fixture(scope="module")
def audit_run() -> dict[str, Any]:
    client = TestClient(create_app(ApiSettings()))
    response = client.post("/audit/runs", json=GENERATED)
    assert response.status_code == 200
    return response.json()


@pytest.fixture
def app_db_path(tmp_path: Path) -> Path:
    return tmp_path / "application.sqlite"


@pytest.fixture
def client(app_db_path: Path) -> TestClient:
    return TestClient(create_app(ApiSettings(application_database=app_db_path)))


def create_case(client: TestClient, dataset_id: str, **overrides: Any) -> dict[str, Any]:
    body = {"title": "Duplicate invoices", "dataset_id": dataset_id, "created_by": "auditor.a"}
    body.update(overrides)
    response = client.post("/cases", json=body)
    assert response.status_code == 201, response.text
    return response.json()


def assign(client: TestClient, case_id: str, finding_ids: list[str], **overrides: Any) -> Any:
    body = {"dataset": GENERATED, "finding_ids": finding_ids, "assigned_by": "auditor.b"}
    body.update(overrides)
    return client.post(f"/cases/{case_id}/findings", json=body)


def history(path: Path, case_id: str) -> list[Any]:
    with ApplicationDatabase.open(path) as database:
        return database.audit_history(case_id)


def finding_ids(run: dict[str, Any], rule_id: str | None = None, limit: int = 2) -> list[str]:
    return [f["finding_id"] for f in run["findings"] if rule_id in (None, f["rule_id"])][:limit]


# --- Create, list and retrieve --------------------------------------------------------


def test_create_case_returns_an_open_empty_case(
    client: TestClient, audit_run: dict[str, Any], app_db_path: Path
) -> None:
    case = create_case(client, audit_run["dataset_id"], title="  Duplicate invoices  ")

    assert case["case_id"].startswith("CASE-")
    assert case["title"] == "Duplicate invoices"
    assert case["dataset_id"] == audit_run["dataset_id"]
    assert case["status"] == "open"
    assert case["finding_count"] == 0
    assert case["created_by"] == "auditor.a"
    (entry,) = history(app_db_path, case["case_id"])
    assert entry.action is HistoryAction.CASE_CREATED
    assert entry.actor == "auditor.a"


def test_list_cases_returns_cases_in_creation_order(
    client: TestClient, audit_run: dict[str, Any]
) -> None:
    assert client.get("/cases").json() == []

    first = create_case(client, audit_run["dataset_id"], title="First")
    second = create_case(client, audit_run["dataset_id"], title="Second")

    listed = client.get("/cases").json()
    assert [c["case_id"] for c in listed] == [first["case_id"], second["case_id"]]


def test_retrieve_case(client: TestClient, audit_run: dict[str, Any]) -> None:
    case = create_case(client, audit_run["dataset_id"])

    response = client.get(f"/cases/{case['case_id']}")

    assert response.status_code == 200
    assert response.json() == case


def test_cases_persist_across_application_restarts(
    app_db_path: Path, audit_run: dict[str, Any]
) -> None:
    case = create_case(
        TestClient(create_app(ApiSettings(application_database=app_db_path))),
        audit_run["dataset_id"],
    )

    restarted = TestClient(create_app(ApiSettings(application_database=app_db_path)))

    assert restarted.get(f"/cases/{case['case_id']}").json()["title"] == case["title"]


@pytest.mark.parametrize(
    "body",
    [
        {"dataset_id": "d", "created_by": "a"},
        {"title": "   ", "dataset_id": "d", "created_by": "a"},
        {"title": "t", "dataset_id": "", "created_by": "a"},
        {"title": "t", "dataset_id": "d", "created_by": "a" * 101},
        {"title": "t" * 201, "dataset_id": "d", "created_by": "a"},
        {"title": "t", "dataset_id": "d", "created_by": "a", "status": "closed"},
        {"title": 5, "dataset_id": "d", "created_by": "a"},
    ],
    ids=[
        "missing-title",
        "blank-title",
        "empty-dataset",
        "long-actor",
        "long-title",
        "extra-field",
        "non-text",
    ],
)
def test_invalid_case_creation_is_rejected(client: TestClient, body: dict[str, Any]) -> None:
    assert client.post("/cases", json=body).status_code == 422
    assert client.get("/cases").json() == []


# --- Missing records ------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/cases/CASE-000000000000", "/cases/CASE-000000000000/findings"])
def test_unknown_case_is_not_found(client: TestClient, path: str) -> None:
    response = client.get(path)

    assert response.status_code == 404
    assert "does not exist" in response.json()["detail"]


@pytest.mark.parametrize("case_id", ["123", "CASE-XYZ", "case-000000000000", "CASE-0000000000000"])
def test_malformed_case_id_is_rejected(client: TestClient, case_id: str) -> None:
    assert client.get(f"/cases/{case_id}").status_code == 422


def test_assigning_to_an_unknown_case_is_not_found(client: TestClient) -> None:
    response = assign(client, "CASE-000000000000", ["F-x"])

    assert response.status_code == 404


def test_unknown_finding_ids_are_not_found_and_nothing_is_stored(
    client: TestClient, audit_run: dict[str, Any], app_db_path: Path
) -> None:
    case = create_case(client, audit_run["dataset_id"])
    real = finding_ids(audit_run, limit=1)

    response = assign(client, case["case_id"], [*real, "F-duplicate_invoices-doesnotexist"])

    assert response.status_code == 404
    assert "F-duplicate_invoices-doesnotexist" in response.json()["detail"]
    assert client.get(f"/cases/{case['case_id']}/findings").json() == []
    assert len(history(app_db_path, case["case_id"])) == 1


# --- Assign and retrieve findings -----------------------------------------------------


def test_assigned_findings_are_the_servers_own_audit_output(
    client: TestClient, audit_run: dict[str, Any], app_db_path: Path
) -> None:
    case = create_case(client, audit_run["dataset_id"])
    ids = finding_ids(audit_run, "duplicate_invoices") + finding_ids(audit_run, "split_payments", 1)

    response = assign(client, case["case_id"], ids)

    assert response.status_code == 201
    assert response.json() == {"case_id": case["case_id"], "assigned_finding_ids": ids}
    stored = client.get(f"/cases/{case['case_id']}/findings").json()
    expected = {f["finding_id"]: Finding.model_validate(f) for f in audit_run["findings"]}
    assert {item["finding"]["finding_id"] for item in stored} == set(ids)
    for item in stored:
        assert Finding.model_validate(item["finding"]) == expected[item["finding"]["finding_id"]]
        assert item["added_by"] == "auditor.b"
    assert client.get(f"/cases/{case['case_id']}").json()["finding_count"] == 3

    actions = [(e.action, e.entity_id, e.actor) for e in history(app_db_path, case["case_id"])]
    assert actions[1:] == [(HistoryAction.FINDING_ADDED, i, "auditor.b") for i in ids]


def test_findings_can_be_assigned_in_several_requests(
    client: TestClient, audit_run: dict[str, Any]
) -> None:
    case = create_case(client, audit_run["dataset_id"])
    first, second = finding_ids(audit_run, limit=2)

    assert assign(client, case["case_id"], [first]).status_code == 201
    assert assign(client, case["case_id"], [second]).status_code == 201
    assert len(client.get(f"/cases/{case['case_id']}/findings").json()) == 2


def test_already_assigned_findings_are_a_conflict(
    client: TestClient, audit_run: dict[str, Any], app_db_path: Path
) -> None:
    case = create_case(client, audit_run["dataset_id"])
    first, second = finding_ids(audit_run, limit=2)
    assign(client, case["case_id"], [first])

    response = assign(client, case["case_id"], [second, first])

    assert response.status_code == 409
    assert first in response.json()["detail"]
    assert [
        i["finding"]["finding_id"] for i in client.get(f"/cases/{case['case_id']}/findings").json()
    ] == [first]
    assert len(history(app_db_path, case["case_id"])) == 2


def test_the_same_finding_may_belong_to_different_cases(
    client: TestClient, audit_run: dict[str, Any]
) -> None:
    (finding_id,) = finding_ids(audit_run, limit=1)
    first = create_case(client, audit_run["dataset_id"])
    second = create_case(client, audit_run["dataset_id"])

    assert assign(client, first["case_id"], [finding_id]).status_code == 201
    assert assign(client, second["case_id"], [finding_id]).status_code == 201


@pytest.mark.parametrize(
    "overrides",
    [
        {"finding_ids": []},
        {"finding_ids": ["F-1", "F-1"]},
        {"finding_ids": [""]},
        {"assigned_by": " "},
        {"dataset": {"source": "generated"}},
        {"dataset": {"source": "spreadsheet"}},
        {"findings": [{"finding_id": "F-forged"}]},
    ],
    ids=[
        "no-ids",
        "repeated-ids",
        "empty-id",
        "blank-actor",
        "missing-seed",
        "unknown-source",
        "client-supplied-findings",
    ],
)
def test_invalid_assignment_requests_are_rejected(
    client: TestClient, audit_run: dict[str, Any], overrides: dict[str, Any]
) -> None:
    case = create_case(client, audit_run["dataset_id"])
    body = {
        "dataset": GENERATED,
        "finding_ids": finding_ids(audit_run, limit=1),
        "assigned_by": "b",
    }
    body.update(overrides)

    response = client.post(f"/cases/{case['case_id']}/findings", json=body)

    assert response.status_code == 422
    assert client.get(f"/cases/{case['case_id']}/findings").json() == []


def test_findings_from_another_dataset_are_a_conflict(
    client: TestClient, audit_run: dict[str, Any]
) -> None:
    case = create_case(client, audit_run["dataset_id"])

    response = assign(
        client, case["case_id"], ["F-anything"], dataset={"source": "generated", "seed": SEED + 1}
    )

    assert response.status_code == 409
    assert audit_run["dataset_id"] in response.json()["detail"]


def test_closed_case_accepts_no_findings(
    client: TestClient, audit_run: dict[str, Any], app_db_path: Path
) -> None:
    case = create_case(client, audit_run["dataset_id"])
    with ApplicationDatabase.open(app_db_path) as database:
        database.close_case(case["case_id"], actor="manager.m", reason="No issue.")

    response = assign(client, case["case_id"], finding_ids(audit_run, limit=1))

    assert response.status_code == 409
    assert "closed" in response.json()["detail"]
    assert client.get(f"/cases/{case['case_id']}").json()["status"] == CaseStatus.CLOSED


def test_findings_can_come_from_the_configured_analytical_database(
    app_db_path: Path, tmp_path: Path
) -> None:
    dataset = generate_dataset(GeneratorConfig(seed=SEED, **SIZE_SETTINGS[DatasetSize.SMALL]))
    financial = tmp_path / "financial.duckdb"
    with AnalyticalDatabase.open(financial) as database:
        database.load_tables(detector_tables_from(dataset.financial))
    client = TestClient(
        create_app(ApiSettings(financial_database=financial, application_database=app_db_path))
    )
    run = client.post("/audit/runs", json={"source": "database"}).json()
    case = create_case(client, run["dataset_id"])

    response = assign(
        client, case["case_id"], finding_ids(run, limit=1), dataset={"source": "database"}
    )

    assert response.status_code == 201


def test_case_responses_contain_no_ground_truth(
    client: TestClient, audit_run: dict[str, Any]
) -> None:
    case = create_case(client, audit_run["dataset_id"])
    assign(client, case["case_id"], finding_ids(audit_run, limit=3))

    text = json.dumps(client.get(f"/cases/{case['case_id']}/findings").json())

    for key in ('"scenario_id"', '"anomaly_type"', '"injected"', '"ground_truth"'):
        assert key not in text


# --- Configuration and errors ---------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path"),
    [("get", "/cases"), ("post", "/cases"), ("get", "/cases/CASE-000000000000")],
)
def test_case_endpoints_need_an_application_database(method: str, path: str) -> None:
    client = TestClient(create_app(ApiSettings()))
    body = {"title": "t", "dataset_id": "d", "created_by": "a"}

    response = client.get(path) if method == "get" else client.post(path, json=body)

    assert response.status_code == 409
    assert "no application database" in response.json()["detail"]


def test_missing_application_database_directory_is_service_unavailable(tmp_path: Path) -> None:
    client = TestClient(
        create_app(ApiSettings(application_database=tmp_path / "gone" / "app.sqlite"))
    )

    response = client.get("/cases")

    assert response.status_code == 503
    assert str(tmp_path) not in response.text


def test_application_database_can_be_configured_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, app_db_path: Path
) -> None:
    monkeypatch.setenv(APPLICATION_DATABASE_ENV, str(app_db_path))

    assert ApiSettings.from_environment().application_database == app_db_path


def test_case_closed_during_a_request_is_reported_as_a_conflict() -> None:
    # The route checks status first; the storage error covers a close racing the insert.
    error = CaseClosedError("case CASE-000000000000 is closed")

    response = asyncio.run(app_module._workflow_conflict(None, error))  # type: ignore[arg-type]

    assert response.status_code == 409
    assert json.loads(response.body) == {"detail": "case CASE-000000000000 is closed"}


def test_duplicate_key_race_is_reported_as_a_conflict() -> None:
    error = sqlite3.IntegrityError(
        "UNIQUE constraint failed: case_findings.case_id, case_findings.finding_id"
    )

    response = asyncio.run(app_module._integrity_error(None, error))  # type: ignore[arg-type]

    assert response.status_code == 409


def test_other_integrity_errors_are_server_errors_without_details() -> None:
    error = sqlite3.IntegrityError("CHECK constraint failed: risk_score")

    response = asyncio.run(app_module._integrity_error(None, error))  # type: ignore[arg-type]

    assert response.status_code == 500
    assert b"risk_score" not in response.body


def test_assign_endpoint_refuses_unvalidated_generated_reference_without_seed(
    client: TestClient,
    audit_run: dict[str, Any],
) -> None:
    from fastapi import HTTPException

    from src.api.routes.cases import _run_audit
    from src.api.schemas.audit import AuditRunRequest, DatasetSource

    unvalidated = AuditRunRequest.model_construct(
        source=DatasetSource.GENERATED, seed=None, size=DatasetSize.SMALL
    )

    with pytest.raises(HTTPException) as excinfo:
        _run_audit(unvalidated, ApiSettings(), None)  # type: ignore[arg-type]

    assert excinfo.value.status_code == 422
