"""API integration tests with FastAPI's TestClient."""

import json
from pathlib import Path
from typing import Any

import pytest

from src.api import app as app_module
from src.api.app import create_app
from src.api.routes import audit as audit_routes
from src.api.routes.audit import SIZE_SETTINGS
from src.api.schemas.audit import DatasetSize
from src.api.settings import FINANCIAL_DATABASE_ENV, ApiSettings
from src.audit.engine import RULE_REGISTRY, RuleExecutionError, run_audit
from src.audit.models import Finding
from src.config import load_rules
from src.generate.generator import GeneratorConfig, generate_dataset
from src.generate.scenarios import InsufficientDataError
from src.ingestion.validation import detector_tables_from
from src.storage.analytical_db import AnalyticalDatabase
from tests.integration.api_client import TestClient

RULE_IDS = [rule_id for rule_id, _ in RULE_REGISTRY]
SEED = 7
GROUND_TRUTH_KEYS = {"scenario_id", "anomaly_type", "injected", "ground_truth", "seed"}


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app(ApiSettings()))


@pytest.fixture(scope="module")
def generated_run(client: TestClient) -> dict[str, Any]:
    response = client.post("/audit/runs", json={"source": "generated", "seed": SEED})
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture(scope="module")
def database_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    dataset = generate_dataset(GeneratorConfig(seed=SEED, **SIZE_SETTINGS[DatasetSize.SMALL]))
    path = tmp_path_factory.mktemp("api") / "financial.duckdb"
    with AnalyticalDatabase.open(path) as database:
        database.load_tables(detector_tables_from(dataset.financial))
    return path


def all_keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in all_keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in all_keys(v)}
    return set()


def without_runtime(body: dict[str, Any]) -> dict[str, Any]:
    return {
        **body,
        "rule_summaries": [
            {k: v for k, v in s.items() if k != "runtime_seconds"} for s in body["rule_summaries"]
        ],
    }


# --- Health ---------------------------------------------------------------------------


def test_health_reports_ok(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "auditgraph", "version": "0.1.0"}


# --- Audit run on a generated dataset -------------------------------------------------


def test_generated_run_returns_summaries_for_all_six_rules(generated_run: dict[str, Any]) -> None:
    assert generated_run["source"] == "generated"
    assert generated_run["dataset_id"].startswith(f"synthetic-{SEED}-")
    assert [s["rule_id"] for s in generated_run["rule_summaries"]] == RULE_IDS
    for summary in generated_run["rule_summaries"]:
        assert summary["status"] == "completed"
        assert summary["enabled"] is True
        assert summary["finding_count"] >= 1
        assert summary["runtime_seconds"] > 0
    assert generated_run["finding_count"] == len(generated_run["findings"])
    assert generated_run["finding_count"] == sum(
        s["finding_count"] for s in generated_run["rule_summaries"]
    )


def test_findings_are_structured_with_evidence(generated_run: dict[str, Any]) -> None:
    for raw in generated_run["findings"]:
        finding = Finding.model_validate(raw)
        assert finding.dataset_id == generated_run["dataset_id"]
        assert finding.evidence
        for evidence in finding.evidence:
            assert evidence.source_record_id
            assert evidence.explanation
            assert evidence.fields


def test_evidence_values_keep_their_types_through_json(generated_run: dict[str, Any]) -> None:
    duplicate = next(f for f in generated_run["findings"] if f["rule_id"] == "duplicate_invoices")
    amount = next(
        field for field in duplicate["evidence"][0]["fields"] if field["field"] == "amount"
    )

    assert amount["kind"] == "decimal"
    assert isinstance(amount["value"], str)
    assert str(Finding.model_validate(duplicate).evidence[0].value_of("amount")) == amount["value"]


def test_same_seed_gives_the_same_findings(
    client: TestClient, generated_run: dict[str, Any]
) -> None:
    again = client.post("/audit/runs", json={"source": "generated", "seed": SEED}).json()

    assert without_runtime(again) == without_runtime(generated_run)


def test_different_seeds_give_different_datasets(
    client: TestClient, generated_run: dict[str, Any]
) -> None:
    other = client.post("/audit/runs", json={"source": "generated", "seed": SEED + 1}).json()

    assert other["dataset_id"] != generated_run["dataset_id"]


def test_size_defaults_to_small(client: TestClient, generated_run: dict[str, Any]) -> None:
    explicit = client.post(
        "/audit/runs", json={"source": "generated", "seed": SEED, "size": "small"}
    ).json()

    assert explicit["dataset_id"] == generated_run["dataset_id"]


# --- Ground truth is never exposed ----------------------------------------------------


def test_response_contains_no_ground_truth(generated_run: dict[str, Any]) -> None:
    dataset = generate_dataset(GeneratorConfig(seed=SEED, **SIZE_SETTINGS[DatasetSize.SMALL]))
    text = json.dumps(generated_run)

    assert not all_keys(generated_run) & GROUND_TRUTH_KEYS
    for scenario_id in dataset.evaluation.ground_truth["scenario_id"].unique():
        assert scenario_id not in text
    # Some anomaly-type names double as rule IDs (e.g. three_way_mismatch); those may
    # appear as rule_id. The labels-only names must not appear at all.
    for anomaly_type in dataset.evaluation.ground_truth["anomaly_type"].unique():
        if anomaly_type not in RULE_IDS:
            assert f'"{anomaly_type}"' not in text, anomaly_type


def test_openapi_schema_has_no_ground_truth_fields(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()

    assert not all_keys(schema["components"]["schemas"]) & {
        "ground_truth",
        "injected",
        "scenario_id",
    }


def test_api_modules_never_import_evaluation() -> None:
    for path in (Path(app_module.__file__).parent).rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "src.evaluation" not in source, path
        assert "ground_truth" not in source.replace("ground truth", ""), path


# --- Audit run on the configured database ---------------------------------------------


def test_database_run_matches_running_the_engine_directly(database_path: Path) -> None:
    client = TestClient(create_app(ApiSettings(financial_database=database_path)))

    response = client.post("/audit/runs", json={"source": "database"})
    with AnalyticalDatabase.open(database_path, read_only=True) as database:
        direct = run_audit(database, load_rules())

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source"] == "database"
    assert body["dataset_id"] == direct.dataset_id
    assert [Finding.model_validate(f) for f in body["findings"]] == list(direct.findings)


def test_database_is_opened_read_only(database_path: Path) -> None:
    before = database_path.stat().st_mtime_ns
    client = TestClient(create_app(ApiSettings(financial_database=database_path)))

    client.post("/audit/runs", json={"source": "database"})

    assert database_path.stat().st_mtime_ns == before


def test_settings_can_come_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, database_path: Path
) -> None:
    monkeypatch.setenv(FINANCIAL_DATABASE_ENV, str(database_path))

    assert ApiSettings.from_environment().financial_database == database_path


# --- Errors ---------------------------------------------------------------------------


def test_database_source_without_configuration_is_a_conflict(client: TestClient) -> None:
    response = client.post("/audit/runs", json={"source": "database"})

    assert response.status_code == 409
    assert "no analytical database" in response.json()["detail"]


def test_missing_database_file_is_service_unavailable(tmp_path: Path) -> None:
    client = TestClient(create_app(ApiSettings(financial_database=tmp_path / "absent.duckdb")))

    response = client.post("/audit/runs", json={"source": "database"})

    assert response.status_code == 503
    assert str(tmp_path) not in response.text


def test_database_without_dataset_context_is_service_unavailable(tmp_path: Path) -> None:
    path = tmp_path / "empty.duckdb"
    with AnalyticalDatabase.open(path) as database:
        database.create_schema()
    client = TestClient(create_app(ApiSettings(financial_database=path)))

    response = client.post("/audit/runs", json={"source": "database"})

    assert response.status_code == 503
    assert response.json() == {"detail": "the configured analytical database is not usable"}


@pytest.mark.parametrize(
    "body",
    [
        {"source": "generated"},
        {"source": "generated", "seed": -1},
        {"source": "generated", "seed": "seven"},
        {"source": "generated", "seed": 1, "size": "huge"},
        {"source": "database", "seed": 1},
        {"source": "spreadsheet"},
        {"source": "generated", "seed": 1, "include_ground_truth": True},
        {},
    ],
    ids=[
        "missing-seed",
        "negative-seed",
        "text-seed",
        "unknown-size",
        "seed-with-database",
        "unknown-source",
        "extra-field",
        "empty",
    ],
)
def test_invalid_requests_are_rejected(client: TestClient, body: dict[str, Any]) -> None:
    assert client.post("/audit/runs", json=body).status_code == 422


def test_wrong_method_is_not_allowed(client: TestClient) -> None:
    assert client.get("/audit/runs").status_code == 405


def test_unusable_generated_dataset_is_unprocessable(
    monkeypatch: pytest.MonkeyPatch, client: TestClient
) -> None:
    def too_small(*args: Any, **kwargs: Any) -> Any:
        raise InsufficientDataError("not enough vendors")

    monkeypatch.setattr(audit_routes, "generate_dataset", too_small)

    response = client.post("/audit/runs", json={"source": "generated", "seed": 1})

    assert response.status_code == 422
    assert "not enough vendors" in response.json()["detail"]


def test_failing_rule_is_a_server_error_naming_the_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing(*args: Any, **kwargs: Any) -> Any:
        raise RuleExecutionError("split_payments") from ValueError("boom")

    monkeypatch.setattr(audit_routes, "run_audit_on_tables", failing)
    client = TestClient(create_app(), raise_server_exceptions=False)

    response = client.post("/audit/runs", json={"source": "generated", "seed": 1})

    assert response.status_code == 500
    assert response.json() == {"detail": "an audit rule failed", "rule_id": "split_payments"}
    assert "boom" not in response.text


# --- No authentication or other features yet ------------------------------------------


def test_api_is_small_and_has_no_authentication(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()

    assert set(schema["paths"]) == {
        "/health",
        "/audit/runs",
        "/cases",
        "/cases/{case_id}",
        "/cases/{case_id}/findings",
        "/cases/{case_id}/findings/{finding_id}/reviews",
        "/cases/{case_id}/reviews",
        "/cases/{case_id}/close",
        "/cases/{case_id}/history",
        "/cases/{case_id}/findings/{finding_id}/investigations",
        "/cases/{case_id}/investigations",
        "/cases/{case_id}/investigations/{investigation_id}",
        "/cases/{case_id}/investigations/{investigation_id}/report.md",
        "/findings/{finding_id}/transactions",
        "/graph/vendor-relationships",
        "/activity",
        "/reviews/summary",
    }
    assert "securitySchemes" not in schema.get("components", {})


def test_endpoint_refuses_a_generated_request_without_seed_even_if_unvalidated() -> None:
    from fastapi import HTTPException

    from src.api.routes.audit import run_audit_endpoint
    from src.api.schemas.audit import AuditRunRequest, DatasetSource

    unvalidated = AuditRunRequest.model_construct(
        source=DatasetSource.GENERATED, seed=None, size=DatasetSize.SMALL
    )

    with pytest.raises(HTTPException) as excinfo:
        run_audit_endpoint(unvalidated, ApiSettings(), load_rules())

    assert excinfo.value.status_code == 422


def test_unreadable_database_file_is_service_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "locked.duckdb"
    path.write_bytes(b"")

    def denied(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(audit_routes.AnalyticalDatabase, "open", denied)
    client = TestClient(
        create_app(ApiSettings(financial_database=path)), raise_server_exceptions=False
    )

    audit = client.post("/audit/runs", json={"source": "database"})
    graph = client.get("/graph/vendor-relationships", params={"source": "database"})

    for response in (audit, graph):
        assert response.status_code == 503
        assert response.json() == {"detail": "the configured analytical database is not available"}
        assert str(tmp_path) not in response.text


def test_corrupt_database_file_is_service_unavailable(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.duckdb"
    path.write_bytes(b"this is not a duckdb file" * 100)
    client = TestClient(
        create_app(ApiSettings(financial_database=path)), raise_server_exceptions=False
    )

    response = client.post("/audit/runs", json={"source": "database"})

    assert response.status_code == 503
