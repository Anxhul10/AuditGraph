"""API integration tests for AI investigations (mocked LLM) and the dashboard read APIs."""

import json
from pathlib import Path
from typing import Any

import pytest

from src.agents.llm import LLMConfigurationError, LLMProviderError
from src.api.app import create_app
from src.api.settings import ApiSettings
from src.audit.models import Finding
from src.storage.application_db import ApplicationDatabase, HistoryAction, ReviewStatus
from tests.integration.api_client import TestClient
from tests.integration.test_investigator import FakeLLM, good_reply

SEED = 7
GENERATED = {"source": "generated", "seed": SEED}
QUERY = {"source": "generated", "seed": SEED}


@pytest.fixture(scope="module")
def audit_findings() -> list[Finding]:
    response = TestClient(create_app(ApiSettings())).post("/audit/runs", json=GENERATED)
    assert response.status_code == 200
    return [Finding.model_validate(f) for f in response.json()["findings"]]


@pytest.fixture(scope="module")
def split(audit_findings: list[Finding]) -> Finding:
    return next(f for f in audit_findings if f.rule_id == "split_payments")


@pytest.fixture
def app_db_path(tmp_path: Path) -> Path:
    return tmp_path / "application.sqlite"


def make_client(app_db_path: Path, llm: Any) -> TestClient:
    factory = llm if callable(llm) and not isinstance(llm, FakeLLM) else (lambda: llm)
    return TestClient(create_app(ApiSettings(application_database=app_db_path), factory))


@pytest.fixture
def case_id(app_db_path: Path, split: Finding, audit_findings: list[Finding]) -> str:
    with ApplicationDatabase.open(app_db_path) as database:
        return database.create_case(
            title="Split payments",
            dataset_id=split.dataset_id,
            created_by="auditor.a",
            findings=[split, *[f for f in audit_findings if f.rule_id == "benford"]],
        )


def investigate(client: TestClient, case_id: str, finding_id: str, **overrides: Any) -> Any:
    body = {"dataset": GENERATED, "requested_by": "auditor.b"} | overrides
    return client.post(f"/cases/{case_id}/findings/{finding_id}/investigations", json=body)


# --- Running investigations -----------------------------------------------------------


def test_completed_investigation_is_stored_with_its_report(
    app_db_path: Path, case_id: str, split: Finding
) -> None:
    client = make_client(app_db_path, FakeLLM(json.dumps(good_reply(split))))

    response = investigate(client, case_id, split.finding_id)

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["status"] == "completed"
    assert body["investigation_id"].startswith("IR-")
    assert (body["verified_claim_count"], body["rejected_claim_count"]) == (2, 2)
    assert body["not_verifiable_claim_count"] == 1
    assert [f["claim_id"] for f in body["report"]["verified_facts"]] == ["C1", "C2"]
    assert body["report"]["recommendation"]["human_decision"].startswith("Pending")
    assert body["verification"]["verified_by"] == "deterministic_verifier"


def test_investigation_never_changes_review_status_and_is_in_history(
    app_db_path: Path, case_id: str, split: Finding
) -> None:
    client = make_client(
        app_db_path,
        FakeLLM(json.dumps(good_reply(split, recommended_action="no_further_action_suggested"))),
    )

    investigation_id = investigate(client, case_id, split.finding_id).json()["investigation_id"]

    with ApplicationDatabase.open(app_db_path) as database:
        assert database.review_status(case_id, split.finding_id) is ReviewStatus.OPEN
        assert database.reviews(case_id) == []
        entry = database.audit_history(case_id)[-1]
    assert (entry.action, entry.actor, entry.entity_id) == (
        HistoryAction.INVESTIGATION_RECORDED,
        "auditor.b",
        investigation_id,
    )
    assert client.get(f"/cases/{case_id}").json()["status"] == "open"


def test_provider_errors_are_recorded_as_failed_investigations(
    app_db_path: Path, case_id: str, split: Finding
) -> None:
    client = make_client(
        app_db_path, FakeLLM(LLMProviderError("the groq API failed (HTTP 500)", 500))
    )

    response = investigate(client, case_id, split.finding_id)

    assert response.status_code == 201
    body = response.json()
    assert (body["status"], body["error"]) == ("provider_error", "the groq API failed (HTTP 500)")
    assert body["report"] is None and body["verification"] is None


def test_malformed_replies_are_recorded_with_an_excerpt(
    app_db_path: Path, case_id: str, split: Finding
) -> None:
    client = make_client(app_db_path, FakeLLM('{"verdict": "approve this finding"}'))

    body = investigate(client, case_id, split.finding_id).json()

    assert body["status"] == "malformed_response"
    assert "claim schema" in body["error"]
    assert body["reply_excerpt"] == '{"verdict": "approve this finding"}'


def test_unconfigured_investigator_is_unavailable(
    app_db_path: Path, case_id: str, split: Finding
) -> None:
    def unconfigured() -> Any:
        raise LLMConfigurationError("GROQ_API_KEY is not set; the AI investigator is unavailable")

    response = investigate(make_client(app_db_path, unconfigured), case_id, split.finding_id)

    assert response.status_code == 503
    assert "GROQ_API_KEY is not set" in response.json()["detail"]


def test_default_factory_reads_the_environment(
    monkeypatch: pytest.MonkeyPatch, app_db_path: Path, case_id: str, split: Finding
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = TestClient(create_app(ApiSettings(application_database=app_db_path)))

    assert investigate(client, case_id, split.finding_id).status_code == 503


@pytest.mark.parametrize(
    ("finding_id", "overrides", "status_code"),
    [
        ("F-split_payments-0000000000000000", {}, 404),
        (None, {"dataset": {"source": "generated", "seed": SEED + 1}}, 409),
        (None, {"requested_by": " "}, 422),
        (None, {"dataset": {"source": "generated"}}, 422),
        (None, {"approve": True}, 422),
    ],
    ids=["finding-not-in-case", "dataset-mismatch", "blank-actor", "no-seed", "extra-field"],
)
def test_invalid_investigation_requests_are_refused_before_the_model_runs(
    app_db_path: Path,
    case_id: str,
    split: Finding,
    finding_id: str | None,
    overrides: dict[str, Any],
    status_code: int,
) -> None:
    llm = FakeLLM(json.dumps(good_reply(split)))
    client = make_client(app_db_path, llm)

    response = investigate(client, case_id, finding_id or split.finding_id, **overrides)

    assert response.status_code == status_code
    assert llm.prompts == []
    assert client.get(f"/cases/{case_id}/investigations").json() == []


def test_closed_and_unknown_cases_are_refused(
    app_db_path: Path, case_id: str, split: Finding
) -> None:
    client = make_client(app_db_path, FakeLLM(json.dumps(good_reply(split))))
    with ApplicationDatabase.open(app_db_path) as database:
        empty = database.create_case(title="t", dataset_id=split.dataset_id, created_by="a")
        database.close_case(empty, actor="m", reason="Opened in error.")

    assert investigate(client, "CASE-000000000000", split.finding_id).status_code == 404
    closed = investigate(client, empty, split.finding_id)
    assert closed.status_code == 409 and "closed" in closed.json()["detail"]


def test_database_source_needs_a_configured_database(
    app_db_path: Path, case_id: str, split: Finding
) -> None:
    client = make_client(app_db_path, FakeLLM("{}"))

    response = investigate(client, case_id, split.finding_id, dataset={"source": "database"})

    assert response.status_code == 409


# --- Reading investigations -----------------------------------------------------------


def test_investigations_can_be_listed_read_and_rendered_as_markdown(
    app_db_path: Path, case_id: str, split: Finding
) -> None:
    client = make_client(app_db_path, FakeLLM(json.dumps(good_reply(split))))
    created = investigate(client, case_id, split.finding_id).json()
    investigation_id = created["investigation_id"]

    listed = client.get(f"/cases/{case_id}/investigations").json()
    detail = client.get(f"/cases/{case_id}/investigations/{investigation_id}").json()
    markdown = client.get(f"/cases/{case_id}/investigations/{investigation_id}/report.md")

    assert [i["investigation_id"] for i in listed] == [investigation_id]
    assert "report" not in listed[0]
    assert detail == created
    assert markdown.status_code == 200
    assert markdown.headers["content-type"].startswith("text/markdown")
    assert markdown.text.startswith("# Investigation report:")
    assert created["report"]["report_id"] in markdown.text


def test_markdown_of_a_failed_investigation_is_not_found(
    app_db_path: Path, case_id: str, split: Finding
) -> None:
    client = make_client(app_db_path, FakeLLM("not json"))
    investigation_id = investigate(client, case_id, split.finding_id).json()["investigation_id"]

    response = client.get(f"/cases/{case_id}/investigations/{investigation_id}/report.md")

    assert response.status_code == 404
    assert "did not complete" in response.json()["detail"]


@pytest.mark.parametrize(
    ("path", "status_code"),
    [
        ("/investigations/IR-000000000000", 404),
        ("/investigations/IR-000000000000/report.md", 404),
        ("/investigations/not-an-id", 422),
    ],
)
def test_unknown_investigations(
    app_db_path: Path, case_id: str, path: str, status_code: int
) -> None:
    client = make_client(app_db_path, FakeLLM("{}"))

    assert client.get(f"/cases/{case_id}{path}").status_code == status_code


# --- Cases by finding, activity and review summary -------------------------------------


def test_cases_can_be_filtered_by_finding(app_db_path: Path, case_id: str, split: Finding) -> None:
    client = make_client(app_db_path, FakeLLM("{}"))

    assert [
        c["case_id"] for c in client.get("/cases", params={"finding_id": split.finding_id}).json()
    ] == [case_id]
    assert client.get("/cases", params={"finding_id": "F-none"}).json() == []


def test_activity_lists_recent_events_newest_first(
    app_db_path: Path, case_id: str, split: Finding
) -> None:
    client = make_client(app_db_path, FakeLLM(json.dumps(good_reply(split))))
    investigate(client, case_id, split.finding_id)

    activity = client.get("/activity", params={"limit": 2}).json()

    assert [entry["action"] for entry in activity] == ["investigation_recorded", "finding_added"]
    assert client.get("/activity", params={"limit": 0}).status_code == 422
    assert client.get("/activity", params={"limit": 101}).status_code == 422


def test_review_summary_counts_human_outcomes_only(
    app_db_path: Path, case_id: str, split: Finding
) -> None:
    client = make_client(app_db_path, FakeLLM("{}"))
    client.post(
        f"/cases/{case_id}/findings/{split.finding_id}/reviews",
        json={
            "reviewer": "reviewer.r",
            "decision": "under_review",
            "expected_status": "open",
            "comment": "Started.",
        },
    )

    summary = client.get("/reviews/summary").json()

    assert summary["finding_review_status_counts"]["under_review"] == 1
    assert summary["finding_review_status_counts"]["open"] == summary["case_finding_count"] - 1
    assert summary["reviewed_finding_count"] == 1
    assert summary["case_status_counts"] == {"open": 0, "in_review": 1, "closed": 0}


def test_workflow_reads_need_an_application_database() -> None:
    client = TestClient(create_app(ApiSettings()))

    assert client.get("/activity").status_code == 409
    assert client.get("/reviews/summary").status_code == 409


# --- Related transactions -------------------------------------------------------------


def test_related_transactions_for_a_finding(split: Finding) -> None:
    client = TestClient(create_app(ApiSettings()))

    response = client.get(f"/findings/{split.finding_id}/transactions", params=QUERY)

    assert response.status_code == 200, response.text
    body = response.json()
    payments = {p["payment_id"]: p for p in body["payments"]["items"]}
    evidence_payments = {
        e.source_record_id for e in split.evidence if e.source_table.value == "payments"
    }
    assert evidence_payments <= set(payments)
    assert all(payments[p]["referenced_by_finding"] for p in evidence_payments)
    assert (
        body["purchase_orders"]["items"]
        and not body["purchase_orders"]["items"][0]["referenced_by_finding"]
    )
    assert isinstance(next(iter(payments.values()))["amount"], str)


def test_related_transactions_are_bounded(split: Finding) -> None:
    client = TestClient(create_app(ApiSettings()))

    body = client.get(
        f"/findings/{split.finding_id}/transactions", params=QUERY | {"limit": 1}
    ).json()

    assert len(body["payments"]["items"]) == 1
    assert body["payments"]["truncated"] is True
    assert (
        client.get(
            f"/findings/{split.finding_id}/transactions", params=QUERY | {"limit": 51}
        ).status_code
        == 422
    )


@pytest.mark.parametrize(
    ("params", "status_code"),
    [
        ({"source": "generated"}, 422),
        ({"source": "generated", "seed": -1}, 422),
        ({"source": "database", "seed": 1}, 422),
        ({"source": "spreadsheet", "seed": 1}, 422),
        ({}, 422),
        ({"source": "database"}, 409),
    ],
)
def test_dataset_query_is_validated(
    split: Finding, params: dict[str, Any], status_code: int
) -> None:
    client = TestClient(create_app(ApiSettings()))

    response = client.get(f"/findings/{split.finding_id}/transactions", params=params)

    assert response.status_code == status_code


def test_unknown_finding_has_no_transactions() -> None:
    client = TestClient(create_app(ApiSettings()))

    response = client.get("/findings/F-split_payments-0000000000000000/transactions", params=QUERY)

    assert response.status_code == 404


def test_missing_configured_database_is_unavailable(tmp_path: Path) -> None:
    client = TestClient(create_app(ApiSettings(financial_database=tmp_path / "absent.duckdb")))

    response = client.get("/graph/vendor-relationships", params={"source": "database"})

    assert response.status_code == 503


# --- Vendor relationship graph --------------------------------------------------------


@pytest.fixture(scope="module")
def graph() -> dict[str, Any]:
    response = TestClient(create_app(ApiSettings())).get(
        "/graph/vendor-relationships", params=QUERY
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_graph_supplies_typed_nodes_and_edges(graph: dict[str, Any]) -> None:
    node_ids = {node["id"] for node in graph["nodes"]}
    assert {node["node_type"] for node in graph["nodes"]} <= {"vendor", "employee", "bank_account"}
    for edge in graph["edges"]:
        assert edge["source"] in node_ids and edge["target"] in node_ids
        assert 0 <= edge["confidence"] <= 1
        assert edge["provenance"]
        assert edge["source_ref_count"] >= len(edge["source_refs"])


def test_graph_distinguishes_exact_from_fuzzy_matches(graph: dict[str, Any]) -> None:
    kinds = {(edge["edge_type"], edge["match"]) for edge in graph["edges"]}

    assert ("has_bank_account", "exact") in kinds
    assert ("similar_name", "fuzzy") in kinds
    assert all(
        edge["match"] == ("fuzzy" if edge["edge_type"] == "similar_name" else "exact")
        for edge in graph["edges"]
    )
    similar = [e for e in graph["edges"] if e["edge_type"] == "similar_name"]
    assert all(e["status"] and e["similarity"] is not None for e in similar)


def test_graph_shows_the_shared_bank_account(graph: dict[str, Any]) -> None:
    accounts = [n for n in graph["nodes"] if n["node_type"] == "bank_account"]
    (account,) = [
        a
        for a in accounts
        if {e["source"] for e in graph["edges"] if e["target"] == a["id"]}
        == {"vendor:V000064", "vendor:V000065"}
    ]
    assert account["label"].startswith("Bank account ending ")
    (relationship,) = [r for r in graph["relationships"] if r["basis"] == "shared_bank_account"]
    assert relationship["vendor_ids"] == ["V000064", "V000065"]


def test_common_approvers_come_from_the_risk_analysis(graph: dict[str, Any]) -> None:
    named = {
        approver
        for relationship in graph["relationships"]
        for component in relationship["components"]
        if component["component"] == "common_approver"
        for approver in component["explanation"].split(" approved")[0].split(", ")
    }
    employees = {n["entity_id"] for n in graph["nodes"] if n["node_type"] == "employee"}

    assert employees == named
    for edge in graph["edges"]:
        if edge["edge_type"] == "approved_payments_to":
            assert edge["payment_count"] >= 1 and edge["total_amount"]


def test_graph_never_exposes_raw_identifiers_or_accusations(graph: dict[str, Any]) -> None:
    from src.api.routes.audit import SIZE_SETTINGS
    from src.api.schemas.audit import DatasetSize
    from src.generate.generator import GeneratorConfig, generate_dataset
    from src.ingestion.validation import detector_tables_from

    vendors = detector_tables_from(
        generate_dataset(GeneratorConfig(seed=SEED, **SIZE_SETTINGS[DatasetSize.SMALL])).financial
    )["vendors"]
    text = json.dumps(graph)

    for value in set(vendors["bank_account"]) | set(vendors["tax_id"].dropna()):
        assert value not in text
    assert "fraud" not in text.lower().replace("not in itself evidence of wrongdoing", "")
    assert "not in itself evidence of wrongdoing" in graph["note"]


def test_configured_database_serves_the_graph_and_investigations(
    tmp_path: Path, app_db_path: Path, case_id: str, split: Finding
) -> None:
    from src.api.routes.audit import SIZE_SETTINGS
    from src.api.schemas.audit import DatasetSize
    from src.generate.generator import GeneratorConfig, generate_dataset
    from src.ingestion.validation import detector_tables_from
    from src.storage.analytical_db import AnalyticalDatabase

    path = tmp_path / "financial.duckdb"
    dataset = generate_dataset(GeneratorConfig(seed=SEED, **SIZE_SETTINGS[DatasetSize.SMALL]))
    with AnalyticalDatabase.open(path) as database:
        database.load_tables(detector_tables_from(dataset.financial))
    llm = FakeLLM(json.dumps(good_reply(split)))
    client = TestClient(
        create_app(
            ApiSettings(financial_database=path, application_database=app_db_path), lambda: llm
        )
    )

    graph = client.get("/graph/vendor-relationships", params={"source": "database"})
    created = investigate(client, case_id, split.finding_id, dataset={"source": "database"})

    assert graph.status_code == 200 and graph.json()["dataset_id"] == split.dataset_id
    assert created.status_code == 201 and created.json()["status"] == "completed"
