"""Tests for the read-only investigator tools on a real generated dataset."""

import inspect
import json
import re
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.agents import tools as tools_module
from src.agents.tools import (
    MAX_LIMIT,
    TOOL_REGISTRY,
    InvalidToolArgumentsError,
    InvestigationContextError,
    InvestigatorTools,
    OutOfScopeError,
    ToolNotAllowedError,
    ToolRequestError,
    ToolResultTooLargeError,
    UnknownToolError,
)
from src.api.routes.audit import SIZE_SETTINGS
from src.api.schemas.audit import DatasetSize
from src.audit.engine import run_audit
from src.audit.models import (
    EntityReference,
    EntityType,
    Evidence,
    FieldValue,
    Finding,
    Severity,
    SourceTable,
    make_evidence_id,
    make_finding_id,
)
from src.config import load_rules
from src.generate.generator import GeneratedDataset, GeneratorConfig, generate_dataset
from src.graph.masking import IdentifierMask
from src.ingestion.validation import detector_tables_from
from src.storage.analytical_db import TABLES_BY_NAME, AnalyticalDatabase
from src.storage.application_db import ApplicationDatabase, CaseNotFoundError

SEED = 7
# In the seed-7 dataset these two vendors share one bank account.
SHARED_ACCOUNT_VENDORS = ("V000064", "V000065")
TOOL_NAMES = [
    "get_finding",
    "get_finding_evidence",
    "get_related_transactions",
    "get_vendor_details",
    "get_vendor_relationships",
]


@pytest.fixture(scope="module")
def dataset() -> GeneratedDataset:
    return generate_dataset(GeneratorConfig(seed=SEED, **SIZE_SETTINGS[DatasetSize.SMALL]))


@pytest.fixture(scope="module")
def tables(dataset: GeneratedDataset) -> dict[str, pd.DataFrame]:
    return detector_tables_from(dataset.financial)


@pytest.fixture(scope="module")
def database_path(
    tmp_path_factory: pytest.TempPathFactory, tables: dict[str, pd.DataFrame]
) -> Path:
    path = tmp_path_factory.mktemp("investigator") / "financial.duckdb"
    with AnalyticalDatabase.open(path) as database:
        database.load_tables(tables)
    return path


@pytest.fixture(scope="module")
def database(database_path: Path) -> Iterator[AnalyticalDatabase]:
    with AnalyticalDatabase.open(database_path, read_only=True) as opened:
        yield opened


@pytest.fixture(scope="module")
def findings(database: AnalyticalDatabase) -> tuple[Finding, ...]:
    return run_audit(database, load_rules()).findings


def vendor_finding(dataset_id: str, vendor_id: str, name: str) -> Finding:
    """A well-formed finding naming one vendor, as a reviewer might be investigating."""
    entity = EntityReference(entity_type=EntityType.VENDOR, entity_id=vendor_id)
    return Finding(
        finding_id=make_finding_id("vendor_review", dataset_id, [entity]),
        rule_id="vendor_review",
        dataset_id=dataset_id,
        severity=Severity.MEDIUM,
        risk_score=0.5,
        title="Vendor selected for review",
        description="The vendor was selected for a relationship review.",
        entities=(entity,),
        evidence=(
            Evidence(
                evidence_id=make_evidence_id(SourceTable.VENDORS, vendor_id, ["name"]),
                source_table=SourceTable.VENDORS,
                source_record_id=vendor_id,
                fields=(FieldValue(field="name", value=name),),
                explanation="Vendor record under review.",
            ),
        ),
    )


@pytest.fixture(scope="module")
def shared_account_finding(
    findings: tuple[Finding, ...], tables: dict[str, pd.DataFrame]
) -> Finding:
    vendors = tables["vendors"].set_index("vendor_id")
    vendor_id = SHARED_ACCOUNT_VENDORS[0]
    return vendor_finding(findings[0].dataset_id, vendor_id, vendors.loc[vendor_id, "name"])


@pytest.fixture(scope="module")
def tools(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], shared_account_finding: Finding
) -> InvestigatorTools:
    return InvestigatorTools(database, [*findings, shared_account_finding])


def first_finding(findings: tuple[Finding, ...], rule_id: str) -> Finding:
    return next(f for f in findings if f.rule_id == rule_id)


def named_vendor(finding: Finding) -> str:
    return next(e.entity_id for e in finding.entities if e.entity_type is EntityType.VENDOR)


def every_result(tools: InvestigatorTools, findings: tuple[Finding, ...]) -> Iterator[str]:
    for finding in findings:
        for name in ("get_finding", "get_finding_evidence", "get_related_transactions"):
            yield tools.call(name, {"finding_id": finding.finding_id}).to_json()
        vendor_id = named_vendor(finding)
        yield tools.call("get_vendor_details", {"vendor_id": vendor_id}).to_json()
        yield tools.call(
            "get_vendor_relationships", {"vendor_id": vendor_id, "limit": MAX_LIMIT}
        ).to_json()


# --- 1. Allowlist ---------------------------------------------------------------------


def test_registry_holds_exactly_the_five_read_tools(tools: InvestigatorTools) -> None:
    assert list(TOOL_REGISTRY) == TOOL_NAMES
    assert list(tools.allowed_tools) == TOOL_NAMES
    schemas = tools.tool_schemas()
    assert [s["name"] for s in schemas] == TOOL_NAMES
    for schema in schemas:
        assert schema["description"]
        assert schema["parameters"]["additionalProperties"] is False


def test_registry_cannot_be_changed_at_runtime() -> None:
    with pytest.raises(TypeError):
        TOOL_REGISTRY["run_sql"] = TOOL_REGISTRY["get_finding"]  # type: ignore[index]


@pytest.mark.parametrize(
    "name",
    [
        "run_sql",
        "execute_sql",
        "query",
        "call",
        "for_case",
        "tool_schemas",
        "_get_finding",
        "__init__",
        "_database",
        "GET_FINDING",
        "get_finding ",
        "",
        None,
        5,
        ["get_finding"],
    ],
)
def test_unknown_tools_are_refused(tools: InvestigatorTools, name: Any) -> None:
    with pytest.raises(UnknownToolError) as excinfo:
        tools.call(name, {"finding_id": tools.finding_ids[0]})

    assert excinfo.value.to_dict()["error"] == "unknown_tool"


def test_unknown_tool_message_is_bounded(tools: InvestigatorTools) -> None:
    with pytest.raises(UnknownToolError) as excinfo:
        tools.call("x" * 10_000)

    assert len(excinfo.value.message) < 400


def test_tools_outside_a_narrowed_allowlist_are_not_allowed(
    database: AnalyticalDatabase, findings: tuple[Finding, ...]
) -> None:
    narrowed = InvestigatorTools(database, findings, allowed_tools=["get_finding"])

    assert narrowed.allowed_tools == ("get_finding",)
    assert [s["name"] for s in narrowed.tool_schemas()] == ["get_finding"]
    assert narrowed.call("get_finding", {"finding_id": findings[0].finding_id}).data
    with pytest.raises(ToolNotAllowedError) as excinfo:
        narrowed.call("get_vendor_details", {"vendor_id": named_vendor(findings[0])})
    assert excinfo.value.to_dict()["error"] == "tool_not_allowed"


def test_allowlist_may_not_name_unknown_tools(
    database: AnalyticalDatabase, findings: tuple[Finding, ...]
) -> None:
    with pytest.raises(ValueError, match="run_sql"):
        InvestigatorTools(database, findings, allowed_tools=["get_finding", "run_sql"])


def test_only_the_call_interface_is_public() -> None:
    public = {name for name in dir(InvestigatorTools) if not name.startswith("_")}

    assert public == {"allowed_tools", "call", "finding_ids", "for_case", "tool_schemas"}


# --- 2. Argument validation -----------------------------------------------------------


INVALID_ARGUMENTS: list[tuple[str, Any]] = [
    ("get_finding", {}),
    ("get_finding", {"finding_id": ""}),
    ("get_finding", {"finding_id": 5}),
    ("get_finding", {"finding_id": "F 1"}),
    ("get_finding", {"finding_id": "x' OR '1'='1"}),
    ("get_finding", {"finding_id": "F-1; DROP TABLE vendors"}),
    ("get_finding", {"finding_id": "F" * 129}),
    ("get_finding", {"finding_id": "-leading-dash"}),
    ("get_finding", {"finding_id": "F-1", "sql": "SELECT * FROM ground_truth"}),
    ("get_finding_evidence", {"finding_id": "F-1", "limit": 0}),
    ("get_finding_evidence", {"finding_id": "F-1", "limit": MAX_LIMIT + 1}),
    ("get_finding_evidence", {"finding_id": "F-1", "limit": "5"}),
    ("get_finding_evidence", {"finding_id": "F-1", "limit": True}),
    ("get_finding_evidence", {"finding_id": "F-1", "limit": 2.5}),
    ("get_finding_evidence", {"finding_id": "F-1", "offset": -1}),
    ("get_finding_evidence", {"finding_id": "F-1", "offset": 10_001}),
    ("get_related_transactions", {"finding_id": "F-1", "limit": 1000}),
    ("get_vendor_details", {"vendor_id": "V000001' --"}),
    ("get_vendor_details", {"vendor_id": None}),
    ("get_vendor_details", {"finding_id": "F-1"}),
    ("get_vendor_relationships", {"vendor_id": "V000001", "limit": -1}),
    ("get_vendor_relationships", {"vendor_id": "V000001", "depth": 5}),
]


@pytest.mark.parametrize(("name", "arguments"), INVALID_ARGUMENTS)
def test_invalid_arguments_are_rejected(
    tools: InvestigatorTools, name: str, arguments: dict[str, Any]
) -> None:
    with pytest.raises(InvalidToolArgumentsError) as excinfo:
        tools.call(name, arguments)

    error = excinfo.value.to_dict()
    assert error["error"] == "invalid_arguments"
    assert error["details"]
    assert all(set(detail) == {"field", "message"} for detail in error["details"])


@pytest.mark.parametrize("arguments", [["F-1"], "finding_id=F-1", 5, {1: "F-1"}])
def test_arguments_must_be_an_object_with_text_keys(
    tools: InvestigatorTools, arguments: Any
) -> None:
    with pytest.raises(InvalidToolArgumentsError, match="object with text keys"):
        tools.call("get_finding", arguments)


def test_validation_errors_do_not_echo_the_input(tools: InvestigatorTools) -> None:
    payload = "x' UNION SELECT * FROM ground_truth --"

    with pytest.raises(InvalidToolArgumentsError) as excinfo:
        tools.call("get_finding", {"finding_id": payload})

    assert payload not in json.dumps(excinfo.value.to_dict())


def test_defaults_apply_and_are_reported(
    tools: InvestigatorTools, findings: tuple[Finding, ...]
) -> None:
    result = tools.call("get_finding_evidence", {"finding_id": findings[0].finding_id})

    assert result.arguments == {"finding_id": findings[0].finding_id, "offset": 0, "limit": 20}


# --- 3. No arbitrary SQL --------------------------------------------------------------


def test_every_query_is_a_fixed_select_on_detector_tables() -> None:
    for name, sql in tools_module._SQL.items():
        assert sql.startswith("SELECT "), name
        assert ";" not in sql, name
        tables = set(re.findall(r"\bFROM\s+(\w+)", sql))
        assert tables <= set(TABLES_BY_NAME), (name, tables)
        assert not re.search(r"\b(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|ATTACH|COPY)\b", sql)


def test_queries_cannot_be_changed_at_runtime() -> None:
    with pytest.raises(TypeError):
        tools_module._SQL["vendor"] = "DELETE FROM vendors"  # type: ignore[index]


def test_identifiers_are_bound_not_interpolated(tools: InvestigatorTools) -> None:
    # Valid identifier syntax that is not a vendor ID: treated as data, finds nothing.
    with pytest.raises(OutOfScopeError):
        tools.call("get_vendor_details", {"vendor_id": "V000001:OR:1"})


def test_no_tool_accepts_sql_or_table_names() -> None:
    for spec in TOOL_REGISTRY.values():
        fields = set(spec.arguments.model_fields)
        assert fields <= {"finding_id", "vendor_id", "limit", "offset"}, spec.name


# --- 4. No data modification ----------------------------------------------------------


def test_tools_work_on_a_read_only_database_and_change_nothing(
    tools: InvestigatorTools, findings: tuple[Finding, ...], database_path: Path
) -> None:
    before = database_path.stat().st_mtime_ns

    results = list(every_result(tools, findings))

    assert results
    assert database_path.stat().st_mtime_ns == before


def test_case_tools_read_the_application_database_without_writing(
    tmp_path: Path, database: AnalyticalDatabase, findings: tuple[Finding, ...]
) -> None:
    path = tmp_path / "application.sqlite"
    with ApplicationDatabase.open(path) as application:
        case_id = application.create_case(
            title="t", dataset_id=findings[0].dataset_id, created_by="a", findings=findings[:3]
        )
        history_before = application.audit_history()

        case_tools = InvestigatorTools.for_case(application, case_id, database)
        list(every_result(case_tools, findings[:3]))

        assert set(case_tools.finding_ids) == {f.finding_id for f in findings[:3]}
        assert application.audit_history() == history_before
        assert application.reviews(case_id) == []


def test_case_without_findings_cannot_be_investigated(
    database: AnalyticalDatabase, findings: tuple[Finding, ...]
) -> None:
    with ApplicationDatabase.in_memory() as application:
        case_id = application.create_case(title="t", dataset_id="d", created_by="a")

        with pytest.raises(InvestigationContextError, match="no findings"):
            InvestigatorTools.for_case(application, case_id, database)
        with pytest.raises(CaseNotFoundError):
            InvestigatorTools.for_case(application, "CASE-000000000000", database)


def test_returned_data_cannot_alter_later_results(
    tools: InvestigatorTools, findings: tuple[Finding, ...]
) -> None:
    finding_id = findings[0].finding_id
    first = tools.call("get_finding", {"finding_id": finding_id})
    first.data["title"] = "changed"

    assert tools.call("get_finding", {"finding_id": finding_id}).data["title"] == findings[0].title


# --- 5. No ground truth ---------------------------------------------------------------


def test_database_with_ground_truth_is_refused(
    tables: dict[str, pd.DataFrame], findings: tuple[Finding, ...]
) -> None:
    with AnalyticalDatabase.in_memory() as database:
        database.load_tables(tables)
        database.connection.execute("CREATE TABLE ground_truth (entity_id VARCHAR)")

        with pytest.raises(InvestigationContextError, match="ground_truth"):
            InvestigatorTools(database, findings)


def test_results_contain_no_ground_truth(
    tools: InvestigatorTools, findings: tuple[Finding, ...], dataset: GeneratedDataset
) -> None:
    ground_truth = dataset.evaluation.ground_truth
    labels = set(ground_truth["scenario_id"])
    text = "\n".join(every_result(tools, findings))

    for key in ('"scenario_id"', '"anomaly_type"', '"injected"', '"ground_truth"'):
        assert key not in text
    assert not [label for label in labels if label in text]


def test_tools_module_never_loads_evaluation_code() -> None:
    source = inspect.getsource(tools_module)

    assert "src.evaluation" not in source
    assert "ground_truth" not in source


# --- Scope (unauthorized records) -----------------------------------------------------


def test_findings_outside_the_investigation_are_out_of_scope(
    database: AnalyticalDatabase, findings: tuple[Finding, ...]
) -> None:
    scoped = InvestigatorTools(database, findings[:1])

    for finding_id in (findings[1].finding_id, "F-duplicate_invoices-0000000000000000"):
        for name in ("get_finding", "get_finding_evidence", "get_related_transactions"):
            with pytest.raises(OutOfScopeError, match="not part of this investigation") as info:
                scoped.call(name, {"finding_id": finding_id})
            assert info.value.to_dict()["error"] == "out_of_scope"


def test_unrelated_and_unknown_vendors_get_the_same_refusal(
    database: AnalyticalDatabase, findings: tuple[Finding, ...]
) -> None:
    finding = first_finding(findings, "duplicate_invoices")
    scoped = InvestigatorTools(database, [finding])
    unrelated = next(f"V{n:06d}" for n in range(1, 66) if f"V{n:06d}" != named_vendor(finding))

    for vendor_id in (unrelated, "V999999"):
        for name in ("get_vendor_details", "get_vendor_relationships"):
            with pytest.raises(OutOfScopeError) as info:
                scoped.call(name, {"vendor_id": vendor_id})
            assert info.value.message == (
                f"vendor {vendor_id} is not related to the findings in this investigation"
            )


def test_vendors_sharing_an_identifier_are_in_scope(
    tools: InvestigatorTools, shared_account_finding: Finding
) -> None:
    named, linked = SHARED_ACCOUNT_VENDORS

    named_details = tools.call("get_vendor_details", {"vendor_id": named}).data
    linked_details = tools.call("get_vendor_details", {"vendor_id": linked}).data

    assert named_details["in_scope_because"] == "named in a finding"
    assert named_details["named_in_findings"] == [shared_account_finding.finding_id]
    assert linked_details["in_scope_because"] == "linked to a vendor named in a finding"
    assert linked_details["named_in_findings"] == []


@pytest.mark.parametrize(
    ("findings_argument", "message"),
    [([], "at least one finding"), (None, "repeated")],
)
def test_invalid_investigation_scope_is_refused(
    database: AnalyticalDatabase,
    findings: tuple[Finding, ...],
    findings_argument: list[Finding] | None,
    message: str,
) -> None:
    chosen = [findings[0], findings[0]] if findings_argument is None else findings_argument

    with pytest.raises(InvestigationContextError, match=message):
        InvestigatorTools(database, chosen)


def test_findings_from_another_dataset_are_refused(
    database: AnalyticalDatabase, findings: tuple[Finding, ...]
) -> None:
    other = vendor_finding("synthetic-other", "V000001", "Some vendor")

    with pytest.raises(InvestigationContextError, match="synthetic-other"):
        InvestigatorTools(database, [findings[0], other])


def test_too_many_findings_are_refused(
    monkeypatch: pytest.MonkeyPatch, database: AnalyticalDatabase, findings: tuple[Finding, ...]
) -> None:
    monkeypatch.setattr(tools_module, "MAX_FINDINGS_IN_SCOPE", 2)

    with pytest.raises(InvestigationContextError, match="at most 2"):
        InvestigatorTools(database, findings[:3])


def test_non_findings_are_refused(database: AnalyticalDatabase) -> None:
    with pytest.raises(TypeError, match="Finding objects"):
        InvestigatorTools(database, [{"finding_id": "F-1"}])  # type: ignore[list-item]


def test_finding_naming_a_vendor_missing_from_the_data_is_refused(
    database: AnalyticalDatabase, findings: tuple[Finding, ...]
) -> None:
    ghost = vendor_finding(findings[0].dataset_id, "V999999", "Ghost vendor")

    with pytest.raises(InvestigationContextError, match="V999999"):
        InvestigatorTools(database, [ghost])


# --- 6. Structured, bounded results ---------------------------------------------------


def test_get_finding_matches_the_stored_finding(
    tools: InvestigatorTools, findings: tuple[Finding, ...]
) -> None:
    finding = first_finding(findings, "split_payments")

    data = tools.call("get_finding", {"finding_id": finding.finding_id}).data

    assert data["rule_id"] == finding.rule_id
    assert data["severity"] == finding.severity.value
    assert data["risk_score"] == pytest.approx(finding.risk_score)
    assert [e["entity_id"] for e in data["entities"]["items"]] == [
        e.entity_id for e in finding.entities
    ]
    assert data["evidence_count"] == len(finding.evidence)
    assert "not a determination of fraud" in data["note"]


def test_evidence_is_paged(tools: InvestigatorTools, findings: tuple[Finding, ...]) -> None:
    finding = max(findings, key=lambda f: len(f.evidence))
    total = len(finding.evidence)
    assert total >= 3

    first = tools.call("get_finding_evidence", {"finding_id": finding.finding_id, "limit": 2}).data[
        "evidence"
    ]
    rest = tools.call(
        "get_finding_evidence", {"finding_id": finding.finding_id, "offset": 2, "limit": 50}
    ).data["evidence"]

    assert (first["total"], len(first["items"]), first["truncated"]) == (total, 2, True)
    assert (len(rest["items"]), rest["truncated"]) == (total - 2, False)
    ids = [e["evidence_id"] for e in first["items"] + rest["items"]]
    assert ids == [e.evidence_id for e in finding.evidence]


def test_evidence_values_keep_exact_amounts(
    tools: InvestigatorTools, findings: tuple[Finding, ...]
) -> None:
    finding = first_finding(findings, "duplicate_invoices")

    data = tools.call("get_finding_evidence", {"finding_id": finding.finding_id}).data
    item = data["evidence"]["items"][0]
    amount = next(f for f in item["fields"] if f["field"] == "amount")

    assert amount["kind"] == "decimal"
    assert Decimal(amount["value"]) == finding.evidence[0].value_of("amount")


def test_related_transactions_follow_one_key_link(
    tools: InvestigatorTools, findings: tuple[Finding, ...], tables: dict[str, pd.DataFrame]
) -> None:
    finding = first_finding(findings, "split_payments")
    payment_ids = {e.entity_id for e in finding.entities if e.entity_type is EntityType.PAYMENT}

    data = tools.call("get_related_transactions", {"finding_id": finding.finding_id}).data

    payments = {p["payment_id"]: p for p in data["payments"]["items"]}
    assert payment_ids <= set(payments)
    assert all(payments[p]["referenced_by_finding"] for p in payment_ids)
    invoice_ids = {p["invoice_id"] for p in payments.values()}
    expected_pos = set(tables["invoices"].set_index("invoice_id").loc[list(invoice_ids), "po_id"])
    assert {po["po_id"] for po in data["purchase_orders"]["items"]} == expected_pos
    assert not any(po["referenced_by_finding"] for po in data["purchase_orders"]["items"])
    approvers = {p["approver_id"] for p in payments.values()}
    assert approvers <= {e["employee_id"] for e in data["employees"]["items"]}
    assert all(set(e) == {"employee_id", "department"} for e in data["employees"]["items"])
    exact = tables["payments"].set_index("payment_id")["amount"]
    for payment_id, payment in payments.items():
        assert Decimal(payment["amount"]) == Decimal(str(exact[payment_id]))


def test_related_transactions_are_limited_per_table(
    tools: InvestigatorTools, findings: tuple[Finding, ...]
) -> None:
    finding = first_finding(findings, "split_payments")

    data = tools.call(
        "get_related_transactions", {"finding_id": finding.finding_id, "limit": 1}
    ).data

    assert len(data["payments"]["items"]) == 1
    assert data["payments"]["total"] > 1
    assert data["payments"]["truncated"] is True


def test_vendor_details_summarise_activity(
    tools: InvestigatorTools, tables: dict[str, pd.DataFrame]
) -> None:
    vendor_id = SHARED_ACCOUNT_VENDORS[0]
    payments = tables["payments"][tables["payments"]["vendor_id"] == vendor_id]

    data = tools.call("get_vendor_details", {"vendor_id": vendor_id}).data

    assert data["activity"]["payment_count"] == len(payments)
    assert data["activity"]["invoice_count"] == int(
        (tables["invoices"]["vendor_id"] == vendor_id).sum()
    )
    assert data["vendors_sharing_an_identifier"] == 1
    assert set(data["bank_account"]) == {"ref", "last4"}


def test_vendor_relationships_show_shared_account_and_payment_roles(
    tools: InvestigatorTools, tables: dict[str, pd.DataFrame]
) -> None:
    named, linked = SHARED_ACCOUNT_VENDORS

    data = tools.call("get_vendor_relationships", {"vendor_id": named, "limit": 50}).data

    (shared,) = [
        s for s in data["shared_identifiers"]["items"] if s["identifier_type"] == "bank_account"
    ]
    assert shared["other_vendor_ids"] == [linked]
    assert shared["identifier_ref"].startswith("bank_account#")
    (risk,) = [
        r for r in data["relationship_risks"]["items"] if r["basis"] == "shared_bank_account"
    ]
    assert risk["vendor_ids"] == list(SHARED_ACCOUNT_VENDORS)
    assert risk["components"][0]["component"] == "shared_bank_account"
    assert "not in itself evidence of wrongdoing" in data["note"]
    payments = tables["payments"][tables["payments"]["vendor_id"] == named]
    approvals = payments.groupby("approver_id").size().to_dict()
    roles = data["payment_roles"]["items"]
    assert {r["employee_id"]: r["payment_count"] for r in roles if r["role"] == "approver"} == (
        approvals
    )


def test_vendor_relationship_lists_are_limited(tools: InvestigatorTools) -> None:
    data = tools.call(
        "get_vendor_relationships", {"vendor_id": SHARED_ACCOUNT_VENDORS[0], "limit": 1}
    ).data

    roles = data["payment_roles"]
    assert len(roles["items"]) == 1
    assert roles["truncated"] is (roles["total"] > 1)


def test_long_text_is_cut(
    monkeypatch: pytest.MonkeyPatch, tools: InvestigatorTools, findings: tuple[Finding, ...]
) -> None:
    monkeypatch.setattr(tools_module, "MAX_TEXT_LENGTH", 40)

    data = tools.call("get_finding", {"finding_id": findings[0].finding_id}).data

    assert len(data["description"]) == 40
    assert data["description"].endswith(tools_module.TRUNCATION_MARK)


def test_oversized_results_are_refused(
    monkeypatch: pytest.MonkeyPatch, tools: InvestigatorTools, findings: tuple[Finding, ...]
) -> None:
    monkeypatch.setattr(tools_module, "MAX_RESULT_BYTES", 100)

    with pytest.raises(ToolResultTooLargeError, match="100-byte limit"):
        tools.call("get_finding", {"finding_id": findings[0].finding_id})


def test_every_result_is_json_and_within_the_size_limit(
    tools: InvestigatorTools, findings: tuple[Finding, ...]
) -> None:
    for text in every_result(tools, findings):
        payload = json.loads(text)
        assert set(payload) == {"tool", "arguments", "data"}
        assert len(text.encode()) <= tools_module.MAX_RESULT_BYTES


# --- Identifier masking ---------------------------------------------------------------


def test_bank_accounts_and_tax_ids_never_appear_in_results(
    tools: InvestigatorTools, findings: tuple[Finding, ...], tables: dict[str, pd.DataFrame]
) -> None:
    vendors = tables["vendors"]
    identifiers = set(vendors["bank_account"].dropna()) | set(vendors["tax_id"].dropna())
    texts = list(every_result(tools, findings))
    for vendor_id in SHARED_ACCOUNT_VENDORS:
        texts.append(tools.call("get_vendor_details", {"vendor_id": vendor_id}).to_json())
        texts.append(
            tools.call("get_vendor_relationships", {"vendor_id": vendor_id, "limit": 50}).to_json()
        )
    text = "\n".join(texts)

    assert not [value for value in identifiers if value in text]


def test_shared_identifiers_get_the_same_reference(tools: InvestigatorTools) -> None:
    first, second = (
        tools.call("get_vendor_details", {"vendor_id": v}).data for v in SHARED_ACCOUNT_VENDORS
    )

    assert first["bank_account"] == second["bank_account"]
    assert first["tax_id"]["ref"] != second["tax_id"]["ref"]


def test_masking_redacts_raw_and_normalised_spellings() -> None:
    mask = IdentifierMask("d", [{"bank_account": " 1234-5678 ", "tax_id": None}])
    reference = mask.reference(tools_module.IdentifierType.BANK_ACCOUNT, "12345678")

    assert mask.redact("paid to 1234-5678 and 12345678") == f"paid to {reference} and {reference}"
    assert mask.masked(tools_module.IdentifierType.TAX_ID, None) is None
    assert IdentifierMask("d", []).redact("no identifiers") == "no identifiers"


def test_unsupported_result_values_are_an_error() -> None:
    with pytest.raises(TypeError, match="cannot contain object"):
        tools_module._json_ready({"value": object()}, IdentifierMask("d", []))


def test_refusals_are_tool_request_errors(tools: InvestigatorTools) -> None:
    for call in (
        lambda: tools.call("run_sql"),
        lambda: tools.call("get_finding", {"finding_id": "F 1"}),
        lambda: tools.call("get_finding", {"finding_id": "F-unknown"}),
    ):
        with pytest.raises(ToolRequestError):
            call()


def test_missing_arguments_are_treated_as_empty_and_rejected(tools: InvestigatorTools) -> None:
    with pytest.raises(InvalidToolArgumentsError) as excinfo:
        tools.call("get_finding")

    assert excinfo.value.details[0]["field"] == "finding_id"
