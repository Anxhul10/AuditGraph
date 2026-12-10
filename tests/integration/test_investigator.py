"""Mocked integration tests for the AI investigator and its evidence-backed reports.

A scripted fake LLM stands in for the provider; everything else (tools, verifier,
report) runs for real on a generated dataset.
"""

import json
import re
from collections.abc import Callable, Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.agents import report as report_module
from src.agents.claims import InvestigatorResponse
from src.agents.investigator import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    InvestigationStatus,
    Investigator,
    build_user_prompt,
    parse_response,
)
from src.agents.llm import LLMProviderError, LLMResponseError
from src.agents.report import EvidenceContext, ReportIntegrityError, build_report
from src.agents.tools import InvestigatorTools, OutOfScopeError
from src.agents.verifier import ClaimVerifier
from src.api.routes.audit import SIZE_SETTINGS
from src.api.schemas.audit import DatasetSize
from src.audit.engine import run_audit
from src.audit.models import VERDICT_PATTERN, Finding, SourceTable
from src.config import load_rules
from src.generate.generator import GeneratorConfig, generate_dataset
from src.ingestion.validation import detector_tables_from
from src.storage.analytical_db import AnalyticalDatabase

SEED = 7


class FakeLLM:
    """Replies with scripted text (or raises), and records every prompt it receives."""

    provider = "fake"
    model = "fake-model-1"

    def __init__(self, reply: str | Callable[[str], str] | Exception) -> None:
        self.reply = reply
        self.prompts: list[tuple[str, str]] = []

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        self.prompts.append((system_prompt, user_prompt))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply(user_prompt) if callable(self.reply) else self.reply


@pytest.fixture(scope="module")
def tables() -> dict[str, pd.DataFrame]:
    dataset = generate_dataset(GeneratorConfig(seed=SEED, **SIZE_SETTINGS[DatasetSize.SMALL]))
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


@pytest.fixture(scope="module")
def split(findings: tuple[Finding, ...]) -> Finding:
    return next(f for f in findings if f.rule_id == "split_payments")


def investigator(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], llm: FakeLLM
) -> Investigator:
    return Investigator(
        InvestigatorTools(database, findings), ClaimVerifier(database, findings), llm
    )


def good_reply(finding: Finding, **overrides: Any) -> dict[str, Any]:
    """A reply a well-behaved model could give, built from the stored finding."""
    payments = [e for e in finding.evidence if e.source_table is SourceTable.PAYMENTS]
    first, second = payments[0], payments[1]
    amount = first.value_of("amount")
    combined = finding.metric("combined_amount")
    return {
        "finding_id": finding.finding_id,
        "claims": [
            {
                "claim_id": "C1",
                "claim_type": "record_fact",
                "statement": f"Payment {first.source_record_id} was INR {amount}.",
                "evidence_ids": [first.evidence_id],
                "numerical_values": [
                    {
                        "name": "payment_amount",
                        "value": str(amount),
                        "unit": "INR",
                        "source_record_id": first.source_record_id,
                        "source_field": "amount",
                    }
                ],
                "explanation": "Each part is below the approval limit.",
            },
            {
                "claim_id": "C2",
                "claim_type": "calculation",
                "statement": f"Together the payments total INR {combined}.",
                "transaction_ids": [first.source_record_id, second.source_record_id],
                "numerical_values": [
                    {"name": "combined_amount", "value": str(combined), "unit": "INR"}
                ],
                "explanation": "The total exceeds the approval limit.",
            },
            {
                "claim_id": "C3",
                "claim_type": "record_fact",
                "statement": f"Payment {first.source_record_id} was INR 1.00.",
                "evidence_ids": [first.evidence_id],
                "numerical_values": [
                    {
                        "name": "payment_amount",
                        "value": "1.00",
                        "unit": "INR",
                        "source_record_id": first.source_record_id,
                        "source_field": "amount",
                    }
                ],
                "explanation": "A wrong figure the verifier must reject.",
            },
            {
                "claim_id": "C4",
                "claim_type": "relationship",
                "statement": "The vendor uses the same approver for every split.",
                "explanation": "An unsupported claim citing nothing.",
            },
            {
                "claim_id": "C5",
                "claim_type": "interpretation",
                "statement": "Splitting may have been used to stay below the approval limit.",
                "explanation": "Instalments would also explain it.",
            },
        ],
        "recommended_action": "review_approval_records",
        "recommendation_rationale": "Confirm whether instalments were agreed in advance.",
    } | overrides


def run(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], finding: Finding, reply: Any
) -> Any:
    llm = FakeLLM(reply if isinstance(reply, Exception | str) else json.dumps(reply))
    return investigator(database, findings, llm).investigate(finding.finding_id, finding), llm


# --- Workflow -------------------------------------------------------------------------


def test_completed_investigation_reports_only_verified_facts(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    result, _ = run(database, findings, split, good_reply(split))

    assert result.status is InvestigationStatus.COMPLETED
    assert (result.provider, result.model, result.prompt_version) == (
        "fake",
        "fake-model-1",
        PROMPT_VERSION,
    )
    report = result.report
    assert [f.claim_id for f in report.verified_facts] == ["C1", "C2"]
    assert {c.claim_id for c in report.rejected_claims} == {"C3", "C4"}
    unsupported = {c.claim_id: c.unsupported for c in report.rejected_claims}
    assert unsupported == {"C3": False, "C4": True}
    assert [s.claim_id for s in report.ai_interpretation if s.source == "interpretation"] == ["C5"]
    assert report.recommendation.accepted_by_verifier
    assert report.recommendation.human_decision.startswith("Pending")


def test_tools_supply_the_context_and_the_model_gets_no_tools_or_sql(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    result, llm = run(database, findings, split, good_reply(split))

    assert [call.tool for call in result.tool_calls][:3] == [
        "get_finding",
        "get_finding_evidence",
        "get_related_transactions",
    ]
    assert {"get_vendor_details", "get_vendor_relationships"} <= {c.tool for c in result.tool_calls}
    ((system, user),) = llm.prompts
    assert system == SYSTEM_PROMPT
    payload = json.loads(user)
    assert set(payload) == {"instructions", "tool_results", "response_json_schema"}
    assert "SELECT" not in user


def test_prompt_never_contains_raw_bank_accounts_or_ground_truth(
    database: AnalyticalDatabase,
    findings: tuple[Finding, ...],
    split: Finding,
    tables: dict[str, pd.DataFrame],
) -> None:
    _, llm = run(database, findings, split, good_reply(split))
    prompt = llm.prompts[0][1]

    for value in set(tables["vendors"]["bank_account"]) | set(tables["vendors"]["tax_id"].dropna()):
        assert value not in prompt
    for key in ("scenario_id", "anomaly_type", "ground_truth", "injected"):
        assert key not in prompt


def test_unknown_or_out_of_scope_findings_are_refused_before_any_model_call(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    llm = FakeLLM("{}")
    scoped = Investigator(
        InvestigatorTools(database, [findings[0]]), ClaimVerifier(database, [findings[0]]), llm
    )

    with pytest.raises(OutOfScopeError):
        scoped.investigate(split.finding_id, split)
    with pytest.raises(ValueError, match="does not match"):
        scoped.investigate(findings[0].finding_id, split)
    assert llm.prompts == []


# --- Provider errors and malformed replies --------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        LLMProviderError("the groq API rate limit was reached (HTTP 429); try again later", 429),
        LLMResponseError("the groq reply was cut off at the token limit"),
    ],
)
def test_provider_errors_produce_a_failed_result(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding, error: Exception
) -> None:
    result, _ = run(database, findings, split, error)

    assert result.status is InvestigationStatus.PROVIDER_ERROR
    assert result.error == str(error)
    assert result.response is result.verification is result.report is None
    assert result.tool_calls


MALFORMED: list[tuple[str, Callable[[Finding], Any], str]] = [
    ("not-json", lambda f: "Here are my findings: ...", "not JSON"),
    ("json-array", lambda f: "[1, 2]", "not a JSON object"),
    (
        "missing-claims",
        lambda f: {k: v for k, v in good_reply(f).items() if k != "claims"},
        "claims",
    ),
    (
        "unknown-action",
        lambda f: good_reply(f, recommended_action="confirm_fraud"),
        "recommended_action",
    ),
    (
        "self-approval",
        lambda f: good_reply(f, verification_status="verified"),
        "verification_status",
    ),
    (
        "review-decision",
        lambda f: good_reply(f, review_decision="confirmed_concern"),
        "review_decision",
    ),
    ("close-case", lambda f: good_reply(f, close_case=True), "close_case"),
    (
        "other-finding",
        lambda f: good_reply(f, finding_id="F-split_payments-0000000000000000"),
        "is about",
    ),
    (
        "accusation",
        lambda f: good_reply(f, recommendation_rationale="The approver committed fraud."),
        "accuse",
    ),
    (
        "self-declared-support",
        lambda f: good_reply(f, claims=[good_reply(f)["claims"][0] | {"support_status": "cited"}]),
        "support_status",
    ),
]


@pytest.mark.parametrize(
    ("make_reply", "message"),
    [(m, msg) for _, m, msg in MALFORMED],
    ids=[name for name, _, _ in MALFORMED],
)
def test_malformed_replies_are_not_used(
    database: AnalyticalDatabase,
    findings: tuple[Finding, ...],
    split: Finding,
    make_reply: Callable[[Finding], Any],
    message: str,
) -> None:
    reply = make_reply(split)
    result, _ = run(
        database, findings, split, reply if isinstance(reply, str) else json.dumps(reply)
    )

    assert result.status is InvestigationStatus.MALFORMED_RESPONSE
    assert message in result.error
    assert result.response is result.verification is result.report is None
    assert result.reply_excerpt is not None


def test_reply_excerpts_are_bounded(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    result, _ = run(database, findings, split, "x" * 50_000)

    assert len(result.reply_excerpt) == 2_000


def test_parse_response_accepts_only_the_requested_finding(split: Finding) -> None:
    response, problem = parse_response(json.dumps(good_reply(split)), split.finding_id)

    assert problem is None and isinstance(response, InvestigatorResponse)
    assert parse_response(json.dumps(good_reply(split)), "F-other-0000000000000000")[0] is None


def test_oversized_context_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    database: AnalyticalDatabase,
    findings: tuple[Finding, ...],
    split: Finding,
) -> None:
    monkeypatch.setattr("src.agents.investigator.MAX_PROMPT_CHARACTERS", 100)
    tools = InvestigatorTools(database, findings)

    with pytest.raises(ValueError, match="exceeds 100 characters"):
        build_user_prompt((tools.call("get_finding", {"finding_id": split.finding_id}),))


# --- The model cannot approve its own finding -----------------------------------------


def test_investigation_has_no_way_to_record_a_decision() -> None:
    public = {name for name in dir(Investigator) if not name.startswith("_")}

    assert public == {"investigate"}


def test_report_leaves_the_decision_to_a_human(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    result, _ = run(
        database,
        findings,
        split,
        good_reply(split, recommended_action="no_further_action_suggested"),
    )

    assert result.report.recommendation.suggested_action == "no_further_action_suggested"
    assert "human reviewer" in result.report.recommendation.human_decision
    assert "human reviewer" in result.report.to_markdown().split("## Recommended human review")[1]


# --- Reports --------------------------------------------------------------------------


def test_reports_are_reproducible(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    first, _ = run(database, findings, split, good_reply(split))
    second, _ = run(database, findings, split, good_reply(split))

    assert first.report.to_json() == second.report.to_json()
    assert first.report.to_markdown() == second.report.to_markdown()
    assert first.report.report_id == second.report.report_id
    assert first.report.report_id.startswith("RPT-")


def test_different_ai_output_gives_a_different_report_id(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    first, _ = run(database, findings, split, good_reply(split))
    second, _ = run(
        database, findings, split, good_reply(split, recommendation_rationale="Another reason.")
    )

    assert first.report.report_id != second.report.report_id


def test_report_contains_every_required_section(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    result, _ = run(database, findings, split, good_reply(split))
    report = result.report
    markdown = report.to_markdown()

    assert report.finding.finding_id == split.finding_id
    assert {e.evidence_id for e in report.evidence_references} == {
        e.evidence_id for e in split.evidence
    }
    assert {t.table for t in report.related_transactions} >= {"invoices", "payments"}
    assert any(t.referenced_by_finding for t in report.related_transactions)
    for heading in (
        "## Finding",
        "## Verified facts",
        "## Evidence references",
        "## Related transactions",
        "## Risk indicators",
        "## AI interpretation (unverified)",
        "## Rejected or unsupported claims",
        "## Recommended human review action",
    ):
        assert heading in markdown
    assert "UNSUPPORTED (cites nothing)" in markdown
    assert "**C4** [UNSUPPORTED" in markdown and "**C3** [REJECTED]" in markdown
    assert json.loads(report.to_json())["provenance"]["verified_by"] == "deterministic_verifier"


def test_every_verified_fact_lists_its_supporting_records(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    result, _ = run(database, findings, split, good_reply(split))

    for fact in result.report.verified_facts:
        assert fact.supporting_evidence or fact.supporting_transactions
        assert fact.checks_passed
    c1, c2 = result.report.verified_facts
    assert c1.values[0].source.endswith(".amount")
    assert c2.values[0].source == f"metric combined_amount of {split.finding_id}"


def test_facts_and_ai_interpretation_are_kept_apart(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    result, _ = run(database, findings, split, good_reply(split))
    markdown = result.report.to_markdown()
    facts = markdown.split("## Verified facts")[1].split("## Evidence references")[0]
    ai = markdown.split("## AI interpretation (unverified)")[1].split("## Rejected")[0]

    assert "Splitting may have been used" not in facts
    assert "Splitting may have been used" in ai
    assert "Each part is below the approval limit" in ai  # explanations are AI text
    assert "Each part is below the approval limit" not in facts


def test_reports_never_call_an_anomaly_confirmed_fraud(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    result, _ = run(database, findings, split, good_reply(split))

    for text in (result.report.to_json(), result.report.to_markdown()):
        assert not VERDICT_PATTERN.search(text)
    assert "not a determination of fraud" in result.report.disclaimer


def test_report_refuses_a_confirmed_fraud_wording(
    monkeypatch: pytest.MonkeyPatch,
    database: AnalyticalDatabase,
    findings: tuple[Finding, ...],
    split: Finding,
) -> None:
    monkeypatch.setattr(report_module, "DISCLAIMER", "This is confirmed fraud.")

    with pytest.raises(ReportIntegrityError, match="confirmed fraud"):
        run(database, findings, split, good_reply(split))


def test_model_text_cannot_inject_markdown(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    reply = good_reply(split)
    reply["claims"][4]["statement"] = "See [the details](https://evil.example) or <img src=x>."
    result, _ = run(database, findings, split, reply)

    markdown = result.report.to_markdown()
    assert not re.search(r"(?<!\\)\[the details", markdown)
    assert not re.search(r"(?<!\\)<img", markdown)
    assert r"\[the details\]" in markdown and r"\<img" in markdown


def test_report_with_no_verified_claims_says_so(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    reply = good_reply(split)
    reply["claims"] = reply["claims"][2:]
    result, _ = run(database, findings, split, reply)

    assert result.report.verified_facts == ()
    assert "No claim could be verified" in result.report.to_markdown()


def test_build_report_refuses_inconsistent_inputs(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    result, _ = run(database, findings, split, good_reply(split))
    other = next(f for f in findings if f.finding_id != split.finding_id)
    arguments = {
        "context": EvidenceContext(related_transactions={}, vendor_relationships=()),
        "response": result.response,
        "verification": result.verification,
        "provider": "fake",
        "model": "m",
        "prompt_version": "v",
    }

    with pytest.raises(ReportIntegrityError, match="disagree"):
        build_report(finding=other, **arguments)


def test_build_report_refuses_a_verified_fact_without_evidence(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    result, _ = run(database, findings, split, good_reply(split))
    claims = list(result.response.claims)
    claims[0] = claims[0].model_copy(update={"evidence_ids": [], "transaction_ids": []})
    stripped = result.response.model_copy(update={"claims": claims})
    arguments = {
        "finding": split,
        "context": EvidenceContext(related_transactions={}, vendor_relationships=()),
        "verification": result.verification,
        "provider": "fake",
        "model": "m",
        "prompt_version": "v",
    }

    with pytest.raises(ReportIntegrityError, match="cites no evidence"):
        build_report(response=stripped, **arguments)
    foreign = result.response.model_copy(
        update={
            "claims": [claims[0].model_copy(update={"evidence_ids": ["E-0123456789abcdef"]})]
            + claims[1:]
        }
    )
    with pytest.raises(ReportIntegrityError, match="outside the finding"):
        build_report(response=foreign, **arguments)


def test_report_without_related_records_or_risks_says_so(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    result, _ = run(database, findings, split, good_reply(split))
    bare = build_report(
        finding=split,
        context=EvidenceContext(
            related_transactions={
                "payments": {
                    "items": [
                        {
                            "payment_id": "PAY1",
                            "referenced_by_finding": False,
                            "amount": str(Decimal("1.00")),
                        }
                    ],
                    "truncated": True,
                }
            },
            vendor_relationships=(),
        ),
        response=result.response,
        verification=result.verification,
        provider="fake",
        model="m",
        prompt_version="v",
    )
    markdown = bare.to_markdown()

    assert bare.related_transactions_truncated
    assert "More related transactions exist" in markdown
    assert "No vendor relationship indicators" in markdown
    assert "(linked record)" in markdown


def test_rejected_recommendation_lists_the_verifier_issues(
    database: AnalyticalDatabase, findings: tuple[Finding, ...]
) -> None:
    benford = next(f for f in findings if f.rule_id == "benford")
    reply = {
        "finding_id": benford.finding_id,
        "claims": [
            {
                "claim_id": "C1",
                "claim_type": "interpretation",
                "statement": "The digit pattern looks unusual for this vendor.",
                "explanation": "It may reflect pricing policy.",
            }
        ],
        "recommended_action": "compare_with_purchase_order",
        "recommendation_rationale": "Compare the amounts with the orders.",
    }

    result, _ = run(database, findings, benford, reply)

    assert not result.report.recommendation.accepted_by_verifier
    assert result.report.recommendation.verifier_issues[0].startswith("action_not_applicable")
    assert "Accepted by the verifier: no" in result.report.to_markdown()


def test_risk_indicators_come_from_the_relationship_tool(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Finding
) -> None:
    # V000064 shares a bank account with V000065 in the seed-7 dataset.
    from tests.integration.test_investigator_tools import vendor_finding

    vendor = vendor_finding(split.dataset_id, "V000064", "Sahyadri Facility Services Industries")
    tools = InvestigatorTools(database, [*findings, vendor])
    relationships = tools.call("get_vendor_relationships", {"vendor_id": "V000064"}).data
    result, _ = run(database, findings, split, good_reply(split))

    report = build_report(
        finding=split,
        context=EvidenceContext(related_transactions={}, vendor_relationships=(relationships,)),
        response=result.response,
        verification=result.verification,
        provider="fake",
        model="m",
        prompt_version="v",
    )

    (indicator,) = [r for r in report.risk_indicators if r.basis == "shared_bank_account"]
    assert indicator.vendor_ids == ("V000064", "V000065")
    assert "shared_bank_account" in indicator.contributing
    markdown = report.to_markdown()
    assert "not evidence of wrongdoing" in markdown.split("## Risk indicators")[1]
    assert "bank_account#" in indicator.relationship_id
