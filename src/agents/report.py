"""Evidence-backed investigation reports, as JSON and Markdown.

``build_report`` is a pure function of its inputs - the stored finding, the read-only
tool data the investigator saw, the investigator's response and the verifier's report -
so the same inputs always give the same report, byte for byte. ``report_id`` is a digest
of those inputs, and the report holds no timestamps (the stored investigation record
says when it ran).

What goes where:

* **Verified facts** are only claims the deterministic verifier verified. Each lists
  the evidence and transactions that support it; a fact without verified support cannot
  be built (``ReportIntegrityError``).
* **AI interpretation** holds everything the model wrote that is not a checked fact:
  interpretation claims, the explanation given for each claim, and the recommendation
  rationale. It is labelled as unverified AI output.
* **Rejected or unsupported claims** list every claim the verifier rejected, with the
  verifier's reasons, plus whether the claim already cited nothing (``unsupported``).
* **Recommended review action** is the AI's suggestion and whether the verifier accepted
  it; the decision is always left to a human reviewer.

Nothing in a report calls an anomaly confirmed fraud; the rendered output is checked.
"""

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict

from src.agents.claims import Claim, InvestigatorResponse
from src.agents.verifier import ClaimVerdict, VerificationReport
from src.audit.models import VERDICT_PATTERN, Finding

REPORT_VERSION: Final = "1"
DISCLAIMER: Final = (
    "This report describes an anomaly raised by a deterministic audit rule. It is not a "
    "determination of fraud or wrongdoing. Verified facts are backed by stored records; "
    "AI interpretation is unverified. A human reviewer makes every decision."
)
HUMAN_DECISION: Final = "Pending: a human reviewer decides what happens next."


class ReportIntegrityError(ValueError):
    """The inputs would produce a report that breaks its own guarantees."""


class _Section(BaseModel):
    model_config = ConfigDict(frozen=True)


class FindingSection(_Section):
    finding_id: str
    dataset_id: str
    rule_id: str
    severity: str
    risk_score: float
    title: str
    description: str


class EvidenceReference(_Section):
    evidence_id: str
    source_table: str
    source_record_id: str
    explanation: str


class ReportValue(_Section):
    name: str
    value: str
    unit: str
    source: str | None


class VerifiedFact(_Section):
    claim_id: str
    claim_type: str
    statement: str
    supporting_evidence: tuple[EvidenceReference, ...]
    supporting_transactions: tuple[str, ...]
    values: tuple[ReportValue, ...]
    checks_passed: tuple[str, ...]


class RelatedTransaction(_Section):
    table: str
    record_id: str
    referenced_by_finding: bool
    fields: dict[str, Any]


class RiskIndicator(_Section):
    relationship_id: str
    basis: str
    vendor_ids: tuple[str, ...]
    risk_level: str
    contributing: tuple[str, ...]
    explanations: tuple[str, ...]


class AIStatement(_Section):
    source: Literal["interpretation", "claim_explanation", "recommendation_rationale"]
    claim_id: str | None
    text: str


class RejectedClaim(_Section):
    claim_id: str
    claim_type: str
    statement: str
    unsupported: bool
    reasons: tuple[str, ...]


class RecommendationSection(_Section):
    suggested_action: str
    accepted_by_verifier: bool
    verifier_issues: tuple[str, ...]
    human_decision: str = HUMAN_DECISION


class Provenance(_Section):
    provider: str
    model: str
    prompt_version: str
    generated_by: Literal["ai_investigator"] = "ai_investigator"
    verified_by: Literal["deterministic_verifier"] = "deterministic_verifier"


class InvestigationReport(_Section):
    report_version: str
    report_id: str
    finding: FindingSection
    verified_facts: tuple[VerifiedFact, ...]
    evidence_references: tuple[EvidenceReference, ...]
    related_transactions: tuple[RelatedTransaction, ...]
    related_transactions_truncated: bool
    risk_indicators: tuple[RiskIndicator, ...]
    ai_interpretation: tuple[AIStatement, ...]
    rejected_claims: tuple[RejectedClaim, ...]
    recommendation: RecommendationSection
    provenance: Provenance
    disclaimer: str = DISCLAIMER

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    def to_markdown(self) -> str:
        return render_markdown(self)


@dataclass(frozen=True)
class EvidenceContext:
    """Read-only tool data the investigator saw (JSON-ready, identifiers masked)."""

    related_transactions: Mapping[str, Any]
    vendor_relationships: Sequence[Mapping[str, Any]]


# --- Building -------------------------------------------------------------------------


def _digest(*parts: object) -> str:
    canonical = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def _evidence_reference(finding: Finding, evidence_id: str) -> EvidenceReference:
    item = next(e for e in finding.evidence if e.evidence_id == evidence_id)
    return EvidenceReference(
        evidence_id=item.evidence_id,
        source_table=item.source_table.value,
        source_record_id=item.source_record_id,
        explanation=item.explanation,
    )


def _verified_fact(finding: Finding, claim: Claim, verdict: ClaimVerdict) -> VerifiedFact:
    if not claim.evidence_ids and not claim.transaction_ids:
        raise ReportIntegrityError(f"verified claim {claim.claim_id} cites no evidence")
    known = {e.evidence_id for e in finding.evidence}
    unknown = sorted(set(claim.evidence_ids) - known)
    if unknown:
        raise ReportIntegrityError(
            f"verified claim {claim.claim_id} cites evidence outside the finding: {unknown}"
        )
    return VerifiedFact(
        claim_id=claim.claim_id,
        claim_type=claim.claim_type.value,
        statement=claim.statement,
        supporting_evidence=tuple(_evidence_reference(finding, e) for e in claim.evidence_ids),
        supporting_transactions=tuple(claim.transaction_ids),
        values=tuple(
            ReportValue(
                name=value.name,
                value=str(value.value),
                unit=value.unit.value,
                source=(
                    f"{value.source_record_id}.{value.source_field}"
                    if value.source_record_id
                    else f"metric {value.name} of {finding.finding_id}"
                ),
            )
            for value in claim.numerical_values
        ),
        checks_passed=verdict.checks_passed,
    )


def _related_transactions(data: Mapping[str, Any]) -> tuple[tuple[RelatedTransaction, ...], bool]:
    rows: list[RelatedTransaction] = []
    truncated = False
    for table, id_field in (
        ("purchase_orders", "po_id"),
        ("invoices", "invoice_id"),
        ("payments", "payment_id"),
    ):
        section = data.get(table, {"items": [], "truncated": False})
        truncated = truncated or bool(section["truncated"])
        for item in section["items"]:
            rows.append(
                RelatedTransaction(
                    table=table,
                    record_id=item[id_field],
                    referenced_by_finding=bool(item["referenced_by_finding"]),
                    fields={
                        k: v
                        for k, v in sorted(item.items())
                        if k not in (id_field, "referenced_by_finding")
                    },
                )
            )
    return tuple(rows), truncated


def _risk_indicators(relationships: Iterable[Mapping[str, Any]]) -> tuple[RiskIndicator, ...]:
    by_id: dict[str, RiskIndicator] = {}
    for data in relationships:
        for risk in data["relationship_risks"]["items"]:
            by_id[risk["relationship_id"]] = RiskIndicator(
                relationship_id=risk["relationship_id"],
                basis=risk["basis"],
                vendor_ids=tuple(risk["vendor_ids"]),
                risk_level=risk["risk_level"],
                contributing=tuple(c["component"] for c in risk["components"] if c["contributes"]),
                explanations=tuple(c["explanation"] for c in risk["components"]),
            )
    return tuple(by_id[key] for key in sorted(by_id))


def _ai_statements(
    response: InvestigatorResponse, verification: VerificationReport
) -> tuple[AIStatement, ...]:
    statements = [
        AIStatement(source="interpretation", claim_id=v.claim_id, text=v.statement)
        for v in verification.not_verifiable_claims
    ]
    statements += [
        AIStatement(source="claim_explanation", claim_id=c.claim_id, text=c.explanation)
        for c in response.claims
    ]
    statements.append(
        AIStatement(
            source="recommendation_rationale",
            claim_id=None,
            text=response.recommendation_rationale,
        )
    )
    return tuple(statements)


def build_report(
    *,
    finding: Finding,
    context: EvidenceContext,
    response: InvestigatorResponse,
    verification: VerificationReport,
    provider: str,
    model: str,
    prompt_version: str,
) -> InvestigationReport:
    """Assemble the report. Raises ``ReportIntegrityError`` for inconsistent inputs."""
    if response.finding_id != finding.finding_id or verification.finding_id != finding.finding_id:
        raise ReportIntegrityError("the response, verification and finding disagree")
    claims = {claim.claim_id: claim for claim in response.claims}
    verified = [
        _verified_fact(finding, claims[v.claim_id], v) for v in verification.verified_claims
    ]
    rejected = [
        RejectedClaim(
            claim_id=v.claim_id,
            claim_type=v.claim_type.value,
            statement=v.statement,
            unsupported=claims[v.claim_id].support_status.value == "unsupported",
            reasons=tuple(f"{i.reason.value}: {i.message}" for i in v.issues),
        )
        for v in verification.rejected_claims
    ]
    transactions, truncated = _related_transactions(context.related_transactions)
    recommendation = verification.recommendation
    report = InvestigationReport(
        report_version=REPORT_VERSION,
        report_id="RPT-"
        + _digest(
            REPORT_VERSION,
            finding.model_dump(mode="json"),
            context.related_transactions,
            list(context.vendor_relationships),
            response.model_dump(mode="json", exclude_computed_fields=True),
            verification.model_dump(mode="json"),
            provider,
            model,
            prompt_version,
        ),
        finding=FindingSection(
            finding_id=finding.finding_id,
            dataset_id=finding.dataset_id,
            rule_id=finding.rule_id,
            severity=finding.severity.value,
            risk_score=finding.risk_score,
            title=finding.title,
            description=finding.description,
        ),
        verified_facts=tuple(verified),
        evidence_references=tuple(
            _evidence_reference(finding, e.evidence_id) for e in finding.evidence
        ),
        related_transactions=transactions,
        related_transactions_truncated=truncated,
        risk_indicators=_risk_indicators(context.vendor_relationships),
        ai_interpretation=_ai_statements(response, verification),
        rejected_claims=tuple(rejected),
        recommendation=RecommendationSection(
            suggested_action=recommendation.action.value,
            accepted_by_verifier=recommendation.accepted,
            verifier_issues=tuple(f"{i.reason.value}: {i.message}" for i in recommendation.issues),
        ),
        provenance=Provenance(provider=provider, model=model, prompt_version=prompt_version),
    )
    for text in (report.to_json(), report.to_markdown()):
        if VERDICT_PATTERN.search(text):
            raise ReportIntegrityError("a report must never present an anomaly as confirmed fraud")
    return report


# --- Markdown -------------------------------------------------------------------------

_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]<>#|~])")


def _md(text: object) -> str:
    """Escape text so model output cannot add links, HTML, tables or headings."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", " ".join(str(text).split()))


def _code(text: object) -> str:
    return "`" + str(text).replace("`", "'") + "`"


def render_markdown(report: InvestigationReport) -> str:
    f = report.finding
    lines = [
        f"# Investigation report: {_md(f.title)}",
        "",
        f"> {DISCLAIMER}",
        "",
        "## Finding",
        "",
        f"- Finding: {_code(f.finding_id)}",
        f"- Rule: {_code(f.rule_id)}",
        f"- Dataset: {_code(f.dataset_id)}",
        f"- Severity: {f.severity} (risk score {f.risk_score:.2f})",
        f"- Description: {_md(f.description)}",
        "",
        "## Verified facts",
        "",
        "Each fact below was checked by the deterministic verifier against stored records.",
        "",
    ]
    if not report.verified_facts:
        lines += ["_No claim could be verified. Rely on the evidence below._", ""]
    for fact in report.verified_facts:
        lines.append(f"- **{fact.claim_id}** ({fact.claim_type}): {_md(fact.statement)}")
        support = [_code(e.evidence_id) for e in fact.supporting_evidence]
        support += [_code(t) for t in fact.supporting_transactions]
        lines.append(f"  - Supported by: {', '.join(support)}")
        for value in fact.values:
            lines.append(
                f"  - {_code(value.name)} = {value.value} {value.unit} (from {_md(value.source)})"
            )
    lines += ["", "## Evidence references", ""]
    for evidence in report.evidence_references:
        location = _code(f"{evidence.source_table}/{evidence.source_record_id}")
        lines.append(f"- {_code(evidence.evidence_id)}: {location} - {_md(evidence.explanation)}")
    lines += ["", "## Related transactions", ""]
    if not report.related_transactions:
        lines.append("_None referenced by or linked to this finding._")
    for row in report.related_transactions:
        marker = "referenced by the finding" if row.referenced_by_finding else "linked record"
        details = ", ".join(f"{k}={_md(v)}" for k, v in row.fields.items())
        lines.append(f"- {_code(row.table + '/' + row.record_id)} ({marker}): {details}")
    if report.related_transactions_truncated:
        lines.append("- _More related transactions exist than are listed._")
    lines += ["", "## Risk indicators", ""]
    if not report.risk_indicators:
        lines.append("_No vendor relationship indicators involve this finding's vendors._")
    for risk in report.risk_indicators:
        contributing = ", ".join(risk.contributing) or "none"
        lines.append(
            f"- {_code(risk.relationship_id)} ({risk.basis}, {risk.risk_level}; contributing: "
            f"{contributing}). Vendors: {', '.join(risk.vendor_ids)}. Indicators are prompts "
            "for review, not evidence of wrongdoing."
        )
        lines += [f"  - {_md(text)}" for text in risk.explanations]
    lines += [
        "",
        "## AI interpretation (unverified)",
        "",
        "Generated by the AI investigator. Not verified and not a finding of fact.",
        "",
    ]
    for statement in report.ai_interpretation:
        label = statement.source.replace("_", " ")
        prefix = f"{statement.claim_id}, {label}" if statement.claim_id else label
        lines.append(f"- _{prefix}_: {_md(statement.text)}")
    lines += ["", "## Rejected or unsupported claims", ""]
    if not report.rejected_claims:
        lines.append("_None._")
    for claim in report.rejected_claims:
        flag = "UNSUPPORTED (cites nothing)" if claim.unsupported else "REJECTED"
        lines.append(
            f"- **{claim.claim_id}** [{flag}] ({claim.claim_type}): {_md(claim.statement)}"
        )
        lines += [f"  - {_md(reason)}" for reason in claim.reasons]
    r = report.recommendation
    lines += [
        "",
        "## Recommended human review action",
        "",
        f"- Suggested by the AI: {_code(r.suggested_action)}",
        f"- Accepted by the verifier: {'yes' if r.accepted_by_verifier else 'no'}",
    ]
    lines += [f"  - {_md(issue)}" for issue in r.verifier_issues]
    lines += [
        f"- Decision: {r.human_decision}",
        "",
        "## Provenance",
        "",
        f"- Report {_code(report.report_id)}, version {report.report_version}",
        f"- Generated by the AI investigator ({_md(report.provenance.provider)}, model "
        f"{_code(report.provenance.model)}, prompt {_code(report.provenance.prompt_version)}); "
        "checked by the deterministic verifier.",
        "",
    ]
    return "\n".join(lines)
