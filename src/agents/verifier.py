"""Deterministic verifier for AI investigator claims.

The verifier checks each claim in an ``InvestigatorResponse`` against stored data - the
findings in scope (as stored in the case) and the analytical database - and sorts claims
into ``verified``, ``rejected`` and ``not_verifiable`` (interpretations). It never reads
anything the investigator produced other than the response itself, and nothing about a
claim's wording counts in its favour: a claim is verified only when every reference and
number in it is backed by a stored record.

Checks, each reported with an explicit ``VerificationReason`` when it fails:

1. The finding exists in scope; otherwise every claim and the recommendation are rejected.
2. Every evidence ID exists in a stored finding...
3. ...and belongs to the referenced finding.
4. Every transaction ID exists and is related to the finding (referenced by it, or one
   purchase order -> invoice -> payment link away; see ``src.agents.records``).
5. Numerical values match the data. A value naming a source record and field must equal
   that field of the record (exactly; money must use unit INR), and the record must be
   cited by the claim. A value without a source must equal the finding's stored metric of
   the same name. Numbers, dates and record IDs written in the statement must be declared
   values, or appear in the cited records.
6. The claim type is compatible with the finding's rule (``RULE_CLAIM_TYPES``) and has
   the citations its type needs: a factual claim cites at least one record, a
   ``relationship`` at least two, and a ``record_fact`` quotes only sourced values.
7. The recommended action is in the allowed set and suits the finding (for example,
   comparing with a purchase order needs a related purchase order).

What is *not* checked: the meaning of the statement's words beyond its references and
numbers (that a relationship claim correctly describes its records, for example), and
the claim's ``explanation`` and the recommendation rationale, which are passed through
labelled as unverified. A verified claim means "every reference and number is backed by
stored data", not "the reasoning is right"; the human reviewer decides.
"""

import re
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict

from src.agents.claims import (
    FACTUAL_CLAIM_TYPES,
    Claim,
    ClaimType,
    InvestigatorResponse,
    NumericValue,
    RecommendedAction,
    ValueUnit,
)
from src.agents.records import (
    TRANSACTION_TABLES,
    RelatedTransactions,
    fetch_records,
    related_transactions,
)
from src.audit.dataset import current_dataset_id
from src.audit.models import EntityType, Finding, Metric, SourceTable, ValueKind
from src.storage.analytical_db import MONEY, TABLES_BY_NAME, AnalyticalDatabase
from src.storage.application_db import ApplicationDatabase

ALL_CLAIM_TYPES: Final = frozenset(ClaimType)
# Claim types that can follow from each rule. Outlier and Benford findings describe one
# payment or one vendor's amount distribution, so a link *between* records
# (``relationship``) is not something they establish.
RULE_CLAIM_TYPES: Final[Mapping[str, frozenset[ClaimType]]] = {
    "duplicate_invoices": ALL_CLAIM_TYPES,
    "split_payments": ALL_CLAIM_TYPES,
    "three_way_mismatch": ALL_CLAIM_TYPES,
    "segregation_of_duties": ALL_CLAIM_TYPES,
    "vendor_outliers": ALL_CLAIM_TYPES - {ClaimType.RELATIONSHIP},
    "benford": ALL_CLAIM_TYPES - {ClaimType.RELATIONSHIP},
}

MONEY_COLUMNS: Final = frozenset(
    (table, column.name)
    for table, definition in TABLES_BY_NAME.items()
    for column in definition.columns
    if column.sql_type == MONEY
)

# Record-ID-like words (letters and digits together), ISO dates, and plain numbers.
_REFERENCE_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_-])(?=[A-Za-z0-9_-]*[0-9])(?=[A-Za-z0-9_-]*[A-Za-z])"
    r"[A-Za-z0-9][A-Za-z0-9_-]*[A-Za-z0-9](?![A-Za-z0-9_-])"
)
_DATE_TOKEN = re.compile(r"(?<![\w-])\d{4}-\d{2}-\d{2}(?![\w-])")
_NUMBER_TOKEN = re.compile(r"(?<![\w.,-])\d[\d,]*(?:\.\d+)?(?![\w])")

VERIFIER_NOTE: Final = (
    "Verified claims have every reference and number backed by stored data. Their wording "
    "and explanations are not verified, and no claim is a determination of fraud: the "
    "reviewer decides."
)


class VerifierContextError(ValueError):
    """The verifier cannot be set up safely for the given data."""


class VerificationReason(StrEnum):
    FINDING_NOT_FOUND = "finding_not_found"
    EVIDENCE_NOT_FOUND = "evidence_not_found"
    EVIDENCE_NOT_IN_FINDING = "evidence_not_in_finding"
    EVIDENCE_RECORD_MISSING = "evidence_record_missing"
    TRANSACTION_NOT_FOUND = "transaction_not_found"
    TRANSACTION_NOT_RELATED = "transaction_not_related"
    TRANSACTION_AMBIGUOUS = "transaction_ambiguous"
    VALUE_SOURCE_NOT_CITED = "value_source_not_cited"
    VALUE_FIELD_UNKNOWN = "value_field_unknown"
    VALUE_NOT_NUMERIC = "value_not_numeric"
    VALUE_UNIT_MISMATCH = "value_unit_mismatch"
    VALUE_MISMATCH = "value_mismatch"
    VALUE_NOT_VERIFIABLE = "value_not_verifiable"
    UNSOURCED_RECORD_VALUE = "unsourced_record_value"
    STATEMENT_REFERENCE_UNSUPPORTED = "statement_reference_unsupported"
    STATEMENT_DATE_UNSUPPORTED = "statement_date_unsupported"
    STATEMENT_NUMBER_UNDECLARED = "statement_number_undeclared"
    NO_CITATIONS = "no_citations"
    TOO_FEW_RECORDS = "too_few_records"
    CLAIM_TYPE_INCOMPATIBLE = "claim_type_incompatible"
    ACTION_NOT_ALLOWED = "action_not_allowed"
    ACTION_NOT_APPLICABLE = "action_not_applicable"
    ACTION_UNSUPPORTED_BY_VERIFIED_CLAIMS = "action_unsupported_by_verified_claims"


class ClaimStatus(StrEnum):
    VERIFIED = "verified"
    REJECTED = "rejected"
    NOT_VERIFIABLE = "not_verifiable"


class _Report(BaseModel):
    model_config = ConfigDict(frozen=True)


class Issue(_Report):
    reason: VerificationReason
    message: str
    reference: str | None = None


class ClaimVerdict(_Report):
    claim_id: str
    claim_type: ClaimType
    status: ClaimStatus
    statement: str
    issues: tuple[Issue, ...]
    checks_passed: tuple[str, ...]
    unverified_explanation: str


class RecommendationVerdict(_Report):
    action: RecommendedAction
    accepted: bool
    issues: tuple[Issue, ...]
    unverified_rationale: str


class VerificationReport(_Report):
    finding_id: str
    dataset_id: str
    verified_claims: tuple[ClaimVerdict, ...]
    rejected_claims: tuple[ClaimVerdict, ...]
    not_verifiable_claims: tuple[ClaimVerdict, ...]
    recommendation: RecommendationVerdict
    verified_by: Literal["deterministic_verifier"] = "deterministic_verifier"
    note: str = VERIFIER_NOTE

    def verdict(self, claim_id: str) -> ClaimVerdict:
        for verdict in self.verified_claims + self.rejected_claims + self.not_verifiable_claims:
            if verdict.claim_id == claim_id:
                return verdict
        raise KeyError(claim_id)


# --- Per-finding context --------------------------------------------------------------


class _FindingContext:
    def __init__(self, finding: Finding, related: RelatedTransactions) -> None:
        self.finding = finding
        self.related = related
        self.evidence = {item.evidence_id: item for item in finding.evidence}
        self.metrics: dict[str, Metric] = {metric.name: metric for metric in finding.metrics}


class _ClaimCheck:
    """Collects issues and passed checks for one claim."""

    def __init__(self) -> None:
        self.issues: list[Issue] = []
        self.checks: list[str] = []
        # (table, record id) -> stored row, for every record the claim cites.
        self.cited: dict[tuple[SourceTable, str], dict[str, Any] | None] = {}

    def fail(self, reason: VerificationReason, message: str, reference: str | None = None) -> None:
        self.issues.append(Issue(reason=reason, message=message, reference=reference))

    def passed(self, description: str, *, since: int) -> None:
        if len(self.issues) == since:
            self.checks.append(description)


def _is_number(value: object) -> bool:
    return isinstance(value, int | float | Decimal) and not isinstance(value, bool)


def _decimal_places(value: Decimal) -> int:
    exponent = value.as_tuple().exponent
    return max(0, -exponent) if isinstance(exponent, int) else 0


def _metric_matches(metric: Metric, claimed: Decimal) -> bool:
    if metric.kind is ValueKind.FLOAT:
        # A rounded float is accepted only if correctly rounded, and never as zero
        # unless the metric is zero (a p-value of 7e-27 is not "0").
        if claimed == 0 and metric.value != 0:
            return False
        stored = Decimal(str(metric.value)).quantize(Decimal(1).scaleb(-_decimal_places(claimed)))
        return stored == claimed
    return Decimal(str(metric.value)) == claimed


METRIC_UNITS: Final[Mapping[ValueUnit, frozenset[ValueKind]]] = {
    ValueUnit.INR: frozenset({ValueKind.DECIMAL}),
    ValueUnit.COUNT: frozenset({ValueKind.INTEGER}),
    ValueUnit.DAYS: frozenset({ValueKind.INTEGER}),
    ValueUnit.PERCENT: frozenset({ValueKind.DECIMAL, ValueKind.FLOAT, ValueKind.INTEGER}),
    ValueUnit.RATIO: frozenset({ValueKind.DECIMAL, ValueKind.FLOAT, ValueKind.INTEGER}),
    ValueUnit.SCORE: frozenset({ValueKind.DECIMAL, ValueKind.FLOAT, ValueKind.INTEGER}),
}

# Recommended actions that only make sense when the finding has something to act on.
ACTION_REQUIREMENTS: Final[Mapping[RecommendedAction, str]] = {
    RecommendedAction.COMPARE_WITH_PURCHASE_ORDER: "a related purchase order",
    RecommendedAction.REVIEW_APPROVAL_RECORDS: "a related payment",
    RecommendedAction.REVIEW_VENDOR_MASTER_DATA: "a vendor named in the finding",
    RecommendedAction.REVIEW_RELATED_FINDINGS: "another finding in scope sharing an entity",
}


# --- Verifier -------------------------------------------------------------------------


class ClaimVerifier:
    """Checks investigator responses against the findings of one investigation."""

    def __init__(
        self,
        database: AnalyticalDatabase,
        findings: Iterable[Finding],
        *,
        allowed_actions: Iterable[RecommendedAction] | None = None,
    ) -> None:
        """Raises ``VerifierContextError`` for unusable data, ``TypeError`` for bad input."""
        self._findings: dict[str, Finding] = {}
        for finding in findings:
            if not isinstance(finding, Finding):
                raise TypeError(f"findings must be Finding objects, got {type(finding).__name__}")
            if finding.finding_id in self._findings:
                raise VerifierContextError(f"finding {finding.finding_id} is repeated")
            self._findings[finding.finding_id] = finding
        if not self._findings:
            raise VerifierContextError("the verifier needs at least one finding")
        unexpected = sorted(set(database.table_names()) - set(TABLES_BY_NAME))
        if unexpected:
            raise VerifierContextError(
                f"the analytical database holds tables the verifier must not read: {unexpected}"
            )
        self._dataset_id = current_dataset_id(database)
        other = sorted({f.dataset_id for f in self._findings.values()} - {self._dataset_id})
        if other:
            raise VerifierContextError(
                f"findings come from {other}, but the analytical database holds {self._dataset_id}"
            )
        self._database = database
        self._allowed_actions = frozenset(
            RecommendedAction
            if allowed_actions is None
            else map(RecommendedAction, allowed_actions)
        )
        self._evidence_owners: dict[str, list[str]] = {}
        for finding in self._findings.values():
            for item in finding.evidence:
                self._evidence_owners.setdefault(item.evidence_id, []).append(finding.finding_id)

    @classmethod
    def for_case(
        cls,
        application_database: ApplicationDatabase,
        case_id: str,
        database: AnalyticalDatabase,
        *,
        allowed_actions: Iterable[RecommendedAction] | None = None,
    ) -> "ClaimVerifier":
        findings = [record.finding for record in application_database.case_findings(case_id)]
        if not findings:
            raise VerifierContextError(f"case {case_id} has no findings to verify against")
        return cls(database, findings, allowed_actions=allowed_actions)

    def verify(self, response: InvestigatorResponse) -> VerificationReport:
        """Check every claim and the recommendation; never modifies stored data.

        The response is validated again first, so objects built without validation
        (``model_construct``) are checked like any other.

        Raises:
            TypeError: if ``response`` is not an ``InvestigatorResponse``.
            pydantic.ValidationError: if it does not satisfy the claim schema.
        """
        if not isinstance(response, InvestigatorResponse):
            raise TypeError(
                f"response must be an InvestigatorResponse, got {type(response).__name__}"
            )
        response = InvestigatorResponse.model_validate(
            response.model_dump(exclude_computed_fields=True)
        )
        finding = self._findings.get(response.finding_id)
        if finding is None:
            return self._finding_not_found(response)

        context = _FindingContext(finding, related_transactions(self._database, finding))
        verdicts = [self._verify_claim(claim, context) for claim in response.claims]
        verified = tuple(v for v in verdicts if v.status is ClaimStatus.VERIFIED)
        return VerificationReport(
            finding_id=finding.finding_id,
            dataset_id=self._dataset_id,
            verified_claims=verified,
            rejected_claims=tuple(v for v in verdicts if v.status is ClaimStatus.REJECTED),
            not_verifiable_claims=tuple(
                v for v in verdicts if v.status is ClaimStatus.NOT_VERIFIABLE
            ),
            recommendation=self._verify_recommendation(response, context, bool(verified)),
        )

    # --- 1. Finding ---------------------------------------------------------------------

    def _finding_not_found(self, response: InvestigatorResponse) -> VerificationReport:
        issue = Issue(
            reason=VerificationReason.FINDING_NOT_FOUND,
            message=f"finding {response.finding_id} is not one of the stored findings in scope",
            reference=response.finding_id,
        )
        return VerificationReport(
            finding_id=response.finding_id,
            dataset_id=self._dataset_id,
            verified_claims=(),
            rejected_claims=tuple(
                ClaimVerdict(
                    claim_id=claim.claim_id,
                    claim_type=claim.claim_type,
                    status=ClaimStatus.REJECTED,
                    statement=claim.statement,
                    issues=(issue,),
                    checks_passed=(),
                    unverified_explanation=claim.explanation,
                )
                for claim in response.claims
            ),
            not_verifiable_claims=(),
            recommendation=RecommendationVerdict(
                action=response.recommended_action,
                accepted=False,
                issues=(issue,),
                unverified_rationale=response.recommendation_rationale,
            ),
        )

    # --- Claims -------------------------------------------------------------------------

    def _verify_claim(self, claim: Claim, context: _FindingContext) -> ClaimVerdict:
        check = _ClaimCheck()
        self._check_evidence(claim, context, check)
        self._check_transactions(claim, context, check)
        self._load_cited_records(check)
        self._check_claim_type(claim, context, check)
        self._check_values(claim, context, check)
        self._check_statement(claim, context, check)

        if check.issues:
            status = ClaimStatus.REJECTED
        elif claim.claim_type is ClaimType.INTERPRETATION:
            status = ClaimStatus.NOT_VERIFIABLE
        else:
            status = ClaimStatus.VERIFIED
        return ClaimVerdict(
            claim_id=claim.claim_id,
            claim_type=claim.claim_type,
            status=status,
            statement=claim.statement,
            issues=tuple(check.issues),
            checks_passed=tuple(check.checks),
            unverified_explanation=claim.explanation,
        )

    # 2-3. Evidence
    def _check_evidence(self, claim: Claim, context: _FindingContext, check: _ClaimCheck) -> None:
        before = len(check.issues)
        for evidence_id in claim.evidence_ids:
            item = context.evidence.get(evidence_id)
            if item is not None:
                check.cited[(item.source_table, item.source_record_id)] = None
            elif evidence_id in self._evidence_owners:
                check.fail(
                    VerificationReason.EVIDENCE_NOT_IN_FINDING,
                    f"evidence {evidence_id} belongs to "
                    f"{', '.join(self._evidence_owners[evidence_id])}, not to "
                    f"{context.finding.finding_id}",
                    evidence_id,
                )
            else:
                check.fail(
                    VerificationReason.EVIDENCE_NOT_FOUND,
                    f"evidence {evidence_id} does not exist in any stored finding",
                    evidence_id,
                )
        if claim.evidence_ids:
            check.passed("evidence IDs exist and belong to the finding", since=before)

    # 4. Transactions
    def _check_transactions(
        self, claim: Claim, context: _FindingContext, check: _ClaimCheck
    ) -> None:
        before = len(check.issues)
        unrelated: list[str] = []
        for transaction_id in claim.transaction_ids:
            tables = context.related.table_of(transaction_id)
            if len(tables) > 1:
                check.fail(
                    VerificationReason.TRANSACTION_AMBIGUOUS,
                    f"{transaction_id} identifies records in several tables "
                    f"({', '.join(t.value for t in tables)})",
                    transaction_id,
                )
            elif tables:
                check.cited[(tables[0], transaction_id)] = None
            else:
                unrelated.append(transaction_id)
        if unrelated:
            existing = {
                record_id: table
                for table, _, _ in TRANSACTION_TABLES
                for record_id in fetch_records(self._database, table, unrelated)
            }
            for transaction_id in unrelated:
                if transaction_id in existing:
                    check.fail(
                        VerificationReason.TRANSACTION_NOT_RELATED,
                        f"{existing[transaction_id].value} record {transaction_id} exists but "
                        f"is not related to finding {context.finding.finding_id}",
                        transaction_id,
                    )
                else:
                    check.fail(
                        VerificationReason.TRANSACTION_NOT_FOUND,
                        f"no purchase order, invoice or payment has ID {transaction_id}",
                        transaction_id,
                    )
        if claim.transaction_ids:
            check.passed("transaction IDs exist and relate to the finding", since=before)

    def _load_cited_records(self, check: _ClaimCheck) -> None:
        by_table: dict[SourceTable, list[str]] = {}
        for table, record_id in check.cited:
            by_table.setdefault(table, []).append(record_id)
        for table, ids in by_table.items():
            rows = fetch_records(self._database, table, ids)
            for record_id in ids:
                row = rows.get(record_id)
                check.cited[(table, record_id)] = row
                if row is None:
                    check.fail(
                        VerificationReason.EVIDENCE_RECORD_MISSING,
                        f"{table.value} record {record_id} cited by the claim is not in the "
                        "analytical database",
                        record_id,
                    )

    # 6. Claim type
    def _check_claim_type(self, claim: Claim, context: _FindingContext, check: _ClaimCheck) -> None:
        before = len(check.issues)
        rule_id = context.finding.rule_id
        compatible = RULE_CLAIM_TYPES.get(rule_id, frozenset({ClaimType.INTERPRETATION}))
        if claim.claim_type not in compatible:
            check.fail(
                VerificationReason.CLAIM_TYPE_INCOMPATIBLE,
                f"{claim.claim_type.value} claims do not follow from {rule_id} findings; "
                f"allowed: {sorted(t.value for t in compatible)}",
            )
        if claim.claim_type in FACTUAL_CLAIM_TYPES:
            if not claim.evidence_ids and not claim.transaction_ids:
                check.fail(
                    VerificationReason.NO_CITATIONS,
                    "a factual claim must cite at least one evidence item or transaction",
                )
            if claim.claim_type is ClaimType.RELATIONSHIP and len(check.cited) < 2:
                check.fail(
                    VerificationReason.TOO_FEW_RECORDS,
                    f"a relationship claim must cite at least two records; it cites "
                    f"{len(check.cited)}",
                )
            if claim.claim_type is ClaimType.RECORD_FACT:
                for value in claim.numerical_values:
                    if not value.is_sourced:
                        check.fail(
                            VerificationReason.UNSOURCED_RECORD_VALUE,
                            f"record fact value {value.name} does not name its source record "
                            "and field",
                            value.name,
                        )
        check.passed(f"claim type is compatible with {rule_id}", since=before)

    # 5. Numerical values
    def _check_values(self, claim: Claim, context: _FindingContext, check: _ClaimCheck) -> None:
        before = len(check.issues)
        for value in claim.numerical_values:
            if value.is_sourced:
                self._check_sourced_value(value, check)
            elif claim.claim_type is not ClaimType.RECORD_FACT:  # reported in claim type check
                self._check_metric_value(value, context, check)
        if claim.numerical_values:
            check.passed("numerical values match stored records and metrics", since=before)

    def _check_sourced_value(self, value: NumericValue, check: _ClaimCheck) -> None:
        matches = [
            (table, row)
            for (table, record_id), row in check.cited.items()
            if record_id == value.source_record_id
        ]
        if not matches:
            check.fail(
                VerificationReason.VALUE_SOURCE_NOT_CITED,
                f"{value.name} quotes {value.source_record_id}, which the claim does not cite",
                value.source_record_id,
            )
            return
        table, row = matches[0]
        if row is None:  # missing record, already reported
            return
        field = value.source_field
        if field not in row:
            check.fail(
                VerificationReason.VALUE_FIELD_UNKNOWN,
                f"{table.value} records have no field {field}",
                f"{value.source_record_id}.{field}",
            )
            return
        stored = row[field]
        reference = f"{value.source_record_id}.{field}"
        if not _is_number(stored):
            check.fail(
                VerificationReason.VALUE_NOT_NUMERIC,
                f"{reference} is not a number",
                reference,
            )
            return
        if (table.value, field) in MONEY_COLUMNS and value.unit is not ValueUnit.INR:
            check.fail(
                VerificationReason.VALUE_UNIT_MISMATCH,
                f"{reference} is an INR amount, but {value.name} is given in {value.unit.value}",
                reference,
            )
        if Decimal(str(stored)) != value.value:
            check.fail(
                VerificationReason.VALUE_MISMATCH,
                f"{value.name} is given as {value.value}, but {reference} is {stored}",
                reference,
            )

    def _check_metric_value(
        self, value: NumericValue, context: _FindingContext, check: _ClaimCheck
    ) -> None:
        metric = context.metrics.get(value.name)
        if metric is None:
            check.fail(
                VerificationReason.VALUE_NOT_VERIFIABLE,
                f"{value.name} names no source record and is not a stored metric of "
                f"{context.finding.finding_id}; derived values can only be checked against "
                "stored metrics",
                value.name,
            )
            return
        if not _is_number(metric.value):
            check.fail(
                VerificationReason.VALUE_NOT_NUMERIC,
                f"metric {metric.name} is not a number",
                metric.name,
            )
            return
        if metric.kind not in METRIC_UNITS[value.unit]:
            check.fail(
                VerificationReason.VALUE_UNIT_MISMATCH,
                f"metric {metric.name} is {metric.kind.value}, which cannot be given in "
                f"{value.unit.value}",
                metric.name,
            )
        if not _metric_matches(metric, value.value):
            check.fail(
                VerificationReason.VALUE_MISMATCH,
                f"{value.name} is given as {value.value}, but the stored metric is {metric.value}",
                metric.name,
            )

    def _check_statement(self, claim: Claim, context: _FindingContext, check: _ClaimCheck) -> None:
        """References, dates and numbers in the statement must be backed by cited data."""
        before = len(check.issues)
        finding = context.finding
        allowed_references = {finding.finding_id, *(e.entity_id for e in finding.entities)}
        allowed_references.update(claim.evidence_ids)
        allowed_dates: set[str] = set()
        for (_, record_id), row in check.cited.items():
            allowed_references.add(record_id)
            for field_value in (row or {}).values():
                if isinstance(field_value, str):
                    allowed_references.add(field_value)
                elif isinstance(field_value, datetime | date):
                    allowed_dates.add(field_value.isoformat()[:10])

        text = claim.statement
        for token in sorted(set(_REFERENCE_TOKEN.findall(text))):
            if token not in allowed_references:
                check.fail(
                    VerificationReason.STATEMENT_REFERENCE_UNSUPPORTED,
                    f"the statement mentions {token}, which is not the finding, one of its "
                    "entities, or a cited record or its field values",
                    token,
                )
        for token in sorted(set(_DATE_TOKEN.findall(text))):
            if token not in allowed_dates:
                check.fail(
                    VerificationReason.STATEMENT_DATE_UNSUPPORTED,
                    f"the statement mentions the date {token}, which no cited record holds",
                    token,
                )
        remainder = _DATE_TOKEN.sub(" ", _REFERENCE_TOKEN.sub(" ", text))
        declared = {value.value for value in claim.numerical_values}
        for token in _NUMBER_TOKEN.findall(remainder):
            if Decimal(token.replace(",", "")) not in declared:
                check.fail(
                    VerificationReason.STATEMENT_NUMBER_UNDECLARED,
                    f"the statement mentions {token}, which is not one of the claim's "
                    "numerical values",
                    token,
                )
        check.passed("statement references, dates and numbers are backed", since=before)

    # --- 7. Recommendation --------------------------------------------------------------

    def _verify_recommendation(
        self, response: InvestigatorResponse, context: _FindingContext, any_verified: bool
    ) -> RecommendationVerdict:
        action = response.recommended_action
        issues: list[Issue] = []
        if action not in self._allowed_actions:
            issues.append(
                Issue(
                    reason=VerificationReason.ACTION_NOT_ALLOWED,
                    message=f"{action.value} is not an allowed action for this investigation",
                    reference=action.value,
                )
            )
        requirement = ACTION_REQUIREMENTS.get(action)
        if requirement is not None and not self._action_applies(action, context):
            issues.append(
                Issue(
                    reason=VerificationReason.ACTION_NOT_APPLICABLE,
                    message=f"{action.value} needs {requirement}, and "
                    f"{context.finding.finding_id} has none",
                    reference=action.value,
                )
            )
        if action is RecommendedAction.ESCALATE_TO_SENIOR_REVIEWER and not any_verified:
            issues.append(
                Issue(
                    reason=VerificationReason.ACTION_UNSUPPORTED_BY_VERIFIED_CLAIMS,
                    message="escalation is suggested, but no claim in the response is verified",
                    reference=action.value,
                )
            )
        return RecommendationVerdict(
            action=action,
            accepted=not issues,
            issues=tuple(issues),
            unverified_rationale=response.recommendation_rationale,
        )

    def _action_applies(self, action: RecommendedAction, context: _FindingContext) -> bool:
        finding = context.finding
        if action is RecommendedAction.COMPARE_WITH_PURCHASE_ORDER:
            return bool(context.related.all_ids(SourceTable.PURCHASE_ORDERS))
        if action is RecommendedAction.REVIEW_APPROVAL_RECORDS:
            return bool(context.related.all_ids(SourceTable.PAYMENTS))
        if action is RecommendedAction.REVIEW_VENDOR_MASTER_DATA:
            return any(e.entity_type is EntityType.VENDOR for e in finding.entities)
        entities = set(finding.entities)
        return any(
            other.finding_id != finding.finding_id and entities & set(other.entities)
            for other in self._findings.values()
        )
