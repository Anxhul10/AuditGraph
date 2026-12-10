"""Structured claims an AI investigator returns about one finding. No LLM is connected yet.

An ``InvestigatorResponse`` is *generated* content. It is never treated as fact:

* every response carries ``generated_by="ai_investigator"`` and
  ``verification_status="unverified"``; these are fixed values, so a model cannot mark
  its own output as verified (any other value, or an extra field such as ``verified``, is
  rejected). Only a deterministic verifier, comparing claims with stored evidence, may
  later establish whether a claim holds.
* each claim states what it cites. ``support_status`` makes unsupported claims easy to
  find: a factual claim citing no evidence or transaction, or quoting a record value
  without naming the record and field it came from, is ``unsupported``; a claim of type
  ``interpretation`` is opinion, never fact, and may not carry numerical values.
* explanations must not accuse anyone: words such as "fraud", "embezzlement" or
  "kickback" are rejected. An anomaly is a concern for human review.
* ``recommended_action`` is limited to ``RecommendedAction``: review steps a human may
  take. None of them changes a review status, closes a case, or acts against a vendor or
  employee; the final decision stays with the reviewer.

``support_status`` is computed, never accepted as input (a model cannot declare its own
claims supported). To store a response and validate it again later, dump it with
``model_dump(exclude_computed_fields=True)``.

Validation errors are structural (malformed IDs, unknown fields, duplicates, empty or
overlong text, non-finite numbers, too many items). Whether a cited record exists, or a
quoted value matches it, is the verifier's job, not this schema's.
"""

import re
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    computed_field,
    field_validator,
    model_validator,
)

FINDING_ID_PATTERN = r"^F-[a-z][a-z0-9_]*-[0-9a-f]{16}$"
EVIDENCE_ID_PATTERN = r"^E-[0-9a-f]{16}$"
RECORD_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$"
CLAIM_ID_PATTERN = r"^C[1-9][0-9]{0,2}$"
VALUE_NAME_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"

MAX_CLAIMS = 20
MAX_CITATIONS = 50
MAX_VALUES = 10
MAX_STATEMENT_LENGTH = 500
MAX_EXPLANATION_LENGTH = 1_000
MAX_ABSOLUTE_VALUE = Decimal("1e12")
MAX_DECIMAL_PLACES = 6

# Accusatory wording an investigator must not use; it describes concerns, not guilt.
ACCUSATION_PATTERN = re.compile(
    r"\b(fraud\w*|embezzl\w*|theft|thie(?:f|ves)|st(?:ole|olen|eal\w*)|kickbacks?|"
    r"brib\w*|launder\w*|collu\w*|guilty|criminal\w*)\b",
    re.IGNORECASE,
)

FindingId = Annotated[str, StringConstraints(pattern=FINDING_ID_PATTERN)]
EvidenceId = Annotated[str, StringConstraints(pattern=EVIDENCE_ID_PATTERN)]
RecordId = Annotated[str, StringConstraints(pattern=RECORD_ID_PATTERN)]
ClaimId = Annotated[str, StringConstraints(pattern=CLAIM_ID_PATTERN)]
ValueName = Annotated[str, StringConstraints(pattern=VALUE_NAME_PATTERN)]
Statement = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_STATEMENT_LENGTH)
]
Explanation = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_EXPLANATION_LENGTH),
]


class ClaimType(StrEnum):
    RECORD_FACT = "record_fact"  # a value stated in specific records
    RELATIONSHIP = "relationship"  # a link between records or entities
    CALCULATION = "calculation"  # a number derived from cited records
    INTERPRETATION = "interpretation"  # the investigator's reading; never a fact


FACTUAL_CLAIM_TYPES = frozenset(
    {ClaimType.RECORD_FACT, ClaimType.RELATIONSHIP, ClaimType.CALCULATION}
)


class SupportStatus(StrEnum):
    CITED = "cited"  # cites records; still unverified
    UNSUPPORTED = "unsupported"  # factual, but cites nothing to check it against
    INTERPRETATION = "interpretation"  # opinion, not checkable as fact


class ValueUnit(StrEnum):
    INR = "INR"
    COUNT = "count"
    PERCENT = "percent"
    RATIO = "ratio"
    DAYS = "days"
    SCORE = "score"


class RecommendedAction(StrEnum):
    """Review steps the investigator may suggest to the human reviewer."""

    REQUEST_SUPPORTING_DOCUMENTS = "request_supporting_documents"
    REVIEW_APPROVAL_RECORDS = "review_approval_records"
    COMPARE_WITH_PURCHASE_ORDER = "compare_with_purchase_order"
    REVIEW_VENDOR_MASTER_DATA = "review_vendor_master_data"
    REVIEW_RELATED_FINDINGS = "review_related_findings"
    ESCALATE_TO_SENIOR_REVIEWER = "escalate_to_senior_reviewer"
    NO_FURTHER_ACTION_SUGGESTED = "no_further_action_suggested"


def _decimal_places(value: Decimal) -> int:
    exponent = value.as_tuple().exponent
    return max(0, -exponent) if isinstance(exponent, int) else 0


def _no_accusation(text: str) -> str:
    match = ACCUSATION_PATTERN.search(text)
    if match:
        raise ValueError(
            f"investigator text must describe concerns for review, not accuse anyone "
            f"(found {match.group(0)!r})"
        )
    return text


def _unique(name: str, values: list[str]) -> list[str]:
    repeated = sorted({value for value in values if values.count(value) > 1})
    if repeated:
        raise ValueError(f"{name} repeat: {repeated}")
    return values


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class NumericValue(_Model):
    """A number a claim relies on.

    ``source_record_id`` and ``source_field`` name the record value quoted, and must be
    given together. A ``record_fact`` value without them cannot be checked.
    """

    name: ValueName
    value: Decimal = Field(allow_inf_nan=False)
    unit: ValueUnit
    source_record_id: RecordId | None = None
    source_field: ValueName | None = None

    @field_validator("value")
    @classmethod
    def bounded(cls, value: Decimal) -> Decimal:
        if abs(value) > MAX_ABSOLUTE_VALUE:
            raise ValueError(f"value must be within ±{MAX_ABSOLUTE_VALUE}")
        if _decimal_places(value) > MAX_DECIMAL_PLACES:
            raise ValueError(f"value may have at most {MAX_DECIMAL_PLACES} decimal places")
        return value

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if (self.source_record_id is None) != (self.source_field is None):
            raise ValueError("source_record_id and source_field must be given together")
        if self.unit is ValueUnit.INR and _decimal_places(self.value) > 2:
            raise ValueError("INR amounts may have at most 2 decimal places")
        if (
            self.unit in (ValueUnit.COUNT, ValueUnit.DAYS)
            and self.value != self.value.to_integral()
        ):
            raise ValueError(f"{self.unit.value} values must be whole numbers")
        if self.unit is ValueUnit.COUNT and self.value < 0:
            raise ValueError("count values cannot be negative")
        return self

    @property
    def is_sourced(self) -> bool:
        return self.source_record_id is not None


class Claim(_Model):
    claim_id: ClaimId
    claim_type: ClaimType
    statement: Statement
    evidence_ids: list[EvidenceId] = Field(default_factory=list, max_length=MAX_CITATIONS)
    transaction_ids: list[RecordId] = Field(default_factory=list, max_length=MAX_CITATIONS)
    numerical_values: list[NumericValue] = Field(default_factory=list, max_length=MAX_VALUES)
    explanation: Explanation

    @field_validator("statement", "explanation")
    @classmethod
    def no_accusation(cls, text: str) -> str:
        return _no_accusation(text)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        _unique("evidence_ids", self.evidence_ids)
        _unique("transaction_ids", self.transaction_ids)
        _unique("numerical value names", [value.name for value in self.numerical_values])
        if self.claim_type is ClaimType.INTERPRETATION and self.numerical_values:
            raise ValueError(
                "interpretation claims may not carry numerical values; state numbers in a "
                "record_fact or calculation claim"
            )
        if self.claim_type is ClaimType.CALCULATION and not self.numerical_values:
            raise ValueError("calculation claims must state their numerical values")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def support_status(self) -> SupportStatus:
        if self.claim_type is ClaimType.INTERPRETATION:
            return SupportStatus.INTERPRETATION
        if not self.evidence_ids and not self.transaction_ids:
            return SupportStatus.UNSUPPORTED
        if self.claim_type is ClaimType.RECORD_FACT and not all(
            value.is_sourced for value in self.numerical_values
        ):
            return SupportStatus.UNSUPPORTED
        return SupportStatus.CITED


class InvestigatorResponse(_Model):
    """An AI investigator's account of one finding: generated, unverified, advisory."""

    finding_id: FindingId
    claims: list[Claim] = Field(min_length=1, max_length=MAX_CLAIMS)
    recommended_action: RecommendedAction
    recommendation_rationale: Explanation
    generated_by: Literal["ai_investigator"] = "ai_investigator"
    verification_status: Literal["unverified"] = "unverified"

    @field_validator("recommendation_rationale")
    @classmethod
    def no_accusation(cls, text: str) -> str:
        return _no_accusation(text)

    @model_validator(mode="after")
    def unique_claim_ids(self) -> Self:
        _unique("claim_ids", [claim.claim_id for claim in self.claims])
        return self

    @property
    def unsupported_claims(self) -> tuple[Claim, ...]:
        return tuple(c for c in self.claims if c.support_status is SupportStatus.UNSUPPORTED)

    @property
    def factual_claims(self) -> tuple[Claim, ...]:
        return tuple(c for c in self.claims if c.claim_type in FACTUAL_CLAIM_TYPES)
