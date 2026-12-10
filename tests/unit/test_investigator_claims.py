"""Schema tests for the investigator claim models, with valid and invalid examples."""

import copy
import json
from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from src.agents.claims import (
    MAX_CITATIONS,
    MAX_CLAIMS,
    MAX_EXPLANATION_LENGTH,
    MAX_STATEMENT_LENGTH,
    Claim,
    ClaimType,
    InvestigatorResponse,
    NumericValue,
    RecommendedAction,
    SupportStatus,
)
from src.audit.models import (
    EntityReference,
    EntityType,
    SourceTable,
    make_evidence_id,
    make_finding_id,
)

FINDING_ID = make_finding_id(
    "split_payments",
    "synthetic-7-abc",
    [EntityReference(entity_type=EntityType.INVOICE, entity_id="INV000988")],
)
EVIDENCE_ID = make_evidence_id(SourceTable.PAYMENTS, "PAY000988", ["amount"])
OTHER_EVIDENCE_ID = make_evidence_id(SourceTable.PAYMENTS, "PAY000989", ["amount"])


def record_fact() -> dict[str, Any]:
    return {
        "claim_id": "C1",
        "claim_type": "record_fact",
        "statement": "Payment PAY000988 for invoice INV000988 was INR 81,318.13.",
        "evidence_ids": [EVIDENCE_ID],
        "transaction_ids": ["PAY000988", "INV000988"],
        "numerical_values": [
            {
                "name": "payment_amount",
                "value": "81318.13",
                "unit": "INR",
                "source_record_id": "PAY000988",
                "source_field": "amount",
            }
        ],
        "explanation": "The amount is below the approval threshold on its own.",
    }


def calculation() -> dict[str, Any]:
    return {
        "claim_id": "C2",
        "claim_type": "calculation",
        "statement": "The two payments for INV000988 total INR 176,997.56.",
        "evidence_ids": [EVIDENCE_ID, OTHER_EVIDENCE_ID],
        "transaction_ids": ["PAY000988", "PAY000989"],
        "numerical_values": [
            {"name": "combined_amount", "value": 176997.56, "unit": "INR"},
            {"name": "payment_count", "value": 2, "unit": "count"},
            {"name": "days_between_payments", "value": 5, "unit": "days"},
        ],
        "explanation": "Together they exceed the approval threshold.",
    }


def relationship() -> dict[str, Any]:
    return {
        "claim_id": "C3",
        "claim_type": "relationship",
        "statement": "Both payments were approved by employee E000015.",
        "transaction_ids": ["PAY000988", "PAY000989"],
        "explanation": "A single approver handled both parts of the invoice.",
    }


def interpretation() -> dict[str, Any]:
    return {
        "claim_id": "C4",
        "claim_type": "interpretation",
        "statement": "The pattern is consistent with splitting a payment to stay below the "
        "approval limit.",
        "explanation": "It may also have a legitimate business reason, such as instalments.",
    }


def response(*claims: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    return {
        "finding_id": FINDING_ID,
        "claims": list(claims) or [record_fact(), calculation(), relationship(), interpretation()],
        "recommended_action": "review_approval_records",
        "recommendation_rationale": "Check whether instalment payments were agreed for this PO.",
    } | overrides


# --- Valid examples -------------------------------------------------------------------


def test_complete_response_is_valid() -> None:
    parsed = InvestigatorResponse.model_validate(response())

    assert parsed.finding_id == FINDING_ID
    assert [c.claim_type for c in parsed.claims] == [
        ClaimType.RECORD_FACT,
        ClaimType.CALCULATION,
        ClaimType.RELATIONSHIP,
        ClaimType.INTERPRETATION,
    ]
    assert parsed.recommended_action is RecommendedAction.REVIEW_APPROVAL_RECORDS
    assert parsed.claims[0].numerical_values[0].value == Decimal("81318.13")
    assert parsed.claims[1].numerical_values[0].value == Decimal("176997.56")


def test_responses_are_always_ai_generated_and_unverified() -> None:
    parsed = InvestigatorResponse.model_validate(response())
    dumped = json.loads(parsed.model_dump_json())

    assert dumped["generated_by"] == "ai_investigator"
    assert dumped["verification_status"] == "unverified"


def test_response_can_be_parsed_from_model_json() -> None:
    text = json.dumps(response())

    assert InvestigatorResponse.model_validate_json(text).claims[2].claim_id == "C3"


def test_stored_response_round_trips_without_computed_fields() -> None:
    parsed = InvestigatorResponse.model_validate(response())

    stored = parsed.model_dump(mode="json", exclude_computed_fields=True)

    assert InvestigatorResponse.model_validate(stored) == parsed


def test_text_is_trimmed() -> None:
    claim = Claim.model_validate(relationship() | {"statement": "  Same approver.  "})

    assert claim.statement == "Same approver."


def test_mentioning_an_anomaly_or_concern_is_allowed() -> None:
    claim = Claim.model_validate(
        interpretation() | {"statement": "This anomaly is a concern that needs review."}
    )

    assert claim.support_status is SupportStatus.INTERPRETATION


@pytest.mark.parametrize(
    "value",
    [
        {"name": "approval_limit_share", "value": "0.81318", "unit": "ratio"},
        {"name": "excess_percent", "value": -12.5, "unit": "percent"},
        {"name": "risk", "value": 1, "unit": "score"},
        {"name": "zero_count", "value": 0, "unit": "count"},
        {"name": "days_early", "value": -3, "unit": "days"},
        {"name": "count_as_decimal", "value": "2.00", "unit": "count"},
    ],
)
def test_valid_numeric_values(value: dict[str, Any]) -> None:
    assert NumericValue.model_validate(value).unit.value == value["unit"]


# --- Unsupported claims are identifiable ----------------------------------------------


def test_cited_claims_are_cited_but_still_unverified() -> None:
    parsed = InvestigatorResponse.model_validate(response())

    assert [c.support_status for c in parsed.claims] == [
        SupportStatus.CITED,
        SupportStatus.CITED,
        SupportStatus.CITED,
        SupportStatus.INTERPRETATION,
    ]
    assert parsed.unsupported_claims == ()
    assert parsed.verification_status == "unverified"


@pytest.mark.parametrize(
    "claim",
    [
        relationship() | {"transaction_ids": []},
        record_fact() | {"evidence_ids": [], "transaction_ids": []},
        calculation() | {"evidence_ids": [], "transaction_ids": []},
        record_fact()
        | {"numerical_values": [{"name": "payment_amount", "value": "81318.13", "unit": "INR"}]},
    ],
    ids=[
        "relationship-no-citation",
        "fact-no-citation",
        "calculation-no-citation",
        "unsourced-value",
    ],
)
def test_factual_claims_without_support_are_flagged(claim: dict[str, Any]) -> None:
    parsed = InvestigatorResponse.model_validate(response(claim, interpretation()))

    (unsupported,) = parsed.unsupported_claims
    assert unsupported.claim_id == claim["claim_id"]
    assert unsupported.support_status is SupportStatus.UNSUPPORTED
    assert unsupported in parsed.factual_claims
    dumped = json.loads(parsed.model_dump_json())
    assert dumped["claims"][0]["support_status"] == "unsupported"


def test_interpretations_are_never_counted_as_facts() -> None:
    parsed = InvestigatorResponse.model_validate(response(interpretation()))

    assert parsed.factual_claims == ()
    assert parsed.unsupported_claims == ()
    assert parsed.claims[0].support_status is SupportStatus.INTERPRETATION


# --- The model cannot mark its own output as verified ---------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"verification_status": "verified"},
        {"verification_status": "partially_verified"},
        {"generated_by": "human_reviewer"},
        {"generated_by": "verifier"},
        {"verified": True},
        {"confidence": 0.99},
    ],
)
def test_response_cannot_claim_verification_or_other_authorship(
    overrides: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        InvestigatorResponse.model_validate(response(**overrides))


@pytest.mark.parametrize(
    "extra",
    [{"support_status": "cited"}, {"verified": True}, {"is_fact": True}],
)
def test_claims_cannot_declare_their_own_support(extra: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Claim.model_validate(relationship() | extra)


# --- Recommendations are limited to review actions ------------------------------------


def test_recommended_actions_are_review_steps_only() -> None:
    assert {action.value for action in RecommendedAction} == {
        "request_supporting_documents",
        "review_approval_records",
        "compare_with_purchase_order",
        "review_vendor_master_data",
        "review_related_findings",
        "escalate_to_senior_reviewer",
        "no_further_action_suggested",
    }


@pytest.mark.parametrize(
    "action",
    [
        "confirm_fraud",
        "block_vendor",
        "freeze_payment",
        "close_case",
        "mark_false_positive",
        "confirmed_concern",
        "report_to_police",
        "Review approval records",
        "",
        None,
        3,
    ],
)
def test_other_recommendations_are_rejected(action: Any) -> None:
    with pytest.raises(ValidationError, match="recommended_action"):
        InvestigatorResponse.model_validate(response(recommended_action=action))


def test_recommendation_needs_a_rationale() -> None:
    body = response()
    del body["recommendation_rationale"]

    with pytest.raises(ValidationError, match="recommendation_rationale"):
        InvestigatorResponse.model_validate(body)


# --- Invalid examples -----------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"finding_id": "F-1"},
        {"finding_id": "split_payments-d3c06079e0db65f7"},
        {"finding_id": FINDING_ID.upper()},
        {"finding_id": 12},
        {"claims": []},
        {"claims": [relationship() | {"claim_id": f"C{n}"} for n in range(1, MAX_CLAIMS + 2)]},
        {"claims": [relationship(), relationship()]},
        {"claims": "C1: payments were split"},
        {"recommendation_rationale": "   "},
        {"recommendation_rationale": "x" * (MAX_EXPLANATION_LENGTH + 1)},
    ],
    ids=[
        "short-finding-id",
        "finding-id-without-prefix",
        "finding-id-uppercase",
        "finding-id-number",
        "no-claims",
        "too-many-claims",
        "repeated-claim-id",
        "claims-as-text",
        "blank-rationale",
        "long-rationale",
    ],
)
def test_invalid_responses_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        InvestigatorResponse.model_validate(response(**overrides))


def test_missing_response_fields_are_rejected() -> None:
    for field in ("finding_id", "claims", "recommended_action"):
        body = response()
        del body[field]
        with pytest.raises(ValidationError, match=field):
            InvestigatorResponse.model_validate(body)


INVALID_CLAIMS: list[tuple[str, dict[str, Any], str]] = [
    ("bad-claim-id", {"claim_id": "claim-1"}, "claim_id"),
    ("zero-claim-id", {"claim_id": "C0"}, "claim_id"),
    ("unknown-type", {"claim_type": "fact"}, "claim_type"),
    ("verified-type", {"claim_type": "verified_fact"}, "claim_type"),
    ("empty-statement", {"statement": ""}, "statement"),
    ("long-statement", {"statement": "s" * (MAX_STATEMENT_LENGTH + 1)}, "statement"),
    ("blank-explanation", {"explanation": " "}, "explanation"),
    ("long-explanation", {"explanation": "e" * (MAX_EXPLANATION_LENGTH + 1)}, "explanation"),
    ("bad-evidence-id", {"evidence_ids": ["E-123"]}, "evidence_ids"),
    ("evidence-id-number", {"evidence_ids": [5]}, "evidence_ids"),
    ("repeated-evidence", {"evidence_ids": [EVIDENCE_ID, EVIDENCE_ID]}, "evidence_ids repeat"),
    ("bad-transaction-id", {"transaction_ids": ["PAY 1"]}, "transaction_ids"),
    ("sql-transaction-id", {"transaction_ids": ["PAY1'; DROP TABLE payments"]}, "transaction_ids"),
    ("repeated-transaction", {"transaction_ids": ["PAY1", "PAY1"]}, "transaction_ids repeat"),
    (
        "too-many-transactions",
        {"transaction_ids": [f"PAY{n}" for n in range(MAX_CITATIONS + 1)]},
        "transaction_ids",
    ),
    ("ids-as-text", {"transaction_ids": "PAY1,PAY2"}, "transaction_ids"),
    (
        "repeated-value-name",
        {
            "numerical_values": [
                {"name": "amount", "value": 1, "unit": "INR"},
                {"name": "amount", "value": 2, "unit": "INR"},
            ]
        },
        "numerical value names repeat",
    ),
]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [(o, m) for _, o, m in INVALID_CLAIMS],
    ids=[name for name, _, _ in INVALID_CLAIMS],
)
def test_invalid_claims_are_rejected(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Claim.model_validate(relationship() | overrides)


def test_interpretation_may_not_carry_numbers() -> None:
    claim = interpretation() | {"numerical_values": [{"name": "amount", "value": 1, "unit": "INR"}]}

    with pytest.raises(ValidationError, match="interpretation claims may not carry"):
        Claim.model_validate(claim)


def test_calculation_must_state_its_numbers() -> None:
    with pytest.raises(ValidationError, match="calculation claims must state"):
        Claim.model_validate(calculation() | {"numerical_values": []})


@pytest.mark.parametrize(
    "text",
    [
        "Vendor V000064 committed fraud.",
        "This looks fraudulent.",
        "The approver embezzled the money.",
        "Funds were stolen through split payments.",
        "Possible kickback to the approver.",
        "The employee is guilty of bypassing approval.",
        "This suggests collusion between E000015 and the vendor.",
        "Money LAUNDERING pattern.",
    ],
)
@pytest.mark.parametrize("field", ["statement", "explanation"])
def test_accusatory_wording_is_rejected(field: str, text: str) -> None:
    with pytest.raises(ValidationError, match="not accuse anyone"):
        Claim.model_validate(interpretation() | {field: text})


def test_rationale_may_not_accuse_either() -> None:
    with pytest.raises(ValidationError, match="not accuse anyone"):
        InvestigatorResponse.model_validate(
            response(recommendation_rationale="Escalate because of bribery.")
        )


INVALID_VALUES: list[tuple[str, dict[str, Any], str]] = [
    ("nan", {"value": "NaN"}, "value"),
    ("infinity", {"value": "Infinity"}, "value"),
    ("float-infinity", {"value": float("inf")}, "value"),
    ("text", {"value": "about eighty thousand"}, "value"),
    ("missing-value", {"value": None}, "value"),
    ("too-large", {"value": "1e13"}, "within"),
    ("too-precise", {"value": "0.1234567", "unit": "ratio"}, "at most 6 decimal places"),
    ("inr-paise-fraction", {"value": "10.005"}, "INR amounts may have at most 2"),
    ("fractional-count", {"value": "2.5", "unit": "count"}, "whole numbers"),
    ("fractional-days", {"value": "1.5", "unit": "days"}, "whole numbers"),
    ("negative-count", {"value": -1, "unit": "count"}, "cannot be negative"),
    ("unknown-unit", {"unit": "USD"}, "unit"),
    ("bad-name", {"name": "Payment Amount"}, "name"),
    ("record-without-field", {"source_record_id": "PAY1"}, "given together"),
    ("field-without-record", {"source_field": "amount"}, "given together"),
    ("bad-source-record", {"source_record_id": "PAY 1", "source_field": "amount"}, "source"),
    ("extra-field", {"currency": "INR"}, "Extra inputs"),
]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [(o, m) for _, o, m in INVALID_VALUES],
    ids=[name for name, _, _ in INVALID_VALUES],
)
def test_invalid_numeric_values_are_rejected(overrides: dict[str, Any], message: str) -> None:
    value = {"name": "amount", "value": "100.00", "unit": "INR"} | overrides

    with pytest.raises(ValidationError, match=message):
        NumericValue.model_validate(value)


def test_parsed_responses_are_immutable() -> None:
    parsed = InvestigatorResponse.model_validate(response())

    with pytest.raises(ValidationError):
        parsed.recommended_action = RecommendedAction.NO_FURTHER_ACTION_SUGGESTED  # type: ignore[misc]


def test_input_is_not_modified_by_validation() -> None:
    body = response()
    original = copy.deepcopy(body)

    InvestigatorResponse.model_validate(body)

    assert body == original


# --- JSON Schema (what a model will be given) -----------------------------------------


def test_json_schema_offers_only_permitted_values() -> None:
    schema = InvestigatorResponse.model_json_schema()
    definitions = schema["$defs"]

    assert set(definitions["RecommendedAction"]["enum"]) == {a.value for a in RecommendedAction}
    assert definitions["ClaimType"]["enum"] == [t.value for t in ClaimType]
    assert schema["properties"]["verification_status"]["const"] == "unverified"
    assert schema["additionalProperties"] is False
    assert definitions["Claim"]["additionalProperties"] is False
    assert "support_status" not in definitions["Claim"]["properties"]


def test_id_patterns_accept_ids_the_audit_engine_makes() -> None:
    claim = Claim.model_validate(relationship() | {"evidence_ids": [EVIDENCE_ID]})

    assert claim.evidence_ids == [EVIDENCE_ID]
    assert InvestigatorResponse.model_validate(response()).finding_id == FINDING_ID
