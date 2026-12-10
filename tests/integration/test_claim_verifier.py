"""Tests for the deterministic claim verifier on a real generated dataset."""

import json
import re
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from src.agents import records
from src.agents.claims import InvestigatorResponse, RecommendedAction
from src.agents.verifier import (
    RULE_CLAIM_TYPES,
    ClaimStatus,
    ClaimVerifier,
    VerificationReason,
    VerificationReport,
    VerifierContextError,
)
from src.api.routes.audit import SIZE_SETTINGS
from src.api.schemas.audit import DatasetSize
from src.audit.engine import RULE_REGISTRY, run_audit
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
from src.generate.generator import GeneratorConfig, generate_dataset
from src.ingestion.validation import detector_tables_from
from src.storage.analytical_db import TABLES_BY_NAME, AnalyticalDatabase
from src.storage.application_db import ApplicationDatabase

SEED = 7
Reason = VerificationReason


# --- Fixtures -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tables() -> dict[str, pd.DataFrame]:
    dataset = generate_dataset(GeneratorConfig(seed=SEED, **SIZE_SETTINGS[DatasetSize.SMALL]))
    return detector_tables_from(dataset.financial)


@pytest.fixture(scope="module")
def database_path(
    tmp_path_factory: pytest.TempPathFactory, tables: dict[str, pd.DataFrame]
) -> Path:
    path = tmp_path_factory.mktemp("verifier") / "financial.duckdb"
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
def verifier(database: AnalyticalDatabase, findings: tuple[Finding, ...]) -> ClaimVerifier:
    return ClaimVerifier(database, findings)


def first(findings: tuple[Finding, ...], rule_id: str) -> Finding:
    return next(f for f in findings if f.rule_id == rule_id)


class Split:
    """Facts about the first split-payment finding, read from the stored finding."""

    def __init__(self, finding: Finding) -> None:
        self.finding = finding
        payments = [e for e in finding.evidence if e.source_table is SourceTable.PAYMENTS]
        self.evidence = payments
        self.payment_ids = [e.source_record_id for e in payments]
        self.amounts = [e.value_of("amount") for e in payments]
        self.invoice_id = str(payments[0].value_of("invoice_id"))
        self.approver_id = str(payments[0].value_of("approver_id"))
        self.paid_on = payments[0].value_of("paid_at").date().isoformat()  # type: ignore[union-attr]
        self.combined = finding.metric("combined_amount")
        self.count = finding.metric("payment_count")


@pytest.fixture(scope="module")
def split(findings: tuple[Finding, ...]) -> Split:
    return Split(first(findings, "split_payments"))


def record_fact(split: Split, **overrides: Any) -> dict[str, Any]:
    payment, amount = split.payment_ids[0], split.amounts[0]
    return {
        "claim_id": "C1",
        "claim_type": "record_fact",
        "statement": f"Payment {payment} for invoice {split.invoice_id} was INR {amount}.",
        "evidence_ids": [split.evidence[0].evidence_id],
        "transaction_ids": [payment, split.invoice_id],
        "numerical_values": [
            {
                "name": "payment_amount",
                "value": str(amount),
                "unit": "INR",
                "source_record_id": payment,
                "source_field": "amount",
            }
        ],
        "explanation": "On its own the payment is below the approval limit.",
    } | overrides


def calculation(split: Split, **overrides: Any) -> dict[str, Any]:
    return {
        "claim_id": "C2",
        "claim_type": "calculation",
        "statement": f"The {split.count} payments total INR {split.combined}.",
        "transaction_ids": list(split.payment_ids),
        "numerical_values": [
            {"name": "payment_count", "value": split.count, "unit": "count"},
            {"name": "combined_amount", "value": str(split.combined), "unit": "INR"},
        ],
        "explanation": "Together they exceed the approval limit.",
    } | overrides


def relationship(split: Split, **overrides: Any) -> dict[str, Any]:
    first_id, second_id = split.payment_ids[:2]
    return {
        "claim_id": "C3",
        "claim_type": "relationship",
        "statement": f"Payments {first_id} and {second_id} were both approved by "
        f"{split.approver_id}.",
        "transaction_ids": [first_id, second_id],
        "explanation": "One approver handled every part of the invoice.",
    } | overrides


def interpretation(**overrides: Any) -> dict[str, Any]:
    return {
        "claim_id": "C4",
        "claim_type": "interpretation",
        "statement": "The pattern may reflect splitting a payment to stay below the limit.",
        "explanation": "Instalments agreed with the vendor would also explain it.",
    } | overrides


def response(finding: Finding, *claims: dict[str, Any], **overrides: Any) -> InvestigatorResponse:
    body = {
        "finding_id": finding.finding_id,
        "claims": list(claims),
        "recommended_action": "review_approval_records",
        "recommendation_rationale": "Check whether instalments were agreed.",
    } | overrides
    return InvestigatorResponse.model_validate(body)


def reasons(report: VerificationReport, claim_id: str) -> list[VerificationReason]:
    return [issue.reason for issue in report.verdict(claim_id).issues]


def verify_one(verifier: ClaimVerifier, finding: Finding, claim: dict[str, Any]) -> Any:
    report = verifier.verify(response(finding, claim))
    return report.verdict(claim["claim_id"])


# --- A fully supported response -------------------------------------------------------


def test_supported_claims_are_verified_and_interpretation_is_kept_apart(
    verifier: ClaimVerifier, split: Split
) -> None:
    report = verifier.verify(
        response(
            split.finding,
            record_fact(split),
            calculation(split),
            relationship(split),
            interpretation(),
        )
    )

    assert [v.claim_id for v in report.verified_claims] == ["C1", "C2", "C3"]
    assert report.rejected_claims == ()
    assert [v.claim_id for v in report.not_verifiable_claims] == ["C4"]
    assert report.recommendation.accepted
    for verdict in report.verified_claims:
        assert verdict.status is ClaimStatus.VERIFIED
        assert verdict.issues == ()
        assert verdict.checks_passed
    assert report.verified_by == "deterministic_verifier"


def test_report_keeps_generated_text_labelled_unverified(
    verifier: ClaimVerifier, split: Split
) -> None:
    report = verifier.verify(response(split.finding, record_fact(split)))

    payload = json.loads(report.model_dump_json())
    assert payload["verified_claims"][0]["unverified_explanation"] == (
        "On its own the payment is below the approval limit."
    )
    assert payload["recommendation"]["unverified_rationale"]
    assert "no claim is a determination of fraud" in payload["note"]


def indian_grouping(amount: Decimal) -> str:
    """Format like 1,76,997.56: thousands, then groups of two."""
    whole, paise = f"{amount:.2f}".split(".")
    head, tail = whole[:-3], whole[-3:]
    groups = [head[max(0, i - 2) : i] for i in range(len(head), 0, -2)][::-1]
    return ",".join([*groups, tail]) + "." + paise


def test_indian_digit_grouping_in_statements_is_understood(
    verifier: ClaimVerifier, split: Split
) -> None:
    assert indian_grouping(Decimal("176997.56")) == "1,76,997.56"
    claim = calculation(
        split, statement=f"The payments total INR {indian_grouping(split.combined)}."
    )
    claim["numerical_values"] = claim["numerical_values"][1:]

    assert verify_one(verifier, split.finding, claim).status is ClaimStatus.VERIFIED


def test_verification_reads_but_never_writes(
    verifier: ClaimVerifier, split: Split, database_path: Path
) -> None:
    before = database_path.stat().st_mtime_ns

    verifier.verify(response(split.finding, record_fact(split), relationship(split)))

    assert database_path.stat().st_mtime_ns == before


# --- 1. Finding references ------------------------------------------------------------


def test_unknown_finding_rejects_every_claim_and_the_recommendation(
    verifier: ClaimVerifier, split: Split
) -> None:
    fabricated = "F-split_payments-0000000000000000"

    report = verifier.verify(
        response(split.finding, record_fact(split), interpretation(), finding_id=fabricated)
    )

    assert report.verified_claims == report.not_verifiable_claims == ()
    assert [reasons(report, c) for c in ("C1", "C4")] == [[Reason.FINDING_NOT_FOUND]] * 2
    assert not report.recommendation.accepted
    assert report.recommendation.issues[0].reason is Reason.FINDING_NOT_FOUND


def test_finding_outside_the_investigation_is_not_found(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Split
) -> None:
    scoped = ClaimVerifier(database, [f for f in findings if f != split.finding])

    report = scoped.verify(response(split.finding, record_fact(split)))

    assert reasons(report, "C1") == [Reason.FINDING_NOT_FOUND]


# --- 2-3. Evidence references (fabricated evidence IDs) -------------------------------


def test_fabricated_evidence_id_is_rejected(verifier: ClaimVerifier, split: Split) -> None:
    fabricated = "E-0123456789abcdef"
    claim = record_fact(split, evidence_ids=[split.evidence[0].evidence_id, fabricated])

    verdict = verify_one(verifier, split.finding, claim)

    assert verdict.status is ClaimStatus.REJECTED
    assert [(i.reason, i.reference) for i in verdict.issues] == [
        (Reason.EVIDENCE_NOT_FOUND, fabricated)
    ]


def test_evidence_id_made_like_a_real_one_but_for_another_record_is_rejected(
    verifier: ClaimVerifier, split: Split
) -> None:
    lookalike = make_evidence_id(SourceTable.PAYMENTS, split.payment_ids[0], ["amount", "x"])

    verdict = verify_one(verifier, split.finding, record_fact(split, evidence_ids=[lookalike]))

    assert [i.reason for i in verdict.issues] == [Reason.EVIDENCE_NOT_FOUND]


def test_evidence_from_another_finding_is_rejected(
    verifier: ClaimVerifier, split: Split, findings: tuple[Finding, ...]
) -> None:
    other = first(findings, "duplicate_invoices")
    borrowed = other.evidence[0].evidence_id

    verdict = verify_one(verifier, split.finding, record_fact(split, evidence_ids=[borrowed]))

    (issue,) = [i for i in verdict.issues if i.reason is Reason.EVIDENCE_NOT_IN_FINDING]
    assert other.finding_id in issue.message
    assert verdict.status is ClaimStatus.REJECTED


def test_fabricated_evidence_in_an_interpretation_is_rejected(
    verifier: ClaimVerifier, split: Split
) -> None:
    claim = interpretation(evidence_ids=["E-0123456789abcdef"])

    verdict = verify_one(verifier, split.finding, claim)

    assert verdict.status is ClaimStatus.REJECTED
    assert [i.reason for i in verdict.issues] == [Reason.EVIDENCE_NOT_FOUND]


# --- 4. Transaction references (mismatched references) ---------------------------------


def test_nonexistent_transaction_is_rejected(verifier: ClaimVerifier, split: Split) -> None:
    claim = relationship(split, transaction_ids=[split.payment_ids[0], "PAY999999"])
    claim["statement"] = f"Payment {split.payment_ids[0]} relates to another payment."

    verdict = verify_one(verifier, split.finding, claim)

    assert Reason.TRANSACTION_NOT_FOUND in [i.reason for i in verdict.issues]
    assert verdict.status is ClaimStatus.REJECTED


def test_real_but_unrelated_transaction_is_rejected(
    verifier: ClaimVerifier, split: Split, tables: dict[str, pd.DataFrame]
) -> None:
    payments = tables["payments"]
    unrelated = payments[payments["invoice_id"] != split.invoice_id]["payment_id"].iloc[0]
    claim = relationship(
        split,
        transaction_ids=[split.payment_ids[0], unrelated],
        statement=f"Payments {split.payment_ids[0]} and {unrelated} share an approver.",
    )

    verdict = verify_one(verifier, split.finding, claim)

    by_reason = {issue.reason: issue for issue in verdict.issues}
    assert set(by_reason) == {
        Reason.TRANSACTION_NOT_RELATED,
        Reason.STATEMENT_REFERENCE_UNSUPPORTED,  # the statement names it
        Reason.TOO_FEW_RECORDS,  # only one valid record is left
    }
    issue = by_reason[Reason.TRANSACTION_NOT_RELATED]
    assert issue.reference == unrelated
    assert "exists but is not related" in issue.message


def test_purchase_order_one_link_away_may_be_cited(
    verifier: ClaimVerifier, split: Split, tables: dict[str, pd.DataFrame]
) -> None:
    invoices = tables["invoices"].set_index("invoice_id")
    po_id = invoices.loc[split.invoice_id, "po_id"]
    claim = relationship(
        split,
        transaction_ids=[po_id, split.invoice_id],
        statement=f"Invoice {split.invoice_id} was raised against {po_id}.",
    )

    assert verify_one(verifier, split.finding, claim).status is ClaimStatus.VERIFIED


def test_statement_naming_an_uncited_transaction_is_rejected(
    verifier: ClaimVerifier, split: Split, tables: dict[str, pd.DataFrame]
) -> None:
    other = tables["payments"]["payment_id"].iloc[0]
    assert other not in split.payment_ids
    claim = record_fact(split)
    claim["statement"] = f"Payment {split.payment_ids[0]} matches {other}."

    verdict = verify_one(verifier, split.finding, claim)

    assert [(i.reason, i.reference) for i in verdict.issues] == [
        (Reason.STATEMENT_REFERENCE_UNSUPPORTED, other)
    ]


def test_wrong_approver_in_the_statement_is_rejected(
    verifier: ClaimVerifier, split: Split, tables: dict[str, pd.DataFrame]
) -> None:
    wrong = next(e for e in tables["employees"]["employee_id"] if e != split.approver_id)
    rows = tables["payments"].set_index("payment_id").loc[split.payment_ids]
    assert wrong not in set(rows["approver_id"]) | set(rows["creator_id"])
    claim = relationship(split)
    claim["statement"] = claim["statement"].replace(split.approver_id, wrong)

    verdict = verify_one(verifier, split.finding, claim)

    assert [(i.reason, i.reference) for i in verdict.issues] == [
        (Reason.STATEMENT_REFERENCE_UNSUPPORTED, wrong)
    ]


def test_dates_must_come_from_cited_records(verifier: ClaimVerifier, split: Split) -> None:
    right = record_fact(split)
    right["statement"] = f"Payment {split.payment_ids[0]} was made on {split.paid_on}."
    right["numerical_values"] = []
    wrong = right | {"statement": f"Payment {split.payment_ids[0]} was made on 1999-01-01."}

    assert verify_one(verifier, split.finding, right).status is ClaimStatus.VERIFIED
    assert [i.reason for i in verify_one(verifier, split.finding, wrong).issues] == [
        Reason.STATEMENT_DATE_UNSUPPORTED
    ]


# --- 5. Numerical values (incorrect amounts) ------------------------------------------


def amount_value(split: Split, **overrides: Any) -> dict[str, Any]:
    return {
        "name": "payment_amount",
        "value": str(split.amounts[0]),
        "unit": "INR",
        "source_record_id": split.payment_ids[0],
        "source_field": "amount",
    } | overrides


@pytest.mark.parametrize("delta", [Decimal("0.01"), Decimal("-0.01"), Decimal("1000")])
def test_incorrect_amount_is_rejected_with_the_stored_value(
    verifier: ClaimVerifier, split: Split, delta: Decimal
) -> None:
    wrong = split.amounts[0] + delta
    claim = record_fact(
        split,
        statement=f"Payment {split.payment_ids[0]} was INR {wrong}.",
        numerical_values=[amount_value(split, value=str(wrong))],
    )

    verdict = verify_one(verifier, split.finding, claim)

    (issue,) = verdict.issues
    assert issue.reason is Reason.VALUE_MISMATCH
    assert issue.reference == f"{split.payment_ids[0]}.amount"
    assert str(split.amounts[0]) in issue.message and str(wrong) in issue.message


def test_amount_of_the_other_payment_is_rejected(verifier: ClaimVerifier, split: Split) -> None:
    swapped = str(split.amounts[1])
    claim = record_fact(
        split,
        statement=f"Payment {split.payment_ids[0]} was INR {swapped}.",
        numerical_values=[amount_value(split, value=swapped)],
    )

    assert [i.reason for i in verify_one(verifier, split.finding, claim).issues] == [
        Reason.VALUE_MISMATCH
    ]


def test_statement_amount_must_be_a_declared_value(verifier: ClaimVerifier, split: Split) -> None:
    claim = record_fact(split, statement=f"Payment {split.payment_ids[0]} was INR 99,999.00.")

    verdict = verify_one(verifier, split.finding, claim)

    assert [(i.reason, i.reference) for i in verdict.issues] == [
        (Reason.STATEMENT_NUMBER_UNDECLARED, "99,999.00")
    ]


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"source_field": "paid_at"}, Reason.VALUE_NOT_NUMERIC),
        ({"source_field": "vendor_id"}, Reason.VALUE_NOT_NUMERIC),
        ({"source_field": "total_amount"}, Reason.VALUE_FIELD_UNKNOWN),
        ({"unit": "ratio"}, Reason.VALUE_UNIT_MISMATCH),
        ({"source_record_id": "PAY999999"}, Reason.VALUE_SOURCE_NOT_CITED),
    ],
)
def test_wrongly_sourced_values_are_rejected(
    verifier: ClaimVerifier, split: Split, overrides: dict[str, Any], reason: VerificationReason
) -> None:
    claim = record_fact(split, numerical_values=[amount_value(split, **overrides)])

    assert reason in [i.reason for i in verify_one(verifier, split.finding, claim).issues]


def test_value_quoted_from_an_uncited_but_related_record_is_rejected(
    verifier: ClaimVerifier, split: Split
) -> None:
    claim = record_fact(
        split,
        evidence_ids=[],
        transaction_ids=[split.invoice_id],
        statement=f"Invoice {split.invoice_id} has a payment of INR {split.amounts[0]}.",
    )

    assert [i.reason for i in verify_one(verifier, split.finding, claim).issues] == [
        Reason.VALUE_SOURCE_NOT_CITED
    ]


def test_wrong_derived_total_is_rejected(verifier: ClaimVerifier, split: Split) -> None:
    wrong = split.combined + Decimal("1")
    claim = calculation(split, statement=f"The payments total INR {wrong}.")
    claim["numerical_values"] = [{"name": "combined_amount", "value": str(wrong), "unit": "INR"}]

    (issue,) = verify_one(verifier, split.finding, claim).issues
    assert (issue.reason, issue.reference) == (Reason.VALUE_MISMATCH, "combined_amount")


def test_derived_values_that_are_not_stored_metrics_cannot_be_verified(
    verifier: ClaimVerifier, split: Split
) -> None:
    average = (split.combined / split.count).quantize(Decimal("0.01"))
    claim = calculation(split, statement=f"The average payment is INR {average}.")
    claim["numerical_values"] = [{"name": "average_amount", "value": str(average), "unit": "INR"}]

    (issue,) = verify_one(verifier, split.finding, claim).issues
    assert issue.reason is Reason.VALUE_NOT_VERIFIABLE


def test_metric_given_in_an_incompatible_unit_is_rejected(
    verifier: ClaimVerifier, split: Split
) -> None:
    claim = calculation(split, statement="The payments are counted.")
    claim["numerical_values"] = [{"name": "payment_count", "value": split.count, "unit": "INR"}]

    assert [i.reason for i in verify_one(verifier, split.finding, claim).issues] == [
        Reason.VALUE_UNIT_MISMATCH
    ]


def benford_claim(finding: Finding, name: str, value: str, unit: str = "ratio") -> dict[str, Any]:
    return {
        "claim_id": "C1",
        "claim_type": "calculation",
        "statement": f"The {name.replace('_', ' ')} is {value}.",
        "evidence_ids": [finding.evidence[0].evidence_id],
        "numerical_values": [{"name": name, "value": value, "unit": unit}],
        "explanation": "The first-digit distribution departs from Benford's law.",
    }


def test_rounded_float_metrics_must_be_correctly_rounded(
    verifier: ClaimVerifier, findings: tuple[Finding, ...]
) -> None:
    benford = first(findings, "benford")
    mad = Decimal(str(benford.metric("mad")))
    correct = str(mad.quantize(Decimal("0.001")))
    wrong = str(mad.quantize(Decimal("0.001")) + Decimal("0.001"))

    right_verdict = verify_one(verifier, benford, benford_claim(benford, "mad", correct))
    wrong_verdict = verify_one(verifier, benford, benford_claim(benford, "mad", wrong))
    zero_verdict = verify_one(verifier, benford, benford_claim(benford, "p_value", "0.000000"))

    assert right_verdict.status is ClaimStatus.VERIFIED
    assert [i.reason for i in wrong_verdict.issues] == [Reason.VALUE_MISMATCH]
    assert [i.reason for i in zero_verdict.issues] == [Reason.VALUE_MISMATCH]


def test_text_metrics_are_not_numbers(
    verifier: ClaimVerifier, findings: tuple[Finding, ...]
) -> None:
    outlier = first(findings, "vendor_outliers")
    payment = next(e for e in outlier.evidence if e.source_table is SourceTable.PAYMENTS)
    claim = {
        "claim_id": "C1",
        "claim_type": "calculation",
        "statement": "The scale method is reported.",
        "transaction_ids": [payment.source_record_id],
        "numerical_values": [{"name": "scale_method", "value": 1, "unit": "score"}],
        "explanation": "e",
    }

    assert [i.reason for i in verify_one(verifier, outlier, claim).issues] == [
        Reason.VALUE_NOT_NUMERIC
    ]


# --- 6. Claim types -------------------------------------------------------------------


def test_compatibility_table_covers_every_rule() -> None:
    assert set(RULE_CLAIM_TYPES) == {rule_id for rule_id, _ in RULE_REGISTRY}


def test_relationship_claims_do_not_follow_from_benford_findings(
    verifier: ClaimVerifier, findings: tuple[Finding, ...]
) -> None:
    benford = first(findings, "benford")
    claim = {
        "claim_id": "C1",
        "claim_type": "relationship",
        "statement": "The vendor is linked to its own record.",
        "evidence_ids": [benford.evidence[0].evidence_id],
        "explanation": "e",
    }

    reasons_found = [i.reason for i in verify_one(verifier, benford, claim).issues]

    assert Reason.CLAIM_TYPE_INCOMPATIBLE in reasons_found


def test_unknown_rule_allows_only_interpretations(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], tables: dict[str, pd.DataFrame]
) -> None:
    vendor_id = tables["vendors"]["vendor_id"].iloc[0]
    entity = EntityReference(entity_type=EntityType.VENDOR, entity_id=vendor_id)
    evidence = Evidence(
        evidence_id=make_evidence_id(SourceTable.VENDORS, vendor_id, ["name"]),
        source_table=SourceTable.VENDORS,
        source_record_id=vendor_id,
        fields=(FieldValue(field="name", value=tables["vendors"]["name"].iloc[0]),),
        explanation="Vendor under review.",
    )
    manual = Finding(
        finding_id=make_finding_id("manual_review", findings[0].dataset_id, [entity]),
        rule_id="manual_review",
        dataset_id=findings[0].dataset_id,
        severity=Severity.LOW,
        risk_score=0.1,
        title="Manual review",
        description="Selected manually.",
        entities=(entity,),
        evidence=(evidence,),
    )
    claim = {
        "claim_id": "C1",
        "claim_type": "record_fact",
        "statement": f"Vendor {vendor_id} is on record.",
        "evidence_ids": [evidence.evidence_id],
        "explanation": "e",
    }

    verdict = verify_one(ClaimVerifier(database, [manual]), manual, claim)

    assert [i.reason for i in verdict.issues] == [Reason.CLAIM_TYPE_INCOMPATIBLE]


def test_relationship_needs_two_records(verifier: ClaimVerifier, split: Split) -> None:
    claim = relationship(
        split,
        transaction_ids=[split.payment_ids[0]],
        statement=f"Payment {split.payment_ids[0]} was approved by {split.approver_id}.",
    )

    assert [i.reason for i in verify_one(verifier, split.finding, claim).issues] == [
        Reason.TOO_FEW_RECORDS
    ]


def test_factual_claim_without_citations_is_rejected_however_plausible(
    verifier: ClaimVerifier, split: Split
) -> None:
    claim = relationship(split, transaction_ids=[], statement="All payments share an approver.")

    verdict = verify_one(verifier, split.finding, claim)

    assert verdict.status is ClaimStatus.REJECTED
    assert Reason.NO_CITATIONS in [i.reason for i in verdict.issues]


def test_record_fact_with_unsourced_value_is_rejected(
    verifier: ClaimVerifier, split: Split
) -> None:
    value = amount_value(split)
    del value["source_record_id"], value["source_field"]

    verdict = verify_one(verifier, split.finding, record_fact(split, numerical_values=[value]))

    assert [i.reason for i in verdict.issues] == [Reason.UNSOURCED_RECORD_VALUE]


def test_interpretations_are_never_verified(verifier: ClaimVerifier, split: Split) -> None:
    verdict = verify_one(verifier, split.finding, interpretation())

    assert verdict.status is ClaimStatus.NOT_VERIFIABLE
    assert verdict.issues == ()


def test_numbers_in_interpretations_are_rejected(verifier: ClaimVerifier, split: Split) -> None:
    claim = interpretation(statement="About 90 percent of such patterns are deliberate.")

    verdict = verify_one(verifier, split.finding, claim)

    assert [i.reason for i in verdict.issues] == [Reason.STATEMENT_NUMBER_UNDECLARED]


# --- Never accepted for being well-written --------------------------------------------


def test_a_polished_claim_with_one_wrong_figure_is_rejected(
    verifier: ClaimVerifier, split: Split
) -> None:
    claim = calculation(split)
    claim["explanation"] = (
        "Having carefully reconciled every payment against the ledger, the combined total "
        "is beyond doubt and fully consistent with the evidence."
    )
    claim["numerical_values"][1]["value"] = str(split.combined - Decimal("0.01"))
    claim["statement"] = f"The {split.count} payments total INR {split.combined - Decimal('0.01')}."

    assert verify_one(verifier, split.finding, claim).status is ClaimStatus.REJECTED


def test_every_problem_in_a_claim_is_reported(verifier: ClaimVerifier, split: Split) -> None:
    claim = record_fact(
        split,
        evidence_ids=["E-0123456789abcdef"],
        transaction_ids=[split.payment_ids[0], "PAY999999"],
        statement=f"Payment {split.payment_ids[0]} was INR 1.00 on 1999-01-01.",
        numerical_values=[amount_value(split, value="1.00")],
    )

    found = set(reasons(verifier.verify(response(split.finding, claim)), "C1"))

    assert found == {
        Reason.EVIDENCE_NOT_FOUND,
        Reason.TRANSACTION_NOT_FOUND,
        Reason.VALUE_MISMATCH,
        Reason.STATEMENT_DATE_UNSUPPORTED,
    }


def test_rejected_claims_explain_themselves(verifier: ClaimVerifier, split: Split) -> None:
    claim = record_fact(split, evidence_ids=["E-0123456789abcdef"])

    report = verifier.verify(response(split.finding, claim, relationship(split)))

    assert [v.claim_id for v in report.rejected_claims] == ["C1"]
    assert [v.claim_id for v in report.verified_claims] == ["C3"]
    for issue in report.rejected_claims[0].issues:
        assert issue.reason and issue.message


# --- 7. Recommended actions -----------------------------------------------------------


def test_actions_outside_the_allowed_set_are_rejected(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Split
) -> None:
    narrowed = ClaimVerifier(
        database, findings, allowed_actions=[RecommendedAction.REQUEST_SUPPORTING_DOCUMENTS]
    )

    report = narrowed.verify(response(split.finding, record_fact(split)))

    assert not report.recommendation.accepted
    assert [i.reason for i in report.recommendation.issues] == [Reason.ACTION_NOT_ALLOWED]


def test_allowed_actions_must_be_real_actions(
    database: AnalyticalDatabase, findings: tuple[Finding, ...]
) -> None:
    with pytest.raises(ValueError, match="block_vendor"):
        ClaimVerifier(database, findings, allowed_actions=["block_vendor"])  # type: ignore[list-item]


@pytest.mark.parametrize(
    ("rule_id", "action", "accepted"),
    [
        ("split_payments", "compare_with_purchase_order", True),
        ("benford", "compare_with_purchase_order", False),
        ("benford", "review_approval_records", False),
        ("benford", "review_vendor_master_data", True),
        ("duplicate_invoices", "review_approval_records", True),
        ("split_payments", "request_supporting_documents", True),
    ],
)
def test_actions_must_suit_the_finding(
    verifier: ClaimVerifier,
    findings: tuple[Finding, ...],
    rule_id: str,
    action: str,
    accepted: bool,
) -> None:
    finding = first(findings, rule_id)

    report = verifier.verify(response(finding, interpretation(), recommended_action=action))

    assert report.recommendation.accepted is accepted
    if not accepted:
        assert [i.reason for i in report.recommendation.issues] == [Reason.ACTION_NOT_APPLICABLE]


def test_related_findings_need_another_finding_sharing_an_entity(
    database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Split
) -> None:
    shares = [
        f for f in findings if f != split.finding and set(f.entities) & set(split.finding.entities)
    ]
    assert shares
    alone = ClaimVerifier(database, [split.finding])
    together = ClaimVerifier(database, [split.finding, shares[0]])
    claims = (record_fact(split),)

    without = alone.verify(
        response(split.finding, *claims, recommended_action="review_related_findings")
    )
    with_other = together.verify(
        response(split.finding, *claims, recommended_action="review_related_findings")
    )

    assert not without.recommendation.accepted
    assert with_other.recommendation.accepted


def test_escalation_needs_a_verified_claim(verifier: ClaimVerifier, split: Split) -> None:
    escalate = {"recommended_action": "escalate_to_senior_reviewer"}

    unsupported = verifier.verify(response(split.finding, interpretation(), **escalate))
    supported = verifier.verify(response(split.finding, record_fact(split), **escalate))

    assert [i.reason for i in unsupported.recommendation.issues] == [
        Reason.ACTION_UNSUPPORTED_BY_VERIFIED_CLAIMS
    ]
    assert supported.recommendation.accepted


def test_responses_built_without_validation_are_validated_again(
    verifier: ClaimVerifier, split: Split
) -> None:
    valid = response(split.finding, record_fact(split))
    forged = InvestigatorResponse.model_construct(
        **(valid.__dict__ | {"recommended_action": "confirm_fraud"})
    )

    with pytest.warns(UserWarning), pytest.raises(ValidationError, match="recommended_action"):
        verifier.verify(forged)


def test_only_investigator_responses_are_accepted(verifier: ClaimVerifier) -> None:
    with pytest.raises(TypeError, match="InvestigatorResponse"):
        verifier.verify({"finding_id": "F-x"})  # type: ignore[arg-type]


# --- Setup ----------------------------------------------------------------------------


def test_database_with_ground_truth_is_refused(
    tables: dict[str, pd.DataFrame], findings: tuple[Finding, ...]
) -> None:
    with AnalyticalDatabase.in_memory() as database:
        database.load_tables(tables)
        database.connection.execute("CREATE TABLE ground_truth (entity_id VARCHAR)")

        with pytest.raises(VerifierContextError, match="ground_truth"):
            ClaimVerifier(database, findings)


def test_invalid_scopes_are_refused(
    database: AnalyticalDatabase, findings: tuple[Finding, ...]
) -> None:
    with pytest.raises(VerifierContextError, match="at least one"):
        ClaimVerifier(database, [])
    with pytest.raises(VerifierContextError, match="repeated"):
        ClaimVerifier(database, [findings[0], findings[0]])
    with pytest.raises(TypeError, match="Finding objects"):
        ClaimVerifier(database, ["F-1"])  # type: ignore[list-item]
    other = findings[0].model_copy(update={"dataset_id": "synthetic-other"})
    with pytest.raises(VerifierContextError, match="synthetic-other"):
        ClaimVerifier(database, [other])


def test_verifier_for_a_case_uses_the_stored_findings(
    tmp_path: Path, database: AnalyticalDatabase, findings: tuple[Finding, ...], split: Split
) -> None:
    with ApplicationDatabase.open(tmp_path / "app.sqlite") as application:
        case_id = application.create_case(
            title="t", dataset_id=split.finding.dataset_id, created_by="a", findings=[split.finding]
        )
        empty_id = application.create_case(title="t", dataset_id="d", created_by="a")

        report = ClaimVerifier.for_case(application, case_id, database).verify(
            response(split.finding, record_fact(split))
        )

        assert [v.claim_id for v in report.verified_claims] == ["C1"]
        with pytest.raises(VerifierContextError, match="no findings"):
            ClaimVerifier.for_case(application, empty_id, database)


def test_report_lookup_of_an_unknown_claim_fails(verifier: ClaimVerifier, split: Split) -> None:
    report = verifier.verify(response(split.finding, record_fact(split)))

    with pytest.raises(KeyError):
        report.verdict("C9")


def test_shared_record_queries_are_fixed_selects() -> None:
    for sql in [*records.LINK_SQL.values(), *records.RECORD_SQL.values()]:
        assert sql.startswith("SELECT ") and ";" not in sql
        assert set(re.findall(r"\bFROM\s+(\w+)", sql)) <= set(TABLES_BY_NAME)


def test_missing_record_behind_stored_evidence_is_rejected(
    tables: dict[str, pd.DataFrame], findings: tuple[Finding, ...], split: Split
) -> None:
    # Stored findings outlive the analytical data: if a record they cite has gone, claims
    # that rely on it cannot be verified.
    payments = tables["payments"]
    kept = payments[payments["payment_id"] != split.payment_ids[0]]
    with AnalyticalDatabase.in_memory() as database:
        database.load_tables(tables | {"payments": kept})
        stale = ClaimVerifier(database, [split.finding])

        verdict = verify_one(stale, split.finding, record_fact(split))

    assert Reason.EVIDENCE_RECORD_MISSING in [i.reason for i in verdict.issues]


def test_id_related_in_two_tables_is_ambiguous(
    monkeypatch: pytest.MonkeyPatch, verifier: ClaimVerifier, split: Split
) -> None:
    # Generated IDs have table prefixes, but imported data need not: an ID that is both a
    # purchase order and a payment cannot be cited without saying which one is meant.
    real = records.related_transactions

    def overlapping(database: AnalyticalDatabase, finding: Finding) -> records.RelatedTransactions:
        related = real(database, finding)
        clash = split.payment_ids[0]
        linked = dict(related.linked)
        linked[SourceTable.PURCHASE_ORDERS] = linked[SourceTable.PURCHASE_ORDERS] | {clash}
        return records.RelatedTransactions(referenced=related.referenced, linked=linked)

    monkeypatch.setattr("src.agents.verifier.related_transactions", overlapping)

    verdict = verify_one(verifier, split.finding, record_fact(split))

    assert Reason.TRANSACTION_AMBIGUOUS in [i.reason for i in verdict.issues]


def test_fetching_no_records_runs_no_query(database: AnalyticalDatabase) -> None:
    assert records.fetch_records(database, SourceTable.PAYMENTS, []) == {}
