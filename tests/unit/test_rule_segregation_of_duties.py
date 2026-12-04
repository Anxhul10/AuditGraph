from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from src.audit.models import EntityType, Finding, Severity, SourceTable
from src.audit.rules import segregation_of_duties
from src.audit.rules.segregation_of_duties import (
    RULE_ID,
    detect_segregation_of_duties_violations,
)
from src.config import RulesConfig, load_rules
from tests.unit.rule_fixtures import invoice, load_database, payment

LIMIT = load_rules().settings.approval_limit


def rules_with(enabled: bool = True, limit: Decimal | None = None) -> RulesConfig:
    settings = load_rules().model_dump()
    settings["rules"]["segregation_of_duties"]["enabled"] = enabled
    if limit is not None:
        settings["settings"]["approval_limit"] = limit
    return RulesConfig.model_validate(settings)


def detect(payments: list[dict[str, Any]], rules: RulesConfig | None = None) -> list[Finding]:
    invoices = [
        invoice(
            p["invoice_id"], f"N-{p['invoice_id']}", vendor_id=p["vendor_id"], amount=p["amount"]
        )
        for p in payments
    ]
    with load_database(invoices, payments) as database:
        return detect_segregation_of_duties_violations(database, rules or load_rules())


def ref(finding: Finding, entity_type: EntityType) -> list[str]:
    return [e.entity_id for e in finding.entities if e.entity_type is entity_type]


# --- Negative cases -------------------------------------------------------------------


def test_payments_with_separate_creator_and_approver_are_not_flagged() -> None:
    payments = [
        payment("PAY1", "INV1", creator_id="E000001", approver_id="E000002"),
        payment("PAY2", "INV2", creator_id="E000002", approver_id="E000003"),
    ]

    assert detect(payments) == []


def test_employee_who_creates_one_payment_and_approves_another_is_not_flagged() -> None:
    payments = [
        payment("PAY1", "INV1", creator_id="E000001", approver_id="E000002"),
        payment("PAY2", "INV2", creator_id="E000002", approver_id="E000001"),
    ]

    assert detect(payments) == []


def test_no_payments_means_no_findings() -> None:
    assert detect([]) == []


def test_disabled_rule_returns_no_findings() -> None:
    payments = [payment("PAY1", "INV1", creator_id="E000001", approver_id="E000001")]

    assert detect(payments, rules_with(enabled=False)) == []
    assert len(detect(payments, rules_with(enabled=True))) == 1


# --- Positive cases -------------------------------------------------------------------


def test_self_approved_payment_is_flagged_with_payment_and_employee_references() -> None:
    payments = [
        payment("PAY1", "INV1", creator_id="E000002", approver_id="E000002", amount=5_000.0),
        payment("PAY2", "INV2", creator_id="E000001", approver_id="E000003"),
    ]

    (finding,) = detect(payments)

    assert finding.rule_id == RULE_ID
    assert ref(finding, EntityType.PAYMENT) == ["PAY1"]
    assert ref(finding, EntityType.EMPLOYEE) == ["E000002"]
    assert ref(finding, EntityType.VENDOR) == ["V000001"]


def test_evidence_quotes_the_payment_roles_and_the_employee_record() -> None:
    payments = [
        payment(
            "PAY1",
            "INV1",
            creator_id="E000002",
            approver_id="E000002",
            amount=5_000.0,
            paid_at=datetime(2025, 7, 1, 11, 30),
        )
    ]

    (finding,) = detect(payments)

    payment_evidence, employee_evidence = finding.evidence
    assert payment_evidence.source_table is SourceTable.PAYMENTS
    assert payment_evidence.source_record_id == "PAY1"
    assert payment_evidence.value_of("creator_id") == "E000002"
    assert payment_evidence.value_of("approver_id") == "E000002"
    assert payment_evidence.value_of("amount") == Decimal("5000.00")
    assert payment_evidence.value_of("invoice_id") == "INV1"
    assert payment_evidence.value_of("paid_at") == datetime(2025, 7, 1, 11, 30)
    assert employee_evidence.source_table is SourceTable.EMPLOYEES
    assert employee_evidence.source_record_id == "E000002"
    assert employee_evidence.value_of("name") == "Employee 2"
    assert employee_evidence.value_of("department") == "Finance"


def test_each_affected_payment_is_its_own_finding_in_stable_order() -> None:
    payments = [
        payment(
            "PAY3",
            "INV3",
            creator_id="E000003",
            approver_id="E000003",
            paid_at=datetime(2025, 6, 1, 9),
        ),
        payment(
            "PAY1",
            "INV1",
            creator_id="E000001",
            approver_id="E000001",
            paid_at=datetime(2025, 6, 5, 9),
        ),
        payment(
            "PAY2",
            "INV2",
            creator_id="E000001",
            approver_id="E000001",
            paid_at=datetime(2025, 6, 3, 9),
        ),
    ]

    findings = detect(payments)

    assert [ref(f, EntityType.PAYMENT)[0] for f in findings] == ["PAY2", "PAY1", "PAY3"]
    assert len({f.finding_id for f in findings}) == 3
    assert [f.metric("employee_violation_count") for f in findings] == [2, 2, 1]
    assert "1 other payment(s)" in findings[0].description
    assert "other payment" not in findings[2].description


def test_payment_at_or_above_the_approval_limit_is_high_severity() -> None:
    payments = [
        payment("PAY1", "INV1", creator_id="E000001", approver_id="E000001", amount=float(LIMIT)),
        payment(
            "PAY2", "INV2", creator_id="E000002", approver_id="E000002", amount=float(LIMIT) - 0.01
        ),
    ]

    high, medium = sorted(detect(payments), key=lambda f: ref(f, EntityType.PAYMENT)[0])

    assert (high.severity, high.risk_score) == (Severity.HIGH, 0.85)
    assert high.metric("at_or_above_approval_limit") is True
    assert (medium.severity, medium.risk_score) == (Severity.MEDIUM, 0.6)
    assert medium.metric("at_or_above_approval_limit") is False
    assert high.metric("approval_limit") == LIMIT


def test_severity_follows_the_configured_approval_limit() -> None:
    payments = [
        payment("PAY1", "INV1", creator_id="E000001", approver_id="E000001", amount=5_000.0)
    ]

    (default,) = detect(payments)
    (lowered,) = detect(payments, rules_with(limit=Decimal("1000")))

    assert default.severity is Severity.MEDIUM
    assert lowered.severity is Severity.HIGH


def test_evidence_values_match_the_stored_records() -> None:
    payments = [
        payment("PAY1", "INV1", creator_id="E000003", approver_id="E000003", amount=1234.56)
    ]
    invoices = [invoice("INV1", "N-1", amount=1234.56)]

    with load_database(invoices, payments) as database:
        (finding,) = detect_segregation_of_duties_violations(database, load_rules())
        for evidence in finding.evidence:
            key = "payment_id" if evidence.source_table is SourceTable.PAYMENTS else "employee_id"
            (stored,) = database.fetch_records(
                f"SELECT * FROM {evidence.source_table.value} WHERE {key} = ?",
                [evidence.source_record_id],
            )
            for field in evidence.fields:
                assert field.value == stored[field.field]


# --- Safety ---------------------------------------------------------------------------


def test_output_is_deterministic() -> None:
    payments = [
        payment("PAY1", "INV1", creator_id="E000001", approver_id="E000001"),
        payment("PAY2", "INV2", creator_id="E000002", approver_id="E000002"),
    ]

    assert detect(payments) == detect(list(reversed(payments)))


def test_rule_module_does_not_touch_ground_truth() -> None:
    source = Path(segregation_of_duties.__file__).read_text(encoding="utf-8").lower()
    source = source.replace("never contains ground truth", "")

    for forbidden in ("ground_truth", "src.evaluation", "src.generate", "injected"):
        assert forbidden not in source, forbidden


def test_findings_use_neutral_wording() -> None:
    (finding,) = detect([payment("PAY1", "INV1", creator_id="E000001", approver_id="E000001")])

    assert "fraud" not in finding.description.lower()
    assert "documented exception" in finding.description
