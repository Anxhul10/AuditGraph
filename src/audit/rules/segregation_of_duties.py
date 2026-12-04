"""Segregation-of-duties rule: a payment created and approved by the same employee.

Detection is a DuckDB SQL join of payments to employees where
``creator_id = approver_id``. Each affected payment becomes its own finding, so every
violation can be reviewed and closed separately.

Evidence quotes the payment (creator, approver, amount, vendor, invoice, time) and the
employee record (name, department). Metrics include how many self-approved payments
the same employee has in the dataset.

Scoring uses the shared approval limit (``settings.approval_limit``):

* amount at or above the limit -> high severity, risk 0.85: one person both created and
  approved a payment that also needed higher-level approval;
* below the limit -> medium severity, risk 0.6.

Findings are concerns for review, not conclusions: there may be a documented exception.
The rule reads only the analytical database, which never contains ground truth.
"""

from decimal import Decimal
from typing import Any

from src.audit.dataset import current_dataset_id
from src.audit.models import (
    EntityReference,
    EntityType,
    Evidence,
    FieldValue,
    Finding,
    Metric,
    Severity,
    SourceTable,
    make_evidence_id,
    make_finding_id,
)
from src.config import RulesConfig
from src.storage.analytical_db import AnalyticalDatabase

RULE_ID = "segregation_of_duties"
AT_OR_ABOVE_LIMIT_RISK = (Severity.HIGH, 0.85)
BELOW_LIMIT_RISK = (Severity.MEDIUM, 0.6)
PAYMENT_FIELDS: tuple[str, ...] = (
    "creator_id",
    "approver_id",
    "amount",
    "vendor_id",
    "invoice_id",
    "paid_at",
)
EMPLOYEE_FIELDS: tuple[str, ...] = ("name", "department")

SELF_APPROVED_PAYMENTS_SQL = """
WITH self_approved AS (
    SELECT p.payment_id, p.creator_id, p.approver_id, p.amount, p.vendor_id,
           p.invoice_id, p.paid_at
    FROM payments AS p
    WHERE p.creator_id = p.approver_id
)
SELECT
    s.*,
    e.employee_id,
    e.name,
    e.department,
    count(*) OVER (PARTITION BY s.approver_id) AS employee_violation_count
FROM self_approved AS s
JOIN employees AS e ON e.employee_id = s.approver_id
ORDER BY s.approver_id, s.paid_at, s.payment_id
"""


def _finding(dataset_id: str, row: dict[str, Any], approval_limit: Decimal) -> Finding:
    payment_id, employee_id, amount = row["payment_id"], row["employee_id"], row["amount"]
    at_or_above_limit = amount >= approval_limit
    severity, risk_score = AT_OR_ABOVE_LIMIT_RISK if at_or_above_limit else BELOW_LIMIT_RISK
    entities = (
        EntityReference(entity_type=EntityType.PAYMENT, entity_id=payment_id),
        EntityReference(entity_type=EntityType.EMPLOYEE, entity_id=employee_id),
        EntityReference(entity_type=EntityType.VENDOR, entity_id=row["vendor_id"]),
    )
    limit_note = (
        f"The amount is at or above the approval limit of {approval_limit}, so it also "
        "needed higher-level approval."
        if at_or_above_limit
        else f"The amount is below the approval limit of {approval_limit}."
    )
    others = row["employee_violation_count"] - 1
    history_note = (
        f" The same employee created and approved {others} other payment(s) in this dataset."
        if others
        else ""
    )
    return Finding(
        finding_id=make_finding_id(RULE_ID, dataset_id, entities),
        rule_id=RULE_ID,
        dataset_id=dataset_id,
        severity=severity,
        risk_score=risk_score,
        title=f"Payment {payment_id} created and approved by {employee_id}",
        description=(
            f"Payment {payment_id} of {amount} to vendor {row['vendor_id']} was both created "
            f"and approved by {employee_id} ({row['name']}, {row['department']}), so no "
            f"second person reviewed it. {limit_note}{history_note} The payment should be "
            "reviewed and any documented exception confirmed."
        ),
        entities=entities,
        evidence=(
            Evidence(
                evidence_id=make_evidence_id(SourceTable.PAYMENTS, payment_id, PAYMENT_FIELDS),
                source_table=SourceTable.PAYMENTS,
                source_record_id=payment_id,
                fields=tuple(FieldValue(field=name, value=row[name]) for name in PAYMENT_FIELDS),
                explanation=(
                    f"Payment {payment_id} records {row['creator_id']} as creator and "
                    f"{row['approver_id']} as approver: the same employee."
                ),
            ),
            Evidence(
                evidence_id=make_evidence_id(SourceTable.EMPLOYEES, employee_id, EMPLOYEE_FIELDS),
                source_table=SourceTable.EMPLOYEES,
                source_record_id=employee_id,
                fields=tuple(FieldValue(field=name, value=row[name]) for name in EMPLOYEE_FIELDS),
                explanation=f"Employee {employee_id} is the person who held both roles.",
            ),
        ),
        metrics=(
            Metric(name="amount", value=amount),
            Metric(name="approval_limit", value=approval_limit),
            Metric(name="at_or_above_approval_limit", value=at_or_above_limit),
            Metric(name="employee_violation_count", value=int(row["employee_violation_count"])),
        ),
    )


def detect_segregation_of_duties_violations(
    database: AnalyticalDatabase, rules: RulesConfig
) -> list[Finding]:
    """Return one finding per payment whose creator is also its approver.

    Returns an empty list when the rule is disabled. Findings are ordered by employee,
    payment time and payment ID.
    """
    if not rules.rules.segregation_of_duties.enabled:
        return []
    dataset_id = current_dataset_id(database)
    approval_limit = rules.settings.approval_limit
    return [
        _finding(dataset_id, row, approval_limit)
        for row in database.fetch_records(SELF_APPROVED_PAYMENTS_SQL)
    ]
