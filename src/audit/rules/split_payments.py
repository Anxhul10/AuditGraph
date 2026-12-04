"""Split-payment rule: related payments that each stay below the approval limit but
together reach it.

The approval limit is read from the shared rules configuration
(``settings.approval_limit`` in ``config/rules.yaml``) and passed to SQL as a bound
parameter; it is never written into this module.

Grouping assumptions
--------------------
1. Candidates are payments strictly below the approval limit. A payment at or above
   the limit already needs higher approval, so it is not part of a split.
2. Payments are *related* when they settle the same invoice (and therefore go to the
   same vendor). Sharing a vendor alone is not enough: a busy vendor receives many
   unrelated payments, and grouping on vendor (even vendor plus approver) flagged
   ordinary payment runs during development. Splitting one purchase across *separate*
   invoices is consequently not covered by this rule.
3. A window starts at each candidate payment and covers candidates on the same invoice
   paid on the same calendar date or up to ``window_days`` (default 7) dates later, so
   instalments spread over months are not grouped.
4. A window qualifies when it holds at least two candidates whose total is at or
   above the approval limit ("at or above" is the approval rule in ``rules.yaml``).
5. Overlapping qualifying windows on the same invoice are merged into one cluster, so
   a payment is reported in only one finding. A merged cluster can span more than
   ``window_days``.
6. Scoring is fixed: one approver for every payment in the cluster -> high severity,
   risk 0.85 (each piece stays within one person's authority); several approvers ->
   medium, risk 0.65.

Detection runs entirely in DuckDB SQL. Findings are concerns for review, not
conclusions. The rule reads only the analytical database, which never contains ground
truth.
"""

from decimal import Decimal
from itertools import groupby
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

RULE_ID = "split_payments"
DEFAULT_WINDOW_DAYS = 7
SINGLE_APPROVER_RISK = (Severity.HIGH, 0.85)
SEVERAL_APPROVERS_RISK = (Severity.MEDIUM, 0.65)
EVIDENCE_FIELDS: tuple[str, ...] = (
    "vendor_id",
    "invoice_id",
    "amount",
    "approver_id",
    "creator_id",
    "paid_at",
)

SPLIT_PAYMENTS_SQL = """
WITH parameters AS (
    SELECT CAST($approval_limit AS DECIMAL(18, 2)) AS approval_limit,
           CAST($window_days AS INTEGER) AS window_days
),
candidates AS (
    SELECT p.payment_id, p.invoice_id, p.vendor_id, p.approver_id, p.creator_id,
           p.amount, p.paid_at, CAST(p.paid_at AS DATE) AS paid_date
    FROM payments AS p, parameters
    WHERE p.amount < parameters.approval_limit
),
qualifying_windows AS (
    SELECT
        anchor.payment_id AS anchor_id,
        anchor.invoice_id,
        anchor.paid_at AS window_start,
        max(member.paid_at) AS window_end
    FROM candidates AS anchor
    JOIN candidates AS member
      ON member.invoice_id = anchor.invoice_id
     AND member.paid_at >= anchor.paid_at
     AND member.paid_date <= anchor.paid_date + (SELECT window_days FROM parameters)
    GROUP BY anchor.payment_id, anchor.invoice_id, anchor.paid_at
    HAVING count(*) >= 2
       AND sum(member.amount) >= (SELECT approval_limit FROM parameters)
),
flagged_starts AS (
    SELECT
        *,
        CASE
            WHEN window_start <= max(window_end) OVER (
                PARTITION BY invoice_id
                ORDER BY window_start, anchor_id
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ) THEN 0
            ELSE 1
        END AS starts_cluster
    FROM qualifying_windows
),
numbered AS (
    SELECT
        *,
        sum(starts_cluster) OVER (
            PARTITION BY invoice_id
            ORDER BY window_start, anchor_id
            ROWS UNBOUNDED PRECEDING
        ) AS cluster_number
    FROM flagged_starts
),
clusters AS (
    SELECT invoice_id, cluster_number,
           min(window_start) AS first_paid_at,
           max(window_end) AS last_paid_at
    FROM numbered
    GROUP BY invoice_id, cluster_number
),
members AS (
    SELECT c.cluster_number, c.first_paid_at, c.last_paid_at, p.*
    FROM clusters AS c
    JOIN candidates AS p
      ON p.invoice_id = c.invoice_id
     AND p.paid_at BETWEEN c.first_paid_at AND c.last_paid_at
),
cluster_totals AS (
    SELECT invoice_id, cluster_number,
           count(*) AS payment_count,
           sum(amount) AS combined_amount,
           max(amount) AS largest_amount,
           count(DISTINCT approver_id) AS approver_count
    FROM members
    GROUP BY invoice_id, cluster_number
)
SELECT m.*, t.payment_count, t.combined_amount, t.largest_amount, t.approver_count,
       i.amount AS invoice_amount
FROM members AS m
JOIN cluster_totals AS t USING (invoice_id, cluster_number)
JOIN invoices AS i USING (invoice_id)
ORDER BY m.vendor_id, m.invoice_id, m.cluster_number, m.paid_at, m.payment_id
"""


def _evidence(row: dict[str, Any], approval_limit: Decimal) -> Evidence:
    return Evidence(
        evidence_id=make_evidence_id(SourceTable.PAYMENTS, row["payment_id"], EVIDENCE_FIELDS),
        source_table=SourceTable.PAYMENTS,
        source_record_id=row["payment_id"],
        fields=tuple(FieldValue(field=name, value=row[name]) for name in EVIDENCE_FIELDS),
        explanation=(
            f"Payment {row['payment_id']} of {row['amount']} on invoice {row['invoice_id']} "
            f"is below the approval limit of {approval_limit}, but it is one of "
            f"{row['payment_count']} payments on that invoice within a short period "
            f"that total {row['combined_amount']}."
        ),
    )


def _invoice_evidence(row: dict[str, Any]) -> Evidence:
    fields = ("vendor_id", "amount")
    return Evidence(
        evidence_id=make_evidence_id(SourceTable.INVOICES, row["invoice_id"], fields),
        source_table=SourceTable.INVOICES,
        source_record_id=row["invoice_id"],
        fields=(
            FieldValue(field="vendor_id", value=row["vendor_id"]),
            FieldValue(field="amount", value=row["invoice_amount"]),
        ),
        explanation=(
            f"Invoice {row['invoice_id']} of {row['invoice_amount']} is the bill these "
            "payments settle; it links them as related payments."
        ),
    )


def _finding(
    dataset_id: str, rows: list[dict[str, Any]], approval_limit: Decimal, window_days: int
) -> Finding:
    first = rows[0]
    vendor_id, invoice_id = first["vendor_id"], first["invoice_id"]
    payment_ids = [row["payment_id"] for row in rows]
    approvers = sorted({row["approver_id"] for row in rows})
    single_approver = len(approvers) == 1
    severity, risk_score = SINGLE_APPROVER_RISK if single_approver else SEVERAL_APPROVERS_RISK
    span_days = (first["last_paid_at"].date() - first["first_paid_at"].date()).days
    entities = (
        EntityReference(entity_type=EntityType.VENDOR, entity_id=vendor_id),
        EntityReference(entity_type=EntityType.INVOICE, entity_id=invoice_id),
        *(EntityReference(entity_type=EntityType.EMPLOYEE, entity_id=a) for a in approvers),
        *(EntityReference(entity_type=EntityType.PAYMENT, entity_id=p) for p in payment_ids),
    )
    approver_note = (
        f"All were approved by {approvers[0]}."
        if single_approver
        else f"They were approved by {len(approvers)} different employees: {', '.join(approvers)}."
    )
    return Finding(
        finding_id=make_finding_id(RULE_ID, dataset_id, entities),
        rule_id=RULE_ID,
        dataset_id=dataset_id,
        severity=severity,
        risk_score=risk_score,
        title=(
            f"{len(rows)} below-limit payments on invoice {invoice_id} total "
            f"{first['combined_amount']}"
        ),
        description=(
            f"Invoice {invoice_id} from vendor {vendor_id} was paid in {len(rows)} payments "
            f"within {span_days} day(s), each below the approval limit of {approval_limit}, "
            f"together totalling {first['combined_amount']}. {approver_note} The pattern is "
            "consistent with a payment split to stay within approval authority and should "
            "be reviewed."
        ),
        entities=entities,
        evidence=(
            _invoice_evidence(first),
            *(_evidence(row, approval_limit) for row in rows),
        ),
        metrics=(
            Metric(name="payment_count", value=int(first["payment_count"])),
            Metric(name="combined_amount", value=Decimal(first["combined_amount"])),
            Metric(name="largest_amount", value=Decimal(first["largest_amount"])),
            Metric(name="approval_limit", value=approval_limit),
            Metric(name="approver_count", value=int(first["approver_count"])),
            Metric(name="span_days", value=span_days),
            Metric(name="window_days", value=window_days),
        ),
    )


def detect_split_payments(
    database: AnalyticalDatabase, rules: RulesConfig, window_days: int = DEFAULT_WINDOW_DAYS
) -> list[Finding]:
    """Return one finding per cluster of related below-limit payments that reach the limit.

    See the module docstring for the grouping assumptions. Returns an empty list when
    the rule is disabled. Findings are ordered by vendor, invoice and time.

    Raises:
        TypeError, ValueError: if ``window_days`` is not a positive integer.
    """
    if isinstance(window_days, bool) or not isinstance(window_days, int):
        raise TypeError(f"window_days must be an int, got {type(window_days).__name__}")
    if window_days < 1:
        raise ValueError(f"window_days must be at least 1, got {window_days}")
    if not rules.rules.split_payments.enabled:
        return []

    approval_limit = rules.settings.approval_limit
    dataset_id = current_dataset_id(database)
    rows = database.fetch_records(
        SPLIT_PAYMENTS_SQL, {"approval_limit": approval_limit, "window_days": window_days}
    )
    return [
        _finding(dataset_id, list(group), approval_limit, window_days)
        for _, group in groupby(rows, key=lambda row: (row["invoice_id"], row["cluster_number"]))
    ]
