"""Duplicate-invoice rule: one vendor, one invoice number, more than one invoice record.

Detection runs as a single DuckDB query. Invoice numbers are compared after trimming
surrounding spaces and ignoring case, so ``INV-1`` and `` inv-1`` count as the same
number; evidence quotes each invoice's stored value unchanged.

Each group becomes one finding, listing the vendor and every invoice in the group, with
one evidence item per invoice. Scoring is fixed and explainable:

* all invoices in the group have the same amount -> high severity, risk 0.9
  (looks like a resubmission of the same bill);
* amounts differ -> medium severity, risk 0.6 (may be a numbering error).

A finding is a concern for review, not a conclusion. The rule reads only the
analytical database, which never contains ground truth.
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

RULE_ID = "duplicate_invoices"
SAME_AMOUNT_RISK = (Severity.HIGH, 0.9)
DIFFERENT_AMOUNT_RISK = (Severity.MEDIUM, 0.6)
EVIDENCE_FIELDS: tuple[str, ...] = (
    "invoice_number",
    "vendor_id",
    "po_id",
    "amount",
    "invoice_date",
)

DUPLICATE_INVOICES_SQL = """
WITH keyed AS (
    SELECT
        invoice_id,
        invoice_number,
        vendor_id,
        po_id,
        amount,
        invoice_date,
        upper(trim(invoice_number)) AS number_key
    FROM invoices
),
duplicate_groups AS (
    SELECT
        vendor_id,
        number_key,
        count(*) AS invoice_count,
        sum(amount) AS total_amount,
        count(DISTINCT amount) AS distinct_amount_count,
        min(invoice_date) AS first_invoice_date,
        max(invoice_date) AS last_invoice_date
    FROM keyed
    GROUP BY vendor_id, number_key
    HAVING count(*) > 1
)
SELECT
    k.vendor_id,
    k.number_key,
    k.invoice_id,
    k.invoice_number,
    k.po_id,
    k.amount,
    k.invoice_date,
    g.invoice_count,
    g.total_amount,
    g.distinct_amount_count,
    g.first_invoice_date,
    g.last_invoice_date
FROM keyed AS k
JOIN duplicate_groups AS g USING (vendor_id, number_key)
ORDER BY k.vendor_id, k.number_key, k.invoice_date, k.invoice_id
"""


def _evidence(row: dict[str, Any], others: list[str]) -> Evidence:
    return Evidence(
        evidence_id=make_evidence_id(SourceTable.INVOICES, row["invoice_id"], EVIDENCE_FIELDS),
        source_table=SourceTable.INVOICES,
        source_record_id=row["invoice_id"],
        fields=tuple(FieldValue(field=name, value=row[name]) for name in EVIDENCE_FIELDS),
        explanation=(
            f"Invoice {row['invoice_id']} from vendor {row['vendor_id']} carries invoice "
            f"number {row['invoice_number']!r}, which the same vendor also used on "
            f"{', '.join(others)}."
        ),
    )


def _finding(dataset_id: str, rows: list[dict[str, Any]]) -> Finding:
    first = rows[0]
    vendor_id = first["vendor_id"]
    invoice_ids = [row["invoice_id"] for row in rows]
    same_amount = first["distinct_amount_count"] == 1
    severity, risk_score = SAME_AMOUNT_RISK if same_amount else DIFFERENT_AMOUNT_RISK
    entities = (
        EntityReference(entity_type=EntityType.VENDOR, entity_id=vendor_id),
        *(EntityReference(entity_type=EntityType.INVOICE, entity_id=i) for i in invoice_ids),
    )
    amount_note = (
        f"{'Both' if len(rows) == 2 else f'All {len(rows)}'} invoices are for the same "
        f"amount ({first['amount']})."
        if same_amount
        else f"The amounts differ ({first['distinct_amount_count']} distinct values)."
    )
    date_span_days = (first["last_invoice_date"] - first["first_invoice_date"]).days
    return Finding(
        finding_id=make_finding_id(RULE_ID, dataset_id, entities),
        rule_id=RULE_ID,
        dataset_id=dataset_id,
        severity=severity,
        risk_score=risk_score,
        title=f"Invoice number {first['invoice_number']} used {len(rows)} times by {vendor_id}",
        description=(
            f"Vendor {vendor_id} has {len(rows)} invoice records with invoice number "
            f"{first['invoice_number']!r}: {', '.join(invoice_ids)}. {amount_note} "
            f"They are dated {date_span_days} day(s) apart. This may be a duplicate "
            "submission and should be reviewed before (further) payment."
        ),
        entities=entities,
        evidence=tuple(
            _evidence(row, [other for other in invoice_ids if other != row["invoice_id"]])
            for row in rows
        ),
        metrics=(
            Metric(name="invoice_count", value=int(first["invoice_count"])),
            Metric(name="total_amount", value=Decimal(first["total_amount"])),
            Metric(name="distinct_amount_count", value=int(first["distinct_amount_count"])),
            Metric(name="date_span_days", value=date_span_days),
        ),
    )


def detect_duplicate_invoices(database: AnalyticalDatabase, rules: RulesConfig) -> list[Finding]:
    """Return one finding per (vendor, invoice number) used on more than one invoice.

    Returns an empty list when the rule is disabled in ``rules``. Findings are ordered by
    vendor and invoice number, so the output is deterministic.
    """
    if not rules.rules.duplicate_invoices.enabled:
        return []
    dataset_id = current_dataset_id(database)
    rows = database.fetch_records(DUPLICATE_INVOICES_SQL)
    return [
        _finding(dataset_id, list(group))
        for _, group in groupby(rows, key=lambda row: (row["vendor_id"], row["number_key"]))
    ]
