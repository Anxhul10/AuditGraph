"""Three-way mismatch rule: purchase order, invoice and payment amounts that disagree.

Supported mismatches
--------------------
* ``invoice_exceeds_po``: the invoices billed against a purchase order total more than
  its ``approved_amount``. One finding per purchase order, listing every invoice on it.
* ``payment_exceeds_invoice``: the payments made against an invoice total more than its
  ``amount``. One finding per invoice, listing every payment on it.

Business assumptions for partial and missing records
----------------------------------------------------
1. Partial billing is normal: invoices totalling *up to* the approved amount match.
2. A payment total *below* the invoice amount, including an invoice with no payment at
   all, is an outstanding balance, not a mismatch. The data has no due dates or
   payment terms, so an overdue invoice cannot be told apart from a recent one.
3. An invoice without a purchase order cannot occur in the analytical database:
   ``invoices.po_id`` is ``NOT NULL`` and a foreign key. (Revisit if data dictionary Q1
   makes it nullable.)
4. Amounts are exact to the paisa (``DECIMAL(18, 2)``), so any excess above zero is
   reported.
5. Duplicate invoices also push their purchase order's total up, so the same records
   can appear in a duplicate-invoice finding and an ``invoice_exceeds_po`` finding.
   Each rule describes its own concern.

Scoring is fixed: an excess of more than 10% of the reference amount (approved amount
or invoice amount) -> high severity, risk 0.8; otherwise medium, risk 0.55.

Detection uses DuckDB SQL joins and aggregates. Findings are concerns for review, not
conclusions. The rule reads only the analytical database, which never contains ground
truth.
"""

from decimal import ROUND_HALF_UP, Decimal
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

RULE_ID = "three_way_mismatch"
INVOICE_EXCEEDS_PO = "invoice_exceeds_po"
PAYMENT_EXCEEDS_INVOICE = "payment_exceeds_invoice"
HIGH_EXCESS_RATIO = Decimal("0.10")
HIGH_RISK = (Severity.HIGH, 0.8)
MEDIUM_RISK = (Severity.MEDIUM, 0.55)

PO_FIELDS: tuple[str, ...] = ("vendor_id", "approved_amount")
INVOICE_FIELDS: tuple[str, ...] = ("invoice_number", "vendor_id", "po_id", "amount")
PAYMENT_FIELDS: tuple[str, ...] = ("invoice_id", "vendor_id", "amount", "paid_at")

OVER_BILLED_PURCHASE_ORDERS_SQL = """
WITH invoiced AS (
    SELECT po.po_id,
           count(i.invoice_id) AS invoice_count,
           sum(i.amount) AS invoiced_total
    FROM purchase_orders AS po
    JOIN invoices AS i ON i.po_id = po.po_id
    GROUP BY po.po_id
)
SELECT
    po.po_id,
    po.vendor_id AS po_vendor_id,
    po.approved_amount,
    t.invoice_count,
    t.invoiced_total,
    i.invoice_id,
    i.invoice_number,
    i.vendor_id,
    i.amount,
    i.invoice_date
FROM purchase_orders AS po
JOIN invoiced AS t ON t.po_id = po.po_id
JOIN invoices AS i ON i.po_id = po.po_id
WHERE t.invoiced_total > po.approved_amount
ORDER BY po.po_id, i.invoice_date, i.invoice_id
"""

OVER_PAID_INVOICES_SQL = """
WITH paid AS (
    SELECT i.invoice_id,
           count(p.payment_id) AS payment_count,
           sum(p.amount) AS paid_total
    FROM invoices AS i
    JOIN payments AS p ON p.invoice_id = i.invoice_id
    GROUP BY i.invoice_id
)
SELECT
    i.invoice_id,
    i.invoice_number,
    i.vendor_id AS invoice_vendor_id,
    i.po_id,
    i.amount AS invoice_amount,
    t.payment_count,
    t.paid_total,
    p.payment_id,
    p.vendor_id,
    p.amount,
    p.paid_at
FROM invoices AS i
JOIN paid AS t ON t.invoice_id = i.invoice_id
JOIN payments AS p ON p.invoice_id = i.invoice_id
WHERE t.paid_total > i.amount
ORDER BY i.invoice_id, p.paid_at, p.payment_id
"""


def _evidence(
    table: SourceTable,
    record_id: str,
    values: dict[str, Any],
    field_names: tuple[str, ...],
    explanation: str,
) -> Evidence:
    return Evidence(
        evidence_id=make_evidence_id(table, record_id, field_names),
        source_table=table,
        source_record_id=record_id,
        fields=tuple(FieldValue(field=name, value=values[name]) for name in field_names),
        explanation=explanation,
    )


def _excess(total: Decimal, reference: Decimal) -> tuple[Decimal, Decimal]:
    excess = total - reference
    ratio = (excess / reference).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    return excess, ratio


def _risk(ratio: Decimal) -> tuple[Severity, float]:
    return HIGH_RISK if ratio > HIGH_EXCESS_RATIO else MEDIUM_RISK


def _over_billed_po_finding(dataset_id: str, rows: list[dict[str, Any]]) -> Finding:
    first = rows[0]
    po_id = first["po_id"]
    approved, invoiced = first["approved_amount"], first["invoiced_total"]
    excess, ratio = _excess(invoiced, approved)
    severity, risk_score = _risk(ratio)
    invoice_ids = [row["invoice_id"] for row in rows]
    entities = (
        EntityReference(entity_type=EntityType.PURCHASE_ORDER, entity_id=po_id),
        EntityReference(entity_type=EntityType.VENDOR, entity_id=first["po_vendor_id"]),
        *(EntityReference(entity_type=EntityType.INVOICE, entity_id=i) for i in invoice_ids),
    )
    po_evidence = _evidence(
        SourceTable.PURCHASE_ORDERS,
        po_id,
        {"vendor_id": first["po_vendor_id"], "approved_amount": approved},
        PO_FIELDS,
        f"Purchase order {po_id} approves {approved} for vendor {first['po_vendor_id']}.",
    )
    invoice_evidence = [
        _evidence(
            SourceTable.INVOICES,
            row["invoice_id"],
            row,
            INVOICE_FIELDS,
            f"Invoice {row['invoice_id']} bills {row['amount']} against purchase order "
            f"{po_id}; with the other invoices on it the total reaches {invoiced}.",
        )
        for row in rows
    ]
    return Finding(
        finding_id=make_finding_id(RULE_ID, dataset_id, entities),
        rule_id=RULE_ID,
        dataset_id=dataset_id,
        severity=severity,
        risk_score=risk_score,
        title=f"Invoices on {po_id} exceed the approved amount by {excess}",
        description=(
            f"Purchase order {po_id} approves {approved}, but {len(rows)} invoice(s) "
            f"({', '.join(invoice_ids)}) bill {invoiced} against it, {excess} "
            f"({ratio:.2%}) more than approved. The billing should be reconciled with the "
            "purchase order before further payment."
        ),
        entities=entities,
        evidence=(po_evidence, *invoice_evidence),
        metrics=(
            Metric(name="mismatch_type", value=INVOICE_EXCEEDS_PO),
            Metric(name="approved_amount", value=approved),
            Metric(name="invoiced_total", value=invoiced),
            Metric(name="excess_amount", value=excess),
            Metric(name="excess_ratio", value=ratio),
            Metric(name="invoice_count", value=int(first["invoice_count"])),
        ),
    )


def _over_paid_invoice_finding(dataset_id: str, rows: list[dict[str, Any]]) -> Finding:
    first = rows[0]
    invoice_id = first["invoice_id"]
    invoice_amount, paid = first["invoice_amount"], first["paid_total"]
    excess, ratio = _excess(paid, invoice_amount)
    severity, risk_score = _risk(ratio)
    payment_ids = [row["payment_id"] for row in rows]
    entities = (
        EntityReference(entity_type=EntityType.INVOICE, entity_id=invoice_id),
        EntityReference(entity_type=EntityType.VENDOR, entity_id=first["invoice_vendor_id"]),
        *(EntityReference(entity_type=EntityType.PAYMENT, entity_id=p) for p in payment_ids),
    )
    invoice_evidence = _evidence(
        SourceTable.INVOICES,
        invoice_id,
        {
            "invoice_number": first["invoice_number"],
            "vendor_id": first["invoice_vendor_id"],
            "po_id": first["po_id"],
            "amount": invoice_amount,
        },
        INVOICE_FIELDS,
        f"Invoice {invoice_id} is for {invoice_amount}.",
    )
    payment_evidence = [
        _evidence(
            SourceTable.PAYMENTS,
            row["payment_id"],
            row,
            PAYMENT_FIELDS,
            f"Payment {row['payment_id']} of {row['amount']} settles invoice {invoice_id}; "
            f"payments on that invoice total {paid}.",
        )
        for row in rows
    ]
    return Finding(
        finding_id=make_finding_id(RULE_ID, dataset_id, entities),
        rule_id=RULE_ID,
        dataset_id=dataset_id,
        severity=severity,
        risk_score=risk_score,
        title=f"Payments on {invoice_id} exceed the invoice amount by {excess}",
        description=(
            f"Invoice {invoice_id} is for {invoice_amount}, but {len(rows)} payment(s) "
            f"({', '.join(payment_ids)}) total {paid}, {excess} ({ratio:.2%}) more than "
            "invoiced. The over-payment should be reviewed and, if confirmed, recovered."
        ),
        entities=entities,
        evidence=(invoice_evidence, *payment_evidence),
        metrics=(
            Metric(name="mismatch_type", value=PAYMENT_EXCEEDS_INVOICE),
            Metric(name="invoice_amount", value=invoice_amount),
            Metric(name="paid_total", value=paid),
            Metric(name="excess_amount", value=excess),
            Metric(name="excess_ratio", value=ratio),
            Metric(name="payment_count", value=int(first["payment_count"])),
        ),
    )


def detect_three_way_mismatches(database: AnalyticalDatabase, rules: RulesConfig) -> list[Finding]:
    """Return over-billed purchase orders, then over-paid invoices, each in ID order.

    See the module docstring for the supported mismatches and business assumptions.
    Returns an empty list when the rule is disabled.
    """
    if not rules.rules.three_way_mismatch.enabled:
        return []
    dataset_id = current_dataset_id(database)
    po_rows = database.fetch_records(OVER_BILLED_PURCHASE_ORDERS_SQL)
    invoice_rows = database.fetch_records(OVER_PAID_INVOICES_SQL)
    return [
        _over_billed_po_finding(dataset_id, list(group))
        for _, group in groupby(po_rows, key=lambda row: row["po_id"])
    ] + [
        _over_paid_invoice_finding(dataset_id, list(group))
        for _, group in groupby(invoice_rows, key=lambda row: row["invoice_id"])
    ]
