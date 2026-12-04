"""Small hand-built financial datasets for audit-rule tests.

``build_tables`` fills in everything a rule does not care about (vendors, employees,
purchase orders, dataset metadata) so each test only spells out the records that
matter. The result passes ingestion validation and loads into DuckDB.
"""

from datetime import date, datetime
from typing import Any

import pandas as pd

from src.generate.entities import EMPLOYEE_DTYPES, PURCHASE_ORDER_DTYPES, VENDOR_DTYPES
from src.generate.generator import DATASET_METADATA_DTYPES
from src.generate.transactions import INVOICE_DTYPES, PAYMENT_DTYPES
from src.storage.analytical_db import AnalyticalDatabase

DATASET_ID = "test-dataset"
VENDOR_IDS = ("V000001", "V000002", "V000003")
EMPLOYEE_IDS = ("E000001", "E000002", "E000003")


def invoice(
    invoice_id: str,
    invoice_number: str,
    vendor_id: str = "V000001",
    amount: float = 1_000.00,
    invoice_date: date = date(2025, 5, 1),
    po_id: str | None = None,
) -> dict[str, Any]:
    return {
        "invoice_id": invoice_id,
        "invoice_number": invoice_number,
        "vendor_id": vendor_id,
        "po_id": po_id or f"PO-{vendor_id}",
        "amount": amount,
        "invoice_date": datetime.combine(invoice_date, datetime.min.time()),
    }


def payment(
    payment_id: str,
    invoice_id: str,
    vendor_id: str = "V000001",
    amount: float = 1_000.00,
    approver_id: str = "E000001",
    creator_id: str = "E000002",
    paid_at: datetime = datetime(2025, 6, 2, 10, 0),
) -> dict[str, Any]:
    return {
        "payment_id": payment_id,
        "invoice_id": invoice_id,
        "vendor_id": vendor_id,
        "amount": amount,
        "approver_id": approver_id,
        "creator_id": creator_id,
        "paid_at": paid_at,
    }


def _frame(rows: list[dict[str, Any]], dtypes: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(dtypes)).astype(dtypes)


def build_tables(
    invoices: list[dict[str, Any]], payments: list[dict[str, Any]] | None = None
) -> dict[str, pd.DataFrame]:
    """Detector-input tables containing exactly the given invoices and payments.

    One purchase order is created per distinct ``po_id``, owned by the invoice's vendor
    and large enough to cover every invoice billed against it.
    """
    purchase_orders: dict[str, dict[str, Any]] = {}
    for row in invoices:
        order = purchase_orders.setdefault(
            row["po_id"],
            {
                "po_id": row["po_id"],
                "vendor_id": row["vendor_id"],
                "approved_amount": 0.0,
                "created_at": datetime(2025, 4, 1, 9, 0),
            },
        )
        order["approved_amount"] = round(order["approved_amount"] + row["amount"], 2)

    return {
        "vendors": _frame(
            [
                {
                    "vendor_id": vendor_id,
                    "name": f"Vendor {number} Traders",
                    "bank_account": f"10000000000{number}",
                    "tax_id": f"TIN00000000{number}",
                }
                for number, vendor_id in enumerate(VENDOR_IDS, start=1)
            ],
            VENDOR_DTYPES,
        ),
        "employees": _frame(
            [
                {"employee_id": employee_id, "name": f"Employee {n}", "department": "Finance"}
                for n, employee_id in enumerate(EMPLOYEE_IDS, start=1)
            ],
            EMPLOYEE_DTYPES,
        ),
        "purchase_orders": _frame(list(purchase_orders.values()), PURCHASE_ORDER_DTYPES),
        "invoices": _frame(invoices, INVOICE_DTYPES),
        "payments": _frame(payments or [], PAYMENT_DTYPES),
        "dataset_metadata": _frame(
            [
                {
                    "dataset_id": DATASET_ID,
                    "source": "synthetic",
                    "created_at": datetime(2026, 1, 1),
                    "period_start": datetime(2025, 4, 1),
                    "period_end": datetime(2026, 3, 31),
                    "schema_version": "1",
                }
            ],
            DATASET_METADATA_DTYPES,
        ),
    }


def load_database(
    invoices: list[dict[str, Any]], payments: list[dict[str, Any]] | None = None
) -> AnalyticalDatabase:
    """An in-memory analytical database holding ``build_tables(invoices, payments)``."""
    database = AnalyticalDatabase.in_memory()
    database.load_tables(build_tables(invoices, payments))
    return database
