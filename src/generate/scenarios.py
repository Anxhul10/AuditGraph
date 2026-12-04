"""Controlled anomaly scenarios injected into an otherwise normal dataset.

Each injector takes normal tables and returns new tables plus a separate ground-truth
table. Input tables are never modified, existing rows keep their values, and no
injection marker is ever added to a financial table: the only record of what was
injected is the returned ground truth and metadata.

Ground-truth rows have one row per entity involved in a scenario instance:

* ``entity_type`` says which table ``entity_id`` refers to (data dictionary Q12).
* ``injected`` is True for records the injector created and False for pre-existing
  normal records that are part of the pattern, such as the original invoice that was
  duplicated (data dictionary Q13).
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.generate.identifiers import next_sequential_ids
from src.generate.transactions import (
    INVOICE_DTYPES,
    INVOICE_ID_PREFIX,
    PAYMENT_DTYPES,
    PAYMENT_ID_PREFIX,
    pick_creators_and_approvers,
    sample_payment_times,
)
from src.generate.validation import require_count, require_generator, require_table

GROUND_TRUTH_DTYPES: dict[str, str] = {
    "scenario_id": "str",
    "entity_type": "str",
    "entity_id": "str",
    "anomaly_type": "str",
    "injected": "bool",
}

DUPLICATE_INVOICE = "duplicate_invoice"
# A duplicate is dated on the same day as the original or up to this many days later,
# like a resubmitted invoice.
MAX_DUPLICATE_DATE_SHIFT_DAYS = 30


class InsufficientDataError(ValueError):
    """Raised when a dataset has too few eligible records for the requested anomalies."""


@dataclass(frozen=True)
class ScenarioMetadata:
    anomaly_type: str
    requested_count: int
    injected_count: int
    scenario_ids: tuple[str, ...]
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScenarioResult:
    invoices: pd.DataFrame
    payments: pd.DataFrame
    ground_truth: pd.DataFrame
    metadata: ScenarioMetadata


def _require_exact_columns(frame: pd.DataFrame, table_name: str, columns: list[str]) -> None:
    """Reject unexpected columns, so no injection marker can ride along in a table."""
    if list(frame.columns) != columns:
        raise ValueError(
            f"{table_name} columns must be exactly {columns}, got {list(frame.columns)}"
        )


def _validate_inputs(
    invoices: pd.DataFrame, payments: pd.DataFrame, employees: pd.DataFrame
) -> None:
    require_table(invoices, "invoices", "invoice_id", list(INVOICE_DTYPES))
    require_table(payments, "payments", "payment_id", list(PAYMENT_DTYPES))
    require_table(employees, "employees", "employee_id", ["employee_id"], min_rows=2)
    _require_exact_columns(invoices, "invoices", list(INVOICE_DTYPES))
    _require_exact_columns(payments, "payments", list(PAYMENT_DTYPES))


def _ground_truth_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(GROUND_TRUTH_DTYPES)).astype(GROUND_TRUTH_DTYPES)


def inject_duplicate_invoices(
    rng: np.random.Generator,
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    employees: pd.DataFrame,
    count: int,
) -> ScenarioResult:
    """Duplicate ``count`` distinct existing invoices, and pay each duplicate.

    Each duplicate copies the original's vendor, purchase order, invoice number and
    amount, gets a new unique ``invoice_id``, and is dated 0-30 days after the original.
    Each duplicate is paid once, with the same timing and creator/approver rules as
    normal payments, because in normal data every invoice is paid: an unpaid duplicate
    would stand out for reasons unrelated to the pattern.

    Ground truth per instance: the original invoice (``injected=False``), the duplicate
    invoice and its payment (``injected=True``).

    Raises:
        TypeError: for a non-Generator ``rng``, non-int ``count`` or non-DataFrame tables.
        ValueError: for invalid tables (missing or unexpected columns, nulls, duplicate
            IDs, fewer than two employees) or a negative ``count``.
        InsufficientDataError: if ``count`` exceeds the number of invoices.
    """
    require_generator(rng)
    require_count("count", count)
    _validate_inputs(invoices, payments, employees)
    if count > len(invoices):
        raise InsufficientDataError(
            f"cannot inject {count} duplicate invoices: dataset has only {len(invoices)} "
            "invoices to duplicate"
        )

    positions = np.sort(rng.choice(len(invoices), size=count, replace=False))
    originals = invoices.iloc[positions].reset_index(drop=True)

    date_shifts = rng.integers(0, MAX_DUPLICATE_DATE_SHIFT_DAYS + 1, size=count)
    duplicates = originals.copy()
    duplicates["invoice_id"] = next_sequential_ids(INVOICE_ID_PREFIX, invoices["invoice_id"], count)
    duplicates["invoice_date"] = originals["invoice_date"] + pd.to_timedelta(date_shifts, unit="D")

    creator_ids, approver_ids = pick_creators_and_approvers(
        rng, employees["employee_id"].to_numpy(dtype=object), count
    )
    duplicate_payments = pd.DataFrame(
        {
            "payment_id": next_sequential_ids(PAYMENT_ID_PREFIX, payments["payment_id"], count),
            "invoice_id": duplicates["invoice_id"].to_numpy(dtype=object),
            "vendor_id": duplicates["vendor_id"].to_numpy(dtype=object),
            "amount": duplicates["amount"].to_numpy(dtype=np.float64),
            "approver_id": approver_ids,
            "creator_id": creator_ids,
            "paid_at": sample_payment_times(rng, duplicates["invoice_date"].to_numpy()),
        }
    )

    scenario_ids = tuple(f"{DUPLICATE_INVOICE}-{number:04d}" for number in range(1, count + 1))
    ground_truth_rows = []
    for index, scenario_id in enumerate(scenario_ids):
        for entity_type, entity_id, injected in (
            ("invoice", originals.at[index, "invoice_id"], False),
            ("invoice", duplicates.at[index, "invoice_id"], True),
            ("payment", duplicate_payments.at[index, "payment_id"], True),
        ):
            ground_truth_rows.append(
                {
                    "scenario_id": scenario_id,
                    "entity_type": entity_type,
                    "entity_id": entity_id,
                    "anomaly_type": DUPLICATE_INVOICE,
                    "injected": injected,
                }
            )

    combined_invoices = pd.concat([invoices, duplicates], ignore_index=True)
    combined_payments = pd.concat([payments, duplicate_payments], ignore_index=True)
    return ScenarioResult(
        invoices=combined_invoices.astype(INVOICE_DTYPES),
        payments=combined_payments.astype(PAYMENT_DTYPES),
        ground_truth=_ground_truth_frame(ground_truth_rows),
        metadata=ScenarioMetadata(
            anomaly_type=DUPLICATE_INVOICE,
            requested_count=count,
            injected_count=count,
            scenario_ids=scenario_ids,
            parameters={
                "max_date_shift_days": MAX_DUPLICATE_DATE_SHIFT_DAYS,
                "duplicates_are_paid": True,
            },
        ),
    )
