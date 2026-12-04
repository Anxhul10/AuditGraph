"""Generation of normal (non-anomalous) invoices and payments.

Amounts flow down the procure-to-pay chain so that normal records reconcile:

* PO approved amounts come from ``src.generate.distributions`` (see ``entities.py``).
* Each PO is billed by one to three invoices whose amounts split between 90% and 100%
  of the approved amount, exactly, in whole paise. Sampling invoice amounts
  independently would create three-way mismatches in normal data.
* Each invoice is settled by exactly one payment for its full amount, to the invoice's
  vendor, created and approved by two different employees.

Normal data therefore contains no duplicate invoice numbers, no over-billing, no
vendor mismatches, no split payments and no segregation-of-duties conflicts. Anomaly
injection is a separate step.
"""

import string

import numpy as np
import pandas as pd

from src.generate.entities import BUSINESS_DAY_END_SECONDS, BUSINESS_DAY_START_SECONDS
from src.generate.identifiers import make_sequential_ids
from src.generate.validation import require_generator, require_table

INVOICE_DTYPES: dict[str, str] = {
    "invoice_id": "str",
    "invoice_number": "str",
    "vendor_id": "str",
    "po_id": "str",
    "amount": "float64",
    "invoice_date": "datetime64[us]",
}
PAYMENT_DTYPES: dict[str, str] = {
    "payment_id": "str",
    "invoice_id": "str",
    "vendor_id": "str",
    "amount": "float64",
    "approver_id": "str",
    "creator_id": "str",
    "paid_at": "datetime64[us]",
}

INVOICE_ID_PREFIX = "INV"
PAYMENT_ID_PREFIX = "PAY"

# Generator parameters for normal billing and payment behaviour.
INVOICES_PER_PO_CHOICES: tuple[int, ...] = (1, 2, 3)
INVOICES_PER_PO_PROBABILITIES: tuple[float, ...] = (0.75, 0.18, 0.07)
MIN_BILLED_FRACTION = 0.90
MAX_BILLED_FRACTION = 1.00
MIN_INVOICE_DELAY_DAYS = 1
MAX_INVOICE_DELAY_DAYS = 45
MIN_PAYMENT_DELAY_DAYS = 7
MAX_PAYMENT_DELAY_DAYS = 60

VENDOR_CODE_LETTERS = 3
INVOICE_SEQUENCE_START_MAX = 5_000
INVOICE_SEQUENCE_DIGITS = 6


def _to_paise(amounts: pd.Series) -> np.ndarray:
    return np.round(amounts.to_numpy(dtype=np.float64) * 100).astype(np.int64)


def _split_paise(rng: np.random.Generator, total_paise: int, parts: int) -> np.ndarray:
    """Split ``total_paise`` into ``parts`` positive integers that sum to it exactly."""
    if parts == 1:
        return np.array([total_paise], dtype=np.int64)
    cuts = np.sort(rng.choice(total_paise - 1, size=parts - 1, replace=False) + 1)
    return np.diff(np.concatenate(([0], cuts, [total_paise]))).astype(np.int64)


def _vendor_invoice_codes(rng: np.random.Generator, vendor_ids: list[str]) -> dict[str, str]:
    """A distinct three-letter invoice prefix per vendor, e.g. ``QXT``."""
    letters = string.ascii_uppercase
    capacity = len(letters) ** VENDOR_CODE_LETTERS
    if len(vendor_ids) > capacity:
        raise ValueError(f"cannot assign invoice codes to more than {capacity} vendors")

    code_numbers = rng.choice(capacity, size=len(vendor_ids), replace=False)
    codes = {}
    for vendor_id, number in zip(vendor_ids, code_numbers, strict=True):
        digits = np.unravel_index(int(number), (len(letters),) * VENDOR_CODE_LETTERS)
        codes[vendor_id] = "".join(letters[int(digit)] for digit in digits)
    return codes


def _assign_invoice_numbers(rng: np.random.Generator, invoices: pd.DataFrame) -> list[str]:
    """Per-vendor sequential invoice numbers; unique across all vendors.

    ``invoices`` must already be in chronological order.
    """
    vendor_ids = sorted(invoices["vendor_id"].unique())
    codes = _vendor_invoice_codes(rng, vendor_ids)
    starts = rng.integers(1, INVOICE_SEQUENCE_START_MAX, size=len(vendor_ids))
    next_number = dict(zip(vendor_ids, (int(start) for start in starts), strict=True))

    numbers = []
    for vendor_id in invoices["vendor_id"]:
        sequence = next_number[vendor_id]
        next_number[vendor_id] = sequence + 1
        numbers.append(f"{codes[vendor_id]}-{sequence:0{INVOICE_SEQUENCE_DIGITS}d}")
    return numbers


def generate_invoices(rng: np.random.Generator, purchase_orders: pd.DataFrame) -> pd.DataFrame:
    """Generate normal invoices billing the given purchase orders.

    Every PO receives at least one invoice. Invoice vendor equals the PO vendor, invoice
    dates fall 1-45 days after the PO was created (and after any earlier invoice on the
    same PO), and the invoices on a PO total 90-100% of its approved amount.

    Raises:
        TypeError: for a non-Generator ``rng`` or a non-DataFrame table.
        ValueError: for missing columns or values, duplicate ``po_id`` values, or
            non-positive approved amounts.
    """
    require_generator(rng)
    require_table(
        purchase_orders,
        "purchase_orders",
        "po_id",
        ["po_id", "vendor_id", "approved_amount", "created_at"],
    )
    if (purchase_orders["approved_amount"] <= 0).any():
        raise ValueError("purchase_orders contains non-positive approved_amount values")

    approved_paise = _to_paise(purchase_orders["approved_amount"])
    po_dates = purchase_orders["created_at"].to_numpy().astype("datetime64[D]")
    invoices_per_po = rng.choice(
        INVOICES_PER_PO_CHOICES, size=len(purchase_orders), p=INVOICES_PER_PO_PROBABILITIES
    )
    billed_fractions = rng.uniform(MIN_BILLED_FRACTION, MAX_BILLED_FRACTION, len(purchase_orders))

    rows = []
    for po_index, (po_id, vendor_id) in enumerate(
        zip(purchase_orders["po_id"], purchase_orders["vendor_id"], strict=True)
    ):
        billed_paise = max(1, int(approved_paise[po_index] * billed_fractions[po_index]))
        parts = min(int(invoices_per_po[po_index]), billed_paise)
        amounts_paise = _split_paise(rng, billed_paise, parts)
        delays = np.sort(
            rng.integers(MIN_INVOICE_DELAY_DAYS, MAX_INVOICE_DELAY_DAYS + 1, size=parts)
        )
        for part_index in range(parts):
            rows.append(
                {
                    "vendor_id": vendor_id,
                    "po_id": po_id,
                    "part_index": part_index,
                    "amount": amounts_paise[part_index] / 100,
                    "invoice_date": po_dates[po_index]
                    + np.timedelta64(int(delays[part_index]), "D"),
                }
            )

    invoices = pd.DataFrame(
        rows, columns=["vendor_id", "po_id", "part_index", "amount", "invoice_date"]
    )
    invoices = invoices.sort_values(
        ["invoice_date", "po_id", "part_index"], kind="mergesort", ignore_index=True
    )
    invoices.insert(0, "invoice_id", make_sequential_ids(INVOICE_ID_PREFIX, len(invoices)))
    invoices.insert(1, "invoice_number", _assign_invoice_numbers(rng, invoices))
    return invoices[list(INVOICE_DTYPES)].astype(INVOICE_DTYPES)


def sample_payment_times(rng: np.random.Generator, invoice_dates: np.ndarray) -> np.ndarray:
    """Payment timestamps 7-60 days after each invoice date, on a weekday, 09:00-18:00."""
    count = invoice_dates.size
    invoice_days = invoice_dates.astype("datetime64[D]")
    delays = rng.integers(MIN_PAYMENT_DELAY_DAYS, MAX_PAYMENT_DELAY_DAYS + 1, size=count)
    due_days = invoice_days + delays.astype("timedelta64[D]")
    paid_days = np.busday_offset(due_days, 0, roll="forward").astype("datetime64[s]")
    seconds = rng.integers(BUSINESS_DAY_START_SECONDS, BUSINESS_DAY_END_SECONDS, size=count)
    return (paid_days + seconds.astype("timedelta64[s]")).astype("datetime64[us]")


def pick_creators_and_approvers(
    rng: np.random.Generator, employee_ids: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Random (creator, approver) pairs; the two are always different employees."""
    if employee_ids.size < 2:
        raise ValueError("at least two employees are needed to separate creator and approver")
    # Offsetting by 1..n-1 positions guarantees approver != creator.
    creator_indices = rng.integers(0, employee_ids.size, size=count)
    approver_indices = (
        creator_indices + rng.integers(1, employee_ids.size, size=count)
    ) % employee_ids.size
    return employee_ids[creator_indices], employee_ids[approver_indices]


def generate_payments(
    rng: np.random.Generator, invoices: pd.DataFrame, employees: pd.DataFrame
) -> pd.DataFrame:
    """Generate one full payment per invoice.

    Each payment goes to the invoice's vendor for the invoice amount, is made on a
    business day between 09:00 and 18:00 that is 7-60 days after the invoice date, and is
    created and approved by two different employees.

    Raises:
        TypeError: for a non-Generator ``rng`` or a non-DataFrame table.
        ValueError: for missing columns or values, duplicate IDs, non-positive invoice
            amounts, or fewer than two employees.
    """
    require_generator(rng)
    require_table(
        invoices, "invoices", "invoice_id", ["invoice_id", "vendor_id", "amount", "invoice_date"]
    )
    require_table(employees, "employees", "employee_id", ["employee_id"], min_rows=2)
    if (invoices["amount"] <= 0).any():
        raise ValueError("invoices contains non-positive amount values")

    count = len(invoices)
    paid_at = sample_payment_times(rng, invoices["invoice_date"].to_numpy())
    creator_ids, approver_ids = pick_creators_and_approvers(
        rng, employees["employee_id"].to_numpy(dtype=object), count
    )

    payments = pd.DataFrame(
        {
            "invoice_id": invoices["invoice_id"].to_numpy(dtype=object),
            "vendor_id": invoices["vendor_id"].to_numpy(dtype=object),
            "amount": invoices["amount"].to_numpy(dtype=np.float64),
            "approver_id": approver_ids,
            "creator_id": creator_ids,
            "paid_at": paid_at,
        }
    )
    payments = payments.sort_values(["paid_at", "invoice_id"], kind="mergesort", ignore_index=True)
    payments.insert(0, "payment_id", make_sequential_ids(PAYMENT_ID_PREFIX, count))
    return payments[list(PAYMENT_DTYPES)].astype(PAYMENT_DTYPES)
