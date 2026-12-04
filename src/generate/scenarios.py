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

import math
import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_rules
from src.generate.distributions import LogNormalAmountDistribution, sample_amounts
from src.generate.entities import (
    BUSINESS_DAY_END_SECONDS,
    BUSINESS_DAY_START_SECONDS,
    PURCHASE_ORDER_DTYPES,
    PURCHASE_ORDER_ID_PREFIX,
    sample_business_timestamps,
)
from src.generate.identifiers import next_sequential_ids
from src.generate.transactions import (
    INVOICE_DTYPES,
    INVOICE_ID_PREFIX,
    MAX_BILLED_FRACTION,
    MAX_INVOICE_DELAY_DAYS,
    MIN_BILLED_FRACTION,
    MIN_INVOICE_DELAY_DAYS,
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

SPLIT_PAYMENT = "split_payment"
SPLIT_PAYMENTS_PER_INSTANCE_CHOICES: tuple[int, ...] = (2, 3, 4)
SPLIT_PAYMENTS_PER_INSTANCE_PROBABILITIES: tuple[float, ...] = (0.5, 0.3, 0.2)
# Each split payment is structured to sit just under the approval limit.
MIN_SPLIT_FRACTION_OF_LIMIT = 0.80
# All payments of one instance fall within this many business days of the first.
MAX_SPLIT_WINDOW_BUSINESS_DAYS = 5

THREE_WAY_MISMATCH = "three_way_mismatch"
INVOICE_EXCEEDS_PO = "invoice_exceeds_po"
PAYMENT_DIFFERS_FROM_INVOICE = "payment_differs_from_invoice"
# Invoice amount as a multiple of the PO's approved amount (over-billing).
INVOICE_OVER_PO_FACTOR_RANGE: tuple[float, float] = (1.05, 1.50)
# Payment amount as a multiple of the invoice amount (over-payment).
PAYMENT_OVER_INVOICE_FACTOR_RANGE: tuple[float, float] = (1.02, 1.25)

VENDOR_OUTLIER = "vendor_outlier"
# Outlier amounts are placed by robust z-score of log(amount) against normal payments:
# z = (log(amount) - median(log amounts)) / (1.4826 * MAD(log amounts)).
OUTLIER_MIN_ROBUST_Z = 4.0
OUTLIER_MEDIAN_ROBUST_Z = 5.0
OUTLIER_MAX_ROBUST_Z = 6.0
# Spread of outlier log-amounts, as a fraction of the population's robust sigma.
OUTLIER_SIGMA_FRACTION = 0.5
OUTLIER_TRANSACTIONS_PER_VENDOR_RANGE: tuple[int, int] = (3, 6)
MIN_POPULATION_PAYMENTS = 30
MAD_TO_SIGMA = 1.4826

SEGREGATION_OF_DUTIES = "segregation_of_duties"

BENFORD_DEVIATION = "benford_deviation"
FIRST_DIGITS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9)
# Distorted leading-digit distribution: uniform over 1-9, a common shape for invented
# numbers. (Benford's Law expects about 30.1% ones and 4.6% nines.)
DISTORTED_FIRST_DIGIT_PROBABILITIES: tuple[float, ...] = (1 / 9,) * 9
DEFAULT_BENFORD_TRANSACTIONS_PER_VENDOR = 400
# Generator guard: first-digit tests on small groups are too noisy to be meaningful.
MIN_BENFORD_TRANSACTIONS_PER_VENDOR = 200

INVOICE_NUMBER_PATTERN = re.compile(r"([A-Z]+)-(\d+)")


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
    purchase_orders: pd.DataFrame
    invoices: pd.DataFrame
    payments: pd.DataFrame
    ground_truth: pd.DataFrame
    metadata: ScenarioMetadata


# --- Shared helpers -------------------------------------------------------------------


def _require_exact_columns(frame: pd.DataFrame, table_name: str, columns: list[str]) -> None:
    """Reject unexpected columns, so no injection marker can ride along in a table."""
    if list(frame.columns) != columns:
        raise ValueError(
            f"{table_name} columns must be exactly {columns}, got {list(frame.columns)}"
        )


def _validate_inputs(
    purchase_orders: pd.DataFrame,
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    employees: pd.DataFrame,
) -> None:
    require_table(purchase_orders, "purchase_orders", "po_id", list(PURCHASE_ORDER_DTYPES))
    require_table(invoices, "invoices", "invoice_id", list(INVOICE_DTYPES))
    require_table(payments, "payments", "payment_id", list(PAYMENT_DTYPES))
    require_table(employees, "employees", "employee_id", ["employee_id"], min_rows=2)
    _require_exact_columns(purchase_orders, "purchase_orders", list(PURCHASE_ORDER_DTYPES))
    _require_exact_columns(invoices, "invoices", list(INVOICE_DTYPES))
    _require_exact_columns(payments, "payments", list(PAYMENT_DTYPES))


def _ground_truth_row(
    scenario_id: str, entity_type: str, entity_id: str, anomaly_type: str, injected: bool
) -> dict[str, Any]:
    return {
        "scenario_id": scenario_id,
        "entity_type": entity_type,
        "entity_id": entity_id,
        "anomaly_type": anomaly_type,
        "injected": injected,
    }


def _ground_truth_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(GROUND_TRUTH_DTYPES)).astype(GROUND_TRUTH_DTYPES)


def _scenario_ids(anomaly_type: str, count: int) -> tuple[str, ...]:
    return tuple(f"{anomaly_type}-{number:04d}" for number in range(1, count + 1))


def _combine(existing: pd.DataFrame, added: pd.DataFrame, dtypes: dict[str, str]) -> pd.DataFrame:
    if added.empty:
        return existing.astype(dtypes)
    return pd.concat([existing, added.astype(dtypes)], ignore_index=True).astype(dtypes)


# --- Duplicate invoices ---------------------------------------------------------------


def inject_duplicate_invoices(
    rng: np.random.Generator,
    purchase_orders: pd.DataFrame,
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
    would stand out for reasons unrelated to the pattern. Purchase orders are returned
    unchanged.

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
    _validate_inputs(purchase_orders, invoices, payments, employees)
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

    scenario_ids = _scenario_ids(DUPLICATE_INVOICE, count)
    ground_truth_rows = []
    for index, scenario_id in enumerate(scenario_ids):
        for entity_type, entity_id, injected in (
            ("invoice", originals.at[index, "invoice_id"], False),
            ("invoice", duplicates.at[index, "invoice_id"], True),
            ("payment", duplicate_payments.at[index, "payment_id"], True),
        ):
            ground_truth_rows.append(
                _ground_truth_row(scenario_id, entity_type, entity_id, DUPLICATE_INVOICE, injected)
            )

    return ScenarioResult(
        purchase_orders=purchase_orders.astype(PURCHASE_ORDER_DTYPES),
        invoices=_combine(invoices, duplicates, INVOICE_DTYPES),
        payments=_combine(payments, duplicate_payments, PAYMENT_DTYPES),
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


# --- Split payments -------------------------------------------------------------------


def _resolve_approval_limit(approval_limit: Decimal | int | None) -> Decimal:
    if approval_limit is None:
        return load_rules().settings.approval_limit
    if isinstance(approval_limit, bool) or not isinstance(approval_limit, Decimal | int):
        raise TypeError(
            f"approval_limit must be a Decimal or int, got {type(approval_limit).__name__}"
        )
    limit = Decimal(approval_limit)
    if not limit.is_finite() or limit <= 0:
        raise ValueError(f"approval_limit must be a positive finite number, got {approval_limit}")
    return limit


def _split_amount_range_paise(limit: Decimal) -> tuple[int, int]:
    """Inclusive paise range for one split payment: at least 80% of, and below, the limit."""
    limit_paise = limit * 100
    highest = math.ceil(limit_paise) - 1  # largest whole-paise amount strictly below limit
    lowest = max(1, math.ceil(limit_paise * Decimal(str(MIN_SPLIT_FRACTION_OF_LIMIT))))
    if highest < lowest:
        raise ValueError(f"approval_limit {limit} is too small to split into payments below it")
    return lowest, highest


class _InvoiceNumbering:
    """Hands out the next number in each vendor's own invoice sequence, e.g. ``OKS-002167``."""

    def __init__(self, invoices: pd.DataFrame) -> None:
        self._invoices = invoices
        self._next: dict[str, tuple[str, int, int]] = {}

    def _start(self, vendor_id: str) -> tuple[str, int, int]:
        numbers = self._invoices.loc[self._invoices["vendor_id"] == vendor_id, "invoice_number"]
        matches = [INVOICE_NUMBER_PATTERN.fullmatch(number) for number in numbers]
        if not matches or any(match is None for match in matches):
            raise ValueError(
                f"vendor {vendor_id} has invoice numbers that do not follow <CODE>-<digits>"
            )
        codes = {match.group(1) for match in matches}
        if len(codes) != 1:
            raise ValueError(f"vendor {vendor_id} uses several invoice codes: {sorted(codes)}")
        width = len(matches[0].group(2))
        highest = max(int(match.group(2)) for match in matches)
        return codes.pop(), width, highest + 1

    def next(self, vendor_id: str) -> str:
        code, width, number = self._next.get(vendor_id) or self._start(vendor_id)
        self._next[vendor_id] = (code, width, number + 1)
        return f"{code}-{number:0{width}d}"


def _po_period(purchase_orders: pd.DataFrame) -> tuple[date, date]:
    return (
        purchase_orders["created_at"].min().date(),
        purchase_orders["created_at"].max().date(),
    )


def _new_po_and_invoice(
    rng: np.random.Generator,
    *,
    po_id: str,
    invoice_id: str,
    invoice_number: str,
    vendor_id: str,
    approved_paise: int,
    invoice_paise: int,
    po_period: tuple[date, date],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A PO created within ``po_period`` and its invoice dated 1-45 days later."""
    po_created_at = sample_business_timestamps(rng, 1, *po_period)[0]
    invoice_delay = int(rng.integers(MIN_INVOICE_DELAY_DAYS, MAX_INVOICE_DELAY_DAYS + 1))
    invoice_date = po_created_at.astype("datetime64[D]") + np.timedelta64(invoice_delay, "D")
    purchase_order = {
        "po_id": po_id,
        "vendor_id": vendor_id,
        "approved_amount": approved_paise / 100,
        "created_at": po_created_at,
    }
    invoice = {
        "invoice_id": invoice_id,
        "invoice_number": invoice_number,
        "vendor_id": vendor_id,
        "po_id": po_id,
        "amount": invoice_paise / 100,
        "invoice_date": invoice_date,
    }
    return purchase_order, invoice


def _payment_row(
    *,
    payment_id: str,
    invoice_id: str,
    vendor_id: str,
    amount_paise: int,
    approver_id: str,
    creator_id: str,
    paid_at: np.datetime64,
) -> dict[str, Any]:
    return {
        "payment_id": payment_id,
        "invoice_id": invoice_id,
        "vendor_id": vendor_id,
        "amount": amount_paise / 100,
        "approver_id": approver_id,
        "creator_id": creator_id,
        "paid_at": paid_at,
    }


def _combine_all(
    purchase_orders: pd.DataFrame,
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    new_purchase_orders: list[dict[str, Any]],
    new_invoices: list[dict[str, Any]],
    new_payments: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        _combine(
            purchase_orders,
            pd.DataFrame(new_purchase_orders, columns=list(PURCHASE_ORDER_DTYPES)),
            PURCHASE_ORDER_DTYPES,
        ),
        _combine(
            invoices, pd.DataFrame(new_invoices, columns=list(INVOICE_DTYPES)), INVOICE_DTYPES
        ),
        _combine(
            payments, pd.DataFrame(new_payments, columns=list(PAYMENT_DTYPES)), PAYMENT_DTYPES
        ),
    )


def _invoiced_vendor_ids(invoices: pd.DataFrame) -> list[str]:
    return sorted(invoices["vendor_id"].unique())


def inject_split_payments(
    rng: np.random.Generator,
    purchase_orders: pd.DataFrame,
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    employees: pd.DataFrame,
    count: int,
    approval_limit: Decimal | int | None = None,
) -> ScenarioResult:
    """Inject ``count`` split-payment instances structured around the approval limit.

    Each instance, for a distinct existing vendor, adds:

    * a purchase order and an invoice whose amount exceeds the approval limit, numbered
      in that vendor's own invoice sequence, and
    * two to four payments against that invoice, each between 80% of the limit and just
      below it, together paying the invoice in full. They are created and approved by
      the same two (different) employees within five business days.

    The pattern is visible from normal fields only: one vendor, one approver, several
    just-below-limit amounts within a few days, adding up to more than the limit.

    New records are created rather than altering normal ones, so existing rows stay
    unchanged and every foreign key stays valid. ``approval_limit`` defaults to
    ``settings.approval_limit`` in ``config/rules.yaml``.

    Ground truth per instance: the purchase order, invoice and every split payment, all
    ``injected=True``.

    Raises:
        TypeError: for a non-Generator ``rng``, non-int ``count``, non-DataFrame tables,
            or a non-Decimal/int ``approval_limit``.
        ValueError: for invalid tables, a negative ``count``, an approval limit that is
            not positive or too small to split, or malformed vendor invoice numbers.
        InsufficientDataError: if there are fewer invoiced vendors than ``count``, or no
            purchase orders to take a date range from.
    """
    require_generator(rng)
    require_count("count", count)
    _validate_inputs(purchase_orders, invoices, payments, employees)
    limit = _resolve_approval_limit(approval_limit)
    lowest_paise, highest_paise = _split_amount_range_paise(limit)

    eligible_vendor_ids = _invoiced_vendor_ids(invoices)
    if count > len(eligible_vendor_ids):
        raise InsufficientDataError(
            f"cannot inject {count} split-payment instances: dataset has only "
            f"{len(eligible_vendor_ids)} vendors with invoices"
        )
    if count > 0 and purchase_orders.empty:
        raise InsufficientDataError("cannot inject split payments: dataset has no purchase orders")

    vendor_ids = [
        eligible_vendor_ids[int(position)]
        for position in np.sort(rng.choice(len(eligible_vendor_ids), size=count, replace=False))
    ]
    payments_per_instance = rng.choice(
        SPLIT_PAYMENTS_PER_INSTANCE_CHOICES, size=count, p=SPLIT_PAYMENTS_PER_INSTANCE_PROBABILITIES
    )
    invoice_numbering = _InvoiceNumbering(invoices)
    po_ids = next_sequential_ids(PURCHASE_ORDER_ID_PREFIX, purchase_orders["po_id"], count)
    invoice_ids = next_sequential_ids(INVOICE_ID_PREFIX, invoices["invoice_id"], count)
    payment_ids = iter(
        next_sequential_ids(
            PAYMENT_ID_PREFIX, payments["payment_id"], int(payments_per_instance.sum())
        )
    )
    employee_ids = employees["employee_id"].to_numpy(dtype=object)

    new_purchase_orders, new_invoices, new_payments, ground_truth_rows = [], [], [], []
    scenario_ids = _scenario_ids(SPLIT_PAYMENT, count)
    for index, scenario_id in enumerate(scenario_ids):
        vendor_id = vendor_ids[index]
        parts = int(payments_per_instance[index])

        amounts_paise = rng.integers(lowest_paise, highest_paise + 1, size=parts)
        total_paise = int(amounts_paise.sum())
        billed_fraction = rng.uniform(MIN_BILLED_FRACTION, MAX_BILLED_FRACTION)
        approved_paise = max(total_paise, math.ceil(total_paise / billed_fraction))

        po_id, invoice_id = po_ids[index], invoice_ids[index]
        purchase_order, invoice = _new_po_and_invoice(
            rng,
            po_id=po_id,
            invoice_id=invoice_id,
            invoice_number=invoice_numbering.next(vendor_id),
            vendor_id=vendor_id,
            approved_paise=approved_paise,
            invoice_paise=total_paise,
            po_period=_po_period(purchase_orders),
        )
        new_purchase_orders.append(purchase_order)
        new_invoices.append(invoice)

        first_paid_at = sample_payment_times(rng, np.array([invoice["invoice_date"]]))[0]
        later_offsets = np.sort(rng.integers(0, MAX_SPLIT_WINDOW_BUSINESS_DAYS + 1, size=parts - 1))
        later_days = np.busday_offset(first_paid_at.astype("datetime64[D]"), later_offsets)
        later_seconds = rng.integers(
            BUSINESS_DAY_START_SECONDS, BUSINESS_DAY_END_SECONDS, size=parts - 1
        )
        later_paid_at = (
            later_days.astype("datetime64[s]") + later_seconds.astype("timedelta64[s]")
        ).astype("datetime64[us]")
        paid_at = np.sort(np.concatenate(([first_paid_at], later_paid_at)))
        creator_ids, approver_ids = pick_creators_and_approvers(rng, employee_ids, 1)

        ground_truth_rows.append(
            _ground_truth_row(scenario_id, "purchase_order", po_id, SPLIT_PAYMENT, True)
        )
        ground_truth_rows.append(
            _ground_truth_row(scenario_id, "invoice", invoice_id, SPLIT_PAYMENT, True)
        )
        for amount_paise, payment_time in zip(amounts_paise, paid_at, strict=True):
            payment_id = next(payment_ids)
            new_payments.append(
                _payment_row(
                    payment_id=payment_id,
                    invoice_id=invoice_id,
                    vendor_id=vendor_id,
                    amount_paise=int(amount_paise),
                    approver_id=approver_ids[0],
                    creator_id=creator_ids[0],
                    paid_at=payment_time,
                )
            )
            ground_truth_rows.append(
                _ground_truth_row(scenario_id, "payment", payment_id, SPLIT_PAYMENT, True)
            )

    combined_pos, combined_invoices, combined_payments = _combine_all(
        purchase_orders, invoices, payments, new_purchase_orders, new_invoices, new_payments
    )
    return ScenarioResult(
        purchase_orders=combined_pos,
        invoices=combined_invoices,
        payments=combined_payments,
        ground_truth=_ground_truth_frame(ground_truth_rows),
        metadata=ScenarioMetadata(
            anomaly_type=SPLIT_PAYMENT,
            requested_count=count,
            injected_count=count,
            scenario_ids=scenario_ids,
            parameters={
                "approval_limit": str(limit),
                "payments_per_instance": list(SPLIT_PAYMENTS_PER_INSTANCE_CHOICES),
                "min_fraction_of_limit": MIN_SPLIT_FRACTION_OF_LIMIT,
                "max_window_business_days": MAX_SPLIT_WINDOW_BUSINESS_DAYS,
            },
        ),
    )


# --- Three-way mismatch ---------------------------------------------------------------


def inject_three_way_mismatches(
    rng: np.random.Generator,
    purchase_orders: pd.DataFrame,
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    employees: pd.DataFrame,
    *,
    invoice_exceeds_po_count: int,
    payment_differs_count: int,
) -> ScenarioResult:
    """Inject PO -> invoice -> payment chains whose business values do not reconcile.

    Each instance adds a new purchase order, invoice and payment for an existing vendor.
    All references are valid and the vendor is the same on all three records; only the
    amounts disagree:

    * ``invoice_exceeds_po``: the invoice is 105-150% of the PO's approved amount; the
      payment matches the invoice.
    * ``payment_differs_from_invoice``: the invoice bills 90-100% of the PO, as in normal
      data, but the payment is 102-125% of the invoice (an over-payment).

    PO amounts are resampled from existing PO approved amounts so they look like normal
    POs. Each mismatch is detectable from normal data alone: total invoiced per PO versus
    ``approved_amount``, and total paid per invoice versus ``amount``.

    Ground truth per instance: the PO, invoice and payment, all ``injected=True``.
    ``metadata.parameters["mismatch_type_by_scenario"]`` gives each instance's type.

    Raises:
        TypeError: for a non-Generator ``rng``, non-int counts or non-DataFrame tables.
        ValueError: for invalid tables, negative counts or malformed vendor invoice numbers.
        InsufficientDataError: if instances are requested but there are no purchase orders
            or no invoiced vendors to build them from.
    """
    require_generator(rng)
    require_count("invoice_exceeds_po_count", invoice_exceeds_po_count)
    require_count("payment_differs_count", payment_differs_count)
    _validate_inputs(purchase_orders, invoices, payments, employees)

    mismatch_types = [INVOICE_EXCEEDS_PO] * invoice_exceeds_po_count + [
        PAYMENT_DIFFERS_FROM_INVOICE
    ] * payment_differs_count
    count = len(mismatch_types)
    eligible_vendor_ids = _invoiced_vendor_ids(invoices)
    if count > 0 and (purchase_orders.empty or not eligible_vendor_ids):
        raise InsufficientDataError(
            "cannot inject three-way mismatches: dataset needs at least one purchase order "
            "and one invoiced vendor"
        )

    vendor_positions = rng.choice(len(eligible_vendor_ids), size=count) if count else []
    existing_approved_paise = np.round(
        purchase_orders["approved_amount"].to_numpy(dtype=np.float64) * 100
    ).astype(np.int64)
    template_approved_paise = rng.choice(existing_approved_paise, size=count) if count else []

    invoice_numbering = _InvoiceNumbering(invoices)
    po_ids = next_sequential_ids(PURCHASE_ORDER_ID_PREFIX, purchase_orders["po_id"], count)
    invoice_ids = next_sequential_ids(INVOICE_ID_PREFIX, invoices["invoice_id"], count)
    payment_ids = next_sequential_ids(PAYMENT_ID_PREFIX, payments["payment_id"], count)
    employee_ids = employees["employee_id"].to_numpy(dtype=object)

    new_purchase_orders, new_invoices, new_payments, ground_truth_rows = [], [], [], []
    scenario_ids = _scenario_ids(THREE_WAY_MISMATCH, count)
    for index, (scenario_id, mismatch_type) in enumerate(
        zip(scenario_ids, mismatch_types, strict=True)
    ):
        vendor_id = eligible_vendor_ids[int(vendor_positions[index])]
        approved_paise = int(template_approved_paise[index])
        if mismatch_type == INVOICE_EXCEEDS_PO:
            invoice_paise = math.ceil(approved_paise * rng.uniform(*INVOICE_OVER_PO_FACTOR_RANGE))
            payment_paise = invoice_paise
        else:
            billed_fraction = rng.uniform(MIN_BILLED_FRACTION, MAX_BILLED_FRACTION)
            invoice_paise = max(1, math.floor(approved_paise * billed_fraction))
            payment_paise = math.ceil(
                invoice_paise * rng.uniform(*PAYMENT_OVER_INVOICE_FACTOR_RANGE)
            )

        po_id, invoice_id, payment_id = po_ids[index], invoice_ids[index], payment_ids[index]
        purchase_order, invoice = _new_po_and_invoice(
            rng,
            po_id=po_id,
            invoice_id=invoice_id,
            invoice_number=invoice_numbering.next(vendor_id),
            vendor_id=vendor_id,
            approved_paise=approved_paise,
            invoice_paise=invoice_paise,
            po_period=_po_period(purchase_orders),
        )
        paid_at = sample_payment_times(rng, np.array([invoice["invoice_date"]]))[0]
        creator_ids, approver_ids = pick_creators_and_approvers(rng, employee_ids, 1)

        new_purchase_orders.append(purchase_order)
        new_invoices.append(invoice)
        new_payments.append(
            _payment_row(
                payment_id=payment_id,
                invoice_id=invoice_id,
                vendor_id=vendor_id,
                amount_paise=payment_paise,
                approver_id=approver_ids[0],
                creator_id=creator_ids[0],
                paid_at=paid_at,
            )
        )
        for entity_type, entity_id in (
            ("purchase_order", po_id),
            ("invoice", invoice_id),
            ("payment", payment_id),
        ):
            ground_truth_rows.append(
                _ground_truth_row(scenario_id, entity_type, entity_id, THREE_WAY_MISMATCH, True)
            )

    combined_pos, combined_invoices, combined_payments = _combine_all(
        purchase_orders, invoices, payments, new_purchase_orders, new_invoices, new_payments
    )
    return ScenarioResult(
        purchase_orders=combined_pos,
        invoices=combined_invoices,
        payments=combined_payments,
        ground_truth=_ground_truth_frame(ground_truth_rows),
        metadata=ScenarioMetadata(
            anomaly_type=THREE_WAY_MISMATCH,
            requested_count=count,
            injected_count=count,
            scenario_ids=scenario_ids,
            parameters={
                "mismatch_type_by_scenario": dict(zip(scenario_ids, mismatch_types, strict=True)),
                "invoice_over_po_factor_range": list(INVOICE_OVER_PO_FACTOR_RANGE),
                "payment_over_invoice_factor_range": list(PAYMENT_OVER_INVOICE_FACTOR_RANGE),
            },
        ),
    )


# --- Vendor outliers ------------------------------------------------------------------


@dataclass(frozen=True)
class LogAmountStatistics:
    """Robust centre and spread of log(amount) for a set of payments."""

    median_log: float
    robust_sigma: float

    def robust_z(self, amounts: np.ndarray) -> np.ndarray:
        return (np.log(amounts) - self.median_log) / self.robust_sigma

    def amount_at(self, robust_z: float) -> float:
        return math.exp(self.median_log + robust_z * self.robust_sigma)


def log_amount_statistics(amounts: pd.Series) -> LogAmountStatistics:
    """Median and MAD-based sigma of log amounts.

    Raises:
        InsufficientDataError: if there are fewer than 30 amounts.
        ValueError: if any amount is not positive, or the amounts have no spread.
    """
    values = amounts.to_numpy(dtype=np.float64)
    if values.size < MIN_POPULATION_PAYMENTS:
        raise InsufficientDataError(
            f"need at least {MIN_POPULATION_PAYMENTS} payments to describe the normal "
            f"amount population, got {values.size}"
        )
    if (values <= 0).any():
        raise ValueError("payment amounts must be positive to take logarithms")
    logs = np.log(values)
    median_log = float(np.median(logs))
    robust_sigma = MAD_TO_SIGMA * float(np.median(np.abs(logs - median_log)))
    if robust_sigma == 0:
        raise ValueError("payment amounts have no spread; cannot define outliers")
    return LogAmountStatistics(median_log=median_log, robust_sigma=robust_sigma)


def outlier_amount_distribution(statistics: LogAmountStatistics) -> LogNormalAmountDistribution:
    """Log-normal distribution of outlier amounts, truncated to robust z in [4, 6]."""
    return LogNormalAmountDistribution(
        median=statistics.amount_at(OUTLIER_MEDIAN_ROBUST_Z),
        sigma=OUTLIER_SIGMA_FRACTION * statistics.robust_sigma,
        minimum=math.ceil(statistics.amount_at(OUTLIER_MIN_ROBUST_Z) * 100) / 100,
        maximum=math.floor(statistics.amount_at(OUTLIER_MAX_ROBUST_Z) * 100) / 100,
    )


def inject_vendor_outliers(
    rng: np.random.Generator,
    purchase_orders: pd.DataFrame,
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    employees: pd.DataFrame,
    vendor_count: int,
) -> ScenarioResult:
    """Give ``vendor_count`` distinct existing vendors unusually large transactions.

    The normal population is described by the median and MAD-based sigma of log payment
    amounts. Outlier amounts come from ``src.generate.distributions`` with a median at
    robust z = 5, truncated to z between 4 and 6, so every injected amount is far above
    normal payments.

    Each selected vendor receives 3-6 new, internally consistent PO -> invoice ->
    payment chains: invoice and payment both equal the outlier amount and the PO covers
    it, so only the size is unusual. Other vendors, the vendor table and existing rows
    are unchanged.

    Ground truth per instance: the vendor (``injected=False``, existing record) and every
    new PO, invoice and payment (``injected=True``).

    Raises:
        TypeError: for a non-Generator ``rng``, non-int ``vendor_count`` or non-DataFrame
            tables.
        ValueError: for invalid tables, a negative ``vendor_count``, or payment amounts
            with no spread.
        InsufficientDataError: if there are fewer than 30 payments, fewer invoiced
            vendors than ``vendor_count``, or no purchase orders.
    """
    require_generator(rng)
    require_count("vendor_count", vendor_count)
    _validate_inputs(purchase_orders, invoices, payments, employees)
    statistics = log_amount_statistics(payments["amount"])
    distribution = outlier_amount_distribution(statistics)

    eligible_vendor_ids = _invoiced_vendor_ids(invoices)
    if vendor_count > len(eligible_vendor_ids):
        raise InsufficientDataError(
            f"cannot inject {vendor_count} outlier vendors: dataset has only "
            f"{len(eligible_vendor_ids)} vendors with invoices"
        )
    if vendor_count > 0 and purchase_orders.empty:
        raise InsufficientDataError("cannot inject vendor outliers: dataset has no purchase orders")

    vendor_ids = [
        eligible_vendor_ids[int(position)]
        for position in np.sort(
            rng.choice(len(eligible_vendor_ids), size=vendor_count, replace=False)
        )
    ]
    low, high = OUTLIER_TRANSACTIONS_PER_VENDOR_RANGE
    transactions_per_vendor = rng.integers(low, high + 1, size=vendor_count)
    total = int(transactions_per_vendor.sum())
    outlier_amounts = sample_amounts(rng, total, distribution)

    invoice_numbering = _InvoiceNumbering(invoices)
    po_ids = iter(next_sequential_ids(PURCHASE_ORDER_ID_PREFIX, purchase_orders["po_id"], total))
    invoice_ids = iter(next_sequential_ids(INVOICE_ID_PREFIX, invoices["invoice_id"], total))
    payment_ids = iter(next_sequential_ids(PAYMENT_ID_PREFIX, payments["payment_id"], total))
    employee_ids = employees["employee_id"].to_numpy(dtype=object)
    amounts_paise = iter(np.round(outlier_amounts * 100).astype(np.int64))

    new_purchase_orders, new_invoices, new_payments, ground_truth_rows = [], [], [], []
    scenario_ids = _scenario_ids(VENDOR_OUTLIER, vendor_count)
    for index, scenario_id in enumerate(scenario_ids):
        vendor_id = vendor_ids[index]
        ground_truth_rows.append(
            _ground_truth_row(scenario_id, "vendor", vendor_id, VENDOR_OUTLIER, False)
        )
        for _ in range(int(transactions_per_vendor[index])):
            amount_paise = int(next(amounts_paise))
            billed_fraction = rng.uniform(MIN_BILLED_FRACTION, MAX_BILLED_FRACTION)
            approved_paise = max(amount_paise, math.ceil(amount_paise / billed_fraction))
            po_id, invoice_id, payment_id = next(po_ids), next(invoice_ids), next(payment_ids)

            purchase_order, invoice = _new_po_and_invoice(
                rng,
                po_id=po_id,
                invoice_id=invoice_id,
                invoice_number=invoice_numbering.next(vendor_id),
                vendor_id=vendor_id,
                approved_paise=approved_paise,
                invoice_paise=amount_paise,
                po_period=_po_period(purchase_orders),
            )
            paid_at = sample_payment_times(rng, np.array([invoice["invoice_date"]]))[0]
            creator_ids, approver_ids = pick_creators_and_approvers(rng, employee_ids, 1)

            new_purchase_orders.append(purchase_order)
            new_invoices.append(invoice)
            new_payments.append(
                _payment_row(
                    payment_id=payment_id,
                    invoice_id=invoice_id,
                    vendor_id=vendor_id,
                    amount_paise=amount_paise,
                    approver_id=approver_ids[0],
                    creator_id=creator_ids[0],
                    paid_at=paid_at,
                )
            )
            for entity_type, entity_id in (
                ("purchase_order", po_id),
                ("invoice", invoice_id),
                ("payment", payment_id),
            ):
                ground_truth_rows.append(
                    _ground_truth_row(scenario_id, entity_type, entity_id, VENDOR_OUTLIER, True)
                )

    combined_pos, combined_invoices, combined_payments = _combine_all(
        purchase_orders, invoices, payments, new_purchase_orders, new_invoices, new_payments
    )
    return ScenarioResult(
        purchase_orders=combined_pos,
        invoices=combined_invoices,
        payments=combined_payments,
        ground_truth=_ground_truth_frame(ground_truth_rows),
        metadata=ScenarioMetadata(
            anomaly_type=VENDOR_OUTLIER,
            requested_count=vendor_count,
            injected_count=vendor_count,
            scenario_ids=scenario_ids,
            parameters={
                "population_median_log_amount": statistics.median_log,
                "population_robust_sigma": statistics.robust_sigma,
                "outlier_robust_z_range": [OUTLIER_MIN_ROBUST_Z, OUTLIER_MAX_ROBUST_Z],
                "outlier_median_robust_z": OUTLIER_MEDIAN_ROBUST_Z,
                "outlier_amount_minimum": distribution.minimum,
                "outlier_amount_maximum": distribution.maximum,
                "transactions_per_vendor_range": list(OUTLIER_TRANSACTIONS_PER_VENDOR_RANGE),
            },
        ),
    )


# --- Segregation of duties ------------------------------------------------------------


def inject_segregation_of_duties_violations(
    rng: np.random.Generator,
    purchase_orders: pd.DataFrame,
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    employees: pd.DataFrame,
    count: int,
) -> ScenarioResult:
    """Inject ``count`` payments created and approved by the same existing employee.

    Each instance adds a new, otherwise normal PO -> invoice -> payment chain for an
    existing vendor: the PO amount is resampled from existing PO amounts, the invoice
    bills 90-100% of it, and the payment equals the invoice. Only the payment breaks the
    rule, with ``creator_id == approver_id``. Using a new chain, rather than paying an
    existing invoice again, keeps every other relationship consistent.

    Ground truth per instance: the violating payment (``injected=True``) and the
    employee who both created and approved it (``injected=False``, existing record). The
    supporting PO and invoice are not violations and are not labelled.

    Raises:
        TypeError: for a non-Generator ``rng``, non-int ``count`` or non-DataFrame tables.
        ValueError: for invalid tables or a negative ``count``.
        InsufficientDataError: if payments are requested but there are no purchase orders
            or no invoiced vendors.
    """
    require_generator(rng)
    require_count("count", count)
    _validate_inputs(purchase_orders, invoices, payments, employees)

    eligible_vendor_ids = _invoiced_vendor_ids(invoices)
    if count > 0 and (purchase_orders.empty or not eligible_vendor_ids):
        raise InsufficientDataError(
            "cannot inject segregation-of-duties violations: dataset needs at least one "
            "purchase order and one invoiced vendor"
        )

    employee_ids = employees["employee_id"].to_numpy(dtype=object)
    existing_approved_paise = np.round(
        purchase_orders["approved_amount"].to_numpy(dtype=np.float64) * 100
    ).astype(np.int64)
    vendor_positions = rng.choice(len(eligible_vendor_ids), size=count) if count else []
    template_approved_paise = rng.choice(existing_approved_paise, size=count) if count else []
    self_approving_employee_ids = rng.choice(employee_ids, size=count) if count else []

    invoice_numbering = _InvoiceNumbering(invoices)
    po_ids = next_sequential_ids(PURCHASE_ORDER_ID_PREFIX, purchase_orders["po_id"], count)
    invoice_ids = next_sequential_ids(INVOICE_ID_PREFIX, invoices["invoice_id"], count)
    payment_ids = next_sequential_ids(PAYMENT_ID_PREFIX, payments["payment_id"], count)

    new_purchase_orders, new_invoices, new_payments, ground_truth_rows = [], [], [], []
    scenario_ids = _scenario_ids(SEGREGATION_OF_DUTIES, count)
    for index, scenario_id in enumerate(scenario_ids):
        vendor_id = eligible_vendor_ids[int(vendor_positions[index])]
        employee_id = self_approving_employee_ids[index]
        approved_paise = int(template_approved_paise[index])
        billed_fraction = rng.uniform(MIN_BILLED_FRACTION, MAX_BILLED_FRACTION)
        invoice_paise = max(1, math.floor(approved_paise * billed_fraction))

        po_id, invoice_id, payment_id = po_ids[index], invoice_ids[index], payment_ids[index]
        purchase_order, invoice = _new_po_and_invoice(
            rng,
            po_id=po_id,
            invoice_id=invoice_id,
            invoice_number=invoice_numbering.next(vendor_id),
            vendor_id=vendor_id,
            approved_paise=approved_paise,
            invoice_paise=invoice_paise,
            po_period=_po_period(purchase_orders),
        )
        paid_at = sample_payment_times(rng, np.array([invoice["invoice_date"]]))[0]

        new_purchase_orders.append(purchase_order)
        new_invoices.append(invoice)
        new_payments.append(
            _payment_row(
                payment_id=payment_id,
                invoice_id=invoice_id,
                vendor_id=vendor_id,
                amount_paise=invoice_paise,
                approver_id=employee_id,
                creator_id=employee_id,
                paid_at=paid_at,
            )
        )
        ground_truth_rows.append(
            _ground_truth_row(scenario_id, "payment", payment_id, SEGREGATION_OF_DUTIES, True)
        )
        ground_truth_rows.append(
            _ground_truth_row(scenario_id, "employee", employee_id, SEGREGATION_OF_DUTIES, False)
        )

    combined_pos, combined_invoices, combined_payments = _combine_all(
        purchase_orders, invoices, payments, new_purchase_orders, new_invoices, new_payments
    )
    return ScenarioResult(
        purchase_orders=combined_pos,
        invoices=combined_invoices,
        payments=combined_payments,
        ground_truth=_ground_truth_frame(ground_truth_rows),
        metadata=ScenarioMetadata(
            anomaly_type=SEGREGATION_OF_DUTIES,
            requested_count=count,
            injected_count=count,
            scenario_ids=scenario_ids,
            parameters={"rule": "creator_id == approver_id", "violating_entity_type": "payment"},
        ),
    )


# --- Benford's Law deviation ----------------------------------------------------------


def first_digits(amounts: np.ndarray) -> np.ndarray:
    """Leading (most significant) digit of each positive amount."""
    if (amounts <= 0).any():
        raise ValueError("first digits are only defined for positive amounts")
    mantissas = amounts / 10 ** np.floor(np.log10(amounts))
    # Guard against floating-point mantissas such as 9.999999 or 10.0000001.
    return np.clip(np.floor(mantissas + 1e-9).astype(np.int64), 1, 9)


def _with_first_digits(
    amounts: np.ndarray,
    digits: np.ndarray,
    minimum: float,
    maximum: float,
) -> np.ndarray:
    """Replace each amount's leading digit, keeping the rest of its digits.

    The order of magnitude moves by one only if needed to stay within [minimum, maximum].
    """
    exponents = np.floor(np.log10(amounts))
    remainder = amounts / 10**exponents - np.floor(amounts / 10**exponents)
    mantissas = digits + np.minimum(remainder, 0.99)

    candidates = [mantissas * 10 ** (exponents + shift) for shift in (0, -1, 1)]
    result = np.full(amounts.shape, np.nan)
    for candidate in candidates:
        rounded = np.round(candidate, 2)
        fits = np.isnan(result) & (rounded >= minimum) & (rounded <= maximum)
        fits &= first_digits(np.where(rounded > 0, rounded, 1.0)) == digits
        result = np.where(fits, rounded, result)
    if np.isnan(result).any():
        raise ValueError(
            f"normal amount range [{minimum}, {maximum}] is too narrow to place every "
            "leading digit; it must span at least one order of magnitude"
        )
    return result


def inject_benford_deviation(
    rng: np.random.Generator,
    purchase_orders: pd.DataFrame,
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    employees: pd.DataFrame,
    vendor_count: int,
    transactions_per_vendor: int = DEFAULT_BENFORD_TRANSACTIONS_PER_VENDOR,
) -> ScenarioResult:
    """Give ``vendor_count`` vendors a large group of payments with distorted first digits.

    Benford's Law is a screening signal for suitable, sufficiently large datasets that
    span several orders of magnitude; a deviation is a reason to look closer, not proof
    of fraud, and not every financial dataset is expected to follow it.

    For each selected existing vendor, ``transactions_per_vendor`` new, internally
    consistent PO -> invoice -> payment chains are added (invoice equals payment; the PO
    covers it). Amounts start as draws from the normal amount distribution fitted to
    existing payments (``src.generate.distributions``), then have their leading digit
    replaced by one drawn uniformly from 1-9, keeping the remaining digits and staying
    within the normal amount range. Grouping payments by vendor isolates the distorted
    population. Normal records and other vendors are unchanged.

    Ground truth per instance: the vendor whose payments form the tested group
    (``injected=False``, existing record) and each new payment (``injected=True``).
    Supporting POs and invoices are not labelled.

    Raises:
        TypeError: for a non-Generator ``rng``, non-int counts or non-DataFrame tables.
        ValueError: for invalid tables, a negative ``vendor_count``, fewer than 200
            ``transactions_per_vendor``, or a normal amount range narrower than one
            order of magnitude.
        InsufficientDataError: if there are fewer than 30 payments, fewer invoiced
            vendors than ``vendor_count``, or no purchase orders.
    """
    require_generator(rng)
    require_count("vendor_count", vendor_count)
    require_count("transactions_per_vendor", transactions_per_vendor)
    if transactions_per_vendor < MIN_BENFORD_TRANSACTIONS_PER_VENDOR:
        raise ValueError(
            f"transactions_per_vendor must be at least {MIN_BENFORD_TRANSACTIONS_PER_VENDOR} "
            f"for a first-digit test to be meaningful, got {transactions_per_vendor}"
        )
    _validate_inputs(purchase_orders, invoices, payments, employees)
    statistics = log_amount_statistics(payments["amount"])
    minimum = float(payments["amount"].min())
    maximum = float(payments["amount"].max())
    if maximum < 10 * minimum:
        raise ValueError(
            f"normal amount range [{minimum}, {maximum}] is too narrow to place every "
            "leading digit; it must span at least one order of magnitude"
        )
    magnitude_distribution = LogNormalAmountDistribution(
        median=math.exp(statistics.median_log),
        sigma=statistics.robust_sigma,
        minimum=minimum,
        maximum=maximum,
    )

    eligible_vendor_ids = _invoiced_vendor_ids(invoices)
    if vendor_count > len(eligible_vendor_ids):
        raise InsufficientDataError(
            f"cannot inject {vendor_count} Benford-deviation vendors: dataset has only "
            f"{len(eligible_vendor_ids)} vendors with invoices"
        )
    if vendor_count > 0 and purchase_orders.empty:
        raise InsufficientDataError(
            "cannot inject a Benford deviation: dataset has no purchase orders"
        )

    vendor_ids = [
        eligible_vendor_ids[int(position)]
        for position in np.sort(
            rng.choice(len(eligible_vendor_ids), size=vendor_count, replace=False)
        )
    ]
    total = vendor_count * transactions_per_vendor
    base_amounts = sample_amounts(rng, total, magnitude_distribution)
    digits = rng.choice(FIRST_DIGITS, size=total, p=DISTORTED_FIRST_DIGIT_PROBABILITIES)
    amounts = _with_first_digits(base_amounts, digits, minimum, maximum)
    amounts_paise = iter(np.round(amounts * 100).astype(np.int64))

    invoice_numbering = _InvoiceNumbering(invoices)
    po_ids = iter(next_sequential_ids(PURCHASE_ORDER_ID_PREFIX, purchase_orders["po_id"], total))
    invoice_ids = iter(next_sequential_ids(INVOICE_ID_PREFIX, invoices["invoice_id"], total))
    payment_ids = iter(next_sequential_ids(PAYMENT_ID_PREFIX, payments["payment_id"], total))
    employee_ids = employees["employee_id"].to_numpy(dtype=object)

    new_purchase_orders, new_invoices, new_payments, ground_truth_rows = [], [], [], []
    scenario_ids = _scenario_ids(BENFORD_DEVIATION, vendor_count)
    for scenario_id, vendor_id in zip(scenario_ids, vendor_ids, strict=True):
        ground_truth_rows.append(
            _ground_truth_row(scenario_id, "vendor", vendor_id, BENFORD_DEVIATION, False)
        )
        for _ in range(transactions_per_vendor):
            amount_paise = int(next(amounts_paise))
            billed_fraction = rng.uniform(MIN_BILLED_FRACTION, MAX_BILLED_FRACTION)
            approved_paise = max(amount_paise, math.ceil(amount_paise / billed_fraction))
            po_id, invoice_id, payment_id = next(po_ids), next(invoice_ids), next(payment_ids)

            purchase_order, invoice = _new_po_and_invoice(
                rng,
                po_id=po_id,
                invoice_id=invoice_id,
                invoice_number=invoice_numbering.next(vendor_id),
                vendor_id=vendor_id,
                approved_paise=approved_paise,
                invoice_paise=amount_paise,
                po_period=_po_period(purchase_orders),
            )
            paid_at = sample_payment_times(rng, np.array([invoice["invoice_date"]]))[0]
            creator_ids, approver_ids = pick_creators_and_approvers(rng, employee_ids, 1)

            new_purchase_orders.append(purchase_order)
            new_invoices.append(invoice)
            new_payments.append(
                _payment_row(
                    payment_id=payment_id,
                    invoice_id=invoice_id,
                    vendor_id=vendor_id,
                    amount_paise=amount_paise,
                    approver_id=approver_ids[0],
                    creator_id=creator_ids[0],
                    paid_at=paid_at,
                )
            )
            ground_truth_rows.append(
                _ground_truth_row(scenario_id, "payment", payment_id, BENFORD_DEVIATION, True)
            )

    combined_pos, combined_invoices, combined_payments = _combine_all(
        purchase_orders, invoices, payments, new_purchase_orders, new_invoices, new_payments
    )
    return ScenarioResult(
        purchase_orders=combined_pos,
        invoices=combined_invoices,
        payments=combined_payments,
        ground_truth=_ground_truth_frame(ground_truth_rows),
        metadata=ScenarioMetadata(
            anomaly_type=BENFORD_DEVIATION,
            requested_count=vendor_count,
            injected_count=vendor_count,
            scenario_ids=scenario_ids,
            parameters={
                "grouping": "vendor_id",
                "amount_field": "payments.amount",
                "transactions_per_vendor": transactions_per_vendor,
                "first_digit_probabilities": dict(
                    zip(FIRST_DIGITS, DISTORTED_FIRST_DIGIT_PROBABILITIES, strict=True)
                ),
                "amount_range": [minimum, maximum],
            },
        ),
    )
