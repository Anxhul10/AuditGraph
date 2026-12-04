"""Generation of base (non-anomalous) vendors, employees and purchase orders.

Every function takes the caller's ``numpy.random.Generator`` and returns a DataFrame
with the columns and dtypes declared below (matching ``docs/data_dictionary.md``).
Nothing here injects anomalies: in base data, vendor names, bank accounts and tax IDs
are all unique, and every reference points to an existing record.
"""

from datetime import date

import numpy as np
import pandas as pd

from src.generate.distributions import LogNormalAmountDistribution, sample_amounts
from src.generate.identifiers import make_sequential_ids
from src.generate.names import generate_employee_names, generate_vendor_names

VENDOR_DTYPES: dict[str, str] = {
    "vendor_id": "str",
    "name": "str",
    "bank_account": "str",
    "tax_id": "str",
}
EMPLOYEE_DTYPES: dict[str, str] = {
    "employee_id": "str",
    "name": "str",
    "department": "str",
}
PURCHASE_ORDER_DTYPES: dict[str, str] = {
    "po_id": "str",
    "vendor_id": "str",
    "approved_amount": "float64",
    "created_at": "datetime64[us]",
}

VENDOR_ID_PREFIX = "V"
EMPLOYEE_ID_PREFIX = "E"
PURCHASE_ORDER_ID_PREFIX = "PO"

DEPARTMENTS: tuple[str, ...] = (
    "Finance",
    "Procurement",
    "Operations",
    "Information Technology",
    "Human Resources",
    "Sales",
    "Facilities",
    "Legal",
)

BANK_ACCOUNT_DIGITS = 12
# Synthetic tax IDs deliberately do not follow the GSTIN or PAN format, so they cannot
# coincide with a real registration.
TAX_ID_PREFIX = "TIN"
TAX_ID_DIGITS = 9

# Spread of per-vendor purchase-order volume: a few vendors receive many POs, most
# receive few, as in real procurement.
VENDOR_ACTIVITY_SIGMA = 1.0

BUSINESS_DAY_START_SECONDS = 9 * 3600
BUSINESS_DAY_END_SECONDS = 18 * 3600


def _require_generator(rng: object) -> None:
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be a numpy.random.Generator, got {type(rng).__name__}")


def _require_count(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def _unique_digit_strings(rng: np.random.Generator, count: int, digits: int) -> list[str]:
    """Distinct ``digits``-long numeric strings without a leading zero."""
    lowest = 10 ** (digits - 1)
    values = rng.choice(10**digits - lowest, size=count, replace=False) + lowest
    return [str(int(value)) for value in values]


def generate_vendors(rng: np.random.Generator, count: int) -> pd.DataFrame:
    """Generate ``count`` vendors with unique names, bank accounts and tax IDs."""
    _require_generator(rng)
    _require_count("count", count)

    tax_numbers = rng.choice(10**TAX_ID_DIGITS, size=count, replace=False)
    vendors = pd.DataFrame(
        {
            "vendor_id": make_sequential_ids(VENDOR_ID_PREFIX, count),
            "name": generate_vendor_names(rng, count),
            "bank_account": _unique_digit_strings(rng, count, BANK_ACCOUNT_DIGITS),
            "tax_id": [f"{TAX_ID_PREFIX}{int(n):0{TAX_ID_DIGITS}d}" for n in tax_numbers],
        }
    )
    return vendors.astype(VENDOR_DTYPES)


def generate_employees(rng: np.random.Generator, count: int) -> pd.DataFrame:
    """Generate ``count`` employees with unique names and a department each."""
    _require_generator(rng)
    _require_count("count", count)

    department_indices = rng.integers(0, len(DEPARTMENTS), size=count)
    employees = pd.DataFrame(
        {
            "employee_id": make_sequential_ids(EMPLOYEE_ID_PREFIX, count),
            "name": generate_employee_names(rng, count),
            "department": [DEPARTMENTS[int(index)] for index in department_indices],
        }
    )
    return employees.astype(EMPLOYEE_DTYPES)


def _business_days(period_start: date, period_end: date) -> np.ndarray:
    first_day = np.datetime64(period_start, "D")
    day_after_last = np.datetime64(period_end, "D") + np.timedelta64(1, "D")
    days = np.arange(first_day, day_after_last, np.timedelta64(1, "D"))
    return days[np.is_busday(days)]


def _sample_business_timestamps(
    rng: np.random.Generator, count: int, period_start: date, period_end: date
) -> np.ndarray:
    """Timestamps on weekdays within the period, during 09:00-18:00."""
    days = _business_days(period_start, period_end)
    if days.size == 0:
        raise ValueError(f"period {period_start} to {period_end} contains no business days")

    chosen_days = days[rng.integers(0, days.size, size=count)].astype("datetime64[s]")
    seconds = rng.integers(BUSINESS_DAY_START_SECONDS, BUSINESS_DAY_END_SECONDS, size=count)
    return (chosen_days + seconds.astype("timedelta64[s]")).astype("datetime64[us]")


def _validate_vendor_table(vendors: pd.DataFrame) -> None:
    if "vendor_id" not in vendors.columns:
        raise ValueError("vendors must have a 'vendor_id' column")
    if vendors.empty:
        raise ValueError("vendors must contain at least one vendor")
    if vendors["vendor_id"].isna().any():
        raise ValueError("vendors contains missing vendor_id values")
    if vendors["vendor_id"].duplicated().any():
        raise ValueError("vendors contains duplicate vendor_id values")


def generate_purchase_orders(
    rng: np.random.Generator,
    count: int,
    vendors: pd.DataFrame,
    amount_distribution: LogNormalAmountDistribution,
    period_start: date,
    period_end: date,
) -> pd.DataFrame:
    """Generate ``count`` purchase orders for existing vendors within a period.

    POs are spread unevenly across vendors, created on business days between 09:00 and
    18:00, and numbered in chronological order.

    Raises:
        TypeError: for a non-Generator ``rng``, non-int ``count``, or non-date period.
        ValueError: for a negative ``count``, an invalid vendor table, an inverted
            period, or a period with no business days.
    """
    _require_generator(rng)
    _require_count("count", count)
    _validate_vendor_table(vendors)
    for name, value in (("period_start", period_start), ("period_end", period_end)):
        if not isinstance(value, date) or isinstance(value, pd.Timestamp):
            raise TypeError(f"{name} must be a datetime.date, got {type(value).__name__}")
    if period_start > period_end:
        raise ValueError(f"period_start {period_start} is after period_end {period_end}")

    vendor_ids = vendors["vendor_id"].to_numpy(dtype=object)
    activity = rng.lognormal(mean=0.0, sigma=VENDOR_ACTIVITY_SIGMA, size=vendor_ids.size)
    chosen_vendor_ids = rng.choice(vendor_ids, size=count, p=activity / activity.sum())
    approved_amounts = sample_amounts(rng, count, amount_distribution)
    created_at = _sample_business_timestamps(rng, count, period_start, period_end)

    # Number POs chronologically; vendor and amount break ties deterministically.
    order = np.lexsort((approved_amounts, chosen_vendor_ids.astype(str), created_at))
    purchase_orders = pd.DataFrame(
        {
            "po_id": make_sequential_ids(PURCHASE_ORDER_ID_PREFIX, count),
            "vendor_id": chosen_vendor_ids[order],
            "approved_amount": approved_amounts[order],
            "created_at": created_at[order],
        }
    )
    return purchase_orders.astype(PURCHASE_ORDER_DTYPES)
