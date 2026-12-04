import re
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.generate.distributions import LogNormalAmountDistribution
from src.generate.entities import (
    BANK_ACCOUNT_DIGITS,
    DEPARTMENTS,
    EMPLOYEE_DTYPES,
    PURCHASE_ORDER_DTYPES,
    VENDOR_DTYPES,
    generate_employees,
    generate_purchase_orders,
    generate_vendors,
)
from src.generate.identifiers import make_sequential_ids
from src.generate.names import generate_employee_names, generate_vendor_names

PERIOD_START = date(2025, 4, 1)
PERIOD_END = date(2026, 3, 31)
PO_AMOUNTS = LogNormalAmountDistribution(median=50_000, sigma=1.2, minimum=500, maximum=20_000_000)


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def make_purchase_orders(seed: int = 0, count: int = 2_000, vendor_count: int = 50):
    generator = rng(seed)
    vendors = generate_vendors(generator, vendor_count)
    purchase_orders = generate_purchase_orders(
        generator, count, vendors, PO_AMOUNTS, PERIOD_START, PERIOD_END
    )
    return vendors, purchase_orders


def assert_schema(frame: pd.DataFrame, expected_dtypes: dict[str, str]) -> None:
    assert list(frame.columns) == list(expected_dtypes)
    for column, dtype in expected_dtypes.items():
        if dtype == "str":
            assert pd.api.types.is_string_dtype(frame[column]), column
        else:
            assert frame[column].dtype == np.dtype(dtype), column


# --- Identifiers and names ------------------------------------------------------------


def test_sequential_ids_are_ordered_fixed_width_and_unique() -> None:
    assert make_sequential_ids("V", 3) == ["V000001", "V000002", "V000003"]
    assert make_sequential_ids("PO", 0) == []


@pytest.mark.parametrize(
    ("prefix", "count", "message"),
    [("", 1, "prefix"), ("V1", 1, "prefix"), ("V", -1, "non-negative"), ("V", 10**6, "fit")],
)
def test_invalid_id_requests_raise(prefix: str, count: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make_sequential_ids(prefix, count)


def test_generated_names_are_unique_and_reproducible() -> None:
    vendor_names = generate_vendor_names(rng(1), 500)
    employee_names = generate_employee_names(rng(1), 500)

    assert len(set(vendor_names)) == 500
    assert len(set(employee_names)) == 500
    assert vendor_names == generate_vendor_names(rng(1), 500)


def test_requesting_more_names_than_possible_raises() -> None:
    with pytest.raises(ValueError, match="unique names"):
        generate_employee_names(rng(), 10**6)


# --- Vendors --------------------------------------------------------------------------


def test_vendors_have_expected_schema() -> None:
    assert_schema(generate_vendors(rng(), 20), VENDOR_DTYPES)
    assert_schema(generate_vendors(rng(), 0), VENDOR_DTYPES)


def test_vendors_are_reproducible() -> None:
    pd.testing.assert_frame_equal(generate_vendors(rng(3), 100), generate_vendors(rng(3), 100))


def test_vendors_differ_between_seeds() -> None:
    assert not generate_vendors(rng(1), 100).equals(generate_vendors(rng(2), 100))


@pytest.mark.parametrize("column", ["vendor_id", "name", "bank_account", "tax_id"])
def test_base_vendor_columns_are_unique_and_complete(column: str) -> None:
    vendors = generate_vendors(rng(), 1_000)

    assert vendors[column].notna().all()
    assert vendors[column].is_unique


def test_vendor_identifier_formats() -> None:
    vendors = generate_vendors(rng(), 1_000)

    assert vendors["vendor_id"].str.fullmatch(r"V\d{6}").all()
    assert vendors["bank_account"].str.fullmatch(rf"[1-9]\d{{{BANK_ACCOUNT_DIGITS - 1}}}").all()
    assert vendors["tax_id"].str.fullmatch(r"TIN\d{9}").all()


# --- Employees ------------------------------------------------------------------------


def test_employees_have_expected_schema() -> None:
    assert_schema(generate_employees(rng(), 20), EMPLOYEE_DTYPES)


def test_employees_are_reproducible() -> None:
    pd.testing.assert_frame_equal(generate_employees(rng(4), 200), generate_employees(rng(4), 200))


def test_employee_ids_and_names_are_unique() -> None:
    employees = generate_employees(rng(), 500)

    assert employees["employee_id"].is_unique
    assert employees["name"].is_unique
    assert employees["employee_id"].str.fullmatch(r"E\d{6}").all()


def test_employee_departments_come_from_fixed_list() -> None:
    employees = generate_employees(rng(), 500)

    assert set(employees["department"]) <= set(DEPARTMENTS)
    assert employees["department"].nunique() > 1


# --- Purchase orders ------------------------------------------------------------------


def test_purchase_orders_have_expected_schema() -> None:
    _, purchase_orders = make_purchase_orders(count=50)

    assert_schema(purchase_orders, PURCHASE_ORDER_DTYPES)


def test_purchase_orders_are_reproducible() -> None:
    _, first = make_purchase_orders(seed=5)
    _, second = make_purchase_orders(seed=5)

    pd.testing.assert_frame_equal(first, second)


def test_purchase_order_ids_are_unique() -> None:
    _, purchase_orders = make_purchase_orders()

    assert purchase_orders["po_id"].is_unique
    assert purchase_orders["po_id"].str.fullmatch(r"PO\d{6}").all()


def test_purchase_orders_reference_existing_vendors() -> None:
    vendors, purchase_orders = make_purchase_orders()

    assert purchase_orders["vendor_id"].notna().all()
    assert purchase_orders["vendor_id"].isin(vendors["vendor_id"]).all()


def test_purchase_orders_are_spread_unevenly_across_many_vendors() -> None:
    _, purchase_orders = make_purchase_orders(count=5_000, vendor_count=50)
    per_vendor = purchase_orders["vendor_id"].value_counts()

    assert per_vendor.size > 40
    assert per_vendor.max() > 3 * per_vendor.median()


def test_approved_amounts_are_positive_whole_paise_within_bounds() -> None:
    _, purchase_orders = make_purchase_orders()
    amounts = purchase_orders["approved_amount"]

    assert amounts.notna().all()
    assert (amounts > 0).all()
    assert amounts.min() >= PO_AMOUNTS.minimum
    assert amounts.max() <= PO_AMOUNTS.maximum
    assert (amounts.round(2) == amounts).all()


def test_created_at_is_within_period_on_business_days_and_hours() -> None:
    _, purchase_orders = make_purchase_orders()
    created_at = purchase_orders["created_at"]

    assert created_at.notna().all()
    assert created_at.min() >= pd.Timestamp(datetime.combine(PERIOD_START, datetime.min.time()))
    assert created_at.max() < pd.Timestamp(PERIOD_END) + pd.Timedelta(days=1)
    assert (created_at.dt.day_of_week < 5).all()
    assert created_at.dt.hour.between(9, 17).all()


def test_purchase_orders_are_numbered_chronologically() -> None:
    _, purchase_orders = make_purchase_orders()

    assert purchase_orders["created_at"].is_monotonic_increasing
    assert list(purchase_orders["po_id"]) == make_sequential_ids("PO", len(purchase_orders))


def test_zero_purchase_orders_returns_empty_frame_with_schema() -> None:
    _, purchase_orders = make_purchase_orders(count=0)

    assert purchase_orders.empty
    assert_schema(purchase_orders, PURCHASE_ORDER_DTYPES)


# --- Invalid inputs -------------------------------------------------------------------


@pytest.mark.parametrize("generate", [generate_vendors, generate_employees])
@pytest.mark.parametrize("bad_rng", [None, 42, np.random.RandomState(0)], ids=repr)
def test_entity_generators_reject_non_generator_rng(generate: Any, bad_rng: Any) -> None:
    with pytest.raises(TypeError, match="numpy.random.Generator"):
        generate(bad_rng, 5)


@pytest.mark.parametrize("generate", [generate_vendors, generate_employees])
@pytest.mark.parametrize(
    ("count", "error"), [(-1, ValueError), (2.5, TypeError), (True, TypeError), ("5", TypeError)]
)
def test_entity_generators_reject_invalid_counts(generate: Any, count: Any, error: type) -> None:
    with pytest.raises(error, match="count"):
        generate(rng(), count)


def call_purchase_orders(**overrides: Any) -> pd.DataFrame:
    arguments: dict[str, Any] = {
        "rng": rng(),
        "count": 10,
        "vendors": generate_vendors(rng(), 5),
        "amount_distribution": PO_AMOUNTS,
        "period_start": PERIOD_START,
        "period_end": PERIOD_END,
    }
    arguments.update(overrides)
    return generate_purchase_orders(**arguments)


@pytest.mark.parametrize(
    ("vendors", "message"),
    [
        (pd.DataFrame({"vendor_id": pd.Series([], dtype="str")}), "at least one vendor"),
        (pd.DataFrame({"id": ["V000001"]}), "'vendor_id' column"),
        (pd.DataFrame({"vendor_id": ["V000001", "V000001"]}), "duplicate vendor_id"),
        (pd.DataFrame({"vendor_id": ["V000001", None]}), "missing vendor_id"),
    ],
    ids=["empty", "no-column", "duplicate", "missing"],
)
def test_purchase_orders_reject_invalid_vendor_table(vendors: pd.DataFrame, message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        call_purchase_orders(vendors=vendors)


def test_purchase_orders_reject_inverted_period() -> None:
    with pytest.raises(ValueError, match="is after period_end"):
        call_purchase_orders(period_start=PERIOD_END, period_end=PERIOD_START)


def test_purchase_orders_reject_period_without_business_days() -> None:
    # 2025-04-05 and 2025-04-06 are a Saturday and Sunday.
    with pytest.raises(ValueError, match="no business days"):
        call_purchase_orders(period_start=date(2025, 4, 5), period_end=date(2025, 4, 6))


@pytest.mark.parametrize("bad_date", ["2025-04-01", pd.Timestamp("2025-04-01"), None], ids=repr)
def test_purchase_orders_reject_non_date_period(bad_date: Any) -> None:
    with pytest.raises(TypeError, match="period_start must be a datetime.date"):
        call_purchase_orders(period_start=bad_date)


@pytest.mark.parametrize(("count", "error"), [(-1, ValueError), (1.5, TypeError)])
def test_purchase_orders_reject_invalid_count(count: Any, error: type) -> None:
    with pytest.raises(error, match="count"):
        call_purchase_orders(count=count)


def test_purchase_orders_reject_non_generator_rng() -> None:
    with pytest.raises(TypeError, match="numpy.random.Generator"):
        call_purchase_orders(rng=np.random.RandomState(0))
