from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.generate.distributions import LogNormalAmountDistribution
from src.generate.entities import generate_employees, generate_purchase_orders, generate_vendors
from src.generate.transactions import (
    INVOICE_DTYPES,
    MAX_BILLED_FRACTION,
    MAX_INVOICE_DELAY_DAYS,
    MAX_PAYMENT_DELAY_DAYS,
    MIN_BILLED_FRACTION,
    MIN_PAYMENT_DELAY_DAYS,
    PAYMENT_DTYPES,
    generate_invoices,
    generate_payments,
)

PO_AMOUNTS = LogNormalAmountDistribution(median=50_000, sigma=1.2, minimum=500, maximum=20_000_000)


@dataclass(frozen=True)
class Dataset:
    vendors: pd.DataFrame
    employees: pd.DataFrame
    purchase_orders: pd.DataFrame
    invoices: pd.DataFrame
    payments: pd.DataFrame


def build_dataset(seed: int = 0, po_count: int = 1_500) -> Dataset:
    rng = np.random.default_rng(seed)
    vendors = generate_vendors(rng, 80)
    employees = generate_employees(rng, 25)
    purchase_orders = generate_purchase_orders(
        rng, po_count, vendors, PO_AMOUNTS, date(2025, 4, 1), date(2026, 3, 31)
    )
    invoices = generate_invoices(rng, purchase_orders)
    payments = generate_payments(rng, invoices, employees)
    return Dataset(vendors, employees, purchase_orders, invoices, payments)


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    return build_dataset()


def assert_schema(frame: pd.DataFrame, expected_dtypes: dict[str, str]) -> None:
    assert list(frame.columns) == list(expected_dtypes)
    for column, dtype in expected_dtypes.items():
        if dtype == "str":
            assert pd.api.types.is_string_dtype(frame[column]), column
        else:
            assert frame[column].dtype == np.dtype(dtype), column


# --- Schema and reproducibility -------------------------------------------------------


def test_invoices_and_payments_have_expected_schema(dataset: Dataset) -> None:
    assert_schema(dataset.invoices, INVOICE_DTYPES)
    assert_schema(dataset.payments, PAYMENT_DTYPES)


def test_generation_is_reproducible() -> None:
    first, second = build_dataset(seed=3, po_count=300), build_dataset(seed=3, po_count=300)

    pd.testing.assert_frame_equal(first.invoices, second.invoices)
    pd.testing.assert_frame_equal(first.payments, second.payments)


def test_generation_differs_between_seeds() -> None:
    first, second = build_dataset(seed=1, po_count=300), build_dataset(seed=2, po_count=300)

    assert not first.invoices.equals(second.invoices)


def test_empty_inputs_give_empty_tables_with_schema() -> None:
    rng = np.random.default_rng(0)
    vendors = generate_vendors(rng, 5)
    no_pos = generate_purchase_orders(
        rng, 0, vendors, PO_AMOUNTS, date(2025, 4, 1), date(2025, 4, 30)
    )

    invoices = generate_invoices(rng, no_pos)
    payments = generate_payments(rng, invoices, generate_employees(rng, 3))

    assert invoices.empty and payments.empty
    assert_schema(invoices, INVOICE_DTYPES)
    assert_schema(payments, PAYMENT_DTYPES)


# --- Unique identifiers ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("table", "column", "pattern"),
    [
        ("invoices", "invoice_id", r"INV\d{6}"),
        ("invoices", "invoice_number", r"[A-Z]{3}-\d{6}"),
        ("payments", "payment_id", r"PAY\d{6}"),
    ],
)
def test_identifiers_are_unique_and_well_formed(
    dataset: Dataset, table: str, column: str, pattern: str
) -> None:
    values = getattr(dataset, table)[column]

    assert values.notna().all()
    assert values.is_unique
    assert values.str.fullmatch(pattern).all()


def test_each_vendor_uses_one_invoice_prefix_with_increasing_numbers(dataset: Dataset) -> None:
    numbers = dataset.invoices["invoice_number"].str.split("-", expand=True)
    by_vendor = pd.DataFrame(
        {"vendor_id": dataset.invoices["vendor_id"], "code": numbers[0], "seq": numbers[1]}
    )

    assert (by_vendor.groupby("vendor_id")["code"].nunique() == 1).all()
    assert by_vendor.groupby("code")["vendor_id"].nunique().max() == 1
    assert by_vendor.groupby("vendor_id")["seq"].apply(lambda s: s.is_monotonic_increasing).all()


# --- Foreign keys and consistency -----------------------------------------------------


def test_every_purchase_order_is_invoiced(dataset: Dataset) -> None:
    assert set(dataset.invoices["po_id"]) == set(dataset.purchase_orders["po_id"])


def test_invoice_vendor_matches_purchase_order_vendor(dataset: Dataset) -> None:
    merged = dataset.invoices.merge(
        dataset.purchase_orders, on="po_id", how="left", suffixes=("", "_po"), validate="m:1"
    )

    assert merged["vendor_id_po"].notna().all()
    assert (merged["vendor_id"] == merged["vendor_id_po"]).all()
    assert merged["vendor_id"].isin(dataset.vendors["vendor_id"]).all()


def test_every_invoice_has_exactly_one_payment(dataset: Dataset) -> None:
    assert dataset.payments["invoice_id"].is_unique
    assert set(dataset.payments["invoice_id"]) == set(dataset.invoices["invoice_id"])


def test_payment_vendor_and_amount_match_invoice(dataset: Dataset) -> None:
    merged = dataset.payments.merge(
        dataset.invoices, on="invoice_id", how="left", suffixes=("", "_inv"), validate="1:1"
    )

    assert (merged["vendor_id"] == merged["vendor_id_inv"]).all()
    assert (merged["amount"] == merged["amount_inv"]).all()


def test_payment_employees_exist_and_are_different_people(dataset: Dataset) -> None:
    employee_ids = dataset.employees["employee_id"]

    assert dataset.payments["approver_id"].isin(employee_ids).all()
    assert dataset.payments["creator_id"].isin(employee_ids).all()
    assert (dataset.payments["approver_id"] != dataset.payments["creator_id"]).all()


# --- Amounts --------------------------------------------------------------------------


@pytest.mark.parametrize("table", ["invoices", "payments"])
def test_amounts_are_positive_whole_paise(dataset: Dataset, table: str) -> None:
    amounts = getattr(dataset, table)["amount"]

    assert amounts.notna().all()
    assert (amounts > 0).all()
    assert (amounts.round(2) == amounts).all()


def test_invoices_bill_between_90_and_100_percent_of_approved_amount(dataset: Dataset) -> None:
    billed_paise = (
        (dataset.invoices["amount"] * 100)
        .round()
        .astype("int64")
        .groupby(dataset.invoices["po_id"])
        .sum()
    )
    approved_paise = (
        (dataset.purchase_orders.set_index("po_id")["approved_amount"] * 100)
        .round()
        .astype("int64")
    )
    ratio = billed_paise / approved_paise.loc[billed_paise.index]

    assert (billed_paise <= approved_paise.loc[billed_paise.index]).all()
    assert ratio.min() >= MIN_BILLED_FRACTION - 1e-4
    assert ratio.max() <= MAX_BILLED_FRACTION


def test_some_purchase_orders_have_several_invoices(dataset: Dataset) -> None:
    invoices_per_po = dataset.invoices.groupby("po_id").size()

    assert invoices_per_po.min() >= 1
    assert invoices_per_po.max() <= 3
    assert (invoices_per_po > 1).any()


# --- Dates ----------------------------------------------------------------------------


def test_invoice_dates_follow_purchase_order_creation(dataset: Dataset) -> None:
    merged = dataset.invoices.merge(dataset.purchase_orders, on="po_id", validate="m:1")
    delay = merged["invoice_date"] - merged["created_at"].dt.normalize()

    assert (merged["invoice_date"] == merged["invoice_date"].dt.normalize()).all()
    assert (delay >= pd.Timedelta(days=1)).all()
    assert (delay <= pd.Timedelta(days=MAX_INVOICE_DELAY_DAYS)).all()


def test_payments_follow_invoices_on_business_days_and_hours(dataset: Dataset) -> None:
    merged = dataset.payments.merge(dataset.invoices, on="invoice_id", validate="1:1")
    delay = merged["paid_at"].dt.normalize() - merged["invoice_date"]

    assert (delay >= pd.Timedelta(days=MIN_PAYMENT_DELAY_DAYS)).all()
    # Rolling forward to a weekday can add up to two days.
    assert (delay <= pd.Timedelta(days=MAX_PAYMENT_DELAY_DAYS + 2)).all()
    assert (merged["paid_at"].dt.day_of_week < 5).all()
    assert merged["paid_at"].dt.hour.between(9, 17).all()


@pytest.mark.parametrize(
    ("table", "order_column", "id_column"),
    [("invoices", "invoice_date", "invoice_id"), ("payments", "paid_at", "payment_id")],
)
def test_ids_are_assigned_chronologically(
    dataset: Dataset, table: str, order_column: str, id_column: str
) -> None:
    frame = getattr(dataset, table)

    assert frame[order_column].is_monotonic_increasing
    assert frame[id_column].is_monotonic_increasing


# --- Invalid inputs -------------------------------------------------------------------


def test_generators_reject_non_generator_rng(dataset: Dataset) -> None:
    with pytest.raises(TypeError, match="numpy.random.Generator"):
        generate_invoices(np.random.RandomState(0), dataset.purchase_orders)
    with pytest.raises(TypeError, match="numpy.random.Generator"):
        generate_payments(None, dataset.invoices, dataset.employees)


def modified(frame: pd.DataFrame, **changes: Any) -> pd.DataFrame:
    copy = frame.head(5).copy()
    for column, value in changes.items():
        copy[column] = copy[column].astype(object)
        copy.loc[copy.index[0], column] = value
    return copy


@pytest.mark.parametrize(
    ("make_bad_table", "message"),
    [
        (lambda pos: pos.drop(columns="vendor_id"), "missing required columns"),
        (lambda pos: modified(pos, approved_amount=0.0), "non-positive approved_amount"),
        (lambda pos: modified(pos, approved_amount=-10.0), "non-positive approved_amount"),
        (lambda pos: modified(pos, created_at=None), "missing values"),
        (lambda pos: pd.concat([pos.head(2), pos.head(1)]), "duplicate po_id"),
        (lambda pos: pos.to_dict(), "must be a pandas DataFrame"),
    ],
    ids=["no-column", "zero-amount", "negative-amount", "null-date", "duplicate-id", "dict"],
)
def test_invoices_reject_invalid_purchase_orders(
    dataset: Dataset, make_bad_table: Any, message: str
) -> None:
    with pytest.raises((ValueError, TypeError), match=message):
        generate_invoices(np.random.default_rng(0), make_bad_table(dataset.purchase_orders))


@pytest.mark.parametrize(
    ("make_bad_invoices", "message"),
    [
        (lambda inv: inv.drop(columns="amount"), "missing required columns"),
        (lambda inv: modified(inv, amount=0.0), "non-positive amount"),
        (lambda inv: modified(inv, vendor_id=None), "missing values"),
        (lambda inv: pd.concat([inv.head(2), inv.head(1)]), "duplicate invoice_id"),
    ],
    ids=["no-column", "zero-amount", "null-vendor", "duplicate-id"],
)
def test_payments_reject_invalid_invoices(
    dataset: Dataset, make_bad_invoices: Any, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        generate_payments(
            np.random.default_rng(0), make_bad_invoices(dataset.invoices), dataset.employees
        )


def test_payments_require_at_least_two_employees(dataset: Dataset) -> None:
    with pytest.raises(ValueError, match="at least 2 rows"):
        generate_payments(np.random.default_rng(0), dataset.invoices, dataset.employees.head(1))


def test_one_paisa_purchase_order_gets_a_single_one_paisa_invoice() -> None:
    purchase_orders = pd.DataFrame(
        {
            "po_id": [f"PO{i:06d}" for i in range(1, 51)],
            "vendor_id": "V000001",
            "approved_amount": 0.01,
            "created_at": pd.Timestamp("2025-04-01 10:00"),
        }
    )

    invoices = generate_invoices(np.random.default_rng(0), purchase_orders)

    assert len(invoices) == 50
    assert (invoices["amount"] == 0.01).all()


def test_more_vendors_than_invoice_prefixes_raises() -> None:
    from src.generate.transactions import _vendor_invoice_codes

    too_many_vendors = [f"V{i:06d}" for i in range(26**3 + 1)]

    with pytest.raises(ValueError, match="cannot assign invoice codes"):
        _vendor_invoice_codes(np.random.default_rng(0), too_many_vendors)


def test_creator_and_approver_selection_needs_two_employees() -> None:
    from src.generate.transactions import pick_creators_and_approvers

    with pytest.raises(ValueError, match="at least two employees"):
        pick_creators_and_approvers(np.random.default_rng(0), np.array(["E000001"]), 3)
