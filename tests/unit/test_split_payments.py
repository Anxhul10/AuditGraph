from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config import load_rules
from src.generate.distributions import LogNormalAmountDistribution
from src.generate.entities import (
    PURCHASE_ORDER_DTYPES,
    generate_employees,
    generate_purchase_orders,
    generate_vendors,
)
from src.generate.scenarios import (
    GROUND_TRUTH_DTYPES,
    MAX_SPLIT_WINDOW_BUSINESS_DAYS,
    MIN_SPLIT_FRACTION_OF_LIMIT,
    SPLIT_PAYMENT,
    InsufficientDataError,
    ScenarioResult,
    inject_split_payments,
)
from src.generate.transactions import (
    INVOICE_DTYPES,
    PAYMENT_DTYPES,
    generate_invoices,
    generate_payments,
)

PO_AMOUNTS = LogNormalAmountDistribution(median=50_000, sigma=1.2, minimum=500, maximum=20_000_000)
INSTANCE_COUNT = 20


@dataclass(frozen=True)
class NormalData:
    vendors: pd.DataFrame
    employees: pd.DataFrame
    purchase_orders: pd.DataFrame
    invoices: pd.DataFrame
    payments: pd.DataFrame


@pytest.fixture(scope="module")
def normal() -> NormalData:
    rng = np.random.default_rng(0)
    vendors = generate_vendors(rng, 60)
    employees = generate_employees(rng, 20)
    purchase_orders = generate_purchase_orders(
        rng, 400, vendors, PO_AMOUNTS, date(2025, 4, 1), date(2026, 3, 31)
    )
    invoices = generate_invoices(rng, purchase_orders)
    payments = generate_payments(rng, invoices, employees)
    return NormalData(vendors, employees, purchase_orders, invoices, payments)


def inject(
    normal: NormalData, count: int = INSTANCE_COUNT, seed: int = 21, **kwargs: Any
) -> ScenarioResult:
    return inject_split_payments(
        np.random.default_rng(seed),
        normal.purchase_orders,
        normal.invoices,
        normal.payments,
        normal.employees,
        count,
        **kwargs,
    )


@pytest.fixture(scope="module")
def result(normal: NormalData) -> ScenarioResult:
    return inject(normal)


@pytest.fixture(scope="module")
def approval_limit() -> float:
    return float(load_rules().settings.approval_limit)


def injected_ids(result: ScenarioResult, entity_type: str) -> pd.Series:
    rows = result.ground_truth
    return rows.loc[rows["entity_type"] == entity_type, "entity_id"]


def split_payments(result: ScenarioResult) -> pd.DataFrame:
    """Injected payments joined to their scenario_id, using ground truth only to select."""
    payment_rows = result.ground_truth[result.ground_truth["entity_type"] == "payment"]
    return result.payments.merge(
        payment_rows[["scenario_id", "entity_id"]],
        left_on="payment_id",
        right_on="entity_id",
        validate="1:1",
    )


# --- Amounts around the threshold -----------------------------------------------------


def test_individual_split_payments_are_below_the_approval_limit(
    result: ScenarioResult, approval_limit: float
) -> None:
    amounts = split_payments(result)["amount"]

    assert (amounts < approval_limit).all()
    assert (amounts >= approval_limit * MIN_SPLIT_FRACTION_OF_LIMIT).all()


def test_combined_split_payments_exceed_the_approval_limit(
    result: ScenarioResult, approval_limit: float
) -> None:
    per_instance = split_payments(result).groupby("scenario_id")["amount"].agg(["sum", "size"])

    assert len(per_instance) == INSTANCE_COUNT
    assert (per_instance["sum"] > approval_limit).all()
    assert per_instance["size"].between(2, 4).all()


def test_split_payments_settle_their_invoice_exactly(result: ScenarioResult) -> None:
    payments = split_payments(result)
    paid_paise = (
        (payments["amount"] * 100).round().astype("int64").groupby(payments["invoice_id"]).sum()
    )
    invoice_paise = (
        (result.invoices.set_index("invoice_id")["amount"] * 100).round().astype("int64")
    )

    assert (paid_paise == invoice_paise.loc[paid_paise.index]).all()


def test_amounts_are_positive_whole_paise(result: ScenarioResult) -> None:
    amounts = split_payments(result)["amount"]

    assert (amounts > 0).all()
    assert (amounts.round(2) == amounts).all()


def test_uses_explicit_approval_limit_when_given(normal: NormalData) -> None:
    custom = inject(normal, count=10, approval_limit=Decimal("20000"))
    per_instance = split_payments(custom).groupby("scenario_id")["amount"]

    assert (per_instance.max() < 20_000).all()
    assert (per_instance.sum() > 20_000).all()
    assert custom.metadata.parameters["approval_limit"] == "20000"


def test_defaults_to_the_limit_in_rules_config(result: ScenarioResult) -> None:
    assert result.metadata.parameters["approval_limit"] == str(load_rules().settings.approval_limit)


# --- Identifiable from normal fields --------------------------------------------------


def test_each_instance_has_one_vendor_one_approver_and_a_short_window(
    result: ScenarioResult,
) -> None:
    for _, payments in split_payments(result).groupby("scenario_id"):
        assert payments["vendor_id"].nunique() == 1
        assert payments["approver_id"].nunique() == 1
        assert payments["creator_id"].nunique() == 1
        assert (payments["approver_id"] != payments["creator_id"]).all()

        first_day = payments["paid_at"].min().normalize()
        last_day = payments["paid_at"].max().normalize()
        business_days = np.busday_count(
            first_day.to_numpy().astype("datetime64[D]"),
            last_day.to_numpy().astype("datetime64[D]"),
        )
        assert business_days <= MAX_SPLIT_WINDOW_BUSINESS_DAYS


def test_payments_fall_on_business_days_and_hours(result: ScenarioResult) -> None:
    paid_at = split_payments(result)["paid_at"]

    assert (paid_at.dt.day_of_week < 5).all()
    assert paid_at.dt.hour.between(9, 17).all()


# --- Vendor relationships and foreign keys --------------------------------------------


def test_instances_use_distinct_existing_vendors(
    normal: NormalData, result: ScenarioResult
) -> None:
    new_pos = result.purchase_orders[
        result.purchase_orders["po_id"].isin(injected_ids(result, "purchase_order"))
    ]

    assert new_pos["vendor_id"].is_unique
    assert new_pos["vendor_id"].isin(normal.vendors["vendor_id"]).all()
    assert new_pos["vendor_id"].isin(normal.invoices["vendor_id"]).all()


def test_vendor_is_consistent_across_po_invoice_and_payments(result: ScenarioResult) -> None:
    payments = split_payments(result)
    chain = payments.merge(
        result.invoices, on="invoice_id", suffixes=("", "_inv"), validate="m:1"
    ).merge(result.purchase_orders, on="po_id", suffixes=("", "_po"), validate="m:1")

    assert (chain["vendor_id"] == chain["vendor_id_inv"]).all()
    assert (chain["vendor_id"] == chain["vendor_id_po"]).all()


def test_all_foreign_keys_are_valid(normal: NormalData, result: ScenarioResult) -> None:
    assert result.invoices["po_id"].isin(result.purchase_orders["po_id"]).all()
    assert result.payments["invoice_id"].isin(result.invoices["invoice_id"]).all()
    for table in (result.purchase_orders, result.invoices, result.payments):
        assert table["vendor_id"].isin(normal.vendors["vendor_id"]).all()
    for column in ("approver_id", "creator_id"):
        assert result.payments[column].isin(normal.employees["employee_id"]).all()


def test_new_invoice_is_billed_within_its_purchase_order(result: ScenarioResult) -> None:
    invoices = result.invoices[result.invoices["invoice_id"].isin(injected_ids(result, "invoice"))]
    merged = invoices.merge(result.purchase_orders, on="po_id", validate="1:1")

    assert (merged["amount"] <= merged["approved_amount"]).all()
    assert (merged["invoice_date"] > merged["created_at"].dt.normalize()).all()


def test_new_invoice_continues_its_vendors_numbering(
    normal: NormalData, result: ScenarioResult
) -> None:
    invoices = result.invoices[result.invoices["invoice_id"].isin(injected_ids(result, "invoice"))]

    for _, invoice in invoices.iterrows():
        existing = normal.invoices.loc[
            normal.invoices["vendor_id"] == invoice["vendor_id"], "invoice_number"
        ]
        code, sequence = invoice["invoice_number"].split("-")
        assert existing.str.startswith(f"{code}-").all()
        assert int(sequence) == existing.str.split("-").str[1].astype(int).max() + 1

    assert not result.invoices.duplicated(["vendor_id", "invoice_number"]).any()


# --- IDs, normal data and ground-truth separation -------------------------------------


@pytest.mark.parametrize(
    ("table", "id_column"),
    [("purchase_orders", "po_id"), ("invoices", "invoice_id"), ("payments", "payment_id")],
)
def test_ids_remain_unique(result: ScenarioResult, table: str, id_column: str) -> None:
    assert getattr(result, table)[id_column].is_unique


@pytest.mark.parametrize("table", ["purchase_orders", "invoices", "payments"])
def test_normal_records_are_unchanged(
    normal: NormalData, result: ScenarioResult, table: str
) -> None:
    original = getattr(normal, table)

    pd.testing.assert_frame_equal(getattr(result, table).head(len(original)), original)


def test_financial_tables_carry_no_ground_truth_columns(result: ScenarioResult) -> None:
    assert list(result.purchase_orders.columns) == list(PURCHASE_ORDER_DTYPES)
    assert list(result.invoices.columns) == list(INVOICE_DTYPES)
    assert list(result.payments.columns) == list(PAYMENT_DTYPES)
    for frame in (result.purchase_orders, result.invoices, result.payments):
        assert not {"scenario_id", "anomaly_type", "injected"} & set(frame.columns)


def test_ground_truth_is_a_separate_table_referencing_injected_records(
    normal: NormalData, result: ScenarioResult
) -> None:
    ground_truth = result.ground_truth

    assert list(ground_truth.columns) == list(GROUND_TRUTH_DTYPES)
    assert (ground_truth["anomaly_type"] == SPLIT_PAYMENT).all()
    assert ground_truth["injected"].all()
    for entity_type, table, id_column, normal_table in (
        ("purchase_order", "purchase_orders", "po_id", normal.purchase_orders),
        ("invoice", "invoices", "invoice_id", normal.invoices),
        ("payment", "payments", "payment_id", normal.payments),
    ):
        ids = injected_ids(result, entity_type)
        assert ids.isin(getattr(result, table)[id_column]).all()
        assert not ids.isin(normal_table[id_column]).any()


def test_ground_truth_covers_every_added_record(normal: NormalData, result: ScenarioResult) -> None:
    added_payments = len(result.payments) - len(normal.payments)

    assert (result.ground_truth["entity_type"] == "payment").sum() == added_payments
    assert (result.ground_truth["entity_type"] == "invoice").sum() == INSTANCE_COUNT
    assert (result.ground_truth["entity_type"] == "purchase_order").sum() == INSTANCE_COUNT


def test_metadata_describes_the_injection(result: ScenarioResult) -> None:
    metadata = result.metadata

    assert metadata.anomaly_type == SPLIT_PAYMENT
    assert metadata.requested_count == metadata.injected_count == INSTANCE_COUNT
    assert set(metadata.scenario_ids) == set(result.ground_truth["scenario_id"])


# --- Reproducibility ------------------------------------------------------------------


def test_same_seed_reproduces_the_same_scenario(normal: NormalData) -> None:
    first, second = inject(normal, seed=4), inject(normal, seed=4)

    for table in ("purchase_orders", "invoices", "payments", "ground_truth"):
        pd.testing.assert_frame_equal(getattr(first, table), getattr(second, table))
    assert first.metadata == second.metadata


def test_different_seeds_give_different_scenarios(normal: NormalData) -> None:
    first, second = inject(normal, seed=1), inject(normal, seed=2)

    assert not first.payments.equals(second.payments)


# --- Insufficient data and invalid input ----------------------------------------------


def test_more_instances_than_invoiced_vendors_raises(normal: NormalData) -> None:
    vendor_count = normal.invoices["vendor_id"].nunique()

    with pytest.raises(InsufficientDataError, match=f"only {vendor_count} vendors"):
        inject(normal, count=vendor_count + 1)


def test_every_invoiced_vendor_can_be_used(normal: NormalData) -> None:
    vendor_count = normal.invoices["vendor_id"].nunique()

    result = inject(normal, count=vendor_count)

    assert result.metadata.injected_count == vendor_count


def test_zero_count_returns_unchanged_tables(normal: NormalData) -> None:
    result = inject(normal, count=0)

    pd.testing.assert_frame_equal(result.payments, normal.payments)
    pd.testing.assert_frame_equal(result.invoices, normal.invoices)
    pd.testing.assert_frame_equal(result.purchase_orders, normal.purchase_orders)
    assert result.ground_truth.empty


@pytest.mark.parametrize(
    ("approval_limit", "error", "message"),
    [
        (Decimal("0"), ValueError, "positive"),
        (-5, ValueError, "positive"),
        (Decimal("NaN"), ValueError, "positive"),
        (Decimal("0.01"), ValueError, "too small"),
        (100000.0, TypeError, "Decimal or int"),
        (True, TypeError, "Decimal or int"),
        ("100000", TypeError, "Decimal or int"),
    ],
    ids=["zero", "negative", "nan", "one-paisa", "float", "bool", "string"],
)
def test_rejects_invalid_approval_limit(
    normal: NormalData, approval_limit: Any, error: type, message: str
) -> None:
    with pytest.raises(error, match=message):
        inject(normal, count=1, approval_limit=approval_limit)


def test_rejects_vendor_with_malformed_invoice_numbers(normal: NormalData) -> None:
    invoices = normal.invoices.copy()
    invoices["invoice_number"] = "free-text"

    with pytest.raises(ValueError, match="do not follow"):
        inject_split_payments(
            np.random.default_rng(0),
            normal.purchase_orders,
            invoices,
            normal.payments,
            normal.employees,
            1,
        )


def test_rejects_tables_with_extra_columns(normal: NormalData) -> None:
    with pytest.raises(ValueError, match="columns must be exactly"):
        inject_split_payments(
            np.random.default_rng(0),
            normal.purchase_orders.assign(flag=True),
            normal.invoices,
            normal.payments,
            normal.employees,
            1,
        )


def test_rejects_vendor_with_several_invoice_codes(normal: NormalData) -> None:
    invoices = normal.invoices.copy()
    invoices["invoice_number"] = [
        f"{'AAA' if position % 2 else 'BBB'}-{position:06d}" for position in range(len(invoices))
    ]

    with pytest.raises(ValueError, match="several invoice codes"):
        inject_split_payments(
            np.random.default_rng(0),
            normal.purchase_orders,
            invoices,
            normal.payments,
            normal.employees,
            invoices["vendor_id"].nunique(),
        )


def test_missing_purchase_orders_raise_insufficient_data(normal: NormalData) -> None:
    with pytest.raises(InsufficientDataError, match="no purchase orders"):
        inject_split_payments(
            np.random.default_rng(0),
            normal.purchase_orders.head(0),
            normal.invoices,
            normal.payments,
            normal.employees,
            1,
        )
