from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chisquare

from src.generate.distributions import LogNormalAmountDistribution
from src.generate.entities import (
    PURCHASE_ORDER_DTYPES,
    generate_employees,
    generate_purchase_orders,
    generate_vendors,
)
from src.generate.scenarios import (
    BENFORD_DEVIATION,
    DEFAULT_BENFORD_TRANSACTIONS_PER_VENDOR,
    GROUND_TRUTH_DTYPES,
    MIN_BENFORD_TRANSACTIONS_PER_VENDOR,
    InsufficientDataError,
    ScenarioResult,
    first_digits,
    inject_benford_deviation,
)
from src.generate.transactions import (
    INVOICE_DTYPES,
    PAYMENT_DTYPES,
    generate_invoices,
    generate_payments,
)

PO_AMOUNTS = LogNormalAmountDistribution(median=50_000, sigma=1.2, minimum=500, maximum=20_000_000)
VENDOR_COUNT = 3
BENFORD_EXPECTED = np.log10(1 + 1 / np.arange(1, 10))
# Nigrini's first-digit MAD bands: <= 0.012 acceptable conformity, > 0.015 nonconformity.
ACCEPTABLE_CONFORMITY_MAD = 0.012
NONCONFORMITY_MAD = 0.015


@dataclass(frozen=True)
class NormalData:
    vendors: pd.DataFrame
    employees: pd.DataFrame
    purchase_orders: pd.DataFrame
    invoices: pd.DataFrame
    payments: pd.DataFrame


def build_normal(seed: int) -> NormalData:
    rng = np.random.default_rng(seed)
    vendors = generate_vendors(rng, 60)
    employees = generate_employees(rng, 20)
    purchase_orders = generate_purchase_orders(
        rng, 400, vendors, PO_AMOUNTS, date(2025, 4, 1), date(2026, 3, 31)
    )
    invoices = generate_invoices(rng, purchase_orders)
    payments = generate_payments(rng, invoices, employees)
    return NormalData(vendors, employees, purchase_orders, invoices, payments)


@pytest.fixture(scope="module")
def normal() -> NormalData:
    return build_normal(0)


def inject(
    normal: NormalData,
    vendor_count: int = VENDOR_COUNT,
    seed: int = 61,
    transactions_per_vendor: int = DEFAULT_BENFORD_TRANSACTIONS_PER_VENDOR,
    **table_overrides: Any,
) -> ScenarioResult:
    tables = {
        "purchase_orders": normal.purchase_orders,
        "invoices": normal.invoices,
        "payments": normal.payments,
        "employees": normal.employees,
    }
    tables.update(table_overrides)
    return inject_benford_deviation(
        np.random.default_rng(seed),
        tables["purchase_orders"],
        tables["invoices"],
        tables["payments"],
        tables["employees"],
        vendor_count,
        transactions_per_vendor,
    )


@pytest.fixture(scope="module")
def result(normal: NormalData) -> ScenarioResult:
    return inject(normal)


def first_digit_frequencies(amounts: pd.Series) -> np.ndarray:
    counts = np.bincount(first_digits(amounts.to_numpy(dtype=np.float64)), minlength=10)[1:10]
    return counts / counts.sum()


def first_digit_mad(amounts: pd.Series) -> float:
    return float(np.abs(first_digit_frequencies(amounts) - BENFORD_EXPECTED).mean())


def ground_truth_ids(result: ScenarioResult, entity_type: str) -> pd.Series:
    rows = result.ground_truth
    return rows.loc[rows["entity_type"] == entity_type, "entity_id"]


def injected_payments(result: ScenarioResult) -> pd.DataFrame:
    return result.payments[result.payments["payment_id"].isin(ground_truth_ids(result, "payment"))]


# --- First-digit helper ---------------------------------------------------------------


def test_first_digits_handles_magnitudes_and_edge_mantissas() -> None:
    amounts = np.array([1.0, 9.99, 10.0, 19.99, 0.05, 999_999.99, 100_000.0, 7_654.32])

    assert first_digits(amounts).tolist() == [1, 9, 1, 1, 5, 9, 1, 7]


def test_first_digits_rejects_non_positive_amounts() -> None:
    with pytest.raises(ValueError, match="positive"):
        first_digits(np.array([10.0, 0.0]))


# --- The distorted distribution -------------------------------------------------------


def test_normal_payments_conform_to_benford_as_a_baseline(normal: NormalData) -> None:
    assert first_digit_mad(normal.payments["amount"]) <= ACCEPTABLE_CONFORMITY_MAD


def test_injected_first_digits_are_close_to_uniform(result: ScenarioResult) -> None:
    frequencies = first_digit_frequencies(injected_payments(result)["amount"])

    assert np.abs(frequencies - 1 / 9).max() < 0.03
    assert frequencies[0] < 0.2  # Benford expects about 0.301 ones
    assert frequencies[8] > 0.08  # Benford expects about 0.046 nines


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_each_affected_vendor_group_clearly_deviates_from_benford(seed: int) -> None:
    normal = build_normal(seed)
    result = inject(normal, seed=seed + 100)

    for vendor_id in ground_truth_ids(result, "vendor"):
        amounts = result.payments.loc[result.payments["vendor_id"] == vendor_id, "amount"]
        observed = np.bincount(first_digits(amounts.to_numpy()), minlength=10)[1:10]

        assert len(amounts) >= DEFAULT_BENFORD_TRANSACTIONS_PER_VENDOR
        assert first_digit_mad(amounts) > NONCONFORMITY_MAD
        assert chisquare(observed, BENFORD_EXPECTED * observed.sum()).pvalue < 1e-6


def test_affected_population_is_large_enough_for_a_first_digit_test(
    result: ScenarioResult,
) -> None:
    per_vendor = injected_payments(result).groupby("vendor_id").size()

    assert len(per_vendor) == VENDOR_COUNT
    assert (per_vendor == DEFAULT_BENFORD_TRANSACTIONS_PER_VENDOR).all()


def test_injected_amounts_stay_within_the_normal_amount_range(
    normal: NormalData, result: ScenarioResult
) -> None:
    amounts = injected_payments(result)["amount"]

    assert amounts.min() >= normal.payments["amount"].min()
    assert amounts.max() <= normal.payments["amount"].max()
    assert (amounts > 0).all()
    assert (amounts.round(2) == amounts).all()


def test_injected_amounts_still_span_several_orders_of_magnitude(result: ScenarioResult) -> None:
    amounts = injected_payments(result)["amount"]

    assert np.log10(amounts.max() / amounts.min()) >= 3


# --- Normal data and other vendors unaffected -----------------------------------------


@pytest.mark.parametrize("table", ["purchase_orders", "invoices", "payments"])
def test_normal_records_are_unchanged(
    normal: NormalData, result: ScenarioResult, table: str
) -> None:
    original = getattr(normal, table)

    pd.testing.assert_frame_equal(getattr(result, table).head(len(original)), original)


def test_only_selected_vendors_receive_new_transactions(
    normal: NormalData, result: ScenarioResult
) -> None:
    affected = set(ground_truth_ids(result, "vendor"))

    for table in ("purchase_orders", "invoices", "payments"):
        added = getattr(result, table).iloc[len(getattr(normal, table)) :]
        assert set(added["vendor_id"]) == affected


def test_unaffected_vendors_keep_their_payments(normal: NormalData, result: ScenarioResult) -> None:
    affected = set(ground_truth_ids(result, "vendor"))
    before = normal.payments[~normal.payments["vendor_id"].isin(affected)]
    after = result.payments[~result.payments["vendor_id"].isin(affected)]

    pd.testing.assert_frame_equal(after, before)


# --- Foreign keys and consistency -----------------------------------------------------


def test_all_foreign_keys_are_valid(normal: NormalData, result: ScenarioResult) -> None:
    assert result.invoices["po_id"].isin(result.purchase_orders["po_id"]).all()
    assert result.payments["invoice_id"].isin(result.invoices["invoice_id"]).all()
    for table in (result.purchase_orders, result.invoices, result.payments):
        assert table["vendor_id"].isin(normal.vendors["vendor_id"]).all()
    for column in ("approver_id", "creator_id"):
        assert result.payments[column].isin(normal.employees["employee_id"]).all()


def test_injected_chains_reconcile(result: ScenarioResult) -> None:
    chain = (
        injected_payments(result)
        .merge(result.invoices, on="invoice_id", suffixes=("", "_inv"), validate="1:1")
        .merge(result.purchase_orders, on="po_id", suffixes=("", "_po"), validate="1:1")
    )

    assert (chain["amount"] == chain["amount_inv"]).all()
    assert (chain["amount_inv"] <= chain["approved_amount"]).all()
    assert (chain["vendor_id"] == chain["vendor_id_inv"]).all()
    assert (chain["vendor_id"] == chain["vendor_id_po"]).all()
    assert (chain["approver_id"] != chain["creator_id"]).all()
    assert not result.invoices.duplicated(["vendor_id", "invoice_number"]).any()


@pytest.mark.parametrize(
    ("table", "id_column"),
    [("purchase_orders", "po_id"), ("invoices", "invoice_id"), ("payments", "payment_id")],
)
def test_ids_remain_unique(result: ScenarioResult, table: str, id_column: str) -> None:
    assert getattr(result, table)[id_column].is_unique


# --- Ground-truth separation ----------------------------------------------------------


def test_financial_tables_carry_no_ground_truth_columns(result: ScenarioResult) -> None:
    assert list(result.purchase_orders.columns) == list(PURCHASE_ORDER_DTYPES)
    assert list(result.invoices.columns) == list(INVOICE_DTYPES)
    assert list(result.payments.columns) == list(PAYMENT_DTYPES)


def test_ground_truth_labels_vendors_and_their_injected_payments(
    normal: NormalData, result: ScenarioResult
) -> None:
    ground_truth = result.ground_truth
    vendor_rows = ground_truth[ground_truth["entity_type"] == "vendor"]
    payment_rows = ground_truth[ground_truth["entity_type"] == "payment"]

    assert list(ground_truth.columns) == list(GROUND_TRUTH_DTYPES)
    assert set(ground_truth["entity_type"]) == {"vendor", "payment"}
    assert (ground_truth["anomaly_type"] == BENFORD_DEVIATION).all()
    assert (~vendor_rows["injected"]).all() and payment_rows["injected"].all()
    assert vendor_rows["entity_id"].is_unique
    assert vendor_rows["entity_id"].isin(normal.vendors["vendor_id"]).all()
    assert payment_rows["entity_id"].isin(result.payments["payment_id"]).all()
    assert not payment_rows["entity_id"].isin(normal.payments["payment_id"]).any()
    assert len(payment_rows) == len(result.payments) - len(normal.payments)


def test_each_labelled_payment_belongs_to_its_scenarios_vendor(result: ScenarioResult) -> None:
    payments = result.payments.set_index("payment_id")

    for _, rows in result.ground_truth.groupby("scenario_id"):
        vendor_id = rows.loc[rows["entity_type"] == "vendor", "entity_id"].item()
        payment_ids = rows.loc[rows["entity_type"] == "payment", "entity_id"]
        assert (payments.loc[payment_ids, "vendor_id"] == vendor_id).all()


def test_metadata_describes_grouping_and_distortion(result: ScenarioResult) -> None:
    parameters = result.metadata.parameters

    assert result.metadata.anomaly_type == BENFORD_DEVIATION
    assert result.metadata.injected_count == VENDOR_COUNT
    assert parameters["grouping"] == "vendor_id"
    assert parameters["transactions_per_vendor"] == DEFAULT_BENFORD_TRANSACTIONS_PER_VENDOR
    assert sum(parameters["first_digit_probabilities"].values()) == pytest.approx(1.0)


# --- Reproducibility ------------------------------------------------------------------


def test_same_seed_reproduces_the_same_scenario(normal: NormalData) -> None:
    first = inject(normal, seed=7, transactions_per_vendor=MIN_BENFORD_TRANSACTIONS_PER_VENDOR)
    second = inject(normal, seed=7, transactions_per_vendor=MIN_BENFORD_TRANSACTIONS_PER_VENDOR)

    for table in ("purchase_orders", "invoices", "payments", "ground_truth"):
        pd.testing.assert_frame_equal(getattr(first, table), getattr(second, table))
    assert first.metadata == second.metadata


def test_different_seeds_give_different_scenarios(normal: NormalData) -> None:
    first = inject(normal, seed=1, transactions_per_vendor=MIN_BENFORD_TRANSACTIONS_PER_VENDOR)
    second = inject(normal, seed=2, transactions_per_vendor=MIN_BENFORD_TRANSACTIONS_PER_VENDOR)

    assert not first.payments.equals(second.payments)


# --- Insufficient data and invalid input ----------------------------------------------


def test_zero_vendors_returns_unchanged_tables(normal: NormalData) -> None:
    result = inject(normal, vendor_count=0)

    pd.testing.assert_frame_equal(result.payments, normal.payments)
    assert result.ground_truth.empty


def test_too_few_transactions_per_vendor_is_rejected(normal: NormalData) -> None:
    with pytest.raises(ValueError, match="at least 200"):
        inject(normal, transactions_per_vendor=MIN_BENFORD_TRANSACTIONS_PER_VENDOR - 1)


def test_more_vendors_than_available_raises(normal: NormalData) -> None:
    available = normal.invoices["vendor_id"].nunique()

    with pytest.raises(InsufficientDataError, match=f"only {available} vendors"):
        inject(normal, vendor_count=available + 1, transactions_per_vendor=200)


def test_too_few_payments_to_describe_amounts_raises(normal: NormalData) -> None:
    with pytest.raises(InsufficientDataError, match="at least 30 payments"):
        inject(normal, payments=normal.payments.head(10))


def test_missing_purchase_orders_raise_insufficient_data(normal: NormalData) -> None:
    with pytest.raises(InsufficientDataError, match="no purchase orders"):
        inject(normal, purchase_orders=normal.purchase_orders.head(0))


def test_amount_range_narrower_than_one_order_of_magnitude_is_rejected(
    normal: NormalData,
) -> None:
    narrow = normal.payments.copy()
    narrow["amount"] = np.linspace(1_000.0, 5_000.0, len(narrow)).round(2)

    with pytest.raises(ValueError, match="too narrow"):
        inject(normal, payments=narrow)


@pytest.mark.parametrize(("vendor_count", "error"), [(-1, ValueError), (1.5, TypeError)])
def test_rejects_invalid_vendor_count(normal: NormalData, vendor_count: Any, error: type) -> None:
    with pytest.raises(error, match="vendor_count"):
        inject(normal, vendor_count=vendor_count)


def test_rejects_tables_with_extra_columns(normal: NormalData) -> None:
    with pytest.raises(ValueError, match="columns must be exactly"):
        inject(normal, payments=normal.payments.assign(benford_flag=False))


def test_digit_replacement_refuses_amounts_it_cannot_place_within_bounds() -> None:
    from src.generate.scenarios import _with_first_digits

    with pytest.raises(ValueError, match="too narrow"):
        _with_first_digits(np.array([2_000.0]), np.array([9]), 1_000.0, 5_000.0)
