from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import mannwhitneyu

from src.generate.distributions import LogNormalAmountDistribution
from src.generate.entities import (
    PURCHASE_ORDER_DTYPES,
    generate_employees,
    generate_purchase_orders,
    generate_vendors,
)
from src.generate.scenarios import (
    GROUND_TRUTH_DTYPES,
    OUTLIER_MAX_ROBUST_Z,
    OUTLIER_MIN_ROBUST_Z,
    OUTLIER_TRANSACTIONS_PER_VENDOR_RANGE,
    VENDOR_OUTLIER,
    InsufficientDataError,
    ScenarioResult,
    inject_vendor_outliers,
    log_amount_statistics,
    outlier_amount_distribution,
)
from src.generate.transactions import (
    INVOICE_DTYPES,
    PAYMENT_DTYPES,
    generate_invoices,
    generate_payments,
)

PO_AMOUNTS = LogNormalAmountDistribution(median=50_000, sigma=1.2, minimum=500, maximum=20_000_000)
OUTLIER_VENDOR_COUNT = 6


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
    vendor_count: int = OUTLIER_VENDOR_COUNT,
    seed: int = 41,
    **table_overrides: Any,
) -> ScenarioResult:
    tables = {
        "purchase_orders": normal.purchase_orders,
        "invoices": normal.invoices,
        "payments": normal.payments,
        "employees": normal.employees,
    }
    tables.update(table_overrides)
    return inject_vendor_outliers(
        np.random.default_rng(seed),
        tables["purchase_orders"],
        tables["invoices"],
        tables["payments"],
        tables["employees"],
        vendor_count,
    )


@pytest.fixture(scope="module")
def result(normal: NormalData) -> ScenarioResult:
    return inject(normal)


def ground_truth_ids(result: ScenarioResult, entity_type: str) -> pd.Series:
    rows = result.ground_truth
    return rows.loc[rows["entity_type"] == entity_type, "entity_id"]


def injected_payments(result: ScenarioResult) -> pd.DataFrame:
    return result.payments[result.payments["payment_id"].isin(ground_truth_ids(result, "payment"))]


# --- Distinguishable from normal transactions -----------------------------------------


def test_every_injected_payment_is_far_above_the_normal_population(
    normal: NormalData, result: ScenarioResult
) -> None:
    statistics = log_amount_statistics(normal.payments["amount"])
    z_scores = statistics.robust_z(injected_payments(result)["amount"].to_numpy())

    assert z_scores.min() >= OUTLIER_MIN_ROBUST_Z - 1e-6
    assert z_scores.max() <= OUTLIER_MAX_ROBUST_Z + 1e-6


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_normal_payment_reaches_the_outlier_range(seed: int) -> None:
    normal = build_normal(seed)
    result = inject(normal, seed=seed + 100)
    statistics = log_amount_statistics(normal.payments["amount"])

    normal_z = statistics.robust_z(normal.payments["amount"].to_numpy())
    injected_z = statistics.robust_z(injected_payments(result)["amount"].to_numpy())

    assert normal_z.max() < OUTLIER_MIN_ROBUST_Z
    assert injected_z.min() > normal_z.max()


def test_injected_amounts_differ_significantly_from_normal_amounts(
    normal: NormalData, result: ScenarioResult
) -> None:
    test = mannwhitneyu(
        injected_payments(result)["amount"], normal.payments["amount"], alternative="greater"
    )

    assert test.pvalue < 1e-10


def test_each_outlier_vendor_has_several_extreme_payments_and_others_have_none(
    normal: NormalData, result: ScenarioResult
) -> None:
    statistics = log_amount_statistics(normal.payments["amount"])
    extreme = result.payments[
        statistics.robust_z(result.payments["amount"].to_numpy()) >= OUTLIER_MIN_ROBUST_Z
    ]
    extreme_per_vendor = extreme.groupby("vendor_id").size()
    outlier_vendors = set(ground_truth_ids(result, "vendor"))

    assert set(extreme_per_vendor.index) == outlier_vendors
    assert (extreme_per_vendor >= OUTLIER_TRANSACTIONS_PER_VENDOR_RANGE[0]).all()


def test_outlier_amounts_come_from_the_normal_amount_distribution_module(
    normal: NormalData, result: ScenarioResult
) -> None:
    distribution = outlier_amount_distribution(log_amount_statistics(normal.payments["amount"]))
    amounts = injected_payments(result)["amount"]

    assert isinstance(distribution, LogNormalAmountDistribution)
    assert amounts.between(distribution.minimum, distribution.maximum).all()
    assert result.metadata.parameters["outlier_amount_minimum"] == distribution.minimum
    assert result.metadata.parameters["outlier_amount_maximum"] == distribution.maximum


def test_outlier_amounts_vary(result: ScenarioResult) -> None:
    amounts = injected_payments(result)["amount"]

    assert amounts.is_unique
    assert (amounts.round(2) == amounts).all()


# --- Population statistics ------------------------------------------------------------


def test_log_amount_statistics_match_a_manual_calculation() -> None:
    amounts = pd.Series(np.geomspace(100, 1_000_000, 101))
    logs = np.log(amounts.to_numpy())
    expected_sigma = 1.4826 * np.median(np.abs(logs - np.median(logs)))

    statistics = log_amount_statistics(amounts)

    assert statistics.median_log == pytest.approx(np.median(logs))
    assert statistics.robust_sigma == pytest.approx(expected_sigma)
    assert statistics.robust_z(np.array([np.exp(np.median(logs))]))[0] == pytest.approx(0)


def test_statistics_need_enough_payments() -> None:
    with pytest.raises(InsufficientDataError, match="at least 30 payments"):
        log_amount_statistics(pd.Series([100.0] * 29))


def test_statistics_reject_constant_amounts() -> None:
    with pytest.raises(ValueError, match="no spread"):
        log_amount_statistics(pd.Series([500.0] * 40))


def test_statistics_reject_non_positive_amounts() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        log_amount_statistics(pd.Series([100.0] * 39 + [0.0]))


# --- Unrelated vendors, foreign keys and consistency ----------------------------------


@pytest.mark.parametrize("table", ["purchase_orders", "invoices", "payments"])
def test_normal_records_are_unchanged(
    normal: NormalData, result: ScenarioResult, table: str
) -> None:
    original = getattr(normal, table)

    pd.testing.assert_frame_equal(getattr(result, table).head(len(original)), original)


def test_only_selected_vendors_receive_new_transactions(
    normal: NormalData, result: ScenarioResult
) -> None:
    outlier_vendors = set(ground_truth_ids(result, "vendor"))

    for table in ("purchase_orders", "invoices", "payments"):
        added = getattr(result, table).iloc[len(getattr(normal, table)) :]
        assert set(added["vendor_id"]) == outlier_vendors


def test_outlier_vendors_are_distinct_existing_vendors(
    normal: NormalData, result: ScenarioResult
) -> None:
    vendors = ground_truth_ids(result, "vendor")

    assert len(vendors) == OUTLIER_VENDOR_COUNT
    assert vendors.is_unique
    assert vendors.isin(normal.vendors["vendor_id"]).all()


def test_all_foreign_keys_are_valid(normal: NormalData, result: ScenarioResult) -> None:
    assert result.invoices["po_id"].isin(result.purchase_orders["po_id"]).all()
    assert result.payments["invoice_id"].isin(result.invoices["invoice_id"]).all()
    for table in (result.purchase_orders, result.invoices, result.payments):
        assert table["vendor_id"].isin(normal.vendors["vendor_id"]).all()
    for column in ("approver_id", "creator_id"):
        assert result.payments[column].isin(normal.employees["employee_id"]).all()


def test_injected_chains_reconcile_so_only_size_is_unusual(result: ScenarioResult) -> None:
    payments = injected_payments(result)
    chain = payments.merge(
        result.invoices, on="invoice_id", suffixes=("", "_inv"), validate="1:1"
    ).merge(result.purchase_orders, on="po_id", suffixes=("", "_po"), validate="1:1")

    assert (chain["amount"] == chain["amount_inv"]).all()
    assert (chain["amount_inv"] <= chain["approved_amount"]).all()
    assert (chain["vendor_id"] == chain["vendor_id_inv"]).all()
    assert (chain["vendor_id"] == chain["vendor_id_po"]).all()
    assert (chain["paid_at"] > chain["invoice_date"]).all()
    assert (chain["approver_id"] != chain["creator_id"]).all()
    assert not result.invoices.duplicated(["vendor_id", "invoice_number"]).any()


@pytest.mark.parametrize(
    ("table", "id_column"),
    [("purchase_orders", "po_id"), ("invoices", "invoice_id"), ("payments", "payment_id")],
)
def test_ids_remain_unique(result: ScenarioResult, table: str, id_column: str) -> None:
    assert getattr(result, table)[id_column].is_unique


# --- Ground truth ---------------------------------------------------------------------


def test_financial_tables_carry_no_ground_truth_columns(result: ScenarioResult) -> None:
    assert list(result.purchase_orders.columns) == list(PURCHASE_ORDER_DTYPES)
    assert list(result.invoices.columns) == list(INVOICE_DTYPES)
    assert list(result.payments.columns) == list(PAYMENT_DTYPES)


def test_ground_truth_lists_vendor_and_every_new_record(
    normal: NormalData, result: ScenarioResult
) -> None:
    ground_truth = result.ground_truth
    low, high = OUTLIER_TRANSACTIONS_PER_VENDOR_RANGE

    assert list(ground_truth.columns) == list(GROUND_TRUTH_DTYPES)
    assert (ground_truth["anomaly_type"] == VENDOR_OUTLIER).all()
    assert (~ground_truth.loc[ground_truth["entity_type"] == "vendor", "injected"]).all()
    assert ground_truth.loc[ground_truth["entity_type"] != "vendor", "injected"].all()

    for _, rows in ground_truth.groupby("scenario_id"):
        counts = rows["entity_type"].value_counts()
        assert counts["vendor"] == 1
        assert low <= counts["payment"] <= high
        assert counts["payment"] == counts["invoice"] == counts["purchase_order"]

    for entity_type, table, id_column, normal_table in (
        ("purchase_order", "purchase_orders", "po_id", normal.purchase_orders),
        ("invoice", "invoices", "invoice_id", normal.invoices),
        ("payment", "payments", "payment_id", normal.payments),
    ):
        ids = ground_truth_ids(result, entity_type)
        assert ids.isin(getattr(result, table)[id_column]).all()
        assert not ids.isin(normal_table[id_column]).any()
    assert len(result.payments) - len(normal.payments) == len(ground_truth_ids(result, "payment"))


def test_metadata_records_population_and_outlier_parameters(
    normal: NormalData, result: ScenarioResult
) -> None:
    statistics = log_amount_statistics(normal.payments["amount"])
    parameters = result.metadata.parameters

    assert result.metadata.anomaly_type == VENDOR_OUTLIER
    assert result.metadata.injected_count == OUTLIER_VENDOR_COUNT
    assert parameters["population_median_log_amount"] == pytest.approx(statistics.median_log)
    assert parameters["population_robust_sigma"] == pytest.approx(statistics.robust_sigma)
    assert parameters["outlier_robust_z_range"] == [OUTLIER_MIN_ROBUST_Z, OUTLIER_MAX_ROBUST_Z]


# --- Reproducibility ------------------------------------------------------------------


def test_same_seed_reproduces_the_same_scenario(normal: NormalData) -> None:
    first, second = inject(normal, seed=6), inject(normal, seed=6)

    for table in ("purchase_orders", "invoices", "payments", "ground_truth"):
        pd.testing.assert_frame_equal(getattr(first, table), getattr(second, table))
    assert first.metadata == second.metadata


def test_different_seeds_give_different_scenarios(normal: NormalData) -> None:
    assert not inject(normal, seed=1).payments.equals(inject(normal, seed=2).payments)


# --- Insufficient data and invalid input ----------------------------------------------


def test_zero_vendors_returns_unchanged_tables(normal: NormalData) -> None:
    result = inject(normal, vendor_count=0)

    pd.testing.assert_frame_equal(result.payments, normal.payments)
    assert result.ground_truth.empty


def test_more_vendors_than_available_raises(normal: NormalData) -> None:
    available = normal.invoices["vendor_id"].nunique()

    with pytest.raises(InsufficientDataError, match=f"only {available} vendors"):
        inject(normal, vendor_count=available + 1)


def test_too_few_payments_to_describe_the_population_raises(normal: NormalData) -> None:
    with pytest.raises(InsufficientDataError, match="at least 30 payments"):
        inject(normal, payments=normal.payments.head(10))


def test_missing_purchase_orders_raise_insufficient_data(normal: NormalData) -> None:
    with pytest.raises(InsufficientDataError, match="no purchase orders"):
        inject(normal, purchase_orders=normal.purchase_orders.head(0))


@pytest.mark.parametrize(("vendor_count", "error"), [(-1, ValueError), (2.5, TypeError)])
def test_rejects_invalid_vendor_count(normal: NormalData, vendor_count: Any, error: type) -> None:
    with pytest.raises(error, match="vendor_count"):
        inject(normal, vendor_count=vendor_count)


def test_rejects_tables_with_extra_columns(normal: NormalData) -> None:
    with pytest.raises(ValueError, match="columns must be exactly"):
        inject(normal, invoices=normal.invoices.assign(is_outlier=False))
