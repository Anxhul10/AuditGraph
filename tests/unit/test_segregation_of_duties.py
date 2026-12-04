from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.generate.distributions import LogNormalAmountDistribution
from src.generate.entities import (
    PURCHASE_ORDER_DTYPES,
    generate_employees,
    generate_purchase_orders,
    generate_vendors,
)
from src.generate.scenarios import (
    GROUND_TRUTH_DTYPES,
    SEGREGATION_OF_DUTIES,
    InsufficientDataError,
    ScenarioResult,
    inject_segregation_of_duties_violations,
)
from src.generate.transactions import (
    INVOICE_DTYPES,
    MAX_BILLED_FRACTION,
    MIN_BILLED_FRACTION,
    PAYMENT_DTYPES,
    generate_invoices,
    generate_payments,
)

PO_AMOUNTS = LogNormalAmountDistribution(median=50_000, sigma=1.2, minimum=500, maximum=20_000_000)
VIOLATION_COUNT = 30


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
    normal: NormalData, count: int = VIOLATION_COUNT, seed: int = 51, **table_overrides: Any
) -> ScenarioResult:
    tables = {
        "purchase_orders": normal.purchase_orders,
        "invoices": normal.invoices,
        "payments": normal.payments,
        "employees": normal.employees,
    }
    tables.update(table_overrides)
    return inject_segregation_of_duties_violations(
        np.random.default_rng(seed),
        tables["purchase_orders"],
        tables["invoices"],
        tables["payments"],
        tables["employees"],
        count,
    )


@pytest.fixture(scope="module")
def result(normal: NormalData) -> ScenarioResult:
    return inject(normal)


def ground_truth_ids(result: ScenarioResult, entity_type: str) -> pd.Series:
    rows = result.ground_truth
    return rows.loc[rows["entity_type"] == entity_type, "entity_id"]


def injected_payments(result: ScenarioResult) -> pd.DataFrame:
    return result.payments[result.payments["payment_id"].isin(ground_truth_ids(result, "payment"))]


# --- The rule violation ---------------------------------------------------------------


def test_injected_payments_are_created_and_approved_by_the_same_employee(
    result: ScenarioResult,
) -> None:
    payments = injected_payments(result)

    assert len(payments) == VIOLATION_COUNT
    assert (payments["creator_id"] == payments["approver_id"]).all()


def test_rule_applied_to_payment_fields_finds_exactly_the_injected_payments(
    normal: NormalData, result: ScenarioResult
) -> None:
    """Uses only payment fields; ground truth is only used to compare."""
    violating = result.payments[result.payments["creator_id"] == result.payments["approver_id"]]

    assert not (normal.payments["creator_id"] == normal.payments["approver_id"]).any()
    assert set(violating["payment_id"]) == set(ground_truth_ids(result, "payment"))


def test_violations_reuse_existing_employee_ids(normal: NormalData, result: ScenarioResult) -> None:
    payments = injected_payments(result)

    assert payments["creator_id"].isin(normal.employees["employee_id"]).all()
    assert len(result.payments) - len(normal.payments) == VIOLATION_COUNT


def test_violations_are_spread_across_several_employees(result: ScenarioResult) -> None:
    assert injected_payments(result)["creator_id"].nunique() > 1


def test_ground_truth_names_the_self_approving_employee(result: ScenarioResult) -> None:
    payments = injected_payments(result).set_index("payment_id")

    for _, rows in result.ground_truth.groupby("scenario_id"):
        payment_id = rows.loc[rows["entity_type"] == "payment", "entity_id"].item()
        employee_id = rows.loc[rows["entity_type"] == "employee", "entity_id"].item()
        assert payments.loc[payment_id, "creator_id"] == employee_id


# --- Payment relationships and foreign keys -------------------------------------------


def test_all_foreign_keys_are_valid(normal: NormalData, result: ScenarioResult) -> None:
    assert result.invoices["po_id"].isin(result.purchase_orders["po_id"]).all()
    assert result.payments["invoice_id"].isin(result.invoices["invoice_id"]).all()
    for table in (result.purchase_orders, result.invoices, result.payments):
        assert table["vendor_id"].isin(normal.vendors["vendor_id"]).all()
    for column in ("approver_id", "creator_id"):
        assert result.payments[column].isin(normal.employees["employee_id"]).all()


def test_violating_payments_have_otherwise_normal_relationships(result: ScenarioResult) -> None:
    chain = (
        injected_payments(result)
        .merge(result.invoices, on="invoice_id", suffixes=("", "_inv"), validate="1:1")
        .merge(result.purchase_orders, on="po_id", suffixes=("", "_po"), validate="1:1")
    )
    billed_ratio = chain["amount_inv"] / chain["approved_amount"]

    assert (chain["amount"] == chain["amount_inv"]).all()
    assert billed_ratio.between(MIN_BILLED_FRACTION - 0.001, MAX_BILLED_FRACTION).all()
    assert (chain["vendor_id"] == chain["vendor_id_inv"]).all()
    assert (chain["vendor_id"] == chain["vendor_id_po"]).all()
    assert (chain["invoice_date"] > chain["created_at"].dt.normalize()).all()
    assert (chain["paid_at"] > chain["invoice_date"]).all()


def test_each_invoice_is_paid_exactly_once(result: ScenarioResult) -> None:
    assert result.payments["invoice_id"].is_unique
    assert set(result.payments["invoice_id"]) == set(result.invoices["invoice_id"])


def test_invoice_numbers_remain_unique_per_vendor(result: ScenarioResult) -> None:
    assert not result.invoices.duplicated(["vendor_id", "invoice_number"]).any()


@pytest.mark.parametrize(
    ("table", "id_column"),
    [("purchase_orders", "po_id"), ("invoices", "invoice_id"), ("payments", "payment_id")],
)
def test_ids_remain_unique(result: ScenarioResult, table: str, id_column: str) -> None:
    assert getattr(result, table)[id_column].is_unique


# --- Normal payments unaffected and ground truth separate -----------------------------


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


def test_ground_truth_records_injected_payments_and_employees_only(
    normal: NormalData, result: ScenarioResult
) -> None:
    ground_truth = result.ground_truth
    payment_rows = ground_truth[ground_truth["entity_type"] == "payment"]
    employee_rows = ground_truth[ground_truth["entity_type"] == "employee"]

    assert list(ground_truth.columns) == list(GROUND_TRUTH_DTYPES)
    assert set(ground_truth["entity_type"]) == {"payment", "employee"}
    assert (ground_truth["anomaly_type"] == SEGREGATION_OF_DUTIES).all()
    assert payment_rows["injected"].all()
    assert (~employee_rows["injected"]).all()
    assert payment_rows["entity_id"].isin(result.payments["payment_id"]).all()
    assert not payment_rows["entity_id"].isin(normal.payments["payment_id"]).any()
    assert ground_truth.groupby("scenario_id").size().eq(2).all()


def test_metadata_describes_the_injection(result: ScenarioResult) -> None:
    metadata = result.metadata

    assert metadata.anomaly_type == SEGREGATION_OF_DUTIES
    assert metadata.requested_count == metadata.injected_count == VIOLATION_COUNT
    assert set(metadata.scenario_ids) == set(result.ground_truth["scenario_id"])
    assert metadata.parameters["violating_entity_type"] == "payment"


# --- Reproducibility ------------------------------------------------------------------


def test_same_seed_reproduces_the_same_scenario(normal: NormalData) -> None:
    first, second = inject(normal, seed=9), inject(normal, seed=9)

    for table in ("purchase_orders", "invoices", "payments", "ground_truth"):
        pd.testing.assert_frame_equal(getattr(first, table), getattr(second, table))
    assert first.metadata == second.metadata


def test_different_seeds_give_different_scenarios(normal: NormalData) -> None:
    assert not inject(normal, seed=1).payments.equals(inject(normal, seed=2).payments)


# --- Insufficient data and invalid input ----------------------------------------------


def test_zero_count_returns_unchanged_tables(normal: NormalData) -> None:
    result = inject(normal, count=0)

    pd.testing.assert_frame_equal(result.payments, normal.payments)
    assert result.ground_truth.empty


def test_missing_purchase_orders_raise_insufficient_data(normal: NormalData) -> None:
    with pytest.raises(InsufficientDataError, match="at least one purchase order"):
        inject(normal, purchase_orders=normal.purchase_orders.head(0))


def test_missing_invoices_raise_insufficient_data(normal: NormalData) -> None:
    with pytest.raises(InsufficientDataError, match="one invoiced vendor"):
        inject(normal, invoices=normal.invoices.head(0))


@pytest.mark.parametrize(("count", "error"), [(-1, ValueError), (1.5, TypeError)])
def test_rejects_invalid_count(normal: NormalData, count: Any, error: type) -> None:
    with pytest.raises(error, match="count"):
        inject(normal, count=count)


def test_rejects_tables_with_extra_columns(normal: NormalData) -> None:
    with pytest.raises(ValueError, match="columns must be exactly"):
        inject(normal, payments=normal.payments.assign(sod_violation=False))
