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
    INVOICE_EXCEEDS_PO,
    INVOICE_OVER_PO_FACTOR_RANGE,
    PAYMENT_DIFFERS_FROM_INVOICE,
    PAYMENT_OVER_INVOICE_FACTOR_RANGE,
    THREE_WAY_MISMATCH,
    InsufficientDataError,
    ScenarioResult,
    inject_three_way_mismatches,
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
INVOICE_OVER_PO_COUNT = 15
PAYMENT_DIFFERS_COUNT = 12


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
    normal: NormalData,
    invoice_exceeds_po_count: int = INVOICE_OVER_PO_COUNT,
    payment_differs_count: int = PAYMENT_DIFFERS_COUNT,
    seed: int = 31,
    **table_overrides: Any,
) -> ScenarioResult:
    tables = {
        "purchase_orders": normal.purchase_orders,
        "invoices": normal.invoices,
        "payments": normal.payments,
        "employees": normal.employees,
    }
    tables.update(table_overrides)
    return inject_three_way_mismatches(
        np.random.default_rng(seed),
        tables["purchase_orders"],
        tables["invoices"],
        tables["payments"],
        tables["employees"],
        invoice_exceeds_po_count=invoice_exceeds_po_count,
        payment_differs_count=payment_differs_count,
    )


@pytest.fixture(scope="module")
def result(normal: NormalData) -> ScenarioResult:
    return inject(normal)


def injected_chains(result: ScenarioResult) -> pd.DataFrame:
    """One row per instance: its mismatch type and the PO, invoice and payment values."""
    ground_truth = result.ground_truth
    ids = ground_truth.pivot(index="scenario_id", columns="entity_type", values="entity_id")
    types = pd.Series(result.metadata.parameters["mismatch_type_by_scenario"], name="mismatch_type")
    return (
        ids.join(types)
        .reset_index()
        .merge(
            result.payments.rename(columns={"amount": "payment_amount"}),
            left_on="payment",
            right_on="payment_id",
            validate="1:1",
        )
        .merge(
            result.invoices.rename(columns={"amount": "invoice_amount"}),
            on="invoice_id",
            suffixes=("", "_invoice"),
            validate="1:1",
        )
        .merge(result.purchase_orders, on="po_id", suffixes=("", "_po"), validate="1:1")
    )


def chains_of_type(result: ScenarioResult, mismatch_type: str) -> pd.DataFrame:
    chains = injected_chains(result)
    return chains[chains["mismatch_type"] == mismatch_type]


def to_paise(values: pd.Series) -> pd.Series:
    return (values * 100).round().astype("int64")


# --- Invoice exceeding the approved PO amount -----------------------------------------


def test_invoice_exceeds_po_instances_bill_more_than_approved(result: ScenarioResult) -> None:
    chains = chains_of_type(result, INVOICE_EXCEEDS_PO)
    low, high = INVOICE_OVER_PO_FACTOR_RANGE
    ratio = chains["invoice_amount"] / chains["approved_amount"]

    assert len(chains) == INVOICE_OVER_PO_COUNT
    assert (to_paise(chains["invoice_amount"]) > to_paise(chains["approved_amount"])).all()
    assert ratio.between(low, high + 0.001).all()


def test_invoice_exceeds_po_instances_pay_the_invoice_exactly(result: ScenarioResult) -> None:
    chains = chains_of_type(result, INVOICE_EXCEEDS_PO)

    assert (to_paise(chains["payment_amount"]) == to_paise(chains["invoice_amount"])).all()


# --- Payment differing from the invoice amount ----------------------------------------


def test_payment_differs_instances_pay_more_than_invoiced(result: ScenarioResult) -> None:
    chains = chains_of_type(result, PAYMENT_DIFFERS_FROM_INVOICE)
    low, high = PAYMENT_OVER_INVOICE_FACTOR_RANGE
    ratio = chains["payment_amount"] / chains["invoice_amount"]

    assert len(chains) == PAYMENT_DIFFERS_COUNT
    assert (to_paise(chains["payment_amount"]) != to_paise(chains["invoice_amount"])).all()
    assert ratio.between(low, high + 0.001).all()


def test_payment_differs_instances_have_a_normal_po_to_invoice_match(
    result: ScenarioResult,
) -> None:
    chains = chains_of_type(result, PAYMENT_DIFFERS_FROM_INVOICE)
    ratio = chains["invoice_amount"] / chains["approved_amount"]

    assert (to_paise(chains["invoice_amount"]) <= to_paise(chains["approved_amount"])).all()
    assert ratio.between(MIN_BILLED_FRACTION - 0.001, MAX_BILLED_FRACTION).all()


# --- Detectable from normal financial data alone --------------------------------------


def over_billed_po_ids(result: ScenarioResult) -> set[str]:
    invoiced = to_paise(result.invoices["amount"]).groupby(result.invoices["po_id"]).sum()
    approved = to_paise(result.purchase_orders.set_index("po_id")["approved_amount"])
    return set(invoiced.index[invoiced > approved.loc[invoiced.index]])


def mis_paid_invoice_ids(result: ScenarioResult) -> set[str]:
    paid = to_paise(result.payments["amount"]).groupby(result.payments["invoice_id"]).sum()
    invoiced = to_paise(result.invoices.set_index("invoice_id")["amount"])
    return set(paid.index[paid != invoiced.loc[paid.index]])


def test_normal_data_has_no_three_way_mismatches(normal: NormalData) -> None:
    clean = inject(normal, invoice_exceeds_po_count=0, payment_differs_count=0)

    assert over_billed_po_ids(clean) == set()
    assert mis_paid_invoice_ids(clean) == set()


def test_reconciliation_of_financial_tables_finds_exactly_the_injected_instances(
    result: ScenarioResult,
) -> None:
    """Uses only PO, invoice and payment fields; ground truth is only used to compare."""
    assert over_billed_po_ids(result) == set(chains_of_type(result, INVOICE_EXCEEDS_PO)["po_id"])
    assert mis_paid_invoice_ids(result) == set(
        chains_of_type(result, PAYMENT_DIFFERS_FROM_INVOICE)["invoice_id"]
    )


# --- Valid references and consistent vendors ------------------------------------------


def test_all_foreign_keys_are_valid(normal: NormalData, result: ScenarioResult) -> None:
    assert result.invoices["po_id"].isin(result.purchase_orders["po_id"]).all()
    assert result.payments["invoice_id"].isin(result.invoices["invoice_id"]).all()
    for table in (result.purchase_orders, result.invoices, result.payments):
        assert table["vendor_id"].isin(normal.vendors["vendor_id"]).all()
    for column in ("approver_id", "creator_id"):
        assert result.payments[column].isin(normal.employees["employee_id"]).all()


def test_vendor_is_the_same_on_po_invoice_and_payment(result: ScenarioResult) -> None:
    chains = injected_chains(result)

    assert (chains["vendor_id"] == chains["vendor_id_invoice"]).all()
    assert (chains["vendor_id"] == chains["vendor_id_po"]).all()


def test_injected_records_have_plausible_dates_and_people(result: ScenarioResult) -> None:
    chains = injected_chains(result)

    assert (chains["invoice_date"] > chains["created_at"].dt.normalize()).all()
    assert (chains["paid_at"] > chains["invoice_date"]).all()
    assert (chains["approver_id"] != chains["creator_id"]).all()


def test_invoice_numbers_stay_unique_per_vendor_even_when_vendors_repeat(
    normal: NormalData,
) -> None:
    vendor_count = normal.invoices["vendor_id"].nunique()
    result = inject(normal, invoice_exceeds_po_count=vendor_count * 2, payment_differs_count=0)

    assert not result.invoices.duplicated(["vendor_id", "invoice_number"]).any()


@pytest.mark.parametrize(
    ("table", "id_column"),
    [("purchase_orders", "po_id"), ("invoices", "invoice_id"), ("payments", "payment_id")],
)
def test_ids_remain_unique(result: ScenarioResult, table: str, id_column: str) -> None:
    assert getattr(result, table)[id_column].is_unique


# --- Ground truth and normal data -----------------------------------------------------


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


def test_ground_truth_lists_the_new_po_invoice_and_payment_per_instance(
    normal: NormalData, result: ScenarioResult
) -> None:
    ground_truth = result.ground_truth
    total = INVOICE_OVER_PO_COUNT + PAYMENT_DIFFERS_COUNT

    assert list(ground_truth.columns) == list(GROUND_TRUTH_DTYPES)
    assert (ground_truth["anomaly_type"] == THREE_WAY_MISMATCH).all()
    assert ground_truth["injected"].all()
    entities_per_instance = ground_truth.groupby("scenario_id")["entity_type"].apply(sorted)
    assert all(
        entities == ["invoice", "payment", "purchase_order"] for entities in entities_per_instance
    )
    assert ground_truth["scenario_id"].nunique() == total
    for entity_type, table, id_column, normal_table in (
        ("purchase_order", "purchase_orders", "po_id", normal.purchase_orders),
        ("invoice", "invoices", "invoice_id", normal.invoices),
        ("payment", "payments", "payment_id", normal.payments),
    ):
        ids = ground_truth.loc[ground_truth["entity_type"] == entity_type, "entity_id"]
        assert ids.isin(getattr(result, table)[id_column]).all()
        assert not ids.isin(normal_table[id_column]).any()


def test_metadata_records_the_mismatch_type_of_every_instance(result: ScenarioResult) -> None:
    by_scenario = result.metadata.parameters["mismatch_type_by_scenario"]

    assert result.metadata.anomaly_type == THREE_WAY_MISMATCH
    assert result.metadata.injected_count == INVOICE_OVER_PO_COUNT + PAYMENT_DIFFERS_COUNT
    assert set(by_scenario) == set(result.metadata.scenario_ids)
    assert list(by_scenario.values()).count(INVOICE_EXCEEDS_PO) == INVOICE_OVER_PO_COUNT
    assert list(by_scenario.values()).count(PAYMENT_DIFFERS_FROM_INVOICE) == PAYMENT_DIFFERS_COUNT


# --- Reproducibility ------------------------------------------------------------------


def test_same_seed_reproduces_the_same_scenario(normal: NormalData) -> None:
    first, second = inject(normal, seed=8), inject(normal, seed=8)

    for table in ("purchase_orders", "invoices", "payments", "ground_truth"):
        pd.testing.assert_frame_equal(getattr(first, table), getattr(second, table))
    assert first.metadata == second.metadata


def test_different_seeds_give_different_scenarios(normal: NormalData) -> None:
    assert not inject(normal, seed=1).payments.equals(inject(normal, seed=2).payments)


# --- Insufficient data and invalid input ----------------------------------------------


def test_zero_counts_return_unchanged_tables(normal: NormalData) -> None:
    result = inject(normal, invoice_exceeds_po_count=0, payment_differs_count=0)

    pd.testing.assert_frame_equal(result.purchase_orders, normal.purchase_orders)
    pd.testing.assert_frame_equal(result.invoices, normal.invoices)
    pd.testing.assert_frame_equal(result.payments, normal.payments)
    assert result.ground_truth.empty


def test_only_one_mismatch_type_can_be_requested(normal: NormalData) -> None:
    result = inject(normal, invoice_exceeds_po_count=0, payment_differs_count=4)

    assert set(result.metadata.parameters["mismatch_type_by_scenario"].values()) == {
        PAYMENT_DIFFERS_FROM_INVOICE
    }


def test_missing_purchase_orders_raise_insufficient_data(normal: NormalData) -> None:
    with pytest.raises(InsufficientDataError, match="at least one purchase order"):
        inject(normal, purchase_orders=normal.purchase_orders.head(0))


def test_missing_invoices_raise_insufficient_data(normal: NormalData) -> None:
    with pytest.raises(InsufficientDataError, match="one invoiced vendor"):
        inject(normal, invoices=normal.invoices.head(0))


@pytest.mark.parametrize(
    ("counts", "error", "message"),
    [
        ({"invoice_exceeds_po_count": -1}, ValueError, "invoice_exceeds_po_count"),
        ({"payment_differs_count": 2.0}, TypeError, "payment_differs_count"),
    ],
)
def test_rejects_invalid_counts(
    normal: NormalData, counts: dict[str, Any], error: type, message: str
) -> None:
    with pytest.raises(error, match=message):
        inject(normal, **counts)


def test_rejects_tables_with_extra_columns(normal: NormalData) -> None:
    with pytest.raises(ValueError, match="columns must be exactly"):
        inject(normal, payments=normal.payments.assign(is_mismatch=False))


def test_rejects_non_generator_rng(normal: NormalData) -> None:
    with pytest.raises(TypeError, match="numpy.random.Generator"):
        inject_three_way_mismatches(
            np.random.RandomState(0),
            normal.purchase_orders,
            normal.invoices,
            normal.payments,
            normal.employees,
            invoice_exceeds_po_count=1,
            payment_differs_count=1,
        )
