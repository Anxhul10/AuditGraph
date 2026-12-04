from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.generate.distributions import LogNormalAmountDistribution
from src.generate.entities import generate_employees, generate_purchase_orders, generate_vendors
from src.generate.identifiers import next_sequential_ids
from src.generate.scenarios import (
    DUPLICATE_INVOICE,
    GROUND_TRUTH_DTYPES,
    MAX_DUPLICATE_DATE_SHIFT_DAYS,
    InsufficientDataError,
    ScenarioResult,
    inject_duplicate_invoices,
)
from src.generate.transactions import (
    INVOICE_DTYPES,
    PAYMENT_DTYPES,
    generate_invoices,
    generate_payments,
)

PO_AMOUNTS = LogNormalAmountDistribution(median=50_000, sigma=1.2, minimum=500, maximum=20_000_000)
DUPLICATE_COUNT = 25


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


def inject(normal: NormalData, count: int = DUPLICATE_COUNT, seed: int = 11) -> ScenarioResult:
    return inject_duplicate_invoices(
        np.random.default_rng(seed),
        normal.purchase_orders,
        normal.invoices,
        normal.payments,
        normal.employees,
        count,
    )


@pytest.fixture(scope="module")
def result(normal: NormalData) -> ScenarioResult:
    return inject(normal)


def ground_truth_ids(result: ScenarioResult, entity_type: str, injected: bool) -> pd.Series:
    rows = result.ground_truth
    selected = rows[(rows["entity_type"] == entity_type) & (rows["injected"] == injected)]
    return selected["entity_id"]


# --- Scenario injected correctly ------------------------------------------------------


def test_adds_one_invoice_and_one_payment_per_duplicate(
    normal: NormalData, result: ScenarioResult
) -> None:
    assert len(result.invoices) == len(normal.invoices) + DUPLICATE_COUNT
    assert len(result.payments) == len(normal.payments) + DUPLICATE_COUNT


def test_normal_records_are_unchanged(normal: NormalData, result: ScenarioResult) -> None:
    pd.testing.assert_frame_equal(result.invoices.head(len(normal.invoices)), normal.invoices)
    pd.testing.assert_frame_equal(result.payments.head(len(normal.payments)), normal.payments)


def test_input_tables_are_not_mutated(normal: NormalData) -> None:
    invoices_before = normal.invoices.copy()
    payments_before = normal.payments.copy()

    inject(normal, seed=99)

    pd.testing.assert_frame_equal(normal.invoices, invoices_before)
    pd.testing.assert_frame_equal(normal.payments, payments_before)


def test_each_duplicate_matches_its_original_vendor_number_po_and_amount(
    result: ScenarioResult,
) -> None:
    invoices = result.invoices.set_index("invoice_id")
    by_scenario = result.ground_truth[result.ground_truth["entity_type"] == "invoice"]

    for _, rows in by_scenario.groupby("scenario_id"):
        original = invoices.loc[rows.loc[~rows["injected"], "entity_id"].item()]
        duplicate = invoices.loc[rows.loc[rows["injected"], "entity_id"].item()]

        for column in ("vendor_id", "invoice_number", "po_id", "amount"):
            assert duplicate[column] == original[column], column
        shift = duplicate["invoice_date"] - original["invoice_date"]
        assert pd.Timedelta(0) <= shift <= pd.Timedelta(days=MAX_DUPLICATE_DATE_SHIFT_DAYS)


def test_vendor_and_invoice_number_pairs_repeat_only_for_injected_duplicates(
    normal: NormalData, result: ScenarioResult
) -> None:
    assert not normal.invoices.duplicated(["vendor_id", "invoice_number"]).any()

    repeated = result.invoices[
        result.invoices.duplicated(["vendor_id", "invoice_number"], keep=False)
    ]
    expected = set(ground_truth_ids(result, "invoice", True)) | set(
        ground_truth_ids(result, "invoice", False)
    )
    assert set(repeated["invoice_id"]) == expected


def test_duplicates_preserve_vendor_and_purchase_order_relationships(
    normal: NormalData, result: ScenarioResult
) -> None:
    merged = result.invoices.merge(
        normal.purchase_orders, on="po_id", how="left", suffixes=("", "_po"), validate="m:1"
    )

    assert merged["vendor_id_po"].notna().all()
    assert (merged["vendor_id"] == merged["vendor_id_po"]).all()
    assert result.invoices["vendor_id"].isin(normal.vendors["vendor_id"]).all()


def test_each_duplicate_is_paid_once_consistently(
    normal: NormalData, result: ScenarioResult
) -> None:
    payments = result.payments.merge(
        result.invoices, on="invoice_id", how="left", suffixes=("", "_inv"), validate="1:1"
    )
    injected_payments = payments[
        payments["payment_id"].isin(ground_truth_ids(result, "payment", True))
    ]

    assert set(injected_payments["invoice_id"]) == set(ground_truth_ids(result, "invoice", True))
    assert (injected_payments["vendor_id"] == injected_payments["vendor_id_inv"]).all()
    assert (injected_payments["amount"] == injected_payments["amount_inv"]).all()
    assert (injected_payments["paid_at"] > injected_payments["invoice_date"]).all()
    assert (injected_payments["approver_id"] != injected_payments["creator_id"]).all()
    assert injected_payments["approver_id"].isin(normal.employees["employee_id"]).all()


def test_financial_tables_keep_their_schema_and_gain_no_marker_columns(
    result: ScenarioResult,
) -> None:
    for frame, expected_dtypes in (
        (result.invoices, INVOICE_DTYPES),
        (result.payments, PAYMENT_DTYPES),
    ):
        assert list(frame.columns) == list(expected_dtypes)
        for column, dtype in expected_dtypes.items():
            if dtype == "str":
                assert pd.api.types.is_string_dtype(frame[column]), column
            else:
                assert frame[column].dtype == np.dtype(dtype), column


def test_zero_count_returns_unchanged_tables_and_empty_ground_truth(
    normal: NormalData,
) -> None:
    empty = inject(normal, count=0)

    pd.testing.assert_frame_equal(empty.invoices, normal.invoices)
    pd.testing.assert_frame_equal(empty.payments, normal.payments)
    assert empty.ground_truth.empty
    assert empty.metadata.injected_count == 0


# --- Ground truth and metadata --------------------------------------------------------


def test_ground_truth_has_expected_schema(result: ScenarioResult) -> None:
    assert list(result.ground_truth.columns) == list(GROUND_TRUTH_DTYPES)
    assert result.ground_truth["injected"].dtype == np.dtype("bool")


def test_ground_truth_has_three_entities_per_instance(result: ScenarioResult) -> None:
    per_instance = result.ground_truth.groupby("scenario_id").apply(
        lambda rows: sorted(zip(rows["entity_type"], rows["injected"], strict=True)),
        include_groups=False,
    )

    assert len(per_instance) == DUPLICATE_COUNT
    expected = [("invoice", False), ("invoice", True), ("payment", True)]
    assert all(entities == expected for entities in per_instance)
    assert (result.ground_truth["anomaly_type"] == DUPLICATE_INVOICE).all()


@pytest.mark.parametrize(
    ("entity_type", "table", "id_column"),
    [("invoice", "invoices", "invoice_id"), ("payment", "payments", "payment_id")],
)
def test_ground_truth_references_existing_records(
    result: ScenarioResult, entity_type: str, table: str, id_column: str
) -> None:
    referenced = result.ground_truth.loc[
        result.ground_truth["entity_type"] == entity_type, "entity_id"
    ]

    assert referenced.isin(getattr(result, table)[id_column]).all()


def test_ground_truth_originals_are_normal_records_and_injected_are_new(
    normal: NormalData, result: ScenarioResult
) -> None:
    assert ground_truth_ids(result, "invoice", False).isin(normal.invoices["invoice_id"]).all()
    assert not ground_truth_ids(result, "invoice", True).isin(normal.invoices["invoice_id"]).any()
    assert not ground_truth_ids(result, "payment", True).isin(normal.payments["payment_id"]).any()


def test_each_original_is_duplicated_at_most_once(result: ScenarioResult) -> None:
    assert ground_truth_ids(result, "invoice", False).is_unique


def test_metadata_describes_the_injection(result: ScenarioResult) -> None:
    metadata = result.metadata

    assert metadata.anomaly_type == DUPLICATE_INVOICE
    assert metadata.requested_count == metadata.injected_count == DUPLICATE_COUNT
    assert set(metadata.scenario_ids) == set(result.ground_truth["scenario_id"])
    assert len(metadata.scenario_ids) == DUPLICATE_COUNT
    assert metadata.parameters == {
        "max_date_shift_days": MAX_DUPLICATE_DATE_SHIFT_DAYS,
        "duplicates_are_paid": True,
    }


# --- Unique IDs -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("table", "id_column"), [("invoices", "invoice_id"), ("payments", "payment_id")]
)
def test_ids_remain_unique_and_well_formed(
    result: ScenarioResult, table: str, id_column: str
) -> None:
    ids = getattr(result, table)[id_column]

    assert ids.is_unique
    assert ids.str.fullmatch(r"(INV|PAY)\d{6}").all()


def test_next_sequential_ids_continue_after_highest_existing_id() -> None:
    assert next_sequential_ids("INV", ["INV000002", "INV000007"], 2) == ["INV000008", "INV000009"]
    assert next_sequential_ids("INV", [], 1) == ["INV000001"]


def test_next_sequential_ids_reject_malformed_existing_ids() -> None:
    with pytest.raises(ValueError, match="does not match"):
        next_sequential_ids("INV", ["INV000001", "X-1"], 1)


# --- Reproducibility ------------------------------------------------------------------


def test_same_seed_reproduces_the_same_scenario(normal: NormalData) -> None:
    first, second = inject(normal, seed=5), inject(normal, seed=5)

    pd.testing.assert_frame_equal(first.invoices, second.invoices)
    pd.testing.assert_frame_equal(first.payments, second.payments)
    pd.testing.assert_frame_equal(first.ground_truth, second.ground_truth)
    assert first.metadata == second.metadata


def test_different_seeds_pick_different_invoices(normal: NormalData) -> None:
    first, second = inject(normal, seed=1), inject(normal, seed=2)

    assert set(ground_truth_ids(first, "invoice", False)) != set(
        ground_truth_ids(second, "invoice", False)
    )


# --- Too-small datasets and invalid input ---------------------------------------------


def test_requesting_more_duplicates_than_invoices_raises(normal: NormalData) -> None:
    small_invoices = normal.invoices.head(3)

    with pytest.raises(InsufficientDataError, match="only 3 invoices"):
        inject_duplicate_invoices(
            np.random.default_rng(0),
            normal.purchase_orders,
            small_invoices,
            normal.payments,
            normal.employees,
            4,
        )


def test_all_invoices_can_be_duplicated_when_count_equals_size(normal: NormalData) -> None:
    small_invoices = normal.invoices.head(5)

    result = inject_duplicate_invoices(
        np.random.default_rng(0),
        normal.purchase_orders,
        small_invoices,
        normal.payments,
        normal.employees,
        5,
    )

    assert set(ground_truth_ids(result, "invoice", False)) == set(small_invoices["invoice_id"])


def test_insufficient_data_error_is_a_value_error() -> None:
    assert issubclass(InsufficientDataError, ValueError)


def test_rejects_invoices_with_extra_columns(normal: NormalData) -> None:
    marked = normal.invoices.assign(is_anomaly=False)

    with pytest.raises(ValueError, match="columns must be exactly"):
        inject_duplicate_invoices(
            np.random.default_rng(0),
            normal.purchase_orders,
            marked,
            normal.payments,
            normal.employees,
            1,
        )


def test_rejects_payments_with_extra_columns(normal: NormalData) -> None:
    marked = normal.payments.assign(label="normal")

    with pytest.raises(ValueError, match="columns must be exactly"):
        inject_duplicate_invoices(
            np.random.default_rng(0),
            normal.purchase_orders,
            normal.invoices,
            marked,
            normal.employees,
            1,
        )


@pytest.mark.parametrize(("count", "error"), [(-1, ValueError), (1.5, TypeError)])
def test_rejects_invalid_count(normal: NormalData, count: object, error: type) -> None:
    with pytest.raises(error, match="count"):
        inject(normal, count=count)  # type: ignore[arg-type]


def test_rejects_non_generator_rng(normal: NormalData) -> None:
    with pytest.raises(TypeError, match="numpy.random.Generator"):
        inject_duplicate_invoices(
            np.random.RandomState(0),
            normal.purchase_orders,
            normal.invoices,
            normal.payments,
            normal.employees,
            1,
        )


def test_rejects_fewer_than_two_employees(normal: NormalData) -> None:
    with pytest.raises(ValueError, match="at least 2 rows"):
        inject_duplicate_invoices(
            np.random.default_rng(0),
            normal.purchase_orders,
            normal.invoices,
            normal.payments,
            normal.employees.head(1),
            1,
        )
