from collections import Counter
from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.generate.distributions import LogNormalAmountDistribution
from src.generate.entities import (
    VENDOR_DTYPES,
    generate_employees,
    generate_purchase_orders,
    generate_vendors,
)
from src.generate.relationships import (
    MIRRORED_PAYMENTS,
    NAME_VARIATIONS,
    SHARED_BANK_ACCOUNT,
    SHARED_TAX_ID,
    SIMILAR_VENDOR_NAME,
    TRANSACTIONS_PER_NEW_VENDOR_RANGE,
    VENDORS_PER_SHARED_ACCOUNT_RANGE,
    RelationshipResult,
    inject_shared_bank_account_groups,
    inject_similar_vendor_names,
    split_vendor_name,
    vary_vendor_name,
)
from src.generate.scenarios import GROUND_TRUTH_DTYPES, InsufficientDataError
from src.generate.transactions import (
    INVOICE_DTYPES,
    PAYMENT_DTYPES,
    generate_invoices,
    generate_payments,
)

PO_AMOUNTS = LogNormalAmountDistribution(median=50_000, sigma=1.2, minimum=500, maximum=20_000_000)
GROUP_COUNT = 5
RELATED_COUNT = 8
DECOY_COUNT = 6
LOOKALIKE_MIN_SIMILARITY = 0.8
DISSIMILAR_MAX_SIMILARITY = 0.6


@dataclass(frozen=True)
class NormalData:
    vendors: pd.DataFrame
    employees: pd.DataFrame
    purchase_orders: pd.DataFrame
    invoices: pd.DataFrame
    payments: pd.DataFrame

    def tables(self) -> dict[str, pd.DataFrame]:
        return {
            "vendors": self.vendors,
            "purchase_orders": self.purchase_orders,
            "invoices": self.invoices,
            "payments": self.payments,
            "employees": self.employees,
        }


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


def inject_shared(
    normal: NormalData, group_count: int = GROUP_COUNT, seed: int = 71, **overrides: Any
) -> RelationshipResult:
    tables = normal.tables() | overrides
    return inject_shared_bank_account_groups(
        np.random.default_rng(seed),
        tables["vendors"],
        tables["purchase_orders"],
        tables["invoices"],
        tables["payments"],
        tables["employees"],
        group_count,
    )


def inject_similar(
    normal: NormalData,
    related_count: int = RELATED_COUNT,
    decoy_count: int = DECOY_COUNT,
    seed: int = 72,
    **overrides: Any,
) -> RelationshipResult:
    tables = normal.tables() | overrides
    return inject_similar_vendor_names(
        np.random.default_rng(seed),
        tables["vendors"],
        tables["purchase_orders"],
        tables["invoices"],
        tables["payments"],
        tables["employees"],
        related_count,
        decoy_count,
    )


@pytest.fixture(scope="module")
def shared(normal: NormalData) -> RelationshipResult:
    return inject_shared(normal)


@pytest.fixture(scope="module")
def similar(normal: NormalData) -> RelationshipResult:
    return inject_similar(normal)


def name_similarity(first: str, second: str) -> float:
    return SequenceMatcher(None, first.lower(), second.lower()).ratio()


def new_vendors(normal: NormalData, result: RelationshipResult) -> pd.DataFrame:
    return result.vendors.iloc[len(normal.vendors) :]


# --- Name helpers ---------------------------------------------------------------------


def test_split_vendor_name_separates_core_and_suffix() -> None:
    assert split_vendor_name("Deccan Polymers Pvt Ltd") == ("Deccan Polymers", "Pvt Ltd")
    assert split_vendor_name("Apex Office Supplies & Co") == ("Apex Office Supplies", "& Co")


def test_split_vendor_name_rejects_unknown_suffix() -> None:
    with pytest.raises(ValueError, match="known suffix"):
        split_vendor_name("Acme Corporation")


@pytest.mark.parametrize("variation", NAME_VARIATIONS)
def test_name_variations_are_different_but_similar(variation: str) -> None:
    original = "Deccan Polymers Pvt Ltd"
    varied = vary_vendor_name(np.random.default_rng(0), original, variation)

    assert varied != original
    assert name_similarity(original, varied) >= LOOKALIKE_MIN_SIMILARITY


def test_unknown_name_variation_raises() -> None:
    with pytest.raises(ValueError, match="unknown name variation"):
        vary_vendor_name(np.random.default_rng(0), "Deccan Polymers Pvt Ltd", "reverse")


# --- Pattern A: shared bank account and common approver -------------------------------


def test_vendors_grouped_by_bank_account_reveal_exactly_the_injected_groups(
    normal: NormalData, shared: RelationshipResult
) -> None:
    """Uses only vendor fields; metadata is only used to compare."""
    assert normal.vendors["bank_account"].is_unique

    by_account = shared.vendors.groupby("bank_account")["vendor_id"].apply(frozenset)
    discovered = {ids for ids in by_account if len(ids) > 1}
    expected = {
        frozenset(group["vendor_ids"]) for group in shared.metadata.parameters["groups"].values()
    }

    assert discovered == expected
    low, high = VENDORS_PER_SHARED_ACCOUNT_RANGE
    assert all(low <= len(ids) <= high for ids in discovered)


def test_each_group_has_one_common_approver_on_every_payment(
    shared: RelationshipResult,
) -> None:
    for group in shared.metadata.parameters["groups"].values():
        payments = shared.payments[shared.payments["vendor_id"].isin(group["vendor_ids"])]

        assert set(payments["approver_id"]) == {group["common_approver_id"]}
        assert (payments["creator_id"] != payments["approver_id"]).all()
        assert set(payments["vendor_id"]) == set(group["vendor_ids"])


def test_group_vendors_have_dissimilar_names_and_distinct_tax_ids(
    normal: NormalData, shared: RelationshipResult
) -> None:
    names = shared.vendors.set_index("vendor_id")["name"]
    tax_ids = shared.vendors.set_index("vendor_id")["tax_id"]
    existing_cores = {split_vendor_name(name)[0] for name in normal.vendors["name"]}

    for group in shared.metadata.parameters["groups"].values():
        ids = group["vendor_ids"]
        first_words = [names[i].split()[0] for i in ids]
        assert len(set(first_words)) == len(ids)
        assert tax_ids[ids].is_unique
        for first, second in combinations(ids, 2):
            assert name_similarity(names[first], names[second]) < DISSIMILAR_MAX_SIMILARITY
        for vendor_id in ids:
            assert split_vendor_name(names[vendor_id])[0] not in existing_cores


def test_ground_truth_for_shared_accounts(normal: NormalData, shared: RelationshipResult) -> None:
    ground_truth = shared.ground_truth
    vendor_rows = ground_truth[ground_truth["entity_type"] == "vendor"]
    employee_rows = ground_truth[ground_truth["entity_type"] == "employee"]

    assert list(ground_truth.columns) == list(GROUND_TRUTH_DTYPES)
    assert (ground_truth["anomaly_type"] == SHARED_BANK_ACCOUNT).all()
    assert vendor_rows["injected"].all() and (~employee_rows["injected"]).all()
    assert set(vendor_rows["entity_id"]) == set(new_vendors(normal, shared)["vendor_id"])
    assert employee_rows["entity_id"].isin(normal.employees["employee_id"]).all()
    assert ground_truth["scenario_id"].nunique() == GROUP_COUNT


# --- Pattern B: similar names with corroboration --------------------------------------


def pairs(similar: RelationshipResult) -> list[dict[str, Any]]:
    return list(similar.metadata.parameters["pairs"].values())


def test_lookalikes_have_similar_but_different_names(similar: RelationshipResult) -> None:
    names = similar.vendors.set_index("vendor_id")["name"]
    lookalikes = pairs(similar) + [
        {"original_vendor_id": c["original_vendor_id"], "lookalike_vendor_id": c["decoy_vendor_id"]}
        for c in similar.metadata.parameters["negative_controls"]
    ]

    for pair in lookalikes:
        original = names[pair["original_vendor_id"]]
        lookalike = names[pair["lookalike_vendor_id"]]
        assert lookalike != original
        assert name_similarity(original, lookalike) >= LOOKALIKE_MIN_SIMILARITY


def test_shared_tax_id_pairs_match_on_tax_id_but_not_bank_account(
    similar: RelationshipResult,
) -> None:
    vendors = similar.vendors.set_index("vendor_id")
    tax_pairs = [p for p in pairs(similar) if p["corroboration"] == SHARED_TAX_ID]

    assert tax_pairs
    for pair in tax_pairs:
        original = vendors.loc[pair["original_vendor_id"]]
        lookalike = vendors.loc[pair["lookalike_vendor_id"]]
        assert lookalike["tax_id"] == original["tax_id"]
        assert lookalike["bank_account"] != original["bank_account"]


def test_mirrored_payment_pairs_repeat_amounts_and_approvers(
    normal: NormalData, similar: RelationshipResult
) -> None:
    vendors = similar.vendors.set_index("vendor_id")
    mirror_pairs = [p for p in pairs(similar) if p["corroboration"] == MIRRORED_PAYMENTS]

    assert mirror_pairs
    for pair in mirror_pairs:
        original_id, lookalike_id = pair["original_vendor_id"], pair["lookalike_vendor_id"]
        mirrored = normal.payments.set_index("payment_id").loc[pair["mirrored_payment_ids"]]
        lookalike_payments = similar.payments[similar.payments["vendor_id"] == lookalike_id]

        assert (mirrored["vendor_id"] == original_id).all()
        lookalike_pairs = Counter(
            zip(lookalike_payments["amount"], lookalike_payments["approver_id"], strict=True)
        )
        mirrored_pairs = Counter(zip(mirrored["amount"], mirrored["approver_id"], strict=True))
        assert lookalike_pairs == mirrored_pairs
        assert vendors.loc[lookalike_id, "tax_id"] != vendors.loc[original_id, "tax_id"]
        assert vendors.loc[lookalike_id, "bank_account"] != vendors.loc[original_id, "bank_account"]


def test_decoys_share_nothing_but_a_similar_name(
    normal: NormalData, similar: RelationshipResult
) -> None:
    controls = similar.metadata.parameters["negative_controls"]
    vendors = similar.vendors

    assert len(controls) == DECOY_COUNT
    for control in controls:
        original_id, decoy_id = control["original_vendor_id"], control["decoy_vendor_id"]
        decoy = vendors[vendors["vendor_id"] == decoy_id].iloc[0]
        others = vendors[vendors["vendor_id"] != decoy_id]
        original_amounts = set(
            normal.payments.loc[normal.payments["vendor_id"] == original_id, "amount"]
        )
        decoy_amounts = set(
            similar.payments.loc[similar.payments["vendor_id"] == decoy_id, "amount"]
        )

        assert decoy["bank_account"] not in set(others["bank_account"])
        assert decoy["tax_id"] not in set(others["tax_id"])
        assert not decoy_amounts & original_amounts
        low, high = TRANSACTIONS_PER_NEW_VENDOR_RANGE
        assert low <= len(decoy_amounts) <= high


def test_decoys_are_not_labelled_as_anomalies(similar: RelationshipResult) -> None:
    decoy_ids = {c["decoy_vendor_id"] for c in similar.metadata.parameters["negative_controls"]}

    assert not decoy_ids & set(similar.ground_truth["entity_id"])


def test_similar_name_pattern_never_shares_bank_accounts(similar: RelationshipResult) -> None:
    assert similar.vendors["bank_account"].is_unique


def test_corroboration_alternates_and_originals_are_distinct(
    similar: RelationshipResult,
) -> None:
    corroborations = [p["corroboration"] for p in pairs(similar)]
    originals = [p["original_vendor_id"] for p in pairs(similar)] + [
        c["original_vendor_id"] for c in similar.metadata.parameters["negative_controls"]
    ]

    assert set(corroborations) == {SHARED_TAX_ID, MIRRORED_PAYMENTS}
    assert len(originals) == len(set(originals))


def test_ground_truth_for_similar_names(normal: NormalData, similar: RelationshipResult) -> None:
    ground_truth = similar.ground_truth

    assert list(ground_truth.columns) == list(GROUND_TRUTH_DTYPES)
    assert (ground_truth["anomaly_type"] == SIMILAR_VENDOR_NAME).all()
    assert (ground_truth["entity_type"] == "vendor").all()
    for scenario_id, pair in similar.metadata.parameters["pairs"].items():
        rows = ground_truth[ground_truth["scenario_id"] == scenario_id].set_index("entity_id")
        assert not rows.loc[pair["original_vendor_id"], "injected"]
        assert rows.loc[pair["lookalike_vendor_id"], "injected"]
        assert pair["original_vendor_id"] in set(normal.vendors["vendor_id"])


# --- The two patterns stay distinguishable --------------------------------------------


def test_patterns_are_distinguishable(
    shared: RelationshipResult, similar: RelationshipResult
) -> None:
    shared_names = shared.vendors.set_index("vendor_id")["name"]
    for group in shared.metadata.parameters["groups"].values():
        for first, second in combinations(group["vendor_ids"], 2):
            assert name_similarity(shared_names[first], shared_names[second]) < (
                DISSIMILAR_MAX_SIMILARITY
            )

    similar_accounts = similar.vendors.set_index("vendor_id")["bank_account"]
    for pair in pairs(similar):
        assert (
            similar_accounts[pair["original_vendor_id"]]
            != similar_accounts[pair["lookalike_vendor_id"]]
        )


# --- Integrity shared by both patterns ------------------------------------------------


@pytest.fixture(params=["shared", "similar"])
def any_result(
    request: pytest.FixtureRequest, shared: RelationshipResult, similar: RelationshipResult
) -> RelationshipResult:
    return {"shared": shared, "similar": similar}[request.param]


def test_vendor_ids_are_unique(any_result: RelationshipResult) -> None:
    assert any_result.vendors["vendor_id"].is_unique
    assert any_result.vendors["vendor_id"].str.fullmatch(r"V\d{6}").all()


@pytest.mark.parametrize(
    ("table", "id_column"),
    [("purchase_orders", "po_id"), ("invoices", "invoice_id"), ("payments", "payment_id")],
)
def test_transaction_ids_are_unique(
    any_result: RelationshipResult, table: str, id_column: str
) -> None:
    assert getattr(any_result, table)[id_column].is_unique


def test_all_foreign_keys_are_valid(normal: NormalData, any_result: RelationshipResult) -> None:
    vendor_ids = any_result.vendors["vendor_id"]

    assert any_result.invoices["po_id"].isin(any_result.purchase_orders["po_id"]).all()
    assert any_result.payments["invoice_id"].isin(any_result.invoices["invoice_id"]).all()
    for table in (any_result.purchase_orders, any_result.invoices, any_result.payments):
        assert table["vendor_id"].isin(vendor_ids).all()
    for column in ("approver_id", "creator_id"):
        assert any_result.payments[column].isin(normal.employees["employee_id"]).all()


def test_new_transaction_chains_reconcile(any_result: RelationshipResult) -> None:
    chain = any_result.payments.merge(
        any_result.invoices, on="invoice_id", suffixes=("", "_inv"), validate="1:1"
    ).merge(any_result.purchase_orders, on="po_id", suffixes=("", "_po"), validate="m:1")

    assert (chain["amount"] == chain["amount_inv"]).all()
    assert (chain["amount_inv"] <= chain["approved_amount"]).all()
    assert (chain["vendor_id"] == chain["vendor_id_inv"]).all()
    assert (chain["vendor_id"] == chain["vendor_id_po"]).all()
    assert (chain["paid_at"] > chain["invoice_date"]).all()
    assert (chain["approver_id"] != chain["creator_id"]).all()


def test_invoice_numbers_are_unique_and_codes_are_not_shared(
    any_result: RelationshipResult,
) -> None:
    invoices = any_result.invoices
    codes = invoices["invoice_number"].str.split("-").str[0]

    assert invoices["invoice_number"].is_unique
    assert codes.groupby(invoices["vendor_id"]).nunique().eq(1).all()
    assert invoices["vendor_id"].groupby(codes).nunique().eq(1).all()


def test_every_new_vendor_has_transactions(
    normal: NormalData, any_result: RelationshipResult
) -> None:
    added = set(new_vendors(normal, any_result)["vendor_id"])

    assert added <= set(any_result.payments["vendor_id"])


@pytest.mark.parametrize("table", ["vendors", "purchase_orders", "invoices", "payments"])
def test_normal_records_are_unchanged(
    normal: NormalData, any_result: RelationshipResult, table: str
) -> None:
    original = getattr(normal, table)

    pd.testing.assert_frame_equal(getattr(any_result, table).head(len(original)), original)


def test_tables_carry_no_label_columns(any_result: RelationshipResult) -> None:
    assert list(any_result.vendors.columns) == list(VENDOR_DTYPES)
    assert list(any_result.invoices.columns) == list(INVOICE_DTYPES)
    assert list(any_result.payments.columns) == list(PAYMENT_DTYPES)


# --- Reproducibility ------------------------------------------------------------------


@pytest.mark.parametrize("inject", [inject_shared, inject_similar])
def test_same_seed_reproduces_the_same_result(normal: NormalData, inject: Any) -> None:
    first, second = inject(normal, seed=3), inject(normal, seed=3)

    for table in ("vendors", "purchase_orders", "invoices", "payments", "ground_truth"):
        pd.testing.assert_frame_equal(getattr(first, table), getattr(second, table))
    assert first.metadata == second.metadata


@pytest.mark.parametrize("inject", [inject_shared, inject_similar])
def test_different_seeds_give_different_results(normal: NormalData, inject: Any) -> None:
    assert not inject(normal, seed=1).vendors.equals(inject(normal, seed=2).vendors)


# --- Insufficient data and invalid input ----------------------------------------------


def test_zero_counts_return_unchanged_tables(normal: NormalData) -> None:
    for result in (
        inject_shared(normal, group_count=0),
        inject_similar(normal, related_count=0, decoy_count=0),
    ):
        pd.testing.assert_frame_equal(result.vendors, normal.vendors)
        pd.testing.assert_frame_equal(result.payments, normal.payments)
        assert result.ground_truth.empty


def test_too_many_lookalikes_raise_insufficient_data(normal: NormalData) -> None:
    available = len(set(normal.invoices["vendor_id"]) & set(normal.payments["vendor_id"]))

    with pytest.raises(InsufficientDataError, match=f"only {available} vendors"):
        inject_similar(normal, related_count=available, decoy_count=1)


@pytest.mark.parametrize("inject", [inject_shared, inject_similar])
def test_missing_transactions_raise_insufficient_data(normal: NormalData, inject: Any) -> None:
    with pytest.raises(InsufficientDataError, match="purchase orders and invoices"):
        inject(normal, invoices=normal.invoices.head(0))


def test_many_shared_account_groups_keep_name_cores_unique(normal: NormalData) -> None:
    result = inject_shared(normal, group_count=40)
    cores = [split_vendor_name(name)[0] for name in result.vendors["name"]]

    assert len(cores) == len(set(cores))


def test_dissimilar_names_need_distinct_prefix_words() -> None:
    from src.generate.names import VENDOR_NAME_PREFIXES
    from src.generate.relationships import _dissimilar_names

    with pytest.raises(InsufficientDataError, match="distinct words"):
        _dissimilar_names(np.random.default_rng(0), len(VENDOR_NAME_PREFIXES) + 1, pd.Series([]))


# --- Private allocators: retries and exhaustion ---------------------------------------


def test_id_allocator_refuses_ids_beyond_six_digits() -> None:
    from src.generate.relationships import _IdAllocator

    allocator = _IdAllocator("V", pd.Series(["V999998"]))

    assert allocator.next() == "V999999"
    with pytest.raises(ValueError, match="no V IDs left"):
        allocator.next()


def test_unique_digits_skip_values_already_used() -> None:
    from src.generate.relationships import _UniqueDigits

    digits = _UniqueDigits(np.random.default_rng(0), 1, {str(d) for d in range(1, 9)})

    assert digits.next() == "9"


def test_new_vendor_invoice_codes_avoid_used_codes_and_can_run_out() -> None:
    from itertools import product
    from string import ascii_uppercase

    from src.generate.relationships import _NewVendorInvoiceNumbers

    all_codes = ["".join(letters) for letters in product(ascii_uppercase, repeat=3)]
    almost_all = pd.DataFrame({"invoice_number": [f"{c}-000001" for c in all_codes[:-1]]})
    numbering = _NewVendorInvoiceNumbers(np.random.default_rng(0), almost_all)

    assert numbering.next("V000001").startswith(f"{all_codes[-1]}-")

    every_code = pd.DataFrame({"invoice_number": [f"{c}-000001" for c in all_codes]})
    with pytest.raises(InsufficientDataError, match="no unused invoice codes"):
        _NewVendorInvoiceNumbers(np.random.default_rng(0), every_code).next("V000002")


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"related_count": -1}, ValueError),
        ({"decoy_count": 1.5}, TypeError),
    ],
)
def test_similar_names_reject_invalid_counts(
    normal: NormalData, kwargs: dict[str, Any], error: type
) -> None:
    with pytest.raises(error):
        inject_similar(normal, **kwargs)


def test_rejects_vendor_table_with_extra_columns(normal: NormalData) -> None:
    with pytest.raises(ValueError, match="columns must be exactly"):
        inject_shared(normal, vendors=normal.vendors.assign(is_shell=False))


def test_rejects_non_generator_rng(normal: NormalData) -> None:
    with pytest.raises(TypeError, match="numpy.random.Generator"):
        inject_shared_bank_account_groups(
            np.random.RandomState(0),
            normal.vendors,
            normal.purchase_orders,
            normal.invoices,
            normal.payments,
            normal.employees,
            1,
        )


def test_dissimilar_names_skip_cores_already_in_use() -> None:
    from src.generate.names import VENDOR_NAME_INDUSTRIES, VENDOR_NAME_PREFIXES
    from src.generate.relationships import _dissimilar_names

    cores = [f"{p} {i}" for p in VENDOR_NAME_PREFIXES for i in VENDOR_NAME_INDUSTRIES]
    existing = pd.Series([f"{core} Ltd" for core in cores[1:]])

    (name,) = _dissimilar_names(np.random.default_rng(0), 1, existing)

    assert split_vendor_name(name)[0] == cores[0]


def test_shared_account_groups_can_follow_similar_name_injection(normal: NormalData) -> None:
    """Look-alike names (upper case, spelled-out suffixes, typos) must not break naming."""
    lookalikes = inject_similar(normal, related_count=10, decoy_count=10)
    used_cores = {name.lower().rsplit(" ", 1)[0] for name in lookalikes.vendors["name"]} | {
        split_vendor_name(name)[0].lower() for name in normal.vendors["name"]
    }

    result = inject_shared_bank_account_groups(
        np.random.default_rng(5),
        lookalikes.vendors,
        lookalikes.purchase_orders,
        lookalikes.invoices,
        lookalikes.payments,
        normal.employees,
        8,
    )

    new_names = result.vendors["name"].iloc[len(lookalikes.vendors) :]
    for name in new_names:
        core = split_vendor_name(name)[0].lower()
        assert core not in used_cores
        assert not any(
            existing.lower().startswith(core + " ") for existing in lookalikes.vendors["name"]
        )
