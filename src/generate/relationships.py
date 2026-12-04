"""Controlled vendor relationship patterns.

Two patterns, kept distinguishable from each other:

* **Shared bank account** (pattern A): groups of new vendors with dissimilar names that
  share one bank account, and whose payments all have the same approver.
* **Similar vendor name** (pattern B): a new vendor whose name is a variant of an
  existing vendor's name, corroborated either by the same tax ID or by mirrored
  payments (same amounts, same approvers). Pattern B never shares a bank account.

Pattern B also adds *decoys*: look-alike names with nothing else in common. They are
listed only in the metadata as negative controls, so similar names alone are not
treated as one entity.

Existing rows are never changed; new vendors get new unique IDs and ordinary,
internally consistent PO -> invoice -> payment chains. Labels live only in the returned
ground truth and metadata.
"""

import math
import string
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.generate.entities import (
    BANK_ACCOUNT_DIGITS,
    PURCHASE_ORDER_ID_PREFIX,
    TAX_ID_DIGITS,
    TAX_ID_PREFIX,
    VENDOR_DTYPES,
    VENDOR_ID_PREFIX,
)
from src.generate.identifiers import ID_WIDTH, next_sequential_ids
from src.generate.names import (
    VENDOR_NAME_INDUSTRIES,
    VENDOR_NAME_PREFIXES,
    VENDOR_NAME_SUFFIXES,
)
from src.generate.scenarios import (
    INVOICE_NUMBER_PATTERN,
    InsufficientDataError,
    ScenarioMetadata,
    _combine,
    _combine_all,
    _ground_truth_frame,
    _ground_truth_row,
    _new_po_and_invoice,
    _payment_row,
    _po_period,
    _require_exact_columns,
    _scenario_ids,
    _validate_inputs,
)
from src.generate.transactions import (
    INVOICE_ID_PREFIX,
    INVOICE_SEQUENCE_DIGITS,
    INVOICE_SEQUENCE_START_MAX,
    MAX_BILLED_FRACTION,
    MIN_BILLED_FRACTION,
    PAYMENT_ID_PREFIX,
    VENDOR_CODE_LETTERS,
    pick_creators_and_approvers,
    sample_payment_times,
)
from src.generate.validation import require_count, require_generator, require_table

SHARED_BANK_ACCOUNT = "shared_bank_account"
SIMILAR_VENDOR_NAME = "similar_vendor_name"

SHARED_TAX_ID = "shared_tax_id"
MIRRORED_PAYMENTS = "mirrored_payments"
CORROBORATION_TYPES: tuple[str, ...] = (SHARED_TAX_ID, MIRRORED_PAYMENTS)

VENDORS_PER_SHARED_ACCOUNT_RANGE: tuple[int, int] = (2, 3)
TRANSACTIONS_PER_NEW_VENDOR_RANGE: tuple[int, int] = (3, 5)
AMOUNT_JITTER_RANGE: tuple[float, float] = (0.9, 1.1)

# Name variations a vendor master might plausibly contain for the same business.
SUFFIX_EXPANSIONS: dict[str, str] = {
    "Pvt Ltd": "Private Limited",
    "Ltd": "Limited",
    "LLP": "L.L.P.",
    "Enterprises": "Enterprise",
    "Traders": "Trading Co",
    "Industries": "Industry",
    "Solutions": "Solution",
    "& Co": "and Co",
}
NAME_VARIATIONS: tuple[str, ...] = ("suffix_variant", "typo", "uppercase")


@dataclass(frozen=True)
class RelationshipResult:
    vendors: pd.DataFrame
    purchase_orders: pd.DataFrame
    invoices: pd.DataFrame
    payments: pd.DataFrame
    ground_truth: pd.DataFrame
    metadata: ScenarioMetadata


# --- Names ----------------------------------------------------------------------------


def split_vendor_name(name: str) -> tuple[str, str]:
    """Split a generated vendor name into (core, legal suffix)."""
    for suffix in sorted(VENDOR_NAME_SUFFIXES, key=len, reverse=True):
        if name.endswith(f" {suffix}"):
            return name[: -len(suffix) - 1], suffix
    raise ValueError(f"vendor name {name!r} does not end with a known suffix")


def _typo(rng: np.random.Generator, word: str) -> str:
    """Drop or double one interior letter, e.g. ``Deccan`` -> ``Decan`` or ``Deccann``."""
    position = int(rng.integers(1, len(word) - 1))
    if rng.random() < 0.5:
        return word[:position] + word[position + 1 :]
    return word[: position + 1] + word[position] + word[position + 1 :]


def vary_vendor_name(rng: np.random.Generator, name: str, variation: str) -> str:
    """A plausible variant of ``name`` that a person would read as the same business."""
    core, suffix = split_vendor_name(name)
    if variation == "suffix_variant":
        return f"{core} {SUFFIX_EXPANSIONS[suffix]}"
    if variation == "typo":
        first_word, _, rest = core.partition(" ")
        return f"{_typo(rng, first_word)} {rest} {suffix}"
    if variation == "uppercase":
        return name.upper()
    raise ValueError(f"unknown name variation {variation!r}")


def _dissimilar_names(rng: np.random.Generator, count: int, existing_names: pd.Series) -> list[str]:
    """``count`` names whose prefix and industry words differ from each other and are
    not used together by any existing vendor.

    Existing names may be variants (upper case, spelled-out suffixes, typos), so a core
    counts as used when any existing name starts with it, ignoring case.
    """
    existing_lower = [name.lower() for name in existing_names]
    used_cores = {
        f"{prefix} {industry}"
        for prefix in VENDOR_NAME_PREFIXES
        for industry in VENDOR_NAME_INDUSTRIES
        if any(name.startswith(f"{prefix} {industry} ".lower()) for name in existing_lower)
    }
    prefixes = rng.permutation(len(VENDOR_NAME_PREFIXES))
    industries = rng.permutation(len(VENDOR_NAME_INDUSTRIES))
    names = []
    for prefix_index in prefixes:
        if len(names) == count:
            break
        for industry_index in industries:
            prefix = VENDOR_NAME_PREFIXES[int(prefix_index)]
            industry = VENDOR_NAME_INDUSTRIES[int(industry_index)]
            core = f"{prefix} {industry}"
            if core in used_cores:
                continue
            suffix = VENDOR_NAME_SUFFIXES[int(rng.integers(len(VENDOR_NAME_SUFFIXES)))]
            names.append(f"{core} {suffix}")
            used_cores.add(core)
            industries = industries[industries != industry_index]
            break
    if len(names) < count:
        raise InsufficientDataError(f"cannot create {count} vendor names with distinct words")
    return names


# --- Identifiers ----------------------------------------------------------------------


class _IdAllocator:
    """Hands out sequential IDs after the highest existing one."""

    def __init__(self, prefix: str, existing_ids: pd.Series) -> None:
        first = next_sequential_ids(prefix, existing_ids, 1)[0]
        self._prefix = prefix
        self._next = int(first[len(prefix) :])

    def next(self) -> str:
        if self._next >= 10**ID_WIDTH:
            raise ValueError(f"no {self._prefix} IDs left in {ID_WIDTH} digits")
        identifier = f"{self._prefix}{self._next:0{ID_WIDTH}d}"
        self._next += 1
        return identifier


class _UniqueDigits:
    """Draws new digit strings that collide with no existing or earlier value."""

    def __init__(self, rng: np.random.Generator, digits: int, used: set[str], prefix: str = ""):
        self._rng = rng
        self._digits = digits
        self._used = set(used)
        self._prefix = prefix

    def next(self) -> str:
        lowest = 10 ** (self._digits - 1) if not self._prefix else 0
        while True:
            number = int(self._rng.integers(lowest, 10**self._digits))
            value = f"{self._prefix}{number:0{self._digits}d}"
            if value not in self._used:
                self._used.add(value)
                return value


class _NewVendorInvoiceNumbers:
    """Invoice numbering for vendors that have no invoices yet, with an unused code."""

    def __init__(self, rng: np.random.Generator, invoices: pd.DataFrame) -> None:
        self._rng = rng
        self._used_codes = {
            match.group(1)
            for number in invoices["invoice_number"]
            if (match := INVOICE_NUMBER_PATTERN.fullmatch(number))
        }
        self._next: dict[str, tuple[str, int]] = {}

    def _new_code(self) -> str:
        capacity = len(string.ascii_uppercase) ** VENDOR_CODE_LETTERS
        if len(self._used_codes) >= capacity:
            raise InsufficientDataError("no unused invoice codes left for new vendors")
        while True:
            letters = self._rng.choice(list(string.ascii_uppercase), size=VENDOR_CODE_LETTERS)
            code = "".join(letters)
            if code not in self._used_codes:
                self._used_codes.add(code)
                return code

    def next(self, vendor_id: str) -> str:
        if vendor_id not in self._next:
            start = int(self._rng.integers(1, INVOICE_SEQUENCE_START_MAX))
            self._next[vendor_id] = (self._new_code(), start)
        code, number = self._next[vendor_id]
        self._next[vendor_id] = (code, number + 1)
        return f"{code}-{number:0{INVOICE_SEQUENCE_DIGITS}d}"


# --- Shared building blocks -----------------------------------------------------------


@dataclass
class _Builder:
    """Accumulates new vendors and transaction chains for one injection call."""

    rng: np.random.Generator
    vendors: pd.DataFrame
    purchase_orders: pd.DataFrame
    invoices: pd.DataFrame
    payments: pd.DataFrame
    employees: pd.DataFrame

    def __post_init__(self) -> None:
        self.vendor_ids = _IdAllocator(VENDOR_ID_PREFIX, self.vendors["vendor_id"])
        self.po_ids = _IdAllocator(PURCHASE_ORDER_ID_PREFIX, self.purchase_orders["po_id"])
        self.invoice_ids = _IdAllocator(INVOICE_ID_PREFIX, self.invoices["invoice_id"])
        self.payment_ids = _IdAllocator(PAYMENT_ID_PREFIX, self.payments["payment_id"])
        self.bank_accounts = _UniqueDigits(
            self.rng, BANK_ACCOUNT_DIGITS, set(self.vendors["bank_account"])
        )
        self.tax_ids = _UniqueDigits(
            self.rng, TAX_ID_DIGITS, set(self.vendors["tax_id"].dropna()), prefix=TAX_ID_PREFIX
        )
        self.invoice_numbers = _NewVendorInvoiceNumbers(self.rng, self.invoices)
        self.employee_ids = self.employees["employee_id"].to_numpy(dtype=object)
        self.existing_invoice_paise = np.round(
            self.invoices["amount"].to_numpy(dtype=np.float64) * 100
        ).astype(np.int64)
        self.po_period = _po_period(self.purchase_orders)
        self.new_vendors: list[dict[str, Any]] = []
        self.new_purchase_orders: list[dict[str, Any]] = []
        self.new_invoices: list[dict[str, Any]] = []
        self.new_payments: list[dict[str, Any]] = []

    def add_vendor(self, name: str, bank_account: str, tax_id: str) -> str:
        vendor_id = self.vendor_ids.next()
        self.new_vendors.append(
            {"vendor_id": vendor_id, "name": name, "bank_account": bank_account, "tax_id": tax_id}
        )
        return vendor_id

    def typical_invoice_amounts(self, count: int) -> list[int]:
        """Invoice amounts (paise) resampled from existing invoices, then jittered.

        The jitter stops new vendors from repeating existing amounts exactly, which would
        create accidental cross-vendor amount matches.
        """
        templates = self.rng.choice(self.existing_invoice_paise, size=count)
        jitter = self.rng.uniform(*AMOUNT_JITTER_RANGE, size=count)
        return [max(1, int(round(t * j))) for t, j in zip(templates, jitter, strict=True)]

    def add_chain(self, vendor_id: str, amount_paise: int, approver_id: str | None = None) -> str:
        """Add a reconciling PO -> invoice -> payment chain; returns the payment ID."""
        billed_fraction = self.rng.uniform(MIN_BILLED_FRACTION, MAX_BILLED_FRACTION)
        approved_paise = max(amount_paise, math.ceil(amount_paise / billed_fraction))
        purchase_order, invoice = _new_po_and_invoice(
            self.rng,
            po_id=self.po_ids.next(),
            invoice_id=self.invoice_ids.next(),
            invoice_number=self.invoice_numbers.next(vendor_id),
            vendor_id=vendor_id,
            approved_paise=approved_paise,
            invoice_paise=amount_paise,
            po_period=self.po_period,
        )
        paid_at = sample_payment_times(self.rng, np.array([invoice["invoice_date"]]))[0]
        if approver_id is None:
            creator_ids, approver_ids = pick_creators_and_approvers(self.rng, self.employee_ids, 1)
            creator_id, approver_id = creator_ids[0], approver_ids[0]
        else:
            others = self.employee_ids[self.employee_ids != approver_id]
            creator_id = others[int(self.rng.integers(others.size))]

        payment_id = self.payment_ids.next()
        self.new_purchase_orders.append(purchase_order)
        self.new_invoices.append(invoice)
        self.new_payments.append(
            _payment_row(
                payment_id=payment_id,
                invoice_id=invoice["invoice_id"],
                vendor_id=vendor_id,
                amount_paise=amount_paise,
                approver_id=approver_id,
                creator_id=creator_id,
                paid_at=paid_at,
            )
        )
        return payment_id

    def result(
        self, ground_truth_rows: list[dict[str, Any]], metadata: ScenarioMetadata
    ) -> RelationshipResult:
        new_vendors = pd.DataFrame(self.new_vendors, columns=list(VENDOR_DTYPES))
        combined_pos, combined_invoices, combined_payments = _combine_all(
            self.purchase_orders,
            self.invoices,
            self.payments,
            self.new_purchase_orders,
            self.new_invoices,
            self.new_payments,
        )
        return RelationshipResult(
            vendors=_combine(self.vendors, new_vendors, VENDOR_DTYPES),
            purchase_orders=combined_pos,
            invoices=combined_invoices,
            payments=combined_payments,
            ground_truth=_ground_truth_frame(ground_truth_rows),
            metadata=metadata,
        )


def _validate_relationship_inputs(
    vendors: pd.DataFrame,
    purchase_orders: pd.DataFrame,
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    employees: pd.DataFrame,
) -> None:
    require_table(vendors, "vendors", "vendor_id", ["vendor_id", "name", "bank_account"])
    _require_exact_columns(vendors, "vendors", list(VENDOR_DTYPES))
    _validate_inputs(purchase_orders, invoices, payments, employees)
    if purchase_orders.empty or invoices.empty:
        raise InsufficientDataError(
            "vendor relationship patterns need existing purchase orders and invoices to "
            "draw dates and amounts from"
        )


# --- Pattern A: shared bank account ---------------------------------------------------


def inject_shared_bank_account_groups(
    rng: np.random.Generator,
    vendors: pd.DataFrame,
    purchase_orders: pd.DataFrame,
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    employees: pd.DataFrame,
    group_count: int,
) -> RelationshipResult:
    """Add ``group_count`` groups of 2-3 new vendors that share one bank account.

    Vendors in a group have dissimilar names (different prefix and industry words, and
    no name core used by an existing vendor), distinct tax IDs, and a new bank account
    used by no other vendor. Each gets 3-5 ordinary transactions, and every payment in
    the group is approved by the same existing employee (the common approver).

    Ground truth per group: each vendor (``injected=True``) and the common approver
    (``injected=False``, existing record).

    Raises:
        TypeError: for a non-Generator ``rng``, non-int ``group_count`` or non-DataFrame
            tables.
        ValueError: for invalid tables or a negative ``group_count``.
        InsufficientDataError: if there are no purchase orders or invoices to draw from.
    """
    require_generator(rng)
    require_count("group_count", group_count)
    _validate_relationship_inputs(vendors, purchase_orders, invoices, payments, employees)
    builder = _Builder(rng, vendors, purchase_orders, invoices, payments, employees)

    low_vendors, high_vendors = VENDORS_PER_SHARED_ACCOUNT_RANGE
    low_tx, high_tx = TRANSACTIONS_PER_NEW_VENDOR_RANGE
    ground_truth_rows: list[dict[str, Any]] = []
    groups: dict[str, dict[str, Any]] = {}
    known_names = vendors["name"]
    for scenario_id in _scenario_ids(SHARED_BANK_ACCOUNT, group_count):
        size = int(rng.integers(low_vendors, high_vendors + 1))
        names = _dissimilar_names(rng, size, known_names)
        known_names = pd.concat([known_names, pd.Series(names)], ignore_index=True)
        bank_account = builder.bank_accounts.next()
        approver_id = builder.employee_ids[int(rng.integers(builder.employee_ids.size))]

        group_vendor_ids = []
        for name in names:
            vendor_id = builder.add_vendor(name, bank_account, builder.tax_ids.next())
            group_vendor_ids.append(vendor_id)
            for amount in builder.typical_invoice_amounts(int(rng.integers(low_tx, high_tx + 1))):
                builder.add_chain(vendor_id, amount, approver_id=approver_id)
            ground_truth_rows.append(
                _ground_truth_row(scenario_id, "vendor", vendor_id, SHARED_BANK_ACCOUNT, True)
            )
        ground_truth_rows.append(
            _ground_truth_row(scenario_id, "employee", approver_id, SHARED_BANK_ACCOUNT, False)
        )
        groups[scenario_id] = {
            "vendor_ids": group_vendor_ids,
            "bank_account": bank_account,
            "common_approver_id": approver_id,
        }

    return builder.result(
        ground_truth_rows,
        ScenarioMetadata(
            anomaly_type=SHARED_BANK_ACCOUNT,
            requested_count=group_count,
            injected_count=group_count,
            scenario_ids=tuple(groups),
            parameters={
                "groups": groups,
                "vendors_per_group_range": list(VENDORS_PER_SHARED_ACCOUNT_RANGE),
                "transactions_per_vendor_range": list(TRANSACTIONS_PER_NEW_VENDOR_RANGE),
            },
        ),
    )


# --- Pattern B: similar vendor names --------------------------------------------------


def inject_similar_vendor_names(
    rng: np.random.Generator,
    vendors: pd.DataFrame,
    purchase_orders: pd.DataFrame,
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    employees: pd.DataFrame,
    related_count: int,
    decoy_count: int,
) -> RelationshipResult:
    """Add look-alike vendors: ``related_count`` corroborated ones and ``decoy_count``
    unrelated ones.

    Each look-alike is a new vendor whose name is a variant of a distinct existing
    vendor's name (legal suffix spelled differently, a one-letter typo, or upper case).

    * Related look-alikes alternate between two corroborations:
      ``shared_tax_id`` (same tax ID as the original, own bank account) and
      ``mirrored_payments`` (own tax ID and bank account, but payments that repeat the
      amounts of the original vendor's payments, approved by the same employees).
    * Decoys get the same kind of name variant but their own tax ID, bank account and
      ordinary transactions: nothing beyond the name links them to the original.

    No look-alike shares a bank account with anyone, which keeps this pattern separate
    from the shared-bank-account pattern.

    Ground truth per related pair: the original vendor (``injected=False``) and the
    look-alike (``injected=True``). Decoys are not anomalies and appear only in
    ``metadata.parameters["negative_controls"]``.

    Raises:
        TypeError: for a non-Generator ``rng``, non-int counts or non-DataFrame tables.
        ValueError: for invalid tables or negative counts.
        InsufficientDataError: if there are fewer invoiced vendors than
            ``related_count + decoy_count``, or no purchase orders or invoices.
    """
    require_generator(rng)
    require_count("related_count", related_count)
    require_count("decoy_count", decoy_count)
    _validate_relationship_inputs(vendors, purchase_orders, invoices, payments, employees)

    eligible = sorted(set(invoices["vendor_id"]) & set(payments["vendor_id"]))
    needed = related_count + decoy_count
    if needed > len(eligible):
        raise InsufficientDataError(
            f"cannot create {needed} look-alike vendors: dataset has only {len(eligible)} "
            "vendors with invoices and payments to imitate"
        )
    builder = _Builder(rng, vendors, purchase_orders, invoices, payments, employees)
    originals = [eligible[int(i)] for i in rng.choice(len(eligible), size=needed, replace=False)]
    vendor_rows = vendors.set_index("vendor_id")
    low_tx, high_tx = TRANSACTIONS_PER_NEW_VENDOR_RANGE

    ground_truth_rows: list[dict[str, Any]] = []
    pairs: dict[str, dict[str, Any]] = {}
    negative_controls: list[dict[str, str]] = []
    scenario_ids = _scenario_ids(SIMILAR_VENDOR_NAME, related_count)
    for index, original_id in enumerate(originals):
        original = vendor_rows.loc[original_id]
        variation = NAME_VARIATIONS[int(rng.integers(len(NAME_VARIATIONS)))]
        name = vary_vendor_name(rng, original["name"], variation)
        transaction_count = int(rng.integers(low_tx, high_tx + 1))

        if index >= related_count:
            decoy_id = builder.add_vendor(
                name, builder.bank_accounts.next(), builder.tax_ids.next()
            )
            for amount in builder.typical_invoice_amounts(transaction_count):
                builder.add_chain(decoy_id, amount)
            negative_controls.append(
                {
                    "original_vendor_id": original_id,
                    "decoy_vendor_id": decoy_id,
                    "name_variation": variation,
                }
            )
            continue

        scenario_id = scenario_ids[index]
        corroboration = CORROBORATION_TYPES[index % len(CORROBORATION_TYPES)]
        if corroboration == SHARED_TAX_ID:
            lookalike_id = builder.add_vendor(
                name, builder.bank_accounts.next(), str(original["tax_id"])
            )
            for amount in builder.typical_invoice_amounts(transaction_count):
                builder.add_chain(lookalike_id, amount)
            mirrored: list[str] = []
        else:
            lookalike_id = builder.add_vendor(
                name, builder.bank_accounts.next(), builder.tax_ids.next()
            )
            original_payments = payments[payments["vendor_id"] == original_id]
            chosen = original_payments.iloc[
                np.sort(
                    rng.choice(
                        len(original_payments),
                        size=min(transaction_count, len(original_payments)),
                        replace=False,
                    )
                )
            ]
            mirrored = chosen["payment_id"].tolist()
            for amount, approver_id in zip(chosen["amount"], chosen["approver_id"], strict=True):
                builder.add_chain(lookalike_id, int(round(amount * 100)), approver_id=approver_id)

        ground_truth_rows.append(
            _ground_truth_row(scenario_id, "vendor", original_id, SIMILAR_VENDOR_NAME, False)
        )
        ground_truth_rows.append(
            _ground_truth_row(scenario_id, "vendor", lookalike_id, SIMILAR_VENDOR_NAME, True)
        )
        pairs[scenario_id] = {
            "original_vendor_id": original_id,
            "lookalike_vendor_id": lookalike_id,
            "name_variation": variation,
            "corroboration": corroboration,
            "mirrored_payment_ids": mirrored,
        }

    return builder.result(
        ground_truth_rows,
        ScenarioMetadata(
            anomaly_type=SIMILAR_VENDOR_NAME,
            requested_count=related_count,
            injected_count=related_count,
            scenario_ids=scenario_ids,
            parameters={
                "pairs": pairs,
                "negative_controls": negative_controls,
                "corroboration_types": list(CORROBORATION_TYPES),
            },
        ),
    )
