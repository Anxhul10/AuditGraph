"""Vendor entity-resolution candidates: exact identifier links and fuzzy name matches.

The two kinds of evidence are kept apart and returned as different result types:

* ``IdentifierMatch`` - two vendors share an exact bank-account or tax identifier (after
  normalising spaces, hyphens and case; empty identifiers never match). Confidence 1.0
  means the *identifier* is certainly shared, not that the vendors are one entity: a
  bank account shared by vendors with unrelated names is a risk pattern in its own right.
* ``NameMatch`` - two vendors whose names are similar according to RapidFuzz
  (the higher of ``ratio`` and ``token_sort_ratio`` on normalized names, ignoring
  legal-form words such as "Pvt", "Ltd", "Limited"). A similar name alone is never
  treated as the same vendor:

  - ``corroborated``: the pair also shares a tax ID or bank account, or at least two
    identical payment amounts (when payments are supplied), and nothing contradicts it;
  - ``mixed``: corroborating evidence exists, but so does a contradiction;
  - ``conflicting``: both vendors have tax IDs and they differ, with no corroboration;
  - ``needs_review``: similar name and nothing else.

  Only ``corroborated`` matches skip the human-review flag; none is merged.

Name-match confidence is ``similarity x weight`` with fixed weights (1.0 corroborated,
0.7 mixed, 0.6 needs review, 0.4 conflicting). It orders candidates for review; it is a heuristic,
not a calibrated probability.

Every match keeps both vendor IDs, both original names and the identifier values or
reasons that produced it. This module never merges records and never reads ground truth.
"""

import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from itertools import combinations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from src.graph.resolution import normalize_vendor_name

# Chosen on development seeds 101-103: the highest value that still found every injected
# look-alike (one scored 89.7). Not tuned on test seeds.
DEFAULT_NAME_THRESHOLD = 88.0
MIN_SHARED_PAYMENT_AMOUNTS = 2
# Legal-form words ignored when comparing names (kept in the normalized name itself).
LEGAL_FORM_WORDS: frozenset[str] = frozenset(
    {"pvt", "private", "ltd", "limited", "llp", "co", "company", "inc", "corp", "corporation"}
)
DISSIMILAR_NAME_SCORE = 60.0
IDENTIFIER_SEPARATORS = re.compile(r"[\s\-/.]+")


class IdentifierType(StrEnum):
    BANK_ACCOUNT = "bank_account"
    TAX_ID = "tax_id"


class NameMatchStatus(StrEnum):
    CORROBORATED = "corroborated"
    MIXED = "mixed"
    NEEDS_REVIEW = "needs_review"
    CONFLICTING = "conflicting"


CONFIDENCE_WEIGHTS: dict[NameMatchStatus, float] = {
    NameMatchStatus.CORROBORATED: 1.0,
    NameMatchStatus.MIXED: 0.7,
    NameMatchStatus.NEEDS_REVIEW: 0.6,
    NameMatchStatus.CONFLICTING: 0.4,
}


@dataclass(frozen=True)
class IdentifierMatch:
    vendor_id_a: str
    vendor_id_b: str
    identifier_type: IdentifierType
    identifier_value: str
    name_a: str | None
    name_b: str | None
    name_similarity: float
    confidence: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class NameMatch:
    vendor_id_a: str
    vendor_id_b: str
    name_a: str
    name_b: str
    normalized_name_a: str
    normalized_name_b: str
    similarity: float
    status: NameMatchStatus
    confidence: float
    corroborating_evidence: tuple[str, ...]
    conflicting_evidence: tuple[str, ...]

    @property
    def requires_review(self) -> bool:
        return self.status is not NameMatchStatus.CORROBORATED


@dataclass(frozen=True)
class VendorMatchResult:
    identifier_matches: tuple[IdentifierMatch, ...]
    name_matches: tuple[NameMatch, ...]


@dataclass(frozen=True)
class _Vendor:
    vendor_id: str
    name: str | None
    comparison_name: str | None
    identifiers: dict[IdentifierType, str]


# --- Normalisation helpers ------------------------------------------------------------


def normalize_identifier(value: object) -> str | None:
    """Upper-cased identifier without spaces, hyphens, slashes or dots; None if empty."""
    if value is None or value is pd.NA or (isinstance(value, float) and value != value):
        return None
    if not isinstance(value, str):
        raise TypeError(f"identifier must be text, got {type(value).__name__}")
    cleaned = IDENTIFIER_SEPARATORS.sub("", value).upper()
    return cleaned or None


def comparison_name(name: object) -> str | None:
    """Normalized name without legal-form words, used only for similarity scoring."""
    normalized = normalize_vendor_name(name)
    if normalized is None:
        return None
    words = [word for word in normalized.split() if word not in LEGAL_FORM_WORDS]
    return " ".join(words) or normalized


def name_similarity(name_a: object, name_b: object) -> float:
    """RapidFuzz token-sort similarity (0-100) of two names; 0.0 if either is missing."""
    a, b = comparison_name(name_a), comparison_name(name_b)
    if a is None or b is None:
        return 0.0
    return float(max(fuzz.ratio(a, b), fuzz.token_sort_ratio(a, b)))


# --- Input checks ---------------------------------------------------------------------


def _vendor_records(vendors: pd.DataFrame) -> list[_Vendor]:
    if not isinstance(vendors, pd.DataFrame):
        raise TypeError(f"vendors must be a pandas DataFrame, got {type(vendors).__name__}")
    required = ["vendor_id", "name", "bank_account", "tax_id"]
    missing = [column for column in required if column not in vendors.columns]
    if missing:
        raise ValueError(f"vendors is missing required columns: {missing}")
    if vendors["vendor_id"].isna().any():
        raise ValueError("vendors has missing vendor_id values")
    if vendors["vendor_id"].duplicated().any():
        raise ValueError("vendors contains duplicate vendor_id values")

    records = []
    for row in vendors.itertuples(index=False):
        identifiers = {
            identifier_type: value
            for identifier_type, value in (
                (IdentifierType.BANK_ACCOUNT, normalize_identifier(row.bank_account)),
                (IdentifierType.TAX_ID, normalize_identifier(row.tax_id)),
            )
            if value is not None
        }
        name = None if pd.isna(row.name) else row.name
        records.append(_Vendor(str(row.vendor_id), name, comparison_name(name), identifiers))
    return sorted(records, key=lambda vendor: vendor.vendor_id)


def _payment_amounts(payments: pd.DataFrame | None) -> dict[str, set[Decimal]]:
    if payments is None:
        return {}
    if not isinstance(payments, pd.DataFrame):
        raise TypeError(f"payments must be a pandas DataFrame, got {type(payments).__name__}")
    missing = [column for column in ("vendor_id", "amount") if column not in payments.columns]
    if missing:
        raise ValueError(f"payments is missing required columns: {missing}")
    amounts: dict[str, set[Decimal]] = defaultdict(set)
    for vendor_id, amount in zip(payments["vendor_id"], payments["amount"], strict=True):
        if pd.isna(vendor_id) or pd.isna(amount):
            raise ValueError("payments has missing vendor_id or amount values")
        amounts[str(vendor_id)].add(Decimal(f"{float(amount):.2f}"))
    return amounts


# --- Exact identifier matches ---------------------------------------------------------


def _identifier_matches(vendors: list[_Vendor]) -> list[IdentifierMatch]:
    by_value: dict[tuple[IdentifierType, str], list[_Vendor]] = defaultdict(list)
    for vendor in vendors:
        for identifier_type, value in vendor.identifiers.items():
            by_value[(identifier_type, value)].append(vendor)

    matches = []
    for (identifier_type, value), sharing in sorted(by_value.items()):
        for a, b in combinations(sharing, 2):
            similarity = name_similarity(a.name, b.name)
            reasons = [f"same {identifier_type.value} {value}"]
            if a.name is not None and b.name is not None and similarity < DISSIMILAR_NAME_SCORE:
                reasons.append(
                    f"names differ (similarity {similarity:.1f}): a shared identifier "
                    "across unrelated names is a risk indicator, not a duplicate"
                )
            matches.append(
                IdentifierMatch(
                    vendor_id_a=a.vendor_id,
                    vendor_id_b=b.vendor_id,
                    identifier_type=identifier_type,
                    identifier_value=value,
                    name_a=a.name,
                    name_b=b.name,
                    name_similarity=similarity,
                    confidence=1.0,
                    reasons=tuple(reasons),
                )
            )
    return matches


# --- Fuzzy name matches ---------------------------------------------------------------


def _name_match(
    a: _Vendor, b: _Vendor, similarity: float, amounts: dict[str, set[Decimal]]
) -> NameMatch:
    corroborating, conflicting = [], []
    for identifier_type in IdentifierType:
        value_a, value_b = a.identifiers.get(identifier_type), b.identifiers.get(identifier_type)
        if value_a is not None and value_a == value_b:
            corroborating.append(f"same {identifier_type.value} {value_a}")
    tax_a, tax_b = (
        a.identifiers.get(IdentifierType.TAX_ID),
        b.identifiers.get(IdentifierType.TAX_ID),
    )
    if tax_a is not None and tax_b is not None and tax_a != tax_b:
        conflicting.append(f"different tax_id ({tax_a} vs {tax_b})")
    shared_amounts = amounts.get(a.vendor_id, set()) & amounts.get(b.vendor_id, set())
    if len(shared_amounts) >= MIN_SHARED_PAYMENT_AMOUNTS:
        examples = ", ".join(str(amount) for amount in sorted(shared_amounts)[:3])
        corroborating.append(f"{len(shared_amounts)} identical payment amounts (e.g. {examples})")

    if conflicting and corroborating:
        status = NameMatchStatus.MIXED
    elif conflicting:
        status = NameMatchStatus.CONFLICTING
    elif corroborating:
        status = NameMatchStatus.CORROBORATED
    else:
        status = NameMatchStatus.NEEDS_REVIEW
    if a.name is None or b.name is None:
        raise ValueError("name matches can only be built for vendors that have names")
    return NameMatch(
        vendor_id_a=a.vendor_id,
        vendor_id_b=b.vendor_id,
        name_a=a.name,
        name_b=b.name,
        normalized_name_a=normalize_vendor_name(a.name) or "",
        normalized_name_b=normalize_vendor_name(b.name) or "",
        similarity=similarity,
        status=status,
        confidence=round(similarity / 100 * CONFIDENCE_WEIGHTS[status], 4),
        corroborating_evidence=tuple(corroborating),
        conflicting_evidence=tuple(conflicting),
    )


def _name_matches(
    vendors: list[_Vendor], amounts: dict[str, set[Decimal]], threshold: float
) -> list[NameMatch]:
    named = [vendor for vendor in vendors if vendor.comparison_name is not None]
    if len(named) < 2:
        return []
    names = [vendor.comparison_name for vendor in named]
    # ratio catches typos in place; token_sort_ratio catches reordered words. Sorting alone
    # can separate a typo'd word from its original (e.g. "indus" vs "inus" around
    # "infotech"), so the higher of the two scores is used.
    scores = np.maximum(
        process.cdist(names, names, scorer=fuzz.ratio, score_cutoff=threshold),
        process.cdist(names, names, scorer=fuzz.token_sort_ratio, score_cutoff=threshold),
    )
    matches = []
    for i, j in zip(*scores.nonzero(), strict=True):
        if i < j:
            matches.append(_name_match(named[i], named[j], float(scores[i, j]), amounts))
    return sorted(matches, key=lambda m: (-m.confidence, m.vendor_id_a, m.vendor_id_b))


def find_vendor_matches(
    vendors: pd.DataFrame,
    payments: pd.DataFrame | None = None,
    name_threshold: float = DEFAULT_NAME_THRESHOLD,
) -> VendorMatchResult:
    """Exact identifier links and fuzzy name candidates between vendors.

    ``payments`` (``vendor_id``, ``amount``) is optional; when given, identical payment
    amounts can corroborate a name match. Nothing is merged.

    Raises:
        TypeError: for non-DataFrame inputs or non-text identifiers or names.
        ValueError: for missing columns, missing or repeated vendor IDs, missing payment
            values, or a threshold outside 0-100.
    """
    if not 0 <= name_threshold <= 100:
        raise ValueError(f"name_threshold must be between 0 and 100, got {name_threshold}")
    records = _vendor_records(vendors)
    amounts = _payment_amounts(payments)
    return VendorMatchResult(
        identifier_matches=tuple(_identifier_matches(records)),
        name_matches=tuple(_name_matches(records, amounts, name_threshold)),
    )
