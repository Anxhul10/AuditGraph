import ast
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.graph import matching
from src.graph.matching import (
    CONFIDENCE_WEIGHTS,
    DEFAULT_NAME_THRESHOLD,
    IdentifierType,
    NameMatchStatus,
    comparison_name,
    find_vendor_matches,
    name_similarity,
    normalize_identifier,
)


def vendor(
    vendor_id: str, name: Any, bank_account: Any = None, tax_id: Any = None
) -> dict[str, Any]:
    return {"vendor_id": vendor_id, "name": name, "bank_account": bank_account, "tax_id": tax_id}


def frame(*vendors: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(list(vendors), columns=["vendor_id", "name", "bank_account", "tax_id"])


def payments(*rows: tuple[str, float]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["vendor_id", "amount"])


def pair(match: Any) -> tuple[str, str]:
    return match.vendor_id_a, match.vendor_id_b


# --- Helpers --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1234 5678 9012", "123456789012"),
        ("1234-5678-9012", "123456789012"),
        ("tin.001/22", "TIN00122"),
        ("  abc123  ", "ABC123"),
        (None, None),
        (np.nan, None),
        (pd.NA, None),
        ("", None),
        ("  - / ", None),
    ],
    ids=repr,
)
def test_identifiers_are_normalized_and_empty_ones_dropped(value: Any, expected: Any) -> None:
    assert normalize_identifier(value) == expected


def test_non_text_identifiers_are_rejected() -> None:
    with pytest.raises(TypeError, match="identifier must be text"):
        normalize_identifier(123456789012)


def test_comparison_name_ignores_legal_form_words_only() -> None:
    assert comparison_name("Deccan Polymers Pvt. Ltd.") == "deccan polymers"
    assert comparison_name("Deccan Polymers Private Limited") == "deccan polymers"
    assert comparison_name("Deccan Polymers Traders") == "deccan polymers traders"
    assert comparison_name("Ltd & Co") == "and"
    assert comparison_name("Ltd Co") == "ltd co"
    assert comparison_name(None) is None


def test_name_similarity_uses_normalized_names() -> None:
    assert name_similarity("Deccan Polymers Pvt Ltd", "DECCAN POLYMERS PRIVATE LIMITED") == 100.0
    assert name_similarity("Polymers Deccan", "Deccan Polymers") == 100.0
    assert name_similarity("Apex Steel", None) == 0.0
    assert name_similarity("Apex Steel", "Zenith Logistics") < 50


# --- Exact identifier matches ---------------------------------------------------------


def test_shared_bank_account_is_an_exact_identifier_match() -> None:
    vendors = frame(
        vendor("V2", "Zenith Logistics", "1111-2222-3333", "TIN-B"),
        vendor("V1", "Apex Steel", "111122223333", "TIN-A"),
    )

    result = find_vendor_matches(vendors)

    (match,) = result.identifier_matches
    assert pair(match) == ("V1", "V2")
    assert match.identifier_type is IdentifierType.BANK_ACCOUNT
    assert match.identifier_value == "111122223333"
    assert (match.name_a, match.name_b) == ("Apex Steel", "Zenith Logistics")
    assert match.confidence == 1.0
    assert match.reasons[0] == "same bank_account 111122223333"
    assert "risk indicator" in match.reasons[1]
    assert result.name_matches == ()


def test_shared_tax_id_is_reported_per_identifier_type() -> None:
    vendors = frame(
        vendor("V1", "Apex Steel", "111", "TIN-001"),
        vendor("V2", "Apex Steel Works", "222", "tin 001"),
    )

    (match,) = find_vendor_matches(vendors).identifier_matches

    assert match.identifier_type is IdentifierType.TAX_ID
    assert match.identifier_value == "TIN001"
    assert len(match.reasons) == 1


def test_every_pair_sharing_an_identifier_is_listed() -> None:
    vendors = frame(
        vendor("V1", "Apex Steel", "999"),
        vendor("V2", "Zenith Logistics", "999"),
        vendor("V3", "Lotus Agro", "999"),
    )

    matches = find_vendor_matches(vendors).identifier_matches

    assert [pair(m) for m in matches] == [("V1", "V2"), ("V1", "V3"), ("V2", "V3")]


def test_missing_identifiers_never_match_each_other() -> None:
    vendors = frame(
        vendor("V1", "Apex Steel", None, None),
        vendor("V2", "Zenith Logistics", "", np.nan),
    )

    assert find_vendor_matches(vendors).identifier_matches == ()


# --- Fuzzy name matches ---------------------------------------------------------------


def test_similar_name_alone_needs_review() -> None:
    vendors = frame(
        vendor("V1", "Deccan Polymers Pvt Ltd", "111"),
        vendor("V2", "Decan Polymers Pvt Ltd", "222"),
    )

    result = find_vendor_matches(vendors)

    (match,) = result.name_matches
    assert pair(match) == ("V1", "V2")
    assert match.status is NameMatchStatus.NEEDS_REVIEW
    assert match.requires_review
    assert match.similarity >= DEFAULT_NAME_THRESHOLD
    assert match.confidence == round(match.similarity / 100 * 0.6, 4)
    assert (match.name_a, match.name_b) == ("Deccan Polymers Pvt Ltd", "Decan Polymers Pvt Ltd")
    assert match.normalized_name_a == "deccan polymers pvt ltd"
    assert match.corroborating_evidence == () and match.conflicting_evidence == ()
    assert result.identifier_matches == ()


def test_similar_name_with_shared_tax_id_is_corroborated_and_listed_in_both_places() -> None:
    vendors = frame(
        vendor("V1", "Deccan Polymers Pvt Ltd", "111", "TIN-7"),
        vendor("V2", "DECCAN POLYMERS PRIVATE LIMITED", "222", "TIN-7"),
    )

    result = find_vendor_matches(vendors)

    (name_match,) = result.name_matches
    (identifier_match,) = result.identifier_matches
    assert name_match.status is NameMatchStatus.CORROBORATED
    assert not name_match.requires_review
    assert name_match.corroborating_evidence == ("same tax_id TIN7",)
    assert name_match.confidence == 1.0
    assert identifier_match.identifier_type is IdentifierType.TAX_ID


def test_identical_payment_amounts_corroborate_only_from_two_upwards() -> None:
    vendors = frame(
        vendor("V1", "Lotus Agro Traders", "111"), vendor("V2", "Lotus Agro Trader", "222")
    )
    one_shared = payments(("V1", 5000.0), ("V2", 5000.0), ("V2", 70.0))
    two_shared = payments(("V1", 5000.0), ("V1", 1234.5), ("V2", 5000.0), ("V2", 1234.50))

    (weak,) = find_vendor_matches(vendors, one_shared).name_matches
    (strong,) = find_vendor_matches(vendors, two_shared).name_matches

    assert weak.status is NameMatchStatus.NEEDS_REVIEW
    assert strong.status is NameMatchStatus.CORROBORATED
    assert strong.corroborating_evidence == ("2 identical payment amounts (e.g. 1234.50, 5000.00)",)


# --- Conflicts ------------------------------------------------------------------------


def test_similar_names_with_different_tax_ids_conflict() -> None:
    vendors = frame(
        vendor("V1", "Indus Infotech Enterprises", "111", "TIN-1"),
        vendor("V2", "Inus Infotech Enterprises", "222", "TIN-2"),
    )

    (match,) = find_vendor_matches(vendors).name_matches

    assert match.status is NameMatchStatus.CONFLICTING
    assert match.requires_review
    assert match.conflicting_evidence == ("different tax_id (TIN1 vs TIN2)",)
    assert match.confidence == round(match.similarity / 100 * 0.4, 4)


def test_supporting_and_contradicting_evidence_together_is_mixed() -> None:
    vendors = frame(
        vendor("V1", "Indus Infotech Enterprises", "111", "TIN-1"),
        vendor("V2", "INDUS INFOTECH ENTERPRISES", "222", "TIN-2"),
    )
    paid = payments(("V1", 100.0), ("V1", 200.0), ("V2", 100.0), ("V2", 200.0))

    (match,) = find_vendor_matches(vendors, paid).name_matches

    assert match.status is NameMatchStatus.MIXED
    assert match.requires_review
    assert match.corroborating_evidence and match.conflicting_evidence
    assert match.confidence == 0.7


def test_one_missing_tax_id_is_not_a_conflict() -> None:
    vendors = frame(
        vendor("V1", "Indus Infotech Enterprises", "111", "TIN-1"),
        vendor("V2", "Indus Infotech Enterprise", "222", None),
    )

    (match,) = find_vendor_matches(vendors).name_matches

    assert match.status is NameMatchStatus.NEEDS_REVIEW


def test_confidence_orders_corroborated_above_review_above_conflicting() -> None:
    weights = CONFIDENCE_WEIGHTS

    assert (
        weights[NameMatchStatus.CORROBORATED]
        > weights[NameMatchStatus.MIXED]
        > weights[NameMatchStatus.NEEDS_REVIEW]
        > weights[NameMatchStatus.CONFLICTING]
    )


# --- Unrelated vendors and no merging -------------------------------------------------


def test_unrelated_vendors_produce_no_matches() -> None:
    vendors = frame(
        vendor("V1", "Apex Steel Pvt Ltd", "111", "TIN-1"),
        vendor("V2", "Zenith Logistics LLP", "222", "TIN-2"),
        vendor("V3", "Lotus Agro Traders", "333", "TIN-3"),
    )

    result = find_vendor_matches(vendors, payments(("V1", 10.0), ("V2", 20.0)))

    assert result.identifier_matches == ()
    assert result.name_matches == ()


def test_name_matches_are_candidates_only_and_never_merge_vendors() -> None:
    vendors = frame(
        vendor("V1", "Apex Steel", "111"),
        vendor("V2", "APEX STEEL", "222"),
        vendor("V3", "Apex  Steel.", "333"),
    )
    snapshot = vendors.copy(deep=True)

    result = find_vendor_matches(vendors)

    assert [pair(m) for m in result.name_matches] == [("V1", "V2"), ("V1", "V3"), ("V2", "V3")]
    assert all(m.status is NameMatchStatus.NEEDS_REVIEW for m in result.name_matches)
    pd.testing.assert_frame_equal(vendors, snapshot)
    fields = {f.name for f in dataclasses.fields(result)}
    assert fields == {"identifier_matches", "name_matches"}


def test_vendors_without_names_are_skipped_for_name_matching() -> None:
    vendors = frame(
        vendor("V1", None, "111"), vendor("V2", "   ", "111"), vendor("V3", "Apex", "333")
    )

    result = find_vendor_matches(vendors)

    assert result.name_matches == ()
    assert [pair(m) for m in result.identifier_matches] == [("V1", "V2")]
    assert (result.identifier_matches[0].name_a, result.identifier_matches[0].name_b) == (
        None,
        "   ",
    )


def test_threshold_controls_which_names_are_candidates() -> None:
    vendors = frame(vendor("V1", "Apex Steel Works", "1"), vendor("V2", "Apex Steel Wares", "2"))

    assert find_vendor_matches(vendors, name_threshold=80).name_matches
    assert find_vendor_matches(vendors, name_threshold=99).name_matches == ()


def test_name_matches_are_sorted_by_confidence() -> None:
    vendors = frame(
        vendor("V1", "Lotus Agro", "1", "TIN-1"),
        vendor("V2", "Lotus Agro", "2", "TIN-1"),
        vendor("V3", "Zenith Tools", "3", "TIN-3"),
        vendor("V4", "Zenith Tool", "4", "TIN-4"),
    )

    matches = find_vendor_matches(vendors).name_matches

    assert [m.status for m in matches] == [
        NameMatchStatus.CORROBORATED,
        NameMatchStatus.CONFLICTING,
    ]
    assert matches[0].confidence > matches[1].confidence


def test_output_is_deterministic_and_independent_of_row_order() -> None:
    rows = [
        vendor("V1", "Lotus Agro", "1", "TIN-1"),
        vendor("V2", "Lotus Agro.", "1", "TIN-2"),
        vendor("V3", "Zenith Tools", "3"),
    ]

    assert find_vendor_matches(frame(*rows)) == find_vendor_matches(frame(*reversed(rows)))


# --- Invalid input --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("vendors", "error", "message"),
    [
        ([], TypeError, "pandas DataFrame"),
        (pd.DataFrame({"vendor_id": ["V1"], "name": ["A"]}), ValueError, "bank_account"),
        (frame(vendor("V1", "A"), vendor("V1", "B")), ValueError, "duplicate vendor_id"),
        (frame(vendor(None, "A")), ValueError, "missing vendor_id"),
        (frame(vendor("V1", "A", 12345)), TypeError, "identifier must be text"),
    ],
    ids=["not-a-frame", "missing-columns", "duplicate-id", "null-id", "numeric-identifier"],
)
def test_invalid_vendor_tables_are_rejected(vendors: Any, error: type, message: str) -> None:
    with pytest.raises(error, match=message):
        find_vendor_matches(vendors)


@pytest.mark.parametrize(
    ("paid", "error", "message"),
    [
        ({"V1": 1.0}, TypeError, "pandas DataFrame"),
        (pd.DataFrame({"vendor_id": ["V1"]}), ValueError, "amount"),
        (payments(("V1", float("nan"))), ValueError, "missing vendor_id or amount"),
    ],
    ids=["not-a-frame", "missing-amount", "null-amount"],
)
def test_invalid_payments_are_rejected(paid: Any, error: type, message: str) -> None:
    with pytest.raises(error, match=message):
        find_vendor_matches(frame(vendor("V1", "A")), paid)


@pytest.mark.parametrize("threshold", [-1, 100.5])
def test_threshold_must_be_a_percentage(threshold: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 100"):
        find_vendor_matches(frame(vendor("V1", "A")), name_threshold=threshold)


def test_name_match_requires_named_vendors() -> None:
    nameless = matching._Vendor("V1", None, None, {})
    named = matching._Vendor("V2", "Apex", "apex", {})

    with pytest.raises(ValueError, match="vendors that have names"):
        matching._name_match(nameless, named, 95.0, {})


def test_matching_module_depends_on_no_generator_or_evaluation_code() -> None:
    tree = ast.parse(Path(matching.__file__).read_text(encoding="utf-8"))
    imported = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }

    assert not {name for name in imported if name.startswith(("src.generate", "src.evaluation"))}


def test_typo_that_changes_word_order_is_still_a_candidate() -> None:
    """token_sort_ratio alone scores this pair 78; the in-order ratio keeps it a candidate."""
    assert name_similarity("Indus Infotech Enterprises", "Inus Infotech Enterprises") >= 95


def test_reordered_words_are_still_a_candidate() -> None:
    assert name_similarity("Infotech Indus Enterprises", "Indus Infotech Enterprises") == 100.0
