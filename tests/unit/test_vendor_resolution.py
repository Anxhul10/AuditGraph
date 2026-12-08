import ast
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.graph import resolution
from src.graph.resolution import (
    NORMALIZED_VENDOR_COLUMNS,
    normalize_vendor_name,
    normalize_vendors,
)

# --- Case and whitespace --------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Deccan Polymers", "deccan polymers"),
        ("DECCAN POLYMERS", "deccan polymers"),
        ("dEcCaN pOlYmErS", "deccan polymers"),
        ("Straße Tools", "strasse tools"),
    ],
)
def test_case_is_normalized(name: str, expected: str) -> None:
    assert normalize_vendor_name(name) == expected


@pytest.mark.parametrize(
    "name",
    [
        "  Deccan Polymers  ",
        "Deccan    Polymers",
        "Deccan\tPolymers",
        "Deccan\nPolymers",
        "Deccan Polymers",
        "　Deccan Polymers\r\n",
    ],
    ids=["outer", "repeated", "tab", "newline", "no-break-space", "unicode-spaces"],
)
def test_whitespace_is_collapsed_and_trimmed(name: str) -> None:
    assert normalize_vendor_name(name) == "deccan polymers"


# --- Punctuation and symbols ----------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Apex Traders Pvt. Ltd.", "apex traders pvt ltd"),
        ("Apex L.L.P.", "apex llp"),
        ("Patel's Traders", "patels traders"),
        ("Patel’s Traders", "patels traders"),
        ("Apex & Co", "apex and co"),
        ("Apex&Co", "apex and co"),
        ("Apex-Steel/Works", "apex steel works"),
        ("Apex, Steel (Pune)", "apex steel pune"),
        ("Apex Steel™", "apex steel"),
        ("Apex @ Steel #1", "apex steel 1"),
        ("Apex — Steel", "apex steel"),
    ],
)
def test_punctuation_is_removed_or_turned_into_spaces(name: str, expected: str) -> None:
    assert normalize_vendor_name(name) == expected


def test_digits_are_kept() -> None:
    assert normalize_vendor_name("Unit 42 Logistics 2025") == "unit 42 logistics 2025"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Café Infotech", "cafe infotech"),
        ("Ömer Ünal Traders", "omer unal traders"),
        ("Ｆｕｌｌ Ｗｉｄｔｈ", "full width"),
    ],
    ids=["accent", "umlaut", "full-width"],
)
def test_unicode_variants_are_folded(name: str, expected: str) -> None:
    assert normalize_vendor_name(name) == expected


def test_legal_form_words_are_kept() -> None:
    assert normalize_vendor_name("Apex Private Limited") == "apex private limited"
    assert normalize_vendor_name("Apex Pvt Ltd") != normalize_vendor_name("Apex Private Limited")


def test_normalization_is_idempotent() -> None:
    for name in ("  Apex & Co., L.L.P. ", "Café—Ünal's Ｔｏｏｌｓ", "A-1/B"):
        once = normalize_vendor_name(name)
        assert normalize_vendor_name(once) == once


def test_different_names_stay_different() -> None:
    assert normalize_vendor_name("Apex Steel") != normalize_vendor_name("Apex Steels")
    assert normalize_vendor_name("Apex Steel 1") != normalize_vendor_name("Apex Steel 2")


# --- Null and empty values ------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [None, np.nan, float("nan"), pd.NA, pd.NaT, "", "   ", "\t\n", "!!!", "...", "-/-", "''"],
    ids=repr,
)
def test_missing_or_empty_names_normalize_to_none(value: Any) -> None:
    assert normalize_vendor_name(value) is None


@pytest.mark.parametrize("value", [123, 4.5, True, ["Apex"], b"Apex"], ids=repr)
def test_non_text_names_are_rejected(value: Any) -> None:
    with pytest.raises(TypeError, match="vendor name must be text"):
        normalize_vendor_name(value)


# --- Vendor tables --------------------------------------------------------------------


def vendors(names: list[Any], ids: list[str] | None = None) -> pd.DataFrame:
    vendor_ids = ids or [f"V{n:06d}" for n in range(1, len(names) + 1)]
    return pd.DataFrame(
        {
            "vendor_id": vendor_ids,
            "name": pd.Series(names, dtype="str"),
            "bank_account": "111111111111",
            "tax_id": None,
        }
    )


def test_output_has_one_row_per_vendor_in_input_order() -> None:
    result = normalize_vendors(vendors(["Apex Ltd", "Zenith Tools", "Lotus Agro"]))

    assert list(result.columns) == list(NORMALIZED_VENDOR_COLUMNS)
    assert result["vendor_id"].tolist() == ["V000001", "V000002", "V000003"]
    assert result["normalized_name"].tolist() == ["apex ltd", "zenith tools", "lotus agro"]


def test_vendors_with_the_same_key_are_not_merged() -> None:
    result = normalize_vendors(vendors(["Apex Ltd", "APEX LTD.", "  apex   ltd "]))

    assert len(result) == 3
    assert result["vendor_id"].is_unique
    assert result["normalized_name"].nunique() == 1


def test_original_names_are_preserved_exactly() -> None:
    names = ["  Apex   Ltd. ", "Café & Co", "PATEL’S"]

    result = normalize_vendors(vendors(names))

    assert result["name"].tolist() == names


def test_missing_names_give_missing_keys_not_text() -> None:
    result = normalize_vendors(vendors(["Apex Ltd", None, "   ", "!!!"]))

    assert result["normalized_name"].isna().tolist() == [False, True, True, True]
    assert "None" not in result["normalized_name"].dropna().tolist()
    assert "" not in result["normalized_name"].dropna().tolist()
    assert pd.api.types.is_string_dtype(result["normalized_name"])


def test_input_table_is_not_modified() -> None:
    table = vendors(["Apex Ltd", "APEX LTD."])
    snapshot = table.copy(deep=True)

    normalize_vendors(table)

    pd.testing.assert_frame_equal(table, snapshot)


def test_non_default_index_is_reset() -> None:
    table = vendors(["Apex Ltd", "Zenith Tools"])
    table.index = [40, 7]

    result = normalize_vendors(table)

    assert list(result.index) == [0, 1]
    assert result["vendor_id"].tolist() == ["V000001", "V000002"]


def test_empty_vendor_table_gives_empty_result() -> None:
    result = normalize_vendors(vendors([]))

    assert result.empty
    assert list(result.columns) == list(NORMALIZED_VENDOR_COLUMNS)


@pytest.mark.parametrize(
    ("table", "error", "message"),
    [
        ([{"vendor_id": "V1"}], TypeError, "pandas DataFrame"),
        (pd.DataFrame({"vendor_id": ["V1"]}), ValueError, r"missing required columns: \['name'\]"),
        (pd.DataFrame({"name": ["Apex"]}), ValueError, "'vendor_id'"),
        (
            pd.DataFrame({"vendor_id": ["V1", None], "name": ["A", "B"]}),
            ValueError,
            "missing vendor_id",
        ),
        (
            pd.DataFrame({"vendor_id": ["V1", "V1"], "name": ["A", "B"]}),
            ValueError,
            "duplicate vendor_id",
        ),
        (pd.DataFrame({"vendor_id": ["V1"], "name": [42]}), TypeError, "must be text"),
    ],
    ids=["not-a-frame", "no-name", "no-id", "null-id", "duplicate-id", "numeric-name"],
)
def test_invalid_vendor_tables_are_rejected(table: Any, error: type, message: str) -> None:
    with pytest.raises(error, match=message):
        normalize_vendors(table)


def test_generated_look_alike_names_share_a_key_but_stay_separate() -> None:
    table = vendors(
        ["Everest Facility Services Enterprises", "EVEREST FACILITY SERVICES ENTERPRISES"]
    )

    result = normalize_vendors(table)

    assert result.loc[0, "normalized_name"] == result.loc[1, "normalized_name"]
    assert result.loc[0, "name"] != result.loc[1, "name"]
    assert result["vendor_id"].tolist() == ["V000001", "V000002"]


# --- Module boundaries ----------------------------------------------------------------


def test_resolution_module_depends_on_no_generator_or_evaluation_code() -> None:
    tree = ast.parse(Path(resolution.__file__).read_text(encoding="utf-8"))
    imported = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }

    assert not {name for name in imported if name.startswith(("src.generate", "src.evaluation"))}
