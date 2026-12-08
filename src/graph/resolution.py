"""Vendor name normalization for entity resolution.

``normalize_vendor_name`` turns a vendor name into a comparison key so that spelling
noise (case, spacing, punctuation, accents) does not hide that two names are the same
text. The key is for *comparing* names only:

* the original name is always kept alongside it, unchanged;
* equal keys are **not** a decision that two vendors are one entity. Vendors are never
  merged here; later resolution steps must weigh other evidence (identifiers,
  transactions) before linking records.

Normalization steps, in order:

1. Decorative symbols (Unicode category "other symbol", e.g. ``™``, ``®``, ``©``) become
   spaces. This happens first because step 2 would otherwise turn ``™`` into the
   letters ``TM``.
2. Unicode NFKC normalization (full-width and compatibility characters become their
   plain forms).
3. Accents are removed (``Café`` -> ``cafe``).
4. Case folding (``ß`` -> ``ss``), stronger than lower-casing.
5. ``&`` becomes `` and ``.
6. Apostrophes and full stops are removed without a space, so abbreviations collapse:
   ``L.L.P.`` -> ``llp``, ``Patel's`` -> ``patels``.
7. Every other punctuation mark or symbol becomes a space.
8. Runs of whitespace become one space; leading and trailing spaces are removed.

Missing input (``None``, pandas NA/NaT, NaN, empty or whitespace-only text) and names
made of punctuation only normalize to ``None`` (a missing value in ``normalize_vendors``
output), so empty values never look equal to each other.

Legal-form words such as "Pvt Ltd" or "Limited" are deliberately kept: whether they
matter is a matching decision, not a normalization one.
"""

import math
import re
import unicodedata

import pandas as pd

APOSTROPHES_AND_FULL_STOPS = re.compile(r"['’‘`.]")
WHITESPACE = re.compile(r"\s+")
NORMALIZED_VENDOR_COLUMNS: tuple[str, ...] = ("vendor_id", "name", "normalized_name")


def _is_missing(value: object) -> bool:
    return (
        value is None
        or value is pd.NA
        or value is pd.NaT
        or (isinstance(value, float) and math.isnan(value))
    )


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _replace_symbols_with_spaces(text: str) -> str:
    return "".join(" " if unicodedata.category(char)[0] in {"P", "S"} else char for char in text)


def normalize_vendor_name(name: object) -> str | None:
    """Comparison key for a vendor name, or ``None`` when there is no usable name.

    Raises:
        TypeError: if ``name`` is neither text nor a missing value.
    """
    if _is_missing(name):
        return None
    if not isinstance(name, str):
        raise TypeError(f"vendor name must be text, got {type(name).__name__}")

    text = "".join(" " if unicodedata.category(char) == "So" else char for char in name)
    text = unicodedata.normalize("NFKC", text)
    text = _strip_accents(text).casefold()
    text = text.replace("&", " and ")
    text = APOSTROPHES_AND_FULL_STOPS.sub("", text)
    text = _replace_symbols_with_spaces(text)
    text = WHITESPACE.sub(" ", text).strip()
    return text or None


def _check_vendor_table(vendors: object) -> pd.DataFrame:
    if not isinstance(vendors, pd.DataFrame):
        raise TypeError(f"vendors must be a pandas DataFrame, got {type(vendors).__name__}")
    missing = [column for column in ("vendor_id", "name") if column not in vendors.columns]
    if missing:
        raise ValueError(f"vendors is missing required columns: {missing}")
    if vendors["vendor_id"].isna().any():
        raise ValueError("vendors has missing vendor_id values")
    repeated = vendors.loc[vendors["vendor_id"].duplicated(), "vendor_id"].tolist()
    if repeated:
        raise ValueError(f"vendors contains duplicate vendor_id values: {repeated[:5]}")
    return vendors


def normalize_vendors(vendors: pd.DataFrame) -> pd.DataFrame:
    """One row per vendor: ``vendor_id``, original ``name`` and ``normalized_name``.

    Vendors whose names normalize to the same key stay separate rows; nothing is merged.
    The input is not modified. ``normalized_name`` is a pandas string column; a vendor
    without a usable name has a missing value there (``pd.isna`` is true), never "" or
    "None".

    Raises:
        TypeError: if ``vendors`` is not a DataFrame or a name is not text.
        ValueError: if ``vendor_id`` or ``name`` is missing, or vendor IDs are missing or
            repeated.
    """
    table = _check_vendor_table(vendors)
    result = table.loc[:, ["vendor_id", "name"]].reset_index(drop=True)
    result["normalized_name"] = pd.Series(
        [normalize_vendor_name(name) for name in table["name"]], dtype="str"
    )
    return result
