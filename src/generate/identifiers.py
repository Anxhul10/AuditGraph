"""Stable, opaque identifiers for generated records."""

import re
from collections.abc import Iterable

ID_WIDTH = 6


def make_sequential_ids(prefix: str, count: int, width: int = ID_WIDTH) -> list[str]:
    """Return ``count`` IDs such as ``V000001``, ``V000002``, ... in order.

    Raises:
        ValueError: if ``prefix`` is empty or not alphabetic, ``count`` is negative, or
            ``count`` does not fit in ``width`` digits.
    """
    if not prefix or not prefix.isalpha():
        raise ValueError(f"prefix must be a non-empty alphabetic string, got {prefix!r}")
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    if count >= 10**width:
        raise ValueError(f"count {count} does not fit in {width} digits")
    return [f"{prefix}{number:0{width}d}" for number in range(1, count + 1)]


def next_sequential_ids(
    prefix: str, existing_ids: Iterable[str], count: int, width: int = ID_WIDTH
) -> list[str]:
    """Return ``count`` new IDs continuing after the highest of ``existing_ids``.

    Raises:
        ValueError: if any existing ID does not have the form ``<prefix><width digits>``,
            or the new IDs would not fit in ``width`` digits.
    """
    pattern = re.compile(rf"{re.escape(prefix)}(\d{{{width}}})")
    highest = 0
    for existing_id in existing_ids:
        match = pattern.fullmatch(existing_id)
        if match is None:
            raise ValueError(f"existing ID {existing_id!r} does not match {prefix}<{width} digits>")
        highest = max(highest, int(match.group(1)))

    ids = make_sequential_ids(prefix, highest + count, width)
    return ids[highest:]
