"""Stable, opaque identifiers for generated records."""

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
