import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from src.generate.distributions import LogNormalAmountDistribution, sample_amounts

WIDE = LogNormalAmountDistribution(median=20_000, sigma=1.5, minimum=100, maximum=10_000_000)

# Nigrini's first-digit mean absolute deviation (MAD) bands: <= 0.006 is "close
# conformity", > 0.015 is "nonconformity".
BENFORD_CLOSE_CONFORMITY_MAD = 0.006
BENFORD_NONCONFORMITY_MAD = 0.015
BENFORD_EXPECTED = np.log10(1 + 1 / np.arange(1, 10))


def first_digit_mad(amounts: NDArray[np.float64]) -> float:
    leading = (amounts / 10 ** np.floor(np.log10(amounts))).astype(int)
    observed = np.bincount(leading, minlength=10)[1:10] / amounts.size
    return float(np.abs(observed - BENFORD_EXPECTED).mean())


# --- Reproducibility ------------------------------------------------------------------


def test_same_seed_and_parameters_give_identical_output() -> None:
    first = sample_amounts(np.random.default_rng(42), 1_000, WIDE)
    second = sample_amounts(np.random.default_rng(42), 1_000, WIDE)

    np.testing.assert_array_equal(first, second)


def test_different_seeds_give_different_output() -> None:
    first = sample_amounts(np.random.default_rng(1), 1_000, WIDE)
    second = sample_amounts(np.random.default_rng(2), 1_000, WIDE)

    assert not np.array_equal(first, second)


def test_output_does_not_depend_on_global_random_state() -> None:
    np.random.seed(0)
    first = sample_amounts(np.random.default_rng(7), 500, WIDE)
    np.random.seed(999)
    np.random.random(1_000)
    second = sample_amounts(np.random.default_rng(7), 500, WIDE)

    np.testing.assert_array_equal(first, second)


# --- Valid amounts and bounds ---------------------------------------------------------


def test_amounts_are_positive_finite_and_whole_paise() -> None:
    amounts = sample_amounts(np.random.default_rng(3), 10_000, WIDE)

    assert amounts.dtype == np.float64
    assert amounts.shape == (10_000,)
    assert np.all(np.isfinite(amounts))
    assert np.all(amounts > 0)
    np.testing.assert_array_equal(amounts, np.round(amounts, 2))


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [(100, 10_000_000), (5_000, 6_000), (0.01, 1.5), (49_000.01, 50_999.99)],
)
def test_amounts_stay_within_bounds(minimum: float, maximum: float) -> None:
    distribution = LogNormalAmountDistribution(
        median=20_000, sigma=2.0, minimum=minimum, maximum=maximum
    )

    amounts = sample_amounts(np.random.default_rng(5), 5_000, distribution)

    assert amounts.min() >= minimum
    assert amounts.max() <= maximum


def test_truncation_does_not_pile_values_up_at_the_bounds() -> None:
    # Bounds cut off a large part of the distribution; clipping would put many values
    # exactly on them.
    distribution = LogNormalAmountDistribution(
        median=20_000, sigma=2.0, minimum=5_000, maximum=80_000
    )
    amounts = sample_amounts(np.random.default_rng(11), 10_000, distribution)

    assert distribution.truncated_probability_mass() < 0.6
    assert np.count_nonzero(amounts == 5_000) <= 1
    assert np.count_nonzero(amounts == 80_000) <= 1


def test_zero_size_returns_empty_array() -> None:
    amounts = sample_amounts(np.random.default_rng(0), 0, WIDE)

    assert amounts.shape == (0,)


# --- Variety and plausibility ---------------------------------------------------------


def test_most_amounts_are_distinct() -> None:
    amounts = sample_amounts(np.random.default_rng(8), 10_000, WIDE)

    assert np.unique(amounts).size / amounts.size > 0.99


def test_wide_distribution_spans_several_orders_of_magnitude() -> None:
    amounts = sample_amounts(np.random.default_rng(9), 10_000, WIDE)

    orders_of_magnitude = math.log10(amounts.max()) - math.log10(amounts.min())
    assert orders_of_magnitude >= 4


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_wide_distribution_closely_conforms_to_benford(seed: int) -> None:
    amounts = sample_amounts(np.random.default_rng(seed), 20_000, WIDE)

    assert first_digit_mad(amounts) <= BENFORD_CLOSE_CONFORMITY_MAD


def test_narrow_distribution_does_not_conform_to_benford() -> None:
    """Confirms the Benford check above can fail, so it is not trivially satisfied."""
    narrow = LogNormalAmountDistribution(median=20_000, sigma=0.2, minimum=100, maximum=10_000_000)
    amounts = sample_amounts(np.random.default_rng(1), 20_000, narrow)

    assert first_digit_mad(amounts) > BENFORD_NONCONFORMITY_MAD


# --- Invalid inputs -------------------------------------------------------------------


def make_distribution(**overrides: Any) -> LogNormalAmountDistribution:
    params: dict[str, Any] = {
        "median": 20_000,
        "sigma": 1.5,
        "minimum": 100,
        "maximum": 10_000_000,
    }
    params.update(overrides)
    return LogNormalAmountDistribution(**params)


@pytest.mark.parametrize("field", ["median", "sigma", "minimum", "maximum"])
@pytest.mark.parametrize("value", [0, -1, -0.5])
def test_non_positive_parameters_raise(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=f"{field} must be positive"):
        make_distribution(**{field: value})


@pytest.mark.parametrize("field", ["median", "sigma", "minimum", "maximum"])
@pytest.mark.parametrize("value", [math.inf, math.nan])
def test_non_finite_parameters_raise(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=f"{field} must be finite"):
        make_distribution(**{field: value})


@pytest.mark.parametrize("field", ["median", "sigma", "minimum", "maximum"])
@pytest.mark.parametrize("value", ["100", None, True])
def test_non_numeric_parameters_raise(field: str, value: Any) -> None:
    with pytest.raises(TypeError, match=f"{field} must be a number"):
        make_distribution(**{field: value})


@pytest.mark.parametrize(("minimum", "maximum"), [(500, 500), (1_000, 500)])
def test_minimum_not_below_maximum_raises(minimum: float, maximum: float) -> None:
    with pytest.raises(ValueError, match="minimum must be less than maximum"):
        make_distribution(minimum=minimum, maximum=maximum)


@pytest.mark.parametrize("field", ["minimum", "maximum"])
def test_bounds_with_sub_paise_precision_raise(field: str) -> None:
    with pytest.raises(ValueError, match=f"{field} must have at most 2 decimal places"):
        make_distribution(**{field: 100.005})


def test_bounds_far_from_median_raise() -> None:
    with pytest.raises(ValueError, match="contain only"):
        make_distribution(median=100, sigma=0.1, minimum=1_000_000, maximum=2_000_000)


@pytest.mark.parametrize("rng", [None, 42, np.random.RandomState(0)], ids=repr)
def test_non_generator_rng_raises(rng: Any) -> None:
    with pytest.raises(TypeError, match=r"rng must be a numpy\.random\.Generator"):
        sample_amounts(rng, 10, WIDE)


@pytest.mark.parametrize("size", [1.5, "10", True, None], ids=repr)
def test_non_integer_size_raises(size: Any) -> None:
    with pytest.raises(TypeError, match="size must be an int"):
        sample_amounts(np.random.default_rng(0), size, WIDE)


def test_negative_size_raises() -> None:
    with pytest.raises(ValueError, match="size must be non-negative"):
        sample_amounts(np.random.default_rng(0), -1, WIDE)
