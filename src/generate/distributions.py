"""Sampling of normal (non-anomalous) financial amounts.

Amounts follow a log-normal distribution truncated to ``[minimum, maximum]``. A wide
log-normal spans several orders of magnitude, which is how real transaction amounts
behave and is also why their leading digits approximately follow Benford's Law.

Truncation uses inverse-CDF sampling: uniforms are drawn between the CDF values at the
bounds and mapped back through the log-normal quantile function. Unlike clipping, this
does not pile values up at the bounds (which would create many identical amounts and
distort leading-digit frequencies), and unlike rejection sampling it needs no loop.

All randomness comes from the caller's ``numpy.random.Generator``; no global random
state is used.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr, ndtri

AMOUNT_DECIMALS = 2

# Below this, the truncated interval holds so little probability mass that the
# configuration is almost certainly a mistake (and floating-point precision degrades).
MIN_TRUNCATED_PROBABILITY_MASS = 1e-6


@dataclass(frozen=True)
class LogNormalAmountDistribution:
    """Parameters of a truncated log-normal amount distribution.

    Attributes:
        median: Median amount before truncation (``exp(mu)`` of the underlying normal).
        sigma: Standard deviation of ``log(amount)``. Larger means wider; values around
            1.0 or more span several orders of magnitude.
        minimum: Smallest amount that may be produced (inclusive).
        maximum: Largest amount that may be produced (inclusive).
    """

    median: float
    sigma: float
    minimum: float
    maximum: float

    def __post_init__(self) -> None:
        for name in ("median", "sigma", "minimum", "maximum"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"{name} must be a number, got {type(value).__name__}")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value}")
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")

        for name in ("minimum", "maximum"):
            value = getattr(self, name)
            if round(value, AMOUNT_DECIMALS) != value:
                raise ValueError(
                    f"{name} must have at most {AMOUNT_DECIMALS} decimal places, got {value}"
                )

        if self.minimum >= self.maximum:
            raise ValueError(
                f"minimum must be less than maximum, got minimum={self.minimum}, "
                f"maximum={self.maximum}"
            )

        mass = self.truncated_probability_mass()
        if mass < MIN_TRUNCATED_PROBABILITY_MASS:
            raise ValueError(
                f"bounds [{self.minimum}, {self.maximum}] contain only {mass:.2e} of the "
                f"log-normal distribution (median={self.median}, sigma={self.sigma}); "
                "move the bounds or the median closer together"
            )

    @property
    def mu(self) -> float:
        return math.log(self.median)

    def _standard_normal_bounds(self) -> tuple[float, float]:
        lower = (math.log(self.minimum) - self.mu) / self.sigma
        upper = (math.log(self.maximum) - self.mu) / self.sigma
        return lower, upper

    def truncated_probability_mass(self) -> float:
        """Probability that an untruncated draw falls inside ``[minimum, maximum]``."""
        lower, upper = self._standard_normal_bounds()
        return float(ndtr(upper) - ndtr(lower))


def sample_amounts(
    rng: np.random.Generator,
    size: int,
    distribution: LogNormalAmountDistribution,
) -> NDArray[np.float64]:
    """Draw ``size`` amounts from ``distribution``, rounded to whole paise.

    The same generator state, size and distribution always give the same result.

    Raises:
        TypeError: if ``rng`` is not a ``numpy.random.Generator`` or ``size`` is not an int.
        ValueError: if ``size`` is negative.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be a numpy.random.Generator, got {type(rng).__name__}")
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"size must be an int, got {type(size).__name__}")
    if size < 0:
        raise ValueError(f"size must be non-negative, got {size}")

    lower, upper = distribution._standard_normal_bounds()
    cdf_lower, cdf_upper = ndtr(lower), ndtr(upper)

    uniforms = rng.uniform(cdf_lower, cdf_upper, size=size)
    standard_normals = ndtri(uniforms)
    amounts = np.exp(distribution.mu + distribution.sigma * standard_normals)

    # Guard against floating-point drift at the edges before rounding. Both bounds are
    # already whole paise, so rounding cannot move a value outside them.
    amounts = np.clip(amounts, distribution.minimum, distribution.maximum)
    return np.round(amounts, AMOUNT_DECIMALS)
