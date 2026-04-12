"""Statistical tools for canonical evaluation reporting.

All rate/proportion metrics in this project must be accompanied by a
confidence interval. Paired binary comparisons must use a paired test
(McNemar's). Effect sizes (Cohen's h) must be reported alongside
p-values, because large n inflates statistical significance without
implying practical effect.

References:
    - Wilson, E.B. (1927). "Probable inference, the law of succession,
      and statistical inference." J. Am. Stat. Assoc.
    - Brown, L.D., Cai, T.T., DasGupta, A. (2001). "Interval estimation
      for a binomial proportion." Statistical Science 16(2).
      -> Wilson is the recommended default for proportion CIs.
    - Efron, B., Tibshirani, R.J. (1993). "An Introduction to the
      Bootstrap." Chapman & Hall.
    - McNemar, Q. (1947). "Note on the sampling error of the difference
      between correlated proportions or percentages." Psychometrika.
    - Cohen, J. (1988). "Statistical Power Analysis for the Behavioral
      Sciences." Thresholds: h=0.2 small, h=0.5 medium, h=0.8 large.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Proportion CI (Wilson): recommended default for binary rate metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RateReport:
    """A rate metric with its confidence interval.

    Attributes:
        n: Sample size.
        k: Number of successes.
        rate: k / n.
        ci_low: Lower bound of 95% Wilson CI.
        ci_high: Upper bound of 95% Wilson CI.
        method: CI computation method.
    """

    n: int
    k: int
    rate: float
    ci_low: float
    ci_high: float
    method: str = "wilson"

    def as_dict(self) -> dict[str, float | int | str]:
        """Serialize for JSON output."""
        return {
            "n": self.n,
            "k": self.k,
            "rate": round(self.rate, 6),
            "ci_low": round(self.ci_low, 6),
            "ci_high": round(self.ci_high, 6),
            "method": self.method,
        }

    def format_line(self, label: str = "") -> str:
        """Human-readable one-liner."""
        prefix = f"{label}: " if label else ""
        return (
            f"{prefix}{self.rate:.1%} "
            f"[{self.ci_low:.1%}, {self.ci_high:.1%}] "
            f"(k={self.k}/n={self.n}, {self.method})"
        )


def wilson_ci(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion.

    Preferred over normal-approximation ("Wald") CI especially when
    rate is near 0 or 1, or when n is small.

    Args:
        k: Number of successes.
        n: Number of trials.
        confidence: Confidence level (default 0.95).

    Returns:
        ``(ci_low, ci_high)``.

    Raises:
        ValueError: If k > n or n <= 0.
    """
    if n <= 0:
        raise ValueError(f"n must be > 0 (got {n})")
    if k < 0 or k > n:
        raise ValueError(f"k must be in [0, n] (got k={k}, n={n})")
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - spread), min(1.0, center + spread))


def rate_report(k: int, n: int, confidence: float = 0.95) -> RateReport:
    """Build a RateReport with Wilson CI."""
    low, high = wilson_ci(k, n, confidence)
    rate = k / n if n > 0 else 0.0
    return RateReport(n=n, k=k, rate=rate, ci_low=low, ci_high=high)


# ---------------------------------------------------------------------------
# Bootstrap CI: for non-proportion statistics (means, medians, gaps, ...)
# ---------------------------------------------------------------------------


def bootstrap_ci(
    data: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Percentile bootstrap confidence interval.

    n_resamples=10000 is the standard choice for 95% CI stability to the
    third significant digit (Efron & Tibshirani 1993 Sec. 13.3).

    Args:
        data: 1-D sample.
        statistic: Callable applied to each resample.
        n_resamples: Number of bootstrap resamples.
        confidence: Confidence level.
        seed: RNG seed for reproducibility.

    Returns:
        ``(point_estimate, ci_low, ci_high)``.
    """
    arr = np.asarray(data, dtype=float)
    if arr.size == 0:
        raise ValueError("bootstrap_ci requires at least one sample")
    rng = np.random.default_rng(seed)
    point = float(statistic(arr))
    resamples = rng.choice(arr, size=(n_resamples, arr.size), replace=True)
    stats_arr = np.apply_along_axis(statistic, 1, resamples)
    alpha = (1 - confidence) / 2
    low = float(np.quantile(stats_arr, alpha))
    high = float(np.quantile(stats_arr, 1 - alpha))
    return (point, low, high)


# ---------------------------------------------------------------------------
# McNemar test: paired binary outcomes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class McNemarResult:
    """Result of a McNemar test on paired binary outcomes.

    Attributes:
        b: Pairs where condition A=success, B=failure.
        c: Pairs where condition A=failure, B=success.
        statistic: Test statistic (exact binomial if b+c is small,
            chi-square-with-continuity otherwise).
        p_value: Two-sided p-value.
        method: "exact" or "chi2_continuity".
    """

    b: int
    c: int
    statistic: float
    p_value: float
    method: str

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "b": self.b,
            "c": self.c,
            "statistic": round(self.statistic, 6),
            "p_value": round(self.p_value, 6),
            "method": self.method,
        }


def mcnemar_test(b: int, c: int, exact_threshold: int = 25) -> McNemarResult:
    """McNemar's test for paired proportions.

    Given n paired observations where each pair has binary outcome
    under conditions A and B, the relevant counts are:
        - b: A=1, B=0
        - c: A=0, B=1
    Pairs where A==B are not informative.

    If b+c < exact_threshold we use the exact binomial form
    (recommended small-sample practice, see Agresti 2002 "Categorical
    Data Analysis" §10.1.3); otherwise the chi-square form with Yates'
    continuity correction.

    Args:
        b: Count of (A=1, B=0) pairs.
        c: Count of (A=0, B=1) pairs.
        exact_threshold: Use exact test when ``b + c`` is below this.

    Returns:
        ``McNemarResult``.

    Raises:
        ValueError: If b or c is negative.
    """
    if b < 0 or c < 0:
        raise ValueError(f"b, c must be >= 0 (got b={b}, c={c})")
    n_discordant = b + c
    if n_discordant == 0:
        return McNemarResult(b=b, c=c, statistic=0.0, p_value=1.0,
                             method="exact")
    if n_discordant < exact_threshold:
        # Two-sided exact binomial: P(X <= min(b,c) | n, p=0.5) * 2
        k = min(b, c)
        p = stats.binom.cdf(k, n_discordant, 0.5) * 2
        p = min(p, 1.0)
        return McNemarResult(b=b, c=c, statistic=float(k),
                             p_value=float(p), method="exact")
    # Chi-square with Yates' continuity correction
    stat = (abs(b - c) - 1) ** 2 / n_discordant
    p = 1 - stats.chi2.cdf(stat, df=1)
    return McNemarResult(b=b, c=c, statistic=float(stat),
                         p_value=float(p), method="chi2_continuity")


# ---------------------------------------------------------------------------
# Cohen's h: effect size for difference of proportions
# ---------------------------------------------------------------------------


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size for the difference of two proportions.

    h = 2 * (arcsin(sqrt(p1)) - arcsin(sqrt(p2)))

    Interpretation thresholds (Cohen 1988):
        |h| < 0.2  : trivial
        |h| ~ 0.2  : small
        |h| ~ 0.5  : medium
        |h| >= 0.8 : large

    Args:
        p1: First proportion (0..1).
        p2: Second proportion (0..1).

    Returns:
        Cohen's h (can be negative).

    Raises:
        ValueError: If proportions are not in [0, 1].
    """
    for label, p in (("p1", p1), ("p2", p2)):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"{label} must be in [0, 1] (got {p})")
    phi1 = 2 * math.asin(math.sqrt(p1))
    phi2 = 2 * math.asin(math.sqrt(p2))
    return phi1 - phi2


def interpret_cohens_h(h: float) -> str:
    """Return the Cohen (1988) qualitative bucket for an h value."""
    abs_h = abs(h)
    if abs_h < 0.2:
        return "trivial"
    if abs_h < 0.5:
        return "small"
    if abs_h < 0.8:
        return "medium"
    return "large"
