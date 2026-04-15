"""Tests for evaluation statistics (Wilson CI, bootstrap, McNemar, h)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.eval.statistics import (
    bootstrap_ci,
    cohens_d,
    cohens_h,
    interpret_cohens_d,
    interpret_cohens_h,
    mann_whitney_u,
    mcnemar_test,
    rate_report,
    wilson_ci,
)


def test_wilson_ci_typical() -> None:
    """Wilson CI for 70/100 matches published reference."""
    low, high = wilson_ci(70, 100, 0.95)
    # Brown, Cai, DasGupta (2001) Table 1 region: ~[0.603, 0.781].
    assert low == pytest.approx(0.603, abs=0.01)
    assert high == pytest.approx(0.781, abs=0.01)


def test_wilson_ci_zero_successes() -> None:
    """Lower bound at/near 0 when k=0. Upper bound is finite and positive."""
    low, high = wilson_ci(0, 100)
    assert low == pytest.approx(0.0, abs=1e-12)
    assert 0.0 < high < 0.1


def test_wilson_ci_all_successes() -> None:
    low, high = wilson_ci(100, 100)
    assert high == 1.0
    assert 0.9 < low < 1.0


def test_wilson_ci_rejects_invalid() -> None:
    with pytest.raises(ValueError):
        wilson_ci(0, 0)
    with pytest.raises(ValueError):
        wilson_ci(-1, 10)
    with pytest.raises(ValueError):
        wilson_ci(11, 10)


def test_rate_report_structure() -> None:
    r = rate_report(30, 100)
    assert r.n == 100
    assert r.k == 30
    assert r.rate == 0.3
    assert 0 < r.ci_low < r.rate < r.ci_high < 1
    d = r.as_dict()
    assert d["method"] == "wilson"
    assert d["rate"] == 0.3


def test_bootstrap_ci_mean_covers_true() -> None:
    """CI should cover the population mean with high probability."""
    rng = np.random.default_rng(0)
    data = rng.normal(loc=5.0, scale=1.0, size=200).tolist()
    point, low, high = bootstrap_ci(data, np.mean, n_resamples=2000, seed=1)
    assert low < 5.0 < high
    assert abs(point - np.mean(data)) < 1e-9


def test_bootstrap_ci_reproducible() -> None:
    data = list(range(50))
    a = bootstrap_ci(data, np.mean, n_resamples=500, seed=7)
    b = bootstrap_ci(data, np.mean, n_resamples=500, seed=7)
    assert a == b


def test_bootstrap_ci_empty_input_raises() -> None:
    with pytest.raises(ValueError):
        bootstrap_ci([], np.mean)


def test_mcnemar_exact_small_sample() -> None:
    """With b=1, c=7, the exact two-sided p ≈ 0.0703."""
    r = mcnemar_test(1, 7)
    assert r.method == "exact"
    assert r.p_value == pytest.approx(0.0703, abs=0.001)


def test_mcnemar_symmetric_gives_nonsig() -> None:
    """b == c → no evidence against null."""
    r = mcnemar_test(10, 10)
    assert r.p_value > 0.5


def test_mcnemar_chi2_branch_for_large_counts() -> None:
    """Large b+c → chi2 with continuity branch."""
    r = mcnemar_test(50, 100)
    assert r.method == "chi2_continuity"
    # (|50-100|-1)^2 / 150 ≈ 16.006 → p ~ 6e-5
    assert r.statistic == pytest.approx(16.006, abs=0.01)
    assert r.p_value < 0.001


def test_mcnemar_zero_discordant_returns_p_one() -> None:
    r = mcnemar_test(0, 0)
    assert r.p_value == 1.0


def test_mcnemar_negative_rejected() -> None:
    with pytest.raises(ValueError):
        mcnemar_test(-1, 5)


def test_cohens_h_zero_when_equal() -> None:
    assert cohens_h(0.5, 0.5) == 0.0


def test_cohens_h_sign_matches_diff() -> None:
    assert cohens_h(0.7, 0.5) > 0
    assert cohens_h(0.3, 0.5) < 0


def test_cohens_h_known_value() -> None:
    """h for (0.6, 0.5) ≈ 0.2014 (Cohen 1988 Table 6.2.2)."""
    h = cohens_h(0.6, 0.5)
    assert h == pytest.approx(0.2014, abs=0.001)


def test_interpret_cohens_h_buckets() -> None:
    assert interpret_cohens_h(0.05) == "trivial"
    assert interpret_cohens_h(0.25) == "small"
    assert interpret_cohens_h(0.55) == "medium"
    assert interpret_cohens_h(0.85) == "large"
    assert interpret_cohens_h(-0.85) == "large"


def test_cohens_h_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        cohens_h(1.1, 0.5)
    with pytest.raises(ValueError):
        cohens_h(0.5, -0.1)


def test_cohens_d_zero_when_identical() -> None:
    a = [1.0, 2.0, 3.0, 4.0]
    assert cohens_d(a, a) == 0.0


def test_cohens_d_pooled_std_formula() -> None:
    """Manual: a=[1,2,3,4,5] vs b=[3,4,5,6,7].

    var1 = var2 = 2.5; pooled = sqrt(2.5) ≈ 1.5811. mean diff = -2.
    d = -2 / 1.5811 ≈ -1.2649.
    """
    d = cohens_d([1, 2, 3, 4, 5], [3, 4, 5, 6, 7])
    assert d == pytest.approx(-1.2649, abs=0.001)


def test_cohens_d_sign_matches_mean_diff() -> None:
    assert cohens_d([5, 6, 7], [1, 2, 3]) > 0
    assert cohens_d([1, 2, 3], [5, 6, 7]) < 0


def test_cohens_d_rejects_too_small_sample() -> None:
    with pytest.raises(ValueError):
        cohens_d([1.0], [2.0, 3.0])


def test_interpret_cohens_d_buckets() -> None:
    assert interpret_cohens_d(0.05) == "trivial"
    assert interpret_cohens_d(0.25) == "small"
    assert interpret_cohens_d(0.55) == "medium"
    assert interpret_cohens_d(0.85) == "large"
    assert interpret_cohens_d(-0.85) == "large"


def test_mann_whitney_u_known_case() -> None:
    """Two clearly separated samples → small p, large effect."""
    rng = np.random.default_rng(0)
    a = rng.normal(0.0, 1.0, 50).tolist()
    b = rng.normal(2.0, 1.0, 50).tolist()
    r = mann_whitney_u(a, b)
    assert r.n1 == 50 and r.n2 == 50
    assert r.p_value < 1e-6
    assert abs(r.cohens_d) > 1.0
    assert r.effect_interpretation == "large"


def test_mann_whitney_u_identical_samples_gives_high_p() -> None:
    a = [1.0, 2.0, 3.0, 4.0, 5.0] * 10
    r = mann_whitney_u(a, a)
    assert r.p_value > 0.5
    assert r.cohens_d == 0.0
    assert r.effect_interpretation == "trivial"


def test_mann_whitney_u_serialization() -> None:
    r = mann_whitney_u([1, 2, 3, 4], [5, 6, 7, 8])
    d = r.as_dict()
    assert {"n1", "n2", "u_statistic", "p_value",
            "cohens_d", "effect_interpretation"} <= d.keys()


def test_mann_whitney_u_rejects_empty() -> None:
    with pytest.raises(ValueError):
        mann_whitney_u([], [1, 2, 3])
