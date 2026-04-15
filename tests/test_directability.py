"""Tests for directability measurement (SPEC-012)."""

from __future__ import annotations

import numpy as np
import pytest

from src.eval.directability import (
    build_disposition_profiles,
    classify_intent,
    comp_to_vector,
    jaccard_unit_set,
    measure_separation,
)

UNITS = ["archer", "assassin", "cavalry", "golem", "healer", "mage", "warrior"]


# --- jaccard ---------------------------------------------------------------


def test_jaccard_identical_unit_sets() -> None:
    a = {"archer": 2, "warrior": 1}
    b = {"archer": 5, "warrior": 9}
    assert jaccard_unit_set(a, b) == 1.0


def test_jaccard_disjoint_returns_zero() -> None:
    a = {"archer": 1}
    b = {"warrior": 1}
    assert jaccard_unit_set(a, b) == 0.0


def test_jaccard_partial_overlap() -> None:
    a = {"archer": 1, "warrior": 1, "mage": 1}
    b = {"archer": 1, "cavalry": 1}
    # intersect {archer}=1, union {archer,warrior,mage,cavalry}=4
    assert jaccard_unit_set(a, b) == pytest.approx(0.25)


def test_jaccard_both_empty_is_one() -> None:
    assert jaccard_unit_set(None, None) == 1.0
    assert jaccard_unit_set({}, {}) == 1.0
    assert jaccard_unit_set({"archer": 0}, {"warrior": 0}) == 1.0


def test_jaccard_one_empty_is_zero() -> None:
    assert jaccard_unit_set({"archer": 1}, None) == 0.0
    assert jaccard_unit_set(None, {"archer": 1}) == 0.0


def test_jaccard_zero_counts_treated_as_absent() -> None:
    # Unit with count 0 should not enter the set.
    a = {"archer": 1, "warrior": 0}
    b = {"archer": 1}
    assert jaccard_unit_set(a, b) == 1.0


# --- vector / classifier ---------------------------------------------------


def test_comp_to_vector_fixed_order() -> None:
    v = comp_to_vector({"warrior": 3, "archer": 1}, UNITS)
    assert v.tolist() == [1, 0, 0, 0, 0, 0, 3]


def test_comp_to_vector_none_returns_zeros() -> None:
    assert comp_to_vector(None, UNITS).tolist() == [0] * len(UNITS)


def test_classify_intent_nearest_profile() -> None:
    profiles = {
        "aggressive": np.array([2, 2, 0, 0, 0, 2, 0], dtype=float),
        "balanced":   np.array([1, 1, 1, 1, 1, 1, 1], dtype=float),
        "defensive":  np.array([0, 0, 0, 3, 3, 0, 2], dtype=float),
    }
    # heavy archer/mage → aggressive
    nearest, conf = classify_intent(
        {"archer": 2, "mage": 2, "assassin": 2}, profiles, UNITS,
    )
    assert nearest == "aggressive"
    assert conf > 1.0


def test_classify_intent_tie_returns_unknown() -> None:
    profiles = {
        "aggressive": np.array([1, 0, 0, 0, 0, 0, 0], dtype=float),
        "balanced":   np.array([0, 1, 0, 0, 0, 0, 0], dtype=float),
        "defensive":  np.array([0, 0, 1, 0, 0, 0, 0], dtype=float),
    }
    # equidistant input
    nearest, conf = classify_intent(
        {"warrior": 1}, profiles, UNITS,
    )
    assert nearest == "unknown"
    assert conf == 1.0


# --- profiles --------------------------------------------------------------


def test_build_profiles_means() -> None:
    outputs = {
        "aggressive": [{"archer": 2}, {"archer": 4}],
        "balanced":   [{"warrior": 2}, {"warrior": 4}],
        "defensive":  [{"golem": 2}, {"golem": 4}],
    }
    profiles = build_disposition_profiles(outputs, UNITS)
    assert profiles["aggressive"][UNITS.index("archer")] == 3.0
    assert profiles["balanced"][UNITS.index("warrior")] == 3.0
    assert profiles["defensive"][UNITS.index("golem")] == 3.0


# --- separation ------------------------------------------------------------


def _synth_outputs(rng: np.random.Generator, mean: float, n: int) -> list[dict]:
    """n samples of {archer: ~Poisson(mean), warrior: ~Poisson(5-mean)}."""
    out: list[dict] = []
    for _ in range(n):
        a = int(rng.poisson(mean))
        w = int(rng.poisson(max(0.1, 5 - mean)))
        out.append({"archer": a, "warrior": w})
    return out


def test_measure_separation_clearly_distinct_passes() -> None:
    rng = np.random.default_rng(0)
    outputs = {
        "aggressive": _synth_outputs(rng, 5.0, 100),
        "balanced":   _synth_outputs(rng, 2.5, 100),
        "defensive":  _synth_outputs(rng, 0.2, 100),
    }
    report = measure_separation(outputs, UNITS, min_units_required=1)
    assert report.overall_passed is True
    for pair in report.pairs:
        assert pair.units_passing >= 1


def test_measure_separation_identical_distributions_fails() -> None:
    rng = np.random.default_rng(0)
    outputs = {
        "aggressive": _synth_outputs(rng, 2.5, 80),
        "balanced":   _synth_outputs(rng, 2.5, 80),
        "defensive":  _synth_outputs(rng, 2.5, 80),
    }
    report = measure_separation(outputs, UNITS)
    assert report.overall_passed is False


def test_measure_separation_constant_outputs_no_pass() -> None:
    """All-zero outputs across dispositions → 0 units pass."""
    outputs = {
        "aggressive": [{u: 0 for u in UNITS}] * 30,
        "balanced":   [{u: 0 for u in UNITS}] * 30,
        "defensive":  [{u: 0 for u in UNITS}] * 30,
    }
    report = measure_separation(outputs, UNITS)
    assert report.overall_passed is False
    for pair in report.pairs:
        assert pair.units_passing == 0


def test_measure_separation_report_serializable() -> None:
    rng = np.random.default_rng(0)
    outputs = {
        "aggressive": _synth_outputs(rng, 4.0, 50),
        "balanced":   _synth_outputs(rng, 2.5, 50),
        "defensive":  _synth_outputs(rng, 0.5, 50),
    }
    report = measure_separation(outputs, UNITS, min_units_required=1)
    d = report.as_dict()
    assert "pairs" in d
    assert isinstance(d["pairs"][0]["per_unit"]["archer"]["p_value"], float)
