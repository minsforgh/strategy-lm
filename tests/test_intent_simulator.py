"""Test-driven tuning for find_intent_satisfying_comp.

Each test asserts a behavioral expectation: given an intent + enemy +
budget, the simulator's output composition should reflect the intent.
These tests serve as the SPEC for the intent weights.
"""

from __future__ import annotations

import pytest

from src.datagen.rules import load_rules
from src.intent.schema import Intent
from src.intent.simulator import (
    DEFAULT_WEIGHTS,
    _diversity_satisfaction,
    _favor_units_satisfaction,
    _priority_targets_satisfaction,
    _synergy_satisfaction,
    find_intent_satisfying_comp,
    intent_satisfaction_score,
)

V21 = "configs/rules/unit_rules_v2.1.yaml"


@pytest.fixture(scope="module")
def rules():
    return load_rules(V21)


def comp_total(c: dict) -> int:
    return sum(c.values())


# ---------------------------------------------------------------------------
# Helper functions (unit tests)
# ---------------------------------------------------------------------------


def test_priority_targets_counter_credit(rules) -> None:
    # archer counters mage. So a comp with 2 archers gets bonus when
    # priority is mage.
    score = _priority_targets_satisfaction(
        {"archer": 2, "warrior": 0}, ["mage"], rules,
    )
    assert score == 1.0  # all alive units (2 archers) counter mage


def test_priority_targets_no_match(rules) -> None:
    # warrior doesn't counter mage
    score = _priority_targets_satisfaction(
        {"warrior": 3}, ["mage"], rules,
    )
    assert score == 0.0


def test_favor_units_satisfaction(rules) -> None:
    score = _favor_units_satisfaction({"cavalry": 2, "warrior": 1}, ["cavalry"])
    assert score == pytest.approx(2 / 3)


def test_synergy_active_in_comp(rules) -> None:
    # arcane_resonance needs mage >= 2
    score = _synergy_satisfaction(
        {"mage": 2}, ["arcane_resonance"], rules,
    )
    assert score == 1.0
    # 1 mage doesn't trigger
    score = _synergy_satisfaction(
        {"mage": 1}, ["arcane_resonance"], rules,
    )
    assert score == 0.0


def test_diversity_full() -> None:
    # 7 active types out of 7 -> diversity 1.0, target 1.0 → full match
    s = _diversity_satisfaction(
        {u: 1 for u in ["warrior", "archer", "cavalry", "mage",
                         "assassin", "golem", "healer"]},
        target=1.0,
    )
    assert s == 1.0


def test_diversity_low() -> None:
    s = _diversity_satisfaction({"warrior": 5}, target=0.0)
    # observed ~ 1/7 = 0.14, target 0 → s = 1 - 0.14 = 0.86
    assert s == pytest.approx(1 - 1/7)


# ---------------------------------------------------------------------------
# end-to-end behavioral tests
# ---------------------------------------------------------------------------


def test_aggression_high_yields_fewer_rounds(rules) -> None:
    enemy = {"warrior": 3}
    intent_high = Intent(aggression=0.9)
    intent_low = Intent(aggression=0.0)
    comp_high, _, _ = find_intent_satisfying_comp(
        intent_high, enemy, 18, 8, rules,
    )
    comp_low, _, _ = find_intent_satisfying_comp(
        intent_low, enemy, 18, 8, rules,
    )
    # Compute rounds for each result
    from src.datagen.engine import score_combat_detailed
    _, r_high, _ = score_combat_detailed(comp_high, enemy, rules)
    _, r_low, _ = score_combat_detailed(comp_low, enemy, rules)
    assert r_high <= r_low, f"aggressive expected fewer rounds, got high={r_high} low={r_low}"


def test_preserve_units_yields_higher_hp_remaining(rules) -> None:
    enemy = {"warrior": 3}
    intent_preserve = Intent(preserve_units=0.9)
    intent_neutral = Intent()
    comp_p, _, _ = find_intent_satisfying_comp(
        intent_preserve, enemy, 18, 8, rules,
    )
    comp_n, _, _ = find_intent_satisfying_comp(
        intent_neutral, enemy, 18, 8, rules,
    )
    from src.datagen.engine import score_combat_detailed
    _, _, hp_p = score_combat_detailed(comp_p, enemy, rules)
    _, _, hp_n = score_combat_detailed(comp_n, enemy, rules)
    assert hp_p >= hp_n


def test_priority_units_increases_counter_units(rules) -> None:
    enemy = {"mage": 2, "warrior": 1}
    # Without priority, simulator picks anything optimal
    intent_baseline = Intent()
    intent_priority = Intent(priority_units=["mage"])
    comp_b, _, _ = find_intent_satisfying_comp(
        intent_baseline, enemy, 18, 8, rules,
    )
    comp_p, _, _ = find_intent_satisfying_comp(
        intent_priority, enemy, 18, 8, rules,
    )
    # Anti-mage units = archer + assassin (counter mage)
    anti_mage_b = comp_b.get("archer", 0) + comp_b.get("assassin", 0)
    anti_mage_p = comp_p.get("archer", 0) + comp_p.get("assassin", 0)
    assert anti_mage_p >= anti_mage_b


def test_favor_units_includes_named_units(rules) -> None:
    enemy = {"warrior": 2}
    intent = Intent(favor_units=["cavalry"], aggression=0.5)
    comp, _, _ = find_intent_satisfying_comp(intent, enemy, 18, 8, rules)
    assert comp.get("cavalry", 0) > 0


def test_exclude_units_hard_excluded(rules) -> None:
    enemy = {"warrior": 2}
    intent = Intent(exclude_units=["mage", "assassin", "golem", "healer"])
    comp, _, _ = find_intent_satisfying_comp(intent, enemy, 18, 8, rules)
    assert comp.get("mage", 0) == 0
    assert comp.get("assassin", 0) == 0
    assert comp.get("golem", 0) == 0
    assert comp.get("healer", 0) == 0


def test_use_synergy_includes_required_units(rules) -> None:
    enemy = {"warrior": 2}
    intent = Intent(
        favor_units=["cavalry"],
        use_synergy=["cavalry_charge"],
    )
    comp, _, _ = find_intent_satisfying_comp(intent, enemy, 18, 8, rules)
    # cavalry_charge requires cavalry >= 2
    assert comp.get("cavalry", 0) >= 2


def test_diversity_target_high_yields_more_unit_types(rules) -> None:
    enemy = {"warrior": 2, "mage": 1}
    intent_div = Intent(diversity=1.0)
    intent_low = Intent(diversity=0.0)
    comp_d, _, _ = find_intent_satisfying_comp(intent_div, enemy, 22, 10, rules)
    comp_l, _, _ = find_intent_satisfying_comp(intent_low, enemy, 22, 10, rules)
    n_types_d = sum(1 for c in comp_d.values() if c > 0)
    n_types_l = sum(1 for c in comp_l.values() if c > 0)
    assert n_types_d >= n_types_l


def test_no_intent_returns_optimal(rules) -> None:
    """Empty intent should return the same result as the unmodified optimum."""
    enemy = {"warrior": 2, "mage": 1}
    intent_empty = Intent()
    comp, base_score, intent_score = find_intent_satisfying_comp(
        intent_empty, enemy, 18, 8, rules,
    )
    assert intent_score == 0.0
    assert base_score > 0.0
    # The chosen comp should have a high base score (near optimum)
    from src.datagen.engine import find_optimal
    _, opt_score = find_optimal(rules, enemy, 18, 8)
    # It should at least match or come close
    assert base_score >= opt_score - 0.01


def test_avoid_engaging_avoids_weak_units(rules) -> None:
    """When intent says avoid_engaging cavalry, avoid units cavalry counters
    (warrior, healer)."""
    enemy = {"cavalry": 2}
    intent = Intent(avoid_engaging=["cavalry"])
    comp, _, _ = find_intent_satisfying_comp(intent, enemy, 18, 8, rules)
    # We should see fewer warriors and healers (they're countered by cavalry)
    weak_count = comp.get("warrior", 0) + comp.get("healer", 0)
    total = comp_total(comp)
    if total > 0:
        weak_ratio = weak_count / total
        assert weak_ratio < 0.6, f"avoid_engaging not respected: {comp}"


def test_combined_intent_satisfies_multiple_dims(rules) -> None:
    """Composite intent: aggressive + favor cavalry + use cavalry_charge."""
    enemy = {"warrior": 2}
    intent = Intent(
        aggression=0.8,
        favor_units=["cavalry"],
        use_synergy=["cavalry_charge"],
    )
    comp, base, intent_score = find_intent_satisfying_comp(
        intent, enemy, 18, 8, rules,
    )
    assert comp.get("cavalry", 0) >= 2  # synergy + favor


def test_excluded_only_returns_empty(rules) -> None:
    """If all units are excluded, return empty comp."""
    intent = Intent(exclude_units=list(rules.units.keys()))
    comp, base, intent_score = find_intent_satisfying_comp(
        intent, {"warrior": 1}, 18, 8, rules,
    )
    assert comp == {}
    assert base == 0.0
