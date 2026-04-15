"""Tests for v2.1 unit abilities and team synergies.

Verifies that each new mechanic introduced in unit_rules_v2.1.yaml
(charge, stealth, damage_reduction, armor_pierce, volley, regen,
team modifiers) correctly affects combat outcomes vs baseline (v2.0).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.datagen.engine import (
    _apply_damage,
    _apply_regen,
    _apply_volley,
    _build_side_state,
    _compute_atk_synergy_mults,
    _compute_team_modifiers,
    _precompute_atk_table,
    _resolve_attacks,
    score_combat_detailed,
)
from src.datagen.rules import load_rules

V21_RULES = Path("configs/rules/unit_rules_v2.1.yaml")
V20_RULES = Path("configs/rules/unit_rules.yaml")


def _comp(**kw) -> dict[str, int]:
    return {k: v for k, v in kw.items() if v > 0}


# --- charge -----------------------------------------------------------------


def test_cavalry_charge_round1_doubles_atk() -> None:
    rules = load_rules(V21_RULES)
    units = rules.units
    atk_table = _precompute_atk_table(rules, None)
    # 1 cavalry vs 1 warrior, round 1: cavalry ATK 5, x2 charge = 10
    # cavalry counters warrior (warrior is in cavalry counters list)
    # so cavalry counters warrior -> ATK 5 * 1.5 = 7.5 base, x2 = 15
    p_state = _build_side_state(_comp(cavalry=1), rules)
    e_state = _build_side_state(_comp(warrior=1), rules)
    dmg = _resolve_attacks(
        p_state, e_state, atk_table, {},
        attacker_units=units, round_number=1, team_atk_mult=1.0,
    )
    # 1 cavalry, eff_atk = 5 * 1.5 (counter) = 7.5, charge x2 = 15
    assert dmg["warrior"] == pytest.approx(15.0)


def test_cavalry_charge_only_round1() -> None:
    rules = load_rules(V21_RULES)
    units = rules.units
    atk_table = _precompute_atk_table(rules, None)
    p_state = _build_side_state(_comp(cavalry=1), rules)
    e_state = _build_side_state(_comp(warrior=1), rules)
    dmg = _resolve_attacks(
        p_state, e_state, atk_table, {},
        attacker_units=units, round_number=2, team_atk_mult=1.0,
    )
    # No charge in round 2: 5 * 1.5 = 7.5
    assert dmg["warrior"] == pytest.approx(7.5)


# --- stealth ----------------------------------------------------------------


def test_assassin_stealth_round1_takes_no_damage() -> None:
    rules = load_rules(V21_RULES)
    units = rules.units
    state = _build_side_state(_comp(assassin=1), rules)
    starting_hp = state["assassin"][0]
    _apply_damage(
        state, {"assassin": 100.0},
        defender_units=units, round_number=1,
    )
    assert state["assassin"][0] == starting_hp


def test_assassin_takes_damage_round2() -> None:
    rules = load_rules(V21_RULES)
    units = rules.units
    state = _build_side_state(_comp(assassin=1), rules)
    starting_hp = state["assassin"][0]
    _apply_damage(
        state, {"assassin": 3.0},
        defender_units=units, round_number=2,
    )
    assert state["assassin"][0] == pytest.approx(starting_hp - 3.0)


# --- damage reduction -------------------------------------------------------


def test_golem_damage_reduction() -> None:
    rules = load_rules(V21_RULES)
    units = rules.units
    state = _build_side_state(_comp(golem=1), rules)
    starting_hp = state["golem"][0]
    _apply_damage(
        state, {"golem": 10.0},
        defender_units=units, round_number=2,
    )
    # 10 * (1 - 0.3) = 7
    assert state["golem"][0] == pytest.approx(starting_hp - 7.0)


# --- armor pierce -----------------------------------------------------------


def test_mage_armor_pierce_vs_golem() -> None:
    rules = load_rules(V21_RULES)
    units = rules.units
    atk_table = _precompute_atk_table(rules, None)
    # 1 mage vs 1 golem. mage counters golem (atk 5 * 1.5 = 7.5).
    # armor_pierce extra x1.2 = 9.0 (pierce reduced from 1.5 in balance pass).
    p_state = {"mage": [5.0]}
    e_state = {"golem": [16.0]}
    dmg = _resolve_attacks(
        p_state, e_state, atk_table, {},
        attacker_units=units, round_number=2, team_atk_mult=1.0,
    )
    assert dmg["golem"] == pytest.approx(9.0)


def test_mage_no_pierce_vs_warrior() -> None:
    rules = load_rules(V21_RULES)
    units = rules.units
    atk_table = _precompute_atk_table(rules, None)
    # mage counters warrior also (in counters list). 5 * 1.5 = 7.5, no pierce.
    p_state = {"mage": [5.0]}
    e_state = {"warrior": [10.0]}
    dmg = _resolve_attacks(
        p_state, e_state, atk_table, {},
        attacker_units=units, round_number=2, team_atk_mult=1.0,
    )
    assert dmg["warrior"] == pytest.approx(7.5)


# --- volley -----------------------------------------------------------------


def test_volley_triggers_with_3_archers() -> None:
    rules = load_rules(V21_RULES)
    units = rules.units
    atk_table = _precompute_atk_table(rules, None)
    # 3 archers vs 5 warriors. archer counters... no actually warrior counters archer.
    # archer base 3 vs warrior: not a counter, so 3.
    # Volley: 3 archers do 1 extra attack = 9 dmg.
    attackers = {"archer": [6.0, 6.0, 6.0]}
    defenders = {"warrior": [10.0, 10.0, 10.0, 10.0, 10.0]}
    initial_total = sum(sum(v) for v in defenders.values())
    _apply_volley(
        attackers, defenders, atk_table, {},
        attacker_units=units, defender_units=units,
        round_number=2, team_atk_mult=1.0, team_dmg_reduction=0.0,
    )
    after_total = sum(sum(v) for v in defenders.values())
    # Damage applied = 3 archers * 3 atk = 9
    assert (initial_total - after_total) == pytest.approx(9.0)


def test_volley_no_trigger_with_2_archers() -> None:
    rules = load_rules(V21_RULES)
    units = rules.units
    atk_table = _precompute_atk_table(rules, None)
    attackers = {"archer": [6.0, 6.0]}
    defenders = {"warrior": [10.0, 10.0, 10.0]}
    initial_total = sum(sum(v) for v in defenders.values())
    _apply_volley(
        attackers, defenders, atk_table, {},
        attacker_units=units, defender_units=units,
        round_number=2, team_atk_mult=1.0, team_dmg_reduction=0.0,
    )
    after_total = sum(sum(v) for v in defenders.values())
    assert (initial_total - after_total) == 0.0


# --- regen ------------------------------------------------------------------


def test_healer_regen_heals_lowest_hp_ally() -> None:
    rules = load_rules(V21_RULES)
    units = rules.units
    # State: 1 healer + 2 warriors (one wounded)
    state = {
        "healer": [4.0],
        "warrior": [10.0, 5.0],   # one wounded
    }
    initial_max_hp = {"healer": 4.0, "warrior": 10.0}
    _apply_regen(state, units, initial_max_hp, regen_amp=1.0)
    # Wounded warrior (5/10 = 0.5 ratio) heals by 3 → 8
    assert state["warrior"][1] == pytest.approx(8.0)
    assert state["warrior"][0] == 10.0  # healthy warrior unaffected


def test_healer_regen_does_not_overheal() -> None:
    rules = load_rules(V21_RULES)
    units = rules.units
    state = {
        "healer": [4.0],
        "warrior": [9.5],   # almost full
    }
    initial_max_hp = {"healer": 4.0, "warrior": 10.0}
    _apply_regen(state, units, initial_max_hp, regen_amp=1.0)
    assert state["warrior"][0] == 10.0  # capped at max


def test_healer_chorus_amp() -> None:
    rules = load_rules(V21_RULES)
    units = rules.units
    state = {
        "healer": [4.0, 4.0],   # 2 healers triggers healer_chorus
        "warrior": [10.0, 1.0],
    }
    initial_max_hp = {"healer": 4.0, "warrior": 10.0}
    # Without chorus: 2 healers * 3 hp = 6 to wounded warrior (1 → 7)
    # With chorus (regen_amp=1.5): 6 * 1.5 = 9 → capped at 10 (1 + 9 = 10)
    _apply_regen(state, units, initial_max_hp, regen_amp=1.5)
    assert state["warrior"][1] == 10.0


# --- team modifiers ---------------------------------------------------------


def test_mixed_arms_team_atk_bonus() -> None:
    rules = load_rules(V21_RULES)
    state = {
        "warrior": [10.0],
        "archer":  [6.0],
        "mage":    [5.0],
    }
    team_atk, team_dr, regen_amp = _compute_team_modifiers(
        state, rules.synergies, rules.units,
    )
    # mixed_arms triggers: +5% team ATK
    assert team_atk == pytest.approx(1.05)
    assert team_dr == 0.0
    assert regen_amp == 1.0


def test_golem_fortress_team_dr() -> None:
    rules = load_rules(V21_RULES)
    state = {"golem": [16.0, 16.0]}
    team_atk, team_dr, regen_amp = _compute_team_modifiers(
        state, rules.synergies, rules.units,
    )
    # golem_fortress: -10% team damage taken
    assert team_dr == pytest.approx(0.10)


def test_no_synergies_active() -> None:
    rules = load_rules(V21_RULES)
    state = {"warrior": [10.0]}
    team_atk, team_dr, regen_amp = _compute_team_modifiers(
        state, rules.synergies, rules.units,
    )
    assert team_atk == 1.0
    assert team_dr == 0.0
    assert regen_amp == 1.0


# --- end-to-end battle sanity ------------------------------------------------


def test_full_battle_completes_v21() -> None:
    """v2.1 rules end-to-end: simple battle should resolve normally."""
    rules = load_rules(V21_RULES)
    score, rounds, hp_left = score_combat_detailed(
        _comp(warrior=3, archer=2),
        _comp(cavalry=2),
        rules,
    )
    assert 0.0 <= score <= 2.0
    assert rounds >= 1
    assert hp_left >= 0.0


def test_v21_differs_from_v20_due_to_abilities() -> None:
    """Same comp under v2.1 vs v2.0 should produce different combat outcomes
    (because abilities/synergies activate)."""
    v21 = load_rules(V21_RULES)
    v20 = load_rules(V20_RULES)
    # Composition where multiple v2.1 abilities trigger:
    # 3 archers (volley + archer_formation), 2 cavalry (charge + cavalry_charge),
    # 1 healer (regen), and golem to receive mage pierce on enemy side.
    p = _comp(archer=3, cavalry=2, healer=1)
    e = _comp(warrior=2, mage=1, golem=1)
    s21, r21, _ = score_combat_detailed(p, e, v21)
    s20, r20, _ = score_combat_detailed(p, e, v20)
    # Either score differs OR round count differs.
    assert (s21, r21) != (s20, r20)
