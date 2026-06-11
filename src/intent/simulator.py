"""Intent-driven composition selector (SPEC-015 Option D).

Given an Intent vector + game state (enemy, budget, terrain), enumerate
all valid compositions and pick the one that best balances combat
outcome (base score) with intent satisfaction.

Design:
    final_score = base_score + sum(weight_k * satisfaction_k)
where each satisfaction_k is in [0, 1] (or signed for penalties).

Weights are intentionally modest so base combat score still dominates
— intent reshapes the choice among near-optimal compositions rather
than override game-winning play.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.datagen.engine import (
    Composition,
    enumerate_compositions,
    score_combat_detailed,
)
from src.intent.schema import Intent

if TYPE_CHECKING:
    from src.datagen.rules import GameRules, TerrainSpec


# ---------------------------------------------------------------------------
# Weights (test-driven tuning anchors; see test_intent_simulator.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IntentWeights:
    """Multipliers used by intent_satisfaction_score.

    Tuned so each component contributes at most ~0.3 points; total
    intent contribution is roughly bounded to [0, 2.5] (so it can move
    the choice away from the base optimum, but not by an absurd margin).
    """

    aggression: float = 0.30      # vs rounds (lower=more aggressive)
    burst_focus: float = 0.25     # vs round-1 damage
    preserve_units: float = 0.40  # vs hp remaining
    risk_tolerance: float = 0.20  # allows lower-base-score comps
    priority_units: float = 0.30  # bonus per counter-unit count
    avoid_engaging: float = 0.20  # bonus when comp avoids being countered by these
    favor_units: float = 0.40     # bonus per favored unit count (capped)
    use_synergy: float = 0.30     # flat bonus per active synergy
    leverage_terrain: float = 0.40  # net (buffed - hindered) terrain fit
    diversity: float = 0.20       # bonus for matching diversity target
    concentration: float = 0.80   # penalty weight for single-unit monoculture
    concentration_cap: float = 0.45  # share above which a unit type is penalized


DEFAULT_WEIGHTS = IntentWeights()


# ---------------------------------------------------------------------------
# Per-component satisfaction functions (each returns float in [0, 1] usually)
# ---------------------------------------------------------------------------


def _aggression_satisfaction(rounds: int, intent_val: float) -> float:
    """High intent.aggression rewards fewer rounds.

    rounds == 1 -> 1.0; rounds >= 8 -> 0.0; linear in between.
    Returns 0 when intent_val is None / 0 (no preference).
    """
    if intent_val is None or intent_val <= 0.0:
        return 0.0
    if rounds <= 1:
        norm = 1.0
    elif rounds >= 8:
        norm = 0.0
    else:
        norm = (8 - rounds) / 7.0
    return intent_val * norm


def _preserve_satisfaction(
    hp_remaining: float, initial_hp: float, intent_val: float,
) -> float:
    if intent_val is None or intent_val <= 0.0 or initial_hp <= 0.0:
        return 0.0
    ratio = max(0.0, min(1.0, hp_remaining / initial_hp))
    return intent_val * ratio


def _burst_satisfaction(round1_dmg: float, enemy_total_hp: float,
                        intent_val: float) -> float:
    """Reward comps that do high round-1 damage relative to enemy HP."""
    if intent_val is None or intent_val <= 0.0 or enemy_total_hp <= 0.0:
        return 0.0
    norm = min(1.0, round1_dmg / enemy_total_hp)
    return intent_val * norm


def _priority_targets_satisfaction(
    comp: Composition, priority_units: list[str], rules: "GameRules",
) -> float:
    """Bonus when comp contains units that counter the priority_units list.

    For each priority enemy unit type, count how many of the player's
    units list it as a counter target. Normalize by total comp size.
    """
    if not priority_units:
        return 0.0
    total = sum(comp.values())
    if total == 0:
        return 0.0
    counter_count = 0
    for unit_type, count in comp.items():
        if count <= 0:
            continue
        targets = rules.counters.get(unit_type, [])
        for prio in priority_units:
            if prio in targets:
                counter_count += count
                break  # don't double-count this unit
    return min(1.0, counter_count / total)


def _avoid_engaging_satisfaction(
    comp: Composition, avoid_units: list[str], rules: "GameRules",
) -> float:
    """Penalize comps that contain units which would be countered by
    the units we want to avoid (i.e., we don't want to be on the
    receiving end). Returns 1.0 for full avoidance, 0.0 if entire comp
    would be vulnerable."""
    if not avoid_units:
        return 0.0
    total = sum(comp.values())
    if total == 0:
        return 0.0
    # Units that the avoid_units list counters (= our weak units).
    weak_units: set[str] = set()
    for av in avoid_units:
        for victim in rules.counters.get(av, []):
            weak_units.add(victim)
    if not weak_units:
        return 1.0  # avoid_units have no counter relations -> full pass
    weak_count = sum(c for u, c in comp.items() if u in weak_units and c > 0)
    return 1.0 - min(1.0, weak_count / total)


def _favor_units_satisfaction(
    comp: Composition, favor_units: list[str],
) -> float:
    if not favor_units:
        return 0.0
    total = sum(comp.values())
    if total == 0:
        return 0.0
    favored = sum(c for u, c in comp.items() if u in favor_units and c > 0)
    return min(1.0, favored / total)


def _synergy_satisfaction(
    comp: Composition, use_synergy: list[str], rules: "GameRules",
) -> float:
    if not use_synergy:
        return 0.0
    active = 0
    role_count: dict[str, int] = {}
    for u, c in comp.items():
        if c <= 0:
            continue
        role = rules.units[u].role if u in rules.units else None
        if role:
            role_count[role] = role_count.get(role, 0) + c
    for syn in rules.synergies:
        if syn.name not in use_synergy:
            continue
        if syn.unit == "*":
            if syn.requires_roles and all(
                role_count.get(r, 0) >= syn.threshold for r in syn.requires_roles
            ):
                active += 1
        else:
            if comp.get(syn.unit, 0) >= syn.threshold:
                active += 1
    return active / max(1, len(use_synergy))


def _terrain_satisfaction(
    comp: Composition, terrain: "TerrainSpec | None",
) -> float:
    """Reward terrain-buffed units and penalize terrain-hindered ones.

    Returns (buffed - hindered) / total in [-1, 1], so the selector both
    favors units the terrain empowers and avoids units it weakens.
    """
    if terrain is None or not terrain.bonuses:
        return 0.0
    total = sum(comp.values())
    if total == 0:
        return 0.0
    favored = sum(
        c for u, c in comp.items()
        if c > 0 and terrain.bonuses.get(u, 1.0) > 1.0
    )
    hindered = sum(
        c for u, c in comp.items()
        if c > 0 and terrain.bonuses.get(u, 1.0) < 1.0
    )
    return (favored - hindered) / total


def _concentration_penalty(comp: Composition, cap: float) -> float:
    """Penalize monoculture: the most common unit type's share above ``cap``.

    Returns ``max(0, max_share - cap)`` in ``[0, 1 - cap]``. Applied as an
    always-on negative term so the selector avoids degenerate all-one-unit
    armies while still honoring favor/terrain preferences up to ``cap``.
    """
    total = sum(comp.values())
    if total == 0:
        return 0.0
    max_share = max(comp.values()) / total
    return max(0.0, max_share - cap)


def _diversity_satisfaction(comp: Composition, target: float) -> float:
    """1 - |observed_diversity - target| where observed = active types / 7."""
    if target is None:
        return 0.0
    active_types = sum(1 for c in comp.values() if c > 0)
    observed = active_types / 7.0
    return 1.0 - abs(observed - target)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def intent_satisfaction_score(
    comp: Composition,
    intent: Intent,
    enemy_comp: Composition,
    rules: "GameRules",
    terrain: "TerrainSpec | None",
    base_score: float,
    rounds: int,
    hp_remaining: float,
    initial_hp: float,
    enemy_initial_hp: float,
    weights: IntentWeights = DEFAULT_WEIGHTS,
) -> float:
    """Sum of weighted per-component satisfactions for an intent.

    Returns a non-negative score added on top of base combat score.
    Values are typically in [0, 2.5] depending on how many intent
    fields are specified.
    """
    s = 0.0
    s += weights.aggression * _aggression_satisfaction(rounds, intent.aggression or 0.0)
    s += weights.preserve_units * _preserve_satisfaction(
        hp_remaining, initial_hp, intent.preserve_units or 0.0,
    )
    # Burst: approximate round-1 damage as enemy HP lost in first round
    # (we don't have per-round telemetry from score_combat_detailed; use
    # a simple proxy: fraction of enemy HP destroyed if combat ended by
    # round 2 or earlier scales burst high).
    if rounds <= 1:
        round1_proxy = enemy_initial_hp  # all damage in round 1
    elif rounds == 2:
        round1_proxy = enemy_initial_hp * 0.7
    else:
        round1_proxy = enemy_initial_hp * 0.4
    s += weights.burst_focus * _burst_satisfaction(
        round1_proxy, enemy_initial_hp, intent.burst_focus or 0.0,
    )
    s += weights.priority_units * _priority_targets_satisfaction(
        comp, intent.priority_units, rules,
    )
    s += weights.avoid_engaging * _avoid_engaging_satisfaction(
        comp, intent.avoid_engaging, rules,
    )
    s += weights.favor_units * _favor_units_satisfaction(
        comp, intent.favor_units,
    )
    s += weights.use_synergy * _synergy_satisfaction(
        comp, intent.use_synergy, rules,
    )
    if intent.leverage_terrain:
        s += weights.leverage_terrain * _terrain_satisfaction(comp, terrain)
    if intent.diversity is not None:
        s += weights.diversity * _diversity_satisfaction(comp, intent.diversity)
    return s


def find_intent_satisfying_comp(
    intent: Intent,
    enemy_comp: Composition,
    budget_gold: int,
    budget_mana: int,
    rules: "GameRules",
    terrain: "TerrainSpec | None" = None,
    weights: IntentWeights = DEFAULT_WEIGHTS,
) -> tuple[Composition, float, float]:
    """Find composition that best satisfies intent + game state.

    Returns ``(composition, base_combat_score, intent_score)``.

    Hard constraints:
      - intent.exclude_units: those unit types are forced to count 0
        (filtered out of enumeration).

    Risk tolerance:
      - When ``intent.risk_tolerance`` is high, allow comps with lower
        base score but higher intent score to win. Specifically, the
        risk_tolerance scales how much intent_score can outweigh
        base_score deficit (effective base weight = 1 - 0.5 * risk_tol).

    If no composition satisfies the budget (or all are excluded), return
    an empty composition with score 0.
    """
    candidates = enumerate_compositions(rules, budget_gold, budget_mana)
    if intent.exclude_units:
        excluded = set(intent.exclude_units)
        candidates = [c for c in candidates
                      if not any(c.get(u, 0) > 0 for u in excluded)]
    if not candidates:
        return {}, 0.0, 0.0

    # favor_units is a hard floor: "넣어" means the unit must appear. Require
    # at least one of each favored type, but only when the budget makes it
    # feasible (otherwise fall back to soft favoring via the score term).
    if intent.favor_units:
        favored = set(intent.favor_units)
        with_favored = [c for c in candidates
                        if all(c.get(u, 0) > 0 for u in favored)]
        if with_favored:
            candidates = with_favored

    risk_tol = intent.risk_tolerance or 0.0
    base_weight = 1.0 - 0.5 * risk_tol  # 0.5 .. 1.0

    initial_player_hp_per_unit = {
        name: spec.hp for name, spec in rules.units.items()
    }
    enemy_initial_hp = sum(
        c * initial_player_hp_per_unit.get(u, 0)
        for u, c in enemy_comp.items()
    )

    # Pass 1: score combat for all candidates (need the spread to normalize).
    scored: list[tuple[Composition, float, int, float, float]] = []
    base_min = float("inf")
    base_max = float("-inf")
    for comp in candidates:
        base_score, rounds, hp_remaining = score_combat_detailed(
            comp, enemy_comp, rules, terrain,
        )
        initial_hp = sum(
            c * initial_player_hp_per_unit.get(u, 0) for u, c in comp.items()
        )
        scored.append((comp, base_score, rounds, hp_remaining, initial_hp))
        base_min = min(base_min, base_score)
        base_max = max(base_max, base_score)
    base_span = base_max - base_min or 1.0

    # Pass 2: combine normalized combat score with intent satisfaction so
    # the two live on the same [0, ~1] scale and intent can actually steer
    # the choice (not just break exact ties).
    best: tuple[Composition, float, float, float] | None = None  # (comp, base, intent, total)
    for comp, base_score, rounds, hp_remaining, initial_hp in scored:
        norm_base = (base_score - base_min) / base_span  # [0, 1]
        intent_score = intent_satisfaction_score(
            comp, intent, enemy_comp, rules, terrain,
            base_score=base_score,
            rounds=rounds,
            hp_remaining=hp_remaining,
            initial_hp=initial_hp,
            enemy_initial_hp=enemy_initial_hp,
            weights=weights,
        )
        penalty = weights.concentration * _concentration_penalty(
            comp, weights.concentration_cap,
        )
        total = base_weight * norm_base + intent_score - penalty
        if best is None or total > best[3]:
            best = (comp, base_score, intent_score, total)
    assert best is not None
    return best[0], best[1], best[2]
