"""Turn-based combat simulation engine and brute-force composition optimizer."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.datagen.rules import GameRules, SynergySpec, TerrainSpec

Composition = dict[str, int]
SideState = dict[str, list[float]]


@dataclass(frozen=True)
class CombatResult:
    """Result of a combat simulation for a single composition.

    Attributes:
        comp: Unit composition (name -> count).
        score: Combat score in [0, 2]. >1 means player wins.
        rounds: Number of rounds until combat ended.
        hp_remaining: Player's total surviving HP after combat.
    """

    comp: Composition
    score: float
    rounds: int
    hp_remaining: float

_MAX_ROUNDS = 100


def effective_atk(
    attacker: str,
    defender: str,
    base_atk: int,
    counters: dict[str, list[str]],
    strong_multiplier: float,
    terrain_bonus: float = 1.0,
) -> float:
    """Calculate effective attack value considering counters and terrain.

    Args:
        attacker: Name of the attacking unit type.
        defender: Name of the defending unit type.
        base_atk: Base attack stat of the attacker.
        counters: Counter mapping from rules.
        strong_multiplier: Damage multiplier when attacker counters defender.
        terrain_bonus: Terrain ATK multiplier for attacker. Defaults to 1.0.

    Returns:
        Effective attack value.
    """
    counter_mult = (
        strong_multiplier
        if defender in counters.get(attacker, [])
        else 1.0
    )
    return base_atk * terrain_bonus * counter_mult


def _precompute_atk_table(
    rules: GameRules,
    terrain: TerrainSpec | None,
) -> dict[tuple[str, str], float]:
    """Precompute effective ATK for every (attacker, defender) pair.

    Args:
        rules: Game rules.
        terrain: Terrain spec, or None for no terrain bonuses.

    Returns:
        Dict mapping (attacker_type, defender_type) to effective ATK.
    """
    terrain_bonuses = terrain.bonuses if terrain else {}
    table: dict[tuple[str, str], float] = {}
    for a_name, a_spec in rules.units.items():
        t_bonus = terrain_bonuses.get(a_name, 1.0)
        for d_name in rules.units:
            table[(a_name, d_name)] = effective_atk(
                a_name, d_name, a_spec.atk,
                rules.counters, rules.strong_multiplier, t_bonus,
            )
    return table


def _build_side_state(
    comp: Composition,
    rules: GameRules,
) -> SideState:
    """Build initial battle state with HP synergies applied.

    HP synergies are based on the initial composition count and applied once.

    Args:
        comp: Unit composition (name -> count).
        rules: Game rules.

    Returns:
        Side state: unit_type -> list of HP values per individual unit.
    """
    state: SideState = {}
    for unit_type, count in comp.items():
        if count <= 0:
            continue
        base_hp = float(rules.units[unit_type].hp)
        hp_mult = 1.0
        for syn in rules.synergies:
            if syn.hp_bonus_pct > 0.0 and syn.unit == unit_type:
                if comp.get(syn.unit, 0) >= syn.threshold:
                    hp_mult += syn.hp_bonus_pct
        state[unit_type] = [base_hp * hp_mult] * count
    return state


_EMPTY_MULTS: dict[str, float] = {}


def _compute_atk_synergy_mults(
    state: SideState,
    synergies: list[SynergySpec],
) -> dict[str, float]:
    """Compute ATK synergy multipliers based on current alive unit counts.

    Checked each round; deactivates when units fall below threshold.

    Args:
        state: Current side state.
        synergies: Synergy specs from rules.

    Returns:
        Dict mapping unit_type to ATK multiplier (1.0 if no synergy active).
    """
    if not synergies:
        return _EMPTY_MULTS
    mults: dict[str, float] = {}
    for syn in synergies:
        if syn.atk_bonus_pct > 0.0:
            alive_count = len(state.get(syn.unit, []))
            if alive_count >= syn.threshold:
                mults[syn.unit] = mults.get(syn.unit, 1.0) + syn.atk_bonus_pct
    return mults


def _resolve_attacks(
    attackers: SideState,
    defenders: SideState,
    atk_table: dict[tuple[str, str], float],
    atk_syn_mults: dict[str, float],
) -> dict[str, float]:
    """Resolve one side's attacks using greedy focus-fire targeting.

    Each attacker type targets the defender type it deals the most
    effective damage to. Ties broken alphabetically.

    Args:
        attackers: Attacking side state.
        defenders: Defending side state.
        atk_table: Precomputed (attacker, defender) -> effective ATK.
        atk_syn_mults: ATK synergy multipliers for attacking side.

    Returns:
        Damage map: defender_type -> total damage to receive.
    """
    damage_map: dict[str, float] = {}

    for a_type, a_units in attackers.items():
        if not a_units:
            continue
        num_attackers = len(a_units)

        best_target: str | None = None
        best_eff_atk = -1.0

        for d_type in defenders:
            if not defenders[d_type]:
                continue
            eff = atk_table.get((a_type, d_type), 0.0)
            if eff > best_eff_atk or (
                eff == best_eff_atk
                and (best_target is None or d_type < best_target)
            ):
                best_eff_atk = eff
                best_target = d_type

        if best_target is None:
            continue

        syn_mult = atk_syn_mults.get(a_type, 1.0)
        total_dmg = num_attackers * best_eff_atk * syn_mult
        damage_map[best_target] = damage_map.get(best_target, 0.0) + total_dmg

    return damage_map


def _apply_damage(state: SideState, damage_map: dict[str, float]) -> None:
    """Apply damage to a side, killing individual units sequentially.

    Overkill damage on a single unit is wasted (does not carry over
    to the next unit of a different type).

    Args:
        state: Side state to apply damage to (modified in place).
        damage_map: Damage to apply per defender type.
    """
    for d_type, total_dmg in damage_map.items():
        units = state.get(d_type)
        if not units:
            continue
        remaining_dmg = total_dmg
        for i in range(len(units)):
            if remaining_dmg <= 0.0:
                break
            if units[i] <= remaining_dmg:
                remaining_dmg -= units[i]
                units[i] = 0.0
            else:
                units[i] -= remaining_dmg
                remaining_dmg = 0.0


def _remove_dead(state: SideState) -> None:
    """Remove dead units (HP <= 0) from side state.

    Args:
        state: Side state (modified in place).
    """
    for unit_type in list(state.keys()):
        state[unit_type] = [hp for hp in state[unit_type] if hp > 0.0]
        if not state[unit_type]:
            del state[unit_type]


def _total_hp(state: SideState) -> float:
    """Calculate total remaining HP across all units.

    Args:
        state: Side state.

    Returns:
        Sum of all unit HP values.
    """
    return sum(sum(units) for units in state.values())


def comp_stat_sums(comp: Composition, rules: GameRules) -> tuple[int, int]:
    """Compute total ATK and HP for a composition (base stats only).

    Args:
        comp: Unit composition (name -> count).
        rules: Game rules.

    Returns:
        Tuple of (total_atk, total_hp).
    """
    total_atk = sum(
        count * rules.units[unit].atk
        for unit, count in comp.items()
        if unit in rules.units
    )
    total_hp = sum(
        count * rules.units[unit].hp
        for unit, count in comp.items()
        if unit in rules.units
    )
    return total_atk, total_hp


def comp_cost(comp: Composition, rules: GameRules) -> tuple[int, int]:
    """Calculate gold and mana cost for a composition.

    Args:
        comp: Unit composition (name -> count).
        rules: Game rules.

    Returns:
        Tuple of (gold_spent, mana_spent).
    """
    gold = sum(
        count * rules.units[name].cost_gold for name, count in comp.items()
    )
    mana = sum(
        count * rules.units[name].cost_mana for name, count in comp.items()
    )
    return gold, mana


def fix_budget_overflow(
    comp: Composition,
    rules: GameRules,
    budget_gold: int,
    budget_mana: int,
) -> tuple[Composition, bool]:
    """Reduce units to fit within budget constraints.

    Removes the most expensive unit (by gold cost) one at a time until
    the composition fits within budget. Guarantees at least one unit.

    Args:
        comp: Unit composition (name -> count).
        rules: Game rules.
        budget_gold: Gold budget limit.
        budget_mana: Mana budget limit.

    Returns:
        Tuple of (fixed_composition, was_fixed).
    """
    gold, mana = comp_cost(comp, rules)
    if gold <= budget_gold and mana <= budget_mana:
        return comp, False

    fixed = dict(comp)
    units_by_cost = sorted(
        rules.units.keys(),
        key=lambda n: rules.units[n].cost_gold,
        reverse=True,
    )

    for _ in range(100):
        gold, mana = comp_cost(fixed, rules)
        if gold <= budget_gold and mana <= budget_mana:
            break
        reduced = False
        for unit in units_by_cost:
            if fixed.get(unit, 0) > 0:
                fixed[unit] -= 1
                reduced = True
                break
        if not reduced:
            break

    if sum(fixed.values()) == 0:
        cheapest = min(
            rules.units.keys(), key=lambda n: rules.units[n].cost_gold,
        )
        fixed[cheapest] = 1

    return fixed, True


def _run_combat(
    player_comp: Composition,
    enemy_comp: Composition,
    rules: GameRules,
    terrain: TerrainSpec | None = None,
    atk_table: dict[tuple[str, str], float] | None = None,
) -> tuple[float, int, float, SideState, SideState]:
    """Run turn-based combat and return full post-battle state.

    Both sides attack simultaneously each round. Dead units are removed
    after each round. Combat ends when one or both sides are eliminated.

    Args:
        player_comp: Player unit composition (name -> count).
        enemy_comp: Enemy unit composition (name -> count).
        rules: Game rules containing unit specs, counters, terrain, synergies.
        terrain: Terrain for this battle, or None.
        atk_table: Precomputed ATK table. If None, computed internally.

    Returns:
        Tuple of (score, rounds, hp_remaining, player_state, enemy_state).
        score: in [0, 2]. >1 means player wins.
        rounds: number of combat rounds executed.
        hp_remaining: player's total surviving HP.
        player_state: surviving player SideState (unit_type -> [hp_values]).
        enemy_state: surviving enemy SideState.
    """
    total_player = sum(c for c in player_comp.values() if c > 0)
    total_enemy = sum(c for c in enemy_comp.values() if c > 0)
    if total_player == 0 or total_enemy == 0:
        return 0.0, 0, 0.0, {}, {}

    player_state = _build_side_state(player_comp, rules)
    enemy_state = _build_side_state(enemy_comp, rules)

    initial_player_hp = _total_hp(player_state)
    initial_enemy_hp = _total_hp(enemy_state)

    if atk_table is None:
        atk_table = _precompute_atk_table(rules, terrain)

    synergies = rules.synergies
    rounds_used = 0
    for _ in range(_MAX_ROUNDS):
        if not player_state or not enemy_state:
            break

        rounds_used += 1

        player_syn = _compute_atk_synergy_mults(player_state, synergies)
        enemy_syn = _compute_atk_synergy_mults(enemy_state, synergies)

        player_dmg = _resolve_attacks(
            player_state, enemy_state, atk_table, player_syn,
        )
        enemy_dmg = _resolve_attacks(
            enemy_state, player_state, atk_table, enemy_syn,
        )

        _apply_damage(enemy_state, player_dmg)
        _apply_damage(player_state, enemy_dmg)

        _remove_dead(player_state)
        _remove_dead(enemy_state)

    surviving_player_hp = _total_hp(player_state)
    surviving_enemy_hp = _total_hp(enemy_state)

    player_alive = surviving_player_hp > 0.0
    enemy_alive = surviving_enemy_hp > 0.0

    if player_alive and not enemy_alive:
        score = 1.0 + (surviving_player_hp / initial_player_hp)
    elif enemy_alive and not player_alive:
        score = 1.0 - (surviving_enemy_hp / initial_enemy_hp)
    elif not player_alive and not enemy_alive:
        score = 1.0
    else:
        ratio = surviving_player_hp / (surviving_player_hp + surviving_enemy_hp)
        score = ratio * 2.0

    return score, rounds_used, surviving_player_hp, player_state, enemy_state


def score_combat_detailed(
    player_comp: Composition,
    enemy_comp: Composition,
    rules: GameRules,
    terrain: TerrainSpec | None = None,
    atk_table: dict[tuple[str, str], float] | None = None,
) -> tuple[float, int, float]:
    """Run turn-based combat simulation and return detailed results.

    Both sides attack simultaneously each round. Dead units are removed
    after each round. Combat ends when one or both sides are eliminated.

    Args:
        player_comp: Player unit composition (name -> count).
        enemy_comp: Enemy unit composition (name -> count).
        rules: Game rules containing unit specs, counters, terrain, synergies.
        terrain: Terrain for this battle, or None.
        atk_table: Precomputed ATK table. If None, computed internally.

    Returns:
        Tuple of (score, rounds, hp_remaining).
        score: in [0, 2]. >1 means player wins.
        rounds: number of combat rounds executed.
        hp_remaining: player's total surviving HP.
    """
    score, rounds_used, hp_remaining, _, _ = _run_combat(
        player_comp, enemy_comp, rules, terrain, atk_table,
    )
    return score, rounds_used, hp_remaining


def score_combat_with_survivors(
    player_comp: Composition,
    enemy_comp: Composition,
    rules: GameRules,
    terrain: TerrainSpec | None = None,
    atk_table: dict[tuple[str, str], float] | None = None,
) -> tuple[float, int, float, SideState]:
    """Run combat and return player's surviving state.

    Args:
        player_comp: Player unit composition (name -> count).
        enemy_comp: Enemy unit composition (name -> count).
        rules: Game rules containing unit specs, counters, terrain, synergies.
        terrain: Terrain for this battle, or None.
        atk_table: Precomputed ATK table. If None, computed internally.

    Returns:
        Tuple of (score, rounds, hp_remaining, player_survivor_state).
        player_survivor_state: {unit_type: [hp_values]} for surviving units.
    """
    score, rounds_used, hp_remaining, player_state, _ = _run_combat(
        player_comp, enemy_comp, rules, terrain, atk_table,
    )
    return score, rounds_used, hp_remaining, player_state


def survivors_to_comp(state: SideState) -> Composition:
    """Convert a SideState to a Composition by counting alive units.

    Args:
        state: Side state after combat ({unit_type: [hp_values]}).

    Returns:
        Composition dict ({unit_type: count}).
    """
    return {
        unit_type: len(hp_list)
        for unit_type, hp_list in state.items()
        if hp_list
    }


def merge_army(
    survivors: Composition,
    reinforcements: Composition,
) -> Composition:
    """Combine surviving units with newly produced reinforcements.

    Args:
        survivors: Units surviving from previous turn.
        reinforcements: Newly produced units.

    Returns:
        Combined composition.
    """
    merged: Composition = {}
    all_units = set(survivors) | set(reinforcements)
    for unit in all_units:
        total = survivors.get(unit, 0) + reinforcements.get(unit, 0)
        if total > 0:
            merged[unit] = total
    return merged


def score_combat(
    player_comp: Composition,
    enemy_comp: Composition,
    rules: GameRules,
    terrain: TerrainSpec | None = None,
    atk_table: dict[tuple[str, str], float] | None = None,
) -> float:
    """Score a player composition against an enemy via turn-based simulation.

    Wrapper around score_combat_detailed that returns only the score.

    Args:
        player_comp: Player unit composition (name -> count).
        enemy_comp: Enemy unit composition (name -> count).
        rules: Game rules containing unit specs, counters, terrain, synergies.
        terrain: Terrain for this battle, or None.
        atk_table: Precomputed ATK table. If None, computed internally.

    Returns:
        Score in [0, 2]. >1 means player wins, <1 means enemy wins,
        =1 means draw. Higher is better for the player.
    """
    return score_combat_detailed(
        player_comp, enemy_comp, rules, terrain, atk_table,
    )[0]


def enumerate_compositions(
    rules: GameRules,
    budget_gold: int,
    budget_mana: int = 0,
) -> list[Composition]:
    """Generate all valid unit compositions within budget constraints.

    A valid composition has at least one unit and total costs within
    both gold and mana budgets.

    Args:
        rules: Game rules containing unit specs.
        budget_gold: Maximum gold to spend.
        budget_mana: Maximum mana to spend. Defaults to 0 (Phase 1).

    Returns:
        List of all valid compositions (name -> count dicts).
    """
    unit_names = sorted(rules.units.keys())
    costs_gold = [rules.units[n].cost_gold for n in unit_names]
    costs_mana = [rules.units[n].cost_mana for n in unit_names]
    max_counts = [budget_gold // cg for cg in costs_gold]

    compositions: list[Composition] = []
    for counts in product(*(range(m + 1) for m in max_counts)):
        total_gold = sum(c * cg for c, cg in zip(counts, costs_gold))
        if total_gold > budget_gold:
            continue

        total_mana = sum(c * cm for c, cm in zip(counts, costs_mana))
        if total_mana > budget_mana:
            continue

        if sum(counts) == 0:
            continue

        comp = {unit_names[i]: counts[i] for i in range(len(unit_names))}
        compositions.append(comp)

    return compositions


def _comp_sort_key(
    comp: Composition, rules: GameRules,
) -> tuple[int, int, str]:
    """Generate a sort key for tiebreaking compositions.

    Prefers higher gold spent, then higher mana spent, then alphabetical.

    Args:
        comp: Unit composition.
        rules: Game rules.

    Returns:
        Tuple for sorting.
    """
    gold, mana = comp_cost(comp, rules)
    canonical = tuple(sorted(comp.items()))
    return (-gold, -mana, str(canonical))


def score_all_compositions(
    compositions: list[Composition],
    enemy_comp: Composition,
    rules: GameRules,
    terrain: TerrainSpec | None = None,
) -> list[CombatResult]:
    """Score all compositions against an enemy and return sorted results.

    Computes the ATK table once and reuses it for all compositions,
    avoiding redundant simulation when multiple queries (e.g. per-disposition
    selection) need the same scores.

    Args:
        compositions: Pre-computed valid compositions.
        enemy_comp: Enemy unit composition.
        rules: Game rules.
        terrain: Terrain for combat scoring.

    Returns:
        List of CombatResult sorted by descending score, with ties
        broken by higher resource spend then alphabetical order.
        Empty list if no compositions provided.
    """
    if not compositions:
        return []

    atk_table = _precompute_atk_table(rules, terrain)
    results = []
    for comp in compositions:
        score, rounds, hp_rem = score_combat_detailed(
            comp, enemy_comp, rules, terrain, atk_table,
        )
        results.append(CombatResult(
            comp=comp, score=score, rounds=rounds, hp_remaining=hp_rem,
        ))
    results.sort(key=lambda cr: (-cr.score, _comp_sort_key(cr.comp, rules)))
    return results


def find_disposition_comp(
    scored_compositions: list[CombatResult],
    rules: GameRules,
    disposition: str,
    optimal_score: float,
    threshold: float = 0.7,
) -> tuple[CombatResult, bool, bool]:
    """Select the best composition for a given play-style disposition.

    Filters compositions to those within a score threshold of the optimal,
    then picks the one that best matches the disposition:
    - aggressive: fewest rounds to win (fastest kill).
    - defensive: highest surviving HP after combat.
    - balanced: the optimal composition (first in scored list).

    Args:
        scored_compositions: Output of score_all_compositions() (sorted).
        rules: Game rules containing unit specs.
        disposition: One of "aggressive", "balanced", "defensive".
        optimal_score: The score of the balanced-optimal composition.
        threshold: Minimum score ratio vs optimal (default 0.7).

    Returns:
        Tuple of (CombatResult, is_fallback, same_as_balanced).
        is_fallback is True when no composition met the threshold.
        same_as_balanced is True when the chosen comp equals the optimal.
    """
    if not scored_compositions:
        empty = CombatResult(comp={}, score=0.0, rounds=0, hp_remaining=0.0)
        return empty, True, True

    best = scored_compositions[0]

    if disposition == "balanced":
        return best, False, True

    min_score = optimal_score * threshold
    candidates = [
        cr for cr in scored_compositions if cr.score >= min_score
    ]

    if not candidates:
        return best, True, True

    if disposition == "aggressive":
        candidates.sort(key=lambda cr: (cr.rounds, -cr.score))
    else:  # defensive
        candidates.sort(key=lambda cr: (-cr.hp_remaining, -cr.score))

    chosen = candidates[0]
    same_as_balanced = chosen.comp == best.comp

    return chosen, False, same_as_balanced


def find_optimal(
    rules: GameRules,
    enemy_comp: Composition,
    budget_gold: int,
    budget_mana: int = 0,
    compositions: list[Composition] | None = None,
    terrain: TerrainSpec | None = None,
) -> tuple[Composition, float]:
    """Find the optimal player composition against an enemy via brute force.

    Args:
        rules: Game rules.
        enemy_comp: Enemy unit composition.
        budget_gold: Player's gold budget.
        budget_mana: Player's mana budget. Defaults to 0 (Phase 1).
        compositions: Pre-computed valid compositions. If None, enumerates.
        terrain: Terrain for combat scoring.

    Returns:
        Tuple of (best_composition, best_score).
        Returns empty composition with score 0.0 if no valid compositions.
    """
    if compositions is None:
        compositions = enumerate_compositions(rules, budget_gold, budget_mana)
    if not compositions:
        return {}, 0.0

    atk_table = _precompute_atk_table(rules, terrain)

    best_comp = compositions[0]
    best_score = score_combat(best_comp, enemy_comp, rules, terrain, atk_table)
    best_key = _comp_sort_key(best_comp, rules)

    for comp in compositions[1:]:
        s = score_combat(comp, enemy_comp, rules, terrain, atk_table)
        if s > best_score:
            best_score = s
            best_comp = comp
            best_key = _comp_sort_key(comp, rules)
        elif s == best_score:
            key = _comp_sort_key(comp, rules)
            if key < best_key:
                best_comp = comp
                best_key = key

    return best_comp, best_score
