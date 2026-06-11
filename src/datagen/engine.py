"""Turn-based combat simulation engine and brute-force composition optimizer."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.datagen.rules import GameRules, SynergySpec, TerrainSpec, UnitSpec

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
    Only per-unit-type ``atk_bonus_pct`` synergies. Team-wide synergies
    (team_atk_bonus_pct) are computed separately via
    ``_compute_team_modifiers``.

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
        if syn.unit == "*" or syn.atk_bonus_pct <= 0.0:
            continue
        alive_count = len(state.get(syn.unit, []))
        if alive_count >= syn.threshold:
            mults[syn.unit] = mults.get(syn.unit, 1.0) + syn.atk_bonus_pct
    return mults


def _compute_team_modifiers(
    state: SideState,
    synergies: list[SynergySpec],
    units: dict[str, Any] | None = None,
) -> tuple[float, float, float]:
    """Compute team-wide modifiers from active synergies.

    Returns (team_atk_mult, team_damage_reduction, regen_amp).

    - team_atk_mult: multiplier applied on top of per-unit ATK
    - team_damage_reduction: fraction of damage reduced (multiplicative)
    - regen_amp: multiplier on per-healer regen (1 + sum of regen_amps)
    """
    if not synergies:
        return 1.0, 0.0, 1.0
    team_atk = 1.0
    team_dr = 0.0
    regen = 1.0
    role_present: dict[str, int] = {}
    if units is not None:
        for utype, alive in state.items():
            if not alive:
                continue
            role = getattr(units.get(utype), "role", None)
            if role:
                role_present[role] = role_present.get(role, 0) + len(alive)

    for syn in synergies:
        if syn.unit == "*":
            if not syn.requires_roles:
                continue
            if all(role_present.get(r, 0) >= syn.threshold
                   for r in syn.requires_roles):
                team_atk += syn.team_atk_bonus_pct
                team_dr += syn.team_damage_reduction
                regen += syn.regen_amp
            continue
        alive_count = len(state.get(syn.unit, []))
        if alive_count < syn.threshold:
            continue
        team_atk += syn.team_atk_bonus_pct
        team_dr += syn.team_damage_reduction
        regen += syn.regen_amp
    # Clamp damage reduction to [0, 0.95] to avoid degenerate immortality.
    team_dr = max(0.0, min(0.95, team_dr))
    return team_atk, team_dr, regen


# Front-line roles: these soak attacks while alive, shielding the back line.
FRONT_ROLES = frozenset({"melee", "charge", "tank"})


def _resolve_attacks(
    attackers: SideState,
    defenders: SideState,
    atk_table: dict[tuple[str, str], float],
    atk_syn_mults: dict[str, float],
    attacker_units: dict[str, Any] | None = None,
    round_number: int = 1,
    team_atk_mult: float = 1.0,
) -> dict[str, float]:
    """Resolve one side's attacks using greedy focus-fire targeting.

    Each attacker type targets the defender type it deals the most
    effective damage to. Ties broken alphabetically.

    v2.1 abilities applied (when ``attacker_units`` provided):
      - charge_round1: ATK x2 in round 1
      - armor_pierce_targets / armor_pierce_multiplier: extra multiplier
        when the chosen target is in the attacker's pierce list

    Args:
        attackers: Attacking side state.
        defenders: Defending side state.
        atk_table: Precomputed (attacker, defender) -> effective ATK.
        atk_syn_mults: ATK synergy multipliers for attacking side.
        attacker_units: Optional ``rules.units`` for ability lookups.
            When ``None``, no per-unit abilities applied (v2.0 behavior).
        round_number: 1-indexed current round (for round1-only abilities).
        team_atk_mult: Multiplier from team-wide synergies (mixed_arms etc.).

    Returns:
        Damage map: defender_type -> total damage to receive.
    """
    damage_map: dict[str, float] = {}

    # Front-line priority: while any front-line defender type is alive, the
    # back line is shielded (attackers may only target the front). Requires
    # role info via attacker_units; without it, all defenders are targetable.
    front_alive: set[str] = set()
    if attacker_units is not None:
        front_alive = {
            d for d, ul in defenders.items()
            if ul and getattr(attacker_units.get(d), "role", None) in FRONT_ROLES
        }

    for a_type, a_units in attackers.items():
        if not a_units:
            continue
        num_attackers = len(a_units)

        # Determine per-unit ability multipliers.
        ability_mult = 1.0
        pierce_targets: list[str] = []
        pierce_mult = 1.0
        if attacker_units is not None:
            spec = attacker_units.get(a_type)
            ab = getattr(spec, "abilities", {}) or {}
            if round_number == 1 and ab.get("charge_round1"):
                ability_mult *= 2.0
            pierce_targets = list(ab.get("armor_pierce_targets", []) or [])
            pierce_mult = float(ab.get("armor_pierce_multiplier", 1.0))

        syn_mult = atk_syn_mults.get(a_type, 1.0)
        firepower_mult = (
            num_attackers * syn_mult * ability_mult * team_atk_mult
        )

        # Valid targets: front-line restricted; skip round-1 stealth (immune).
        eff_by_target: dict[str, float] = {}
        for d_type in defenders:
            if not defenders[d_type]:
                continue
            if front_alive and d_type not in front_alive:
                continue  # back line shielded while front-line units remain
            if round_number == 1 and attacker_units is not None:
                ab_d = getattr(attacker_units.get(d_type), "abilities", {}) or {}
                if ab_d.get("stealth_round1"):
                    continue
            eff = atk_table.get((a_type, d_type), 0.0)
            if d_type in pierce_targets:
                eff *= pierce_mult
            if eff > 0.0:
                eff_by_target[d_type] = eff

        # Focus the best counter first; once a target's units are dead, the
        # overkill spills to the next target so a thin front line cannot soak
        # the whole attack. The last target absorbs any remainder (wasted only
        # if there is nowhere left to spill, as before).
        ordered = sorted(eff_by_target, key=lambda d: (-eff_by_target[d], d))
        firepower = 1.0  # fraction of this attacker type's attacks remaining
        for i, d_type in enumerate(ordered):
            if firepower <= 0.0:
                break
            rate = eff_by_target[d_type] * firepower_mult
            cap = sum(defenders[d_type])
            if i == len(ordered) - 1:
                use = firepower  # nowhere left to spill: dump the remainder
            else:
                use = min(firepower, cap / rate)
            damage_map[d_type] = damage_map.get(d_type, 0.0) + use * rate
            firepower -= use

    return damage_map


def _apply_damage(
    state: SideState,
    damage_map: dict[str, float],
    defender_units: dict[str, Any] | None = None,
    round_number: int = 1,
    team_dmg_reduction: float = 0.0,
) -> None:
    """Apply damage to a side, killing individual units sequentially.

    Overkill damage on a single unit is wasted (does not carry over
    to the next unit of a different type).

    v2.1 abilities applied (when ``defender_units`` provided):
      - stealth_round1: damage taken is 0 in round 1
      - damage_reduction: scales incoming damage (multiplicative with team)

    Args:
        state: Side state to apply damage to (modified in place).
        damage_map: Damage to apply per defender type.
        defender_units: Optional ``rules.units`` for ability lookups.
        round_number: 1-indexed current round.
        team_dmg_reduction: Team-wide damage reduction fraction [0, 1).
    """
    for d_type, total_dmg in damage_map.items():
        units = state.get(d_type)
        if not units:
            continue
        adjusted_dmg = total_dmg
        if defender_units is not None:
            spec = defender_units.get(d_type)
            ab = getattr(spec, "abilities", {}) or {}
            if round_number == 1 and ab.get("stealth_round1"):
                continue  # immune in round 1
            unit_dr = float(ab.get("damage_reduction", 0.0))
            adjusted_dmg *= (1.0 - unit_dr) * (1.0 - team_dmg_reduction)
        remaining_dmg = adjusted_dmg
        for i in range(len(units)):
            if remaining_dmg <= 0.0:
                break
            if units[i] <= remaining_dmg:
                remaining_dmg -= units[i]
                units[i] = 0.0
            else:
                units[i] -= remaining_dmg
                remaining_dmg = 0.0


def _apply_regen(
    state: SideState,
    units: dict[str, Any],
    initial_max_hp: dict[str, float],
    regen_amp: float = 1.0,
) -> None:
    """End-of-round healing.

    For each surviving healer (with regen_per_round ability), heal the
    single ally unit with the lowest current HP%. ``regen_amp`` scales
    the per-healer amount (e.g., 1.5 from healer_chorus synergy).
    """
    healer_count = 0
    regen_amount = 0.0
    for utype, ulist in state.items():
        if not ulist:
            continue
        spec = units.get(utype)
        ab = getattr(spec, "abilities", {}) or {}
        per_unit = float(ab.get("regen_per_round", 0.0))
        if per_unit > 0.0:
            healer_count += len(ulist)
            regen_amount += per_unit * len(ulist)
    if healer_count == 0 or regen_amount == 0.0:
        return
    total_heal = regen_amount * regen_amp
    # Find the (utype, idx) with the lowest current_hp / max_hp ratio.
    target_utype: str | None = None
    target_idx: int = -1
    lowest_ratio = 2.0
    for utype, ulist in state.items():
        max_hp = initial_max_hp.get(utype, 1.0)
        for i, hp in enumerate(ulist):
            if hp <= 0.0 or hp >= max_hp:
                continue
            ratio = hp / max_hp
            if ratio < lowest_ratio:
                lowest_ratio = ratio
                target_utype = utype
                target_idx = i
    if target_utype is None:
        return
    max_hp = initial_max_hp.get(target_utype, 0.0)
    state[target_utype][target_idx] = min(
        max_hp, state[target_utype][target_idx] + total_heal,
    )


def _apply_volley(
    attackers: SideState,
    defenders: SideState,
    atk_table: dict[tuple[str, str], float],
    atk_syn_mults: dict[str, float],
    attacker_units: dict[str, Any],
    defender_units: dict[str, Any],
    round_number: int,
    team_atk_mult: float,
    team_dmg_reduction: float,
) -> None:
    """End-of-round extra attack for unit types with ``volley_threshold``.

    For each attacker type whose alive count >= volley_threshold, those
    units perform one extra attack pass after the normal round resolves
    (so volley does not preempt enemy retaliation — important balance fix
    after observing first-strike wipes in v2.1 sanity tests).

    Synergy ATK multipliers (``atk_syn_mults``) are applied to volley
    attacks too — e.g., archer_formation +10% benefits volley as well.
    """
    extra_dmg: dict[str, float] = {}
    for a_type, a_units in attackers.items():
        if not a_units:
            continue
        spec = attacker_units.get(a_type)
        ab = getattr(spec, "abilities", {}) or {}
        thr = ab.get("volley_threshold")
        if thr is None or len(a_units) < int(thr):
            continue
        single_type_state: SideState = {a_type: a_units}
        d = _resolve_attacks(
            single_type_state, defenders, atk_table, atk_syn_mults,
            attacker_units=attacker_units,
            round_number=round_number,
            team_atk_mult=team_atk_mult,
        )
        for k, v in d.items():
            extra_dmg[k] = extra_dmg.get(k, 0.0) + v
    if extra_dmg:
        _apply_damage(
            defenders, extra_dmg,
            defender_units=defender_units,
            round_number=round_number,
            team_dmg_reduction=team_dmg_reduction,
        )
        _remove_dead(defenders)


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
    trace_out: list[dict] | None = None,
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
    units = rules.units

    # Per-unit-type initial max HP (after HP synergies) — used by regen
    # to know when an ally is "fully healed" so we don't overheal.
    initial_max_hp: dict[str, float] = {}
    for utype, alive in player_state.items():
        if alive:
            initial_max_hp[utype] = max(alive)
    enemy_initial_max_hp: dict[str, float] = {}
    for utype, alive in enemy_state.items():
        if alive:
            enemy_initial_max_hp[utype] = max(alive)

    def _snapshot(rnd: int) -> dict:
        return {
            "round": rnd,
            "player": {u: len(hps) for u, hps in player_state.items() if hps},
            "enemy": {u: len(hps) for u, hps in enemy_state.items() if hps},
            "player_hp": round(_total_hp(player_state), 1),
            "enemy_hp": round(_total_hp(enemy_state), 1),
            "player_units": {
                u: [round(h / max(1e-6, initial_max_hp.get(u, 1.0)), 3) for h in hps]
                for u, hps in player_state.items() if hps
            },
            "enemy_units": {
                u: [round(h / max(1e-6, enemy_initial_max_hp.get(u, 1.0)), 3) for h in hps]
                for u, hps in enemy_state.items() if hps
            },
        }

    if trace_out is not None:
        trace_out.append(_snapshot(0))

    rounds_used = 0
    for _ in range(_MAX_ROUNDS):
        if not player_state or not enemy_state:
            break

        rounds_used += 1

        player_syn = _compute_atk_synergy_mults(player_state, synergies)
        enemy_syn = _compute_atk_synergy_mults(enemy_state, synergies)

        # v2.1 team modifiers
        p_team_atk, p_team_dr, p_regen_amp = _compute_team_modifiers(
            player_state, synergies, units,
        )
        e_team_atk, e_team_dr, e_regen_amp = _compute_team_modifiers(
            enemy_state, synergies, units,
        )

        # Normal simultaneous round
        player_dmg = _resolve_attacks(
            player_state, enemy_state, atk_table, player_syn,
            attacker_units=units, round_number=rounds_used,
            team_atk_mult=p_team_atk,
        )
        enemy_dmg = _resolve_attacks(
            enemy_state, player_state, atk_table, enemy_syn,
            attacker_units=units, round_number=rounds_used,
            team_atk_mult=e_team_atk,
        )

        _apply_damage(
            enemy_state, player_dmg,
            defender_units=units, round_number=rounds_used,
            team_dmg_reduction=e_team_dr,
        )
        _apply_damage(
            player_state, enemy_dmg,
            defender_units=units, round_number=rounds_used,
            team_dmg_reduction=p_team_dr,
        )

        _remove_dead(player_state)
        _remove_dead(enemy_state)

        # v2.1 end-of-round volley (no first-strike preemption — both sides
        # already exchanged normal attacks; volley adds sustained DPS).
        if player_state and enemy_state:
            _apply_volley(
                player_state, enemy_state, atk_table, player_syn,
                units, units, rounds_used, p_team_atk, e_team_dr,
            )
        if player_state and enemy_state:
            _apply_volley(
                enemy_state, player_state, atk_table, enemy_syn,
                units, units, rounds_used, e_team_atk, p_team_dr,
            )

        # v2.1 end-of-round healer regen (after deaths so dead healers don't heal)
        _apply_regen(player_state, units, initial_max_hp, p_regen_amp)
        _apply_regen(enemy_state, units, enemy_initial_max_hp, e_regen_amp)

        if trace_out is not None:
            trace_out.append(_snapshot(rounds_used))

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


def score_combat_with_trace(
    player_comp: Composition,
    enemy_comp: Composition,
    rules: GameRules,
    terrain: TerrainSpec | None = None,
) -> tuple[float, int, float, SideState, list[dict]]:
    """Run combat and return a per-round trace for replay/visualization.

    Returns ``(score, rounds, hp_remaining, player_survivors, trace)``.
    ``trace`` is a list of per-round snapshots
    ``{round, player, enemy, player_hp, enemy_hp}`` starting at round 0
    (initial state) — suitable for a client to animate the battle.
    """
    trace: list[dict] = []
    score, rounds, hp_remaining, player_state, _enemy_state = _run_combat(
        player_comp, enemy_comp, rules, terrain, trace_out=trace,
    )
    return score, rounds, hp_remaining, player_state, trace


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
