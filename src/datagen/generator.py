"""Scenario generator and CLI for creating training/evaluation datasets."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import random
from pathlib import Path
from typing import Any, Callable

from src.datagen.engine import (
    CombatResult,
    Composition,
    comp_cost,
    comp_stat_sums,
    enumerate_compositions,
    find_disposition_comp,
    merge_army,
    score_all_compositions,
    score_combat_with_survivors,
    survivors_to_comp,
)
from src.datagen.rules import GameRules, TerrainSpec, load_rules

SYSTEM_PROMPT_TEMPLATE = (
    "You are a strategy game AI advisor.\n"
    "Play style: {disposition} -- {disposition_desc}\n"
    "\n"
    "Available function:\n"
    "produce_units({params}) -> Produces the specified number of each unit type."
)

DISPOSITION_DESCRIPTIONS: dict[str, str] = {
    "aggressive": (
        "Prioritize high damage output. "
        "Favor offensive units over tanks and healers."
    ),
    "balanced": (
        "Find the optimal balance between offense and defense."
    ),
    "defensive": (
        "Prioritize survivability. "
        "Favor tanks and healers to outlast the enemy."
    ),
}


def build_system_prompt(
    rules: GameRules,
    disposition: str = "balanced",
    custom_desc: str | None = None,
) -> str:
    """Build system prompt dynamically from rules and disposition.

    Args:
        rules: Game rules containing unit definitions.
        disposition: Play style key from DISPOSITION_DESCRIPTIONS.
        custom_desc: If provided, overrides the default disposition description.

    Returns:
        Formatted system prompt string.
    """
    unit_names = sorted(rules.units.keys())
    params = ", ".join(f"{name}: int" for name in unit_names)
    desc = custom_desc if custom_desc is not None else DISPOSITION_DESCRIPTIONS[disposition]
    return SYSTEM_PROMPT_TEMPLATE.format(
        params=params,
        disposition=disposition,
        disposition_desc=desc,
    )

DIFFICULTY_WEIGHTS = {
    "easy": {"easy": 1.0, "medium": 0.0, "hard": 0.0},
    "medium": {"easy": 0.0, "medium": 1.0, "hard": 0.0},
    "hard": {"easy": 0.0, "medium": 0.0, "hard": 1.0},
    "balanced": {"easy": 0.3, "medium": 0.4, "hard": 0.3},
}


def _pick_difficulty(rng: random.Random, mode: str) -> str:
    """Sample a difficulty level according to the mode's distribution.

    Args:
        rng: Seeded random instance.
        mode: One of 'easy', 'medium', 'hard', 'balanced'.

    Returns:
        Sampled difficulty string.
    """
    weights = DIFFICULTY_WEIGHTS[mode]
    levels = list(weights.keys())
    probs = [weights[lv] for lv in levels]
    return rng.choices(levels, weights=probs, k=1)[0]


def _max_affordable(rules: GameRules, unit: str, gold: int, mana: int) -> int:
    """Calculate max units affordable within both gold and mana budgets.

    Args:
        rules: Game rules.
        unit: Unit type name.
        gold: Available gold.
        mana: Available mana.

    Returns:
        Maximum count of this unit that fits both budgets.
    """
    spec = rules.units[unit]
    max_by_gold = gold // spec.cost_gold if spec.cost_gold > 0 else 999
    if spec.cost_mana > 0:
        max_by_mana = mana // spec.cost_mana
        return min(max_by_gold, max_by_mana)
    return max_by_gold


def _generate_enemy_comp(
    rng: random.Random,
    rules: GameRules,
    budget_gold: int,
    budget_mana: int,
    difficulty: str,
) -> Composition:
    """Generate a random enemy composition for a given difficulty.

    Respects both gold and mana budgets.

    Args:
        rng: Seeded random instance.
        rules: Game rules.
        budget_gold: Gold budget for the enemy.
        budget_mana: Mana budget for the enemy.
        difficulty: One of 'easy', 'medium', 'hard'.

    Returns:
        Enemy composition dict.
    """
    unit_names = sorted(rules.units.keys())

    if difficulty == "easy":
        dominant = rng.choice(unit_names)
        dominant_ratio = rng.uniform(0.7, 1.0)
        dominant_gold = int(budget_gold * dominant_ratio)
        dominant_mana = int(budget_mana * dominant_ratio)

        count = _max_affordable(rules, dominant, dominant_gold, dominant_mana)
        comp: dict[str, int] = {}
        if count > 0:
            comp[dominant] = count
        spent_gold = count * rules.units[dominant].cost_gold
        spent_mana = count * rules.units[dominant].cost_mana
        rem_gold = budget_gold - spent_gold
        rem_mana = budget_mana - spent_mana

        if rem_gold > 0:
            candidates = [n for n in unit_names if n != dominant]
            if candidates:
                filler = rng.choice(candidates)
                filler_count = _max_affordable(
                    rules, filler, rem_gold, rem_mana,
                )
                if filler_count > 0:
                    comp[filler] = comp.get(filler, 0) + filler_count

    elif difficulty == "medium":
        chosen = rng.sample(unit_names, k=min(2, len(unit_names)))
        split = rng.uniform(0.35, 0.65)
        comp = {}
        rem_gold = budget_gold
        rem_mana = budget_mana
        for unit in chosen:
            spec = rules.units[unit]
            if spec.cost_gold <= rem_gold and spec.cost_mana <= rem_mana:
                comp[unit] = 1
                rem_gold -= spec.cost_gold
                rem_mana -= spec.cost_mana
        if rem_gold > 0 and comp:
            gold_budgets = [
                int(rem_gold * split), rem_gold - int(rem_gold * split),
            ]
            for unit, unit_gold in zip(chosen, gold_budgets):
                if unit not in comp:
                    continue
                extra = _max_affordable(rules, unit, unit_gold, rem_mana)
                if extra > 0:
                    comp[unit] += extra
                    rem_mana -= extra * rules.units[unit].cost_mana

    else:  # hard
        num_types = min(4, len(unit_names))
        chosen = rng.sample(unit_names, k=num_types)
        raw_weights = [rng.random() + 0.1 for _ in chosen]
        total_weight = sum(raw_weights)
        comp = {}
        rem_gold = budget_gold
        rem_mana = budget_mana
        for unit in chosen:
            spec = rules.units[unit]
            if spec.cost_gold <= rem_gold and spec.cost_mana <= rem_mana:
                comp[unit] = 1
                rem_gold -= spec.cost_gold
                rem_mana -= spec.cost_mana
        if rem_gold > 0:
            for i, unit in enumerate(chosen):
                if unit not in comp:
                    continue
                extra_gold = int(rem_gold * raw_weights[i] / total_weight)
                extra = _max_affordable(rules, unit, extra_gold, rem_mana)
                if extra > 0:
                    comp[unit] += extra
                    rem_mana -= extra * rules.units[unit].cost_mana

    total_units = sum(comp.get(n, 0) for n in unit_names)
    if total_units == 0:
        cheapest = min(
            unit_names,
            key=lambda n: rules.units[n].cost_gold,
        )
        comp[cheapest] = 1

    return {name: comp.get(name, 0) for name in unit_names}



def _format_user_prompt(
    enemy_comp: Composition,
    budget_gold: int,
    budget_mana: int,
    rules: GameRules,
    terrain_name: str | None = None,
    terrain_spec: TerrainSpec | None = None,
) -> str:
    """Format the user prompt describing the scenario.

    Adapts format based on Phase: Phase 1 omits mana, terrain, synergies.

    Args:
        enemy_comp: Enemy unit composition.
        budget_gold: Player's gold budget.
        budget_mana: Player's mana budget.
        rules: Game rules.
        terrain_name: Terrain name, or None.
        terrain_spec: TerrainSpec, or None. Avoids re-lookup if provided.

    Returns:
        Formatted user prompt string.
    """
    unit_names = sorted(rules.units.keys())

    enemy_parts = []
    for name in unit_names:
        count = enemy_comp.get(name, 0)
        if count > 0:
            enemy_parts.append(f"{name} x{count}")
    enemy_str = ", ".join(enemy_parts)

    cost_parts = []
    for name in unit_names:
        spec = rules.units[name]
        if spec.cost_mana > 0:
            cost_parts.append(f"{name}={spec.cost_gold}g+{spec.cost_mana}m")
        else:
            cost_parts.append(f"{name}={spec.cost_gold}g")
    cost_str = ", ".join(cost_parts)

    counter_parts = []
    for name in unit_names:
        for target in rules.counters.get(name, []):
            counter_parts.append(f"{name} beats {target}")
    counter_str = ", ".join(counter_parts) if counter_parts else "none"

    lines = [f"Enemy composition: {enemy_str}"]

    if budget_mana > 0:
        lines.append(f"Your budget: {budget_gold} gold, {budget_mana} mana")
    else:
        lines.append(f"Your budget: {budget_gold} gold")

    lines.append(f"Unit costs: {cost_str}")

    terrain = terrain_spec or (
        rules.terrains.get(terrain_name) if terrain_name else None
    )
    if terrain_name and terrain:
        if terrain.bonuses:
            bonus_parts = [
                f"{u} ATK x{m}" for u, m in sorted(terrain.bonuses.items())
            ]
            lines.append(f"Terrain: {terrain_name} ({', '.join(bonus_parts)})")
        else:
            lines.append(f"Terrain: {terrain_name} (no bonuses)")

    lines.append(f"Counters: {counter_str}")

    if rules.synergies:
        syn_parts = []
        for syn in rules.synergies:
            if syn.atk_bonus_pct > 0:
                syn_parts.append(
                    f"{syn.threshold}+ {syn.unit}: {syn.unit} ATK "
                    f"+{syn.atk_bonus_pct:.0%}"
                )
            if syn.hp_bonus_pct > 0:
                syn_parts.append(
                    f"{syn.threshold}+ {syn.unit}: {syn.unit} HP "
                    f"+{syn.hp_bonus_pct:.0%}"
                )
        lines.append(f"Synergies: {', '.join(syn_parts)}")

    return "\n".join(lines)


def _format_assistant_response(
    comp: Composition, rules: GameRules
) -> str:
    """Format the assistant response as a function call.

    Args:
        comp: Optimal unit composition.
        rules: Game rules.

    Returns:
        Function call string with all unit types included.
    """
    unit_names = sorted(rules.units.keys())
    args = ", ".join(f"{name}={comp.get(name, 0)}" for name in unit_names)
    return f"produce_units({args})"


def generate_scenario(
    rng: random.Random,
    rules: GameRules,
    difficulty_mode: str,
    scenario_id: int,
    dispositions: list[str],
    system_prompts: dict[str, str],
    budget_gold_range: tuple[int, int] | None = None,
    budget_mana_range: tuple[int, int] | None = None,
    disposition_threshold: float = 0.7,
    prompt_sampler: Callable[
        [random.Random, str], tuple[str, int]
    ] | None = None,
) -> list[dict[str, Any]] | None:
    """Generate training rows for a single scenario across dispositions.

    For each disposition, selects the appropriate composition and builds
    a separate training row with the disposition-specific system prompt.

    Args:
        rng: Seeded random instance.
        rules: Game rules.
        difficulty_mode: Difficulty distribution mode.
        scenario_id: Numeric ID for this scenario.
        dispositions: List of disposition keys to generate rows for.
        system_prompts: Pre-built system prompts keyed by disposition.
        budget_gold_range: Override gold budget (min, max). None uses rules.
        budget_mana_range: Override mana budget (min, max). None uses rules.
        disposition_threshold: Min score ratio vs optimal for disposition
            selection (default 0.7).
        prompt_sampler: If provided, called with (rng, disposition) to get
            a varied (description, index) pair. Overrides system_prompts.

    Returns:
        List of scenario dicts (one per disposition), or None if filtered.
    """
    difficulty = _pick_difficulty(rng, difficulty_mode)

    gold_min, gold_max = budget_gold_range or (
        rules.budget_gold_min, rules.budget_gold_max,
    )
    budget_gold = rng.randint(gold_min, gold_max)

    if rules.budget_mana_max > 0:
        mana_min, mana_max = budget_mana_range or (
            rules.budget_mana_min, rules.budget_mana_max,
        )
        budget_mana = rng.randint(mana_min, mana_max)
    else:
        budget_mana = 0

    terrain = None
    terrain_name = None
    if rules.terrains:
        terrain_name = rng.choice(sorted(rules.terrains.keys()))
        terrain = rules.terrains[terrain_name]

    enemy_comp = _generate_enemy_comp(
        rng, rules, budget_gold, budget_mana, difficulty,
    )

    valid_comps = enumerate_compositions(rules, budget_gold, budget_mana)
    if len(valid_comps) <= 1:
        return None

    scored = score_all_compositions(valid_comps, enemy_comp, rules, terrain)
    if not scored:
        return None

    optimal = scored[0]

    unit_names = sorted(rules.units.keys())
    full_optimal = {name: optimal.comp.get(name, 0) for name in unit_names}

    user_content = _format_user_prompt(
        enemy_comp, budget_gold, budget_mana,
        rules, terrain_name, terrain,
    )

    rows: list[dict[str, Any]] = []
    for disp in dispositions:
        disp_result, fallback, same_bal = find_disposition_comp(
            scored, rules, disp, optimal.score, disposition_threshold,
        )
        full_disp = {name: disp_result.comp.get(name, 0) for name in unit_names}
        disp_atk, disp_hp = comp_stat_sums(full_disp, rules)
        gold_spent, mana_spent = comp_cost(full_disp, rules)

        if prompt_sampler is not None:
            desc, var_idx = prompt_sampler(rng, disp)
            sys_content = build_system_prompt(rules, disp, custom_desc=desc)
        else:
            sys_content = system_prompts[disp]
            var_idx = -1

        rows.append({
            "id": f"scenario_{scenario_id:05d}_{disp}",
            "messages": [
                {
                    "role": "system",
                    "content": sys_content,
                },
                {"role": "user", "content": user_content},
                {
                    "role": "assistant",
                    "content": _format_assistant_response(full_disp, rules),
                },
            ],
            "metadata": {
                "budget": budget_gold,
                "budget_mana": budget_mana,
                "terrain": terrain_name,
                "enemy_comp": enemy_comp,
                "optimal_comp": full_optimal,
                "disposition": disp,
                "disposition_comp": full_disp,
                "disposition_atk_sum": disp_atk,
                "disposition_hp_sum": disp_hp,
                "disposition_rounds": disp_result.rounds,
                "disposition_hp_remaining": round(disp_result.hp_remaining, 2),
                "disposition_fallback": fallback,
                "disposition_same_as_balanced": same_bal,
                "disposition_score_ratio": round(disp_result.score, 4),
                "gold_spent": gold_spent,
                "mana_spent": mana_spent,
                "score_ratio": round(optimal.score, 4),
                "difficulty": difficulty,
                "prompt_variation_idx": var_idx,
            },
        })

    return rows


def _format_turn2_user_prompt(
    turn1_score: float,
    turn1_rounds: int,
    survivors: Composition,
    turn1_comp: Composition,
    enemy_comp_t2: Composition,
    budget_gold_t2: int,
    budget_mana_t2: int,
    rules: GameRules,
) -> str:
    """Format compact turn 2 user prompt with turn 1 context.

    Omits unit costs, counters, synergies (already stated in turn 1).
    Only shows turn 1 result, survivors, new enemy, and new budget.

    Args:
        turn1_score: Combat score from turn 1.
        turn1_rounds: Rounds used in turn 1 combat.
        survivors: Surviving unit composition from turn 1.
        turn1_comp: Player's turn 1 composition (for context).
        enemy_comp_t2: New enemy wave for turn 2.
        budget_gold_t2: Turn 2 gold budget.
        budget_mana_t2: Turn 2 mana budget.
        rules: Game rules.

    Returns:
        Formatted turn 2 user prompt string.
    """
    unit_names = sorted(rules.units.keys())

    if turn1_score > 1.0:
        result_str = "Victory"
    elif turn1_score == 1.0:
        result_str = "Draw"
    else:
        result_str = "Defeat"

    surv_parts = []
    for name in unit_names:
        count = survivors.get(name, 0)
        if count > 0:
            surv_parts.append(f"{name} x{count}")
    surv_str = ", ".join(surv_parts) if surv_parts else "none"

    your_parts = []
    for name in unit_names:
        count = turn1_comp.get(name, 0)
        if count > 0:
            your_parts.append(f"{name} x{count}")
    your_str = ", ".join(your_parts)

    enemy_parts = []
    for name in unit_names:
        count = enemy_comp_t2.get(name, 0)
        if count > 0:
            enemy_parts.append(f"{name} x{count}")
    enemy_str = ", ".join(enemy_parts)

    lines = [
        f"Previous turn: You chose {your_str}.",
        f"Result: {result_str} in {turn1_rounds} rounds. "
        f"Survivors: {surv_str}.",
        f"New enemy wave: {enemy_str}",
    ]

    if budget_mana_t2 > 0:
        lines.append(f"Your budget: {budget_gold_t2} gold, {budget_mana_t2} mana")
    else:
        lines.append(f"Your budget: {budget_gold_t2} gold")

    return "\n".join(lines)


def generate_multi_turn_scenario(
    rng: random.Random,
    rules: GameRules,
    difficulty_mode: str,
    scenario_id: int,
    dispositions: list[str],
    system_prompts: dict[str, str],
    budget_gold_range: tuple[int, int] | None = None,
    budget_mana_range: tuple[int, int] | None = None,
    disposition_threshold: float = 0.7,
    prompt_sampler: Callable[
        [random.Random, str], tuple[str, int]
    ] | None = None,
) -> list[dict[str, Any]] | None:
    """Generate training rows for a 2-turn multi-turn scenario.

    Turn 1: standard scenario (enemy wave 1 + budget 1).
    Turn 2: new enemy wave + new budget, with turn 1 survivors carrying
    over. The model produces additional units to reinforce survivors.

    Args:
        rng: Seeded random instance.
        rules: Game rules.
        difficulty_mode: Difficulty distribution mode.
        scenario_id: Numeric ID for this scenario.
        dispositions: List of disposition keys to generate rows for.
        system_prompts: Pre-built system prompts keyed by disposition.
        budget_gold_range: Override gold/mana budget ranges.
        budget_mana_range: Override gold/mana budget ranges.
        disposition_threshold: Min score ratio vs optimal.
        prompt_sampler: If provided, varies system prompt per row.

    Returns:
        List of scenario dicts (one per disposition), or None if filtered.
    """
    # --- Turn 1 setup ---
    difficulty_t1 = _pick_difficulty(rng, difficulty_mode)

    gold_min, gold_max = budget_gold_range or (
        rules.budget_gold_min, rules.budget_gold_max,
    )
    budget_gold_t1 = rng.randint(gold_min, gold_max)

    if rules.budget_mana_max > 0:
        mana_min, mana_max = budget_mana_range or (
            rules.budget_mana_min, rules.budget_mana_max,
        )
        budget_mana_t1 = rng.randint(mana_min, mana_max)
    else:
        budget_mana_t1 = 0

    terrain = None
    terrain_name = None
    if rules.terrains:
        terrain_name = rng.choice(sorted(rules.terrains.keys()))
        terrain = rules.terrains[terrain_name]

    enemy_comp_t1 = _generate_enemy_comp(
        rng, rules, budget_gold_t1, budget_mana_t1, difficulty_t1,
    )

    valid_comps_t1 = enumerate_compositions(
        rules, budget_gold_t1, budget_mana_t1,
    )
    if len(valid_comps_t1) <= 1:
        return None

    scored_t1 = score_all_compositions(
        valid_comps_t1, enemy_comp_t1, rules, terrain,
    )
    if not scored_t1:
        return None

    optimal_t1 = scored_t1[0]

    # --- Turn 2 setup ---
    difficulty_t2 = _pick_difficulty(rng, difficulty_mode)
    budget_gold_t2 = rng.randint(gold_min, gold_max)
    if rules.budget_mana_max > 0:
        budget_mana_t2 = rng.randint(mana_min, mana_max)
    else:
        budget_mana_t2 = 0

    enemy_comp_t2 = _generate_enemy_comp(
        rng, rules, budget_gold_t2, budget_mana_t2, difficulty_t2,
    )

    # --- Build rows per disposition ---
    unit_names = sorted(rules.units.keys())
    user_content_t1 = _format_user_prompt(
        enemy_comp_t1, budget_gold_t1, budget_mana_t1,
        rules, terrain_name, terrain,
    )

    rows: list[dict[str, Any]] = []
    for disp in dispositions:
        # Turn 1: select disposition-appropriate composition
        disp_result_t1, fallback_t1, _ = find_disposition_comp(
            scored_t1, rules, disp, optimal_t1.score, disposition_threshold,
        )
        full_t1 = {name: disp_result_t1.comp.get(name, 0) for name in unit_names}

        # Simulate turn 1 combat to get survivors
        score_t1, rounds_t1, hp_t1, survivor_state = (
            score_combat_with_survivors(full_t1, enemy_comp_t1, rules, terrain)
        )
        survivor_comp = survivors_to_comp(survivor_state)

        # Filter: skip if total wipe (no survivors = no multi-turn signal)
        if not survivor_comp or sum(survivor_comp.values()) == 0:
            return None

        # Turn 2: enumerate additions within budget 2, combine with survivors
        valid_additions = enumerate_compositions(
            rules, budget_gold_t2, budget_mana_t2,
        )
        # Include "add nothing" option (survivors fight alone)
        valid_additions.append({name: 0 for name in unit_names})

        # Score each (survivors + addition) vs enemy wave 2
        combined_comps = [
            merge_army(survivor_comp, addition)
            for addition in valid_additions
        ]
        scored_t2 = score_all_compositions(
            combined_comps, enemy_comp_t2, rules, terrain,
        )
        if not scored_t2:
            return None

        optimal_t2 = scored_t2[0]

        # Find disposition-appropriate turn 2 combined comp
        disp_result_t2, fallback_t2, same_bal_t2 = find_disposition_comp(
            scored_t2, rules, disp, optimal_t2.score, disposition_threshold,
        )

        # Extract the addition = combined - survivors
        full_combined = {
            name: disp_result_t2.comp.get(name, 0) for name in unit_names
        }
        full_addition = {
            name: max(full_combined.get(name, 0) - survivor_comp.get(name, 0), 0)
            for name in unit_names
        }

        # Prompt variation
        if prompt_sampler is not None:
            desc, var_idx = prompt_sampler(rng, disp)
            sys_content = build_system_prompt(rules, disp, custom_desc=desc)
        else:
            sys_content = system_prompts[disp]
            var_idx = -1

        # Turn 2 user prompt
        user_content_t2 = _format_turn2_user_prompt(
            score_t1, rounds_t1, survivor_comp, full_t1,
            enemy_comp_t2, budget_gold_t2, budget_mana_t2, rules,
        )

        gold_spent_t1, mana_spent_t1 = comp_cost(full_t1, rules)
        gold_spent_t2, mana_spent_t2 = comp_cost(full_addition, rules)

        rows.append({
            "id": f"scenario_{scenario_id:05d}_{disp}",
            "messages": [
                {"role": "system", "content": sys_content},
                {"role": "user", "content": user_content_t1},
                {
                    "role": "assistant",
                    "content": _format_assistant_response(full_t1, rules),
                },
                {"role": "user", "content": user_content_t2},
                {
                    "role": "assistant",
                    "content": _format_assistant_response(full_addition, rules),
                },
            ],
            "metadata": {
                "multi_turn": True,
                "disposition": disp,
                "prompt_variation_idx": var_idx,
                "terrain": terrain_name,
                # Turn 1
                "turn1_budget": budget_gold_t1,
                "turn1_budget_mana": budget_mana_t1,
                "turn1_enemy_comp": enemy_comp_t1,
                "turn1_disposition_comp": full_t1,
                "turn1_score": round(score_t1, 4),
                "turn1_rounds": rounds_t1,
                "turn1_survivors": {
                    name: survivor_comp.get(name, 0) for name in unit_names
                },
                "turn1_gold_spent": gold_spent_t1,
                "turn1_mana_spent": mana_spent_t1,
                "turn1_difficulty": difficulty_t1,
                "turn1_optimal_score": round(optimal_t1.score, 4),
                # Turn 2
                "turn2_budget": budget_gold_t2,
                "turn2_budget_mana": budget_mana_t2,
                "turn2_enemy_comp": enemy_comp_t2,
                "turn2_addition_comp": full_addition,
                "turn2_combined_comp": full_combined,
                "turn2_score": round(disp_result_t2.score, 4),
                "turn2_rounds": disp_result_t2.rounds,
                "turn2_gold_spent": gold_spent_t2,
                "turn2_mana_spent": mana_spent_t2,
                "turn2_difficulty": difficulty_t2,
                "turn2_optimal_score": round(optimal_t2.score, 4),
            },
        })

    return rows


def _worker_generate_scenario(args: tuple[Any, ...]) -> list[dict[str, Any]] | None:
    """Worker function for parallel scenario generation.

    Each worker gets an independent seed derived from (base_seed, scenario_id)
    to ensure reproducibility regardless of worker count.

    Args:
        args: Tuple of all parameters needed by the scenario function.

    Returns:
        List of scenario rows, or None if filtered.
    """
    (
        scenario_id, base_seed, rules, difficulty_mode,
        dispositions, multi_turn, prompt_diversity,
        budget_gold_range, budget_mana_range, disposition_threshold,
    ) = args

    rng = random.Random(base_seed * 100000 + scenario_id)

    system_prompts = {d: build_system_prompt(rules, d) for d in dispositions}

    sampler: Callable[
        [random.Random, str], tuple[str, int]
    ] | None = None
    if prompt_diversity:
        from src.datagen.prompt_variations import sample_description
        sampler = sample_description

    scenario_fn = (
        generate_multi_turn_scenario if multi_turn else generate_scenario
    )

    return scenario_fn(
        rng, rules, difficulty_mode, scenario_id,
        dispositions, system_prompts,
        budget_gold_range, budget_mana_range,
        disposition_threshold,
        prompt_sampler=sampler,
    )


def generate_dataset(
    rules: GameRules,
    count: int,
    seed: int,
    difficulty: str,
    train_ratio: float,
    output_dir: str | Path,
    budget_gold_range: tuple[int, int] | None = None,
    budget_mana_range: tuple[int, int] | None = None,
    dispositions: list[str] | None = None,
    disposition_threshold: float = 0.7,
    prompt_diversity: bool = False,
    multi_turn: bool = False,
    num_workers: int = 1,
    rules_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a complete dataset and write to JSONL files.

    Each unique scenario produces one row per disposition. The train/eval
    split is done at the scenario level so all dispositions of a single
    battlefield go to the same split.

    Args:
        rules: Game rules.
        count: Number of unique scenarios to generate.
        seed: Random seed for reproducibility.
        difficulty: Difficulty distribution mode.
        train_ratio: Fraction of data for training.
        output_dir: Directory to write output files.
        budget_gold_range: Override gold budget (min, max). None uses rules.
        budget_mana_range: Override mana budget (min, max). None uses rules.
        dispositions: Disposition keys to generate. Defaults to all three.
        disposition_threshold: Min score ratio for disposition selection.
        prompt_diversity: If True, each row gets a randomly varied system
            prompt from prompt_variations instead of a fixed one.
        multi_turn: If True, generates 2-turn scenarios with survivor
            carry-over instead of single-turn scenarios.
        num_workers: Number of parallel workers for data generation.
            Set > 1 to use multiprocessing for faster generation.

    Returns:
        Summary statistics dict.
    """
    if dispositions is None:
        dispositions = ["aggressive", "balanced", "defensive"]

    rng = random.Random(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    system_prompts = {d: build_system_prompt(rules, d) for d in dispositions}

    sampler: Callable[
        [random.Random, str], tuple[str, int]
    ] | None = None
    if prompt_diversity:
        from src.datagen.prompt_variations import sample_description
        sampler = sample_description

    scenario_groups: list[list[dict[str, Any]]] = []

    if num_workers > 1:
        # Parallel generation with per-scenario independent seeds
        max_candidates = count * 3
        worker_args = [
            (
                i + 1, seed, rules, difficulty,
                dispositions, multi_turn, prompt_diversity,
                budget_gold_range, budget_mana_range, disposition_threshold,
            )
            for i in range(max_candidates)
        ]

        print(f"Parallel generation: {num_workers} workers, "
              f"up to {max_candidates} candidates for {count} scenarios")

        with multiprocessing.Pool(num_workers) as pool:
            results = pool.imap_unordered(
                _worker_generate_scenario, worker_args, chunksize=32,
            )
            for result in results:
                if result is not None:
                    scenario_groups.append(result)
                    if len(scenario_groups) >= count:
                        break

        # Sort by scenario_id for deterministic ordering
        scenario_groups.sort(
            key=lambda rows: rows[0]["id"] if rows else "",
        )
        scenario_groups = scenario_groups[:count]
        unique_count = len(scenario_groups)
        attempts = max_candidates
    else:
        # Sequential generation (original path)
        unique_count = 0
        attempts = 0
        max_attempts = count * 3

        scenario_fn = (
            generate_multi_turn_scenario if multi_turn
            else generate_scenario
        )

        while unique_count < count and attempts < max_attempts:
            attempts += 1
            rows = scenario_fn(
                rng, rules, difficulty, unique_count + 1,
                dispositions, system_prompts,
                budget_gold_range, budget_mana_range,
                disposition_threshold,
                prompt_sampler=sampler,
            )
            if rows is not None:
                scenario_groups.append(rows)
                unique_count += 1

    split_idx = int(len(scenario_groups) * train_ratio)
    train_groups = scenario_groups[:split_idx]
    eval_groups = scenario_groups[split_idx:]

    train_data = [row for group in train_groups for row in group]
    eval_data = [row for group in eval_groups for row in group]

    train_path = output_dir / "train.jsonl"
    eval_path = output_dir / "eval.jsonl"

    for path, data in [(train_path, train_data), (eval_path, eval_data)]:
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    difficulty_counts: dict[str, int] = {}
    fallback_count = 0
    same_as_balanced_count = 0
    total_rows = len(train_data) + len(eval_data)

    for group in scenario_groups:
        for row in group:
            meta = row["metadata"]
            if multi_turn:
                for key in ("turn1_difficulty", "turn2_difficulty"):
                    d = meta.get(key, "unknown")
                    difficulty_counts[d] = difficulty_counts.get(d, 0) + 1
            else:
                d = meta["difficulty"]
                difficulty_counts[d] = difficulty_counts.get(d, 0) + 1
            if meta.get("disposition_fallback"):
                fallback_count += 1
            if meta.get("disposition_same_as_balanced"):
                same_as_balanced_count += 1

    return {
        "unique_scenarios": unique_count,
        "total_rows": total_rows,
        "train_rows": len(train_data),
        "eval_rows": len(eval_data),
        "dispositions": dispositions,
        "disposition_threshold": disposition_threshold,
        "fallback_count": fallback_count,
        "same_as_balanced_count": same_as_balanced_count,
        "difficulty_distribution": difficulty_counts,
        "train_path": str(train_path),
        "eval_path": str(eval_path),
        "seed": seed,
        "attempts": attempts,
        "prompt_diversity": prompt_diversity,
        "multi_turn": multi_turn,
    }


def main() -> None:
    """CLI entry point for data generation."""
    parser = argparse.ArgumentParser(
        description="Generate training data for strategy LLM."
    )
    parser.add_argument(
        "--rules",
        type=str,
        required=True,
        help="Path to unit_rules.yaml",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=1000,
        help="Number of scenarios to generate (default: 1000)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Train/eval split ratio (default: 0.8)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--difficulty",
        type=str,
        default="balanced",
        choices=["easy", "medium", "hard", "balanced"],
        help="Difficulty distribution (default: balanced)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/generated/",
        help="Output directory (default: data/generated/)",
    )
    parser.add_argument(
        "--budget-gold-min", type=int, default=None,
        help="Override minimum gold budget",
    )
    parser.add_argument(
        "--budget-gold-max", type=int, default=None,
        help="Override maximum gold budget",
    )
    parser.add_argument(
        "--budget-mana-min", type=int, default=None,
        help="Override minimum mana budget",
    )
    parser.add_argument(
        "--budget-mana-max", type=int, default=None,
        help="Override maximum mana budget",
    )
    parser.add_argument(
        "--dispositions",
        type=str,
        default="aggressive,balanced,defensive",
        help="Comma-separated dispositions (default: aggressive,balanced,defensive)",
    )
    parser.add_argument(
        "--disposition-threshold",
        type=float,
        default=0.7,
        help="Min score ratio vs optimal for disposition selection (default: 0.7)",
    )
    parser.add_argument(
        "--prompt-diversity",
        action="store_true",
        help="Use varied system prompts per row (30 variations per disposition)",
    )
    parser.add_argument(
        "--multi-turn",
        action="store_true",
        help="Generate 2-turn scenarios with survivor carry-over",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers (default: 1, sequential)",
    )

    args = parser.parse_args()

    budget_gold_range = None
    gold_flags = (args.budget_gold_min is not None, args.budget_gold_max is not None)
    if gold_flags == (True, True):
        budget_gold_range = (args.budget_gold_min, args.budget_gold_max)
    elif any(gold_flags):
        parser.error("--budget-gold-min and --budget-gold-max must be specified together")

    budget_mana_range = None
    mana_flags = (args.budget_mana_min is not None, args.budget_mana_max is not None)
    if mana_flags == (True, True):
        budget_mana_range = (args.budget_mana_min, args.budget_mana_max)
    elif any(mana_flags):
        parser.error("--budget-mana-min and --budget-mana-max must be specified together")

    disp_list = [d.strip() for d in args.dispositions.split(",")]
    for d in disp_list:
        if d not in DISPOSITION_DESCRIPTIONS:
            parser.error(
                f"Unknown disposition '{d}'. "
                f"Valid: {', '.join(DISPOSITION_DESCRIPTIONS)}"
            )

    rules = load_rules(args.rules)
    stats = generate_dataset(
        rules=rules,
        count=args.count,
        seed=args.seed,
        difficulty=args.difficulty,
        train_ratio=args.train_ratio,
        output_dir=args.output_dir,
        budget_gold_range=budget_gold_range,
        budget_mana_range=budget_mana_range,
        dispositions=disp_list,
        disposition_threshold=args.disposition_threshold,
        prompt_diversity=args.prompt_diversity,
        multi_turn=args.multi_turn,
        num_workers=args.workers,
        rules_path=args.rules,
    )

    print(f"Generated {stats['unique_scenarios']} scenarios "
          f"x {len(disp_list)} dispositions = {stats['total_rows']} rows "
          f"(seed={stats['seed']})")
    print(f"  Train: {stats['train_rows']} -> {stats['train_path']}")
    print(f"  Eval:  {stats['eval_rows']} -> {stats['eval_path']}")
    print(f"  Dispositions: {stats['dispositions']}")
    print(f"  Threshold: {stats['disposition_threshold']}")
    print(f"  Prompt diversity: {stats['prompt_diversity']}")
    print(f"  Multi-turn: {stats['multi_turn']}")
    print(f"  Fallbacks: {stats['fallback_count']}")
    print(f"  Same as balanced: {stats['same_as_balanced_count']}")
    print(f"  Difficulty: {stats['difficulty_distribution']}")
    print(f"  Attempts: {stats['attempts']}")


if __name__ == "__main__":
    main()
