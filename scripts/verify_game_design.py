"""Game design health check for Phase 2 rules.

Examines whether the current game system produces scenarios where
strategic reasoning (not memorization) is required.

Key questions:
1. Unit utilization — do all 7 units appear in optimal solutions?
2. Counter effectiveness — does facing countered units shift composition?
3. Terrain impact — does terrain change the optimal answer?
4. Synergy utilization — are synergy thresholds reached in optimal solutions?
5. Enemy sensitivity — does changing the enemy change the answer?
6. Decision entropy — how many "good" answers exist per scenario?

Usage:
    conda activate unsloth_env
    python scripts/verify_game_design.py --rules configs/rules/unit_rules.yaml
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datagen.engine import (
    Composition,
    comp_cost,
    comp_stat_sums,
    enumerate_compositions,
    score_all_compositions,
)
from src.datagen.generator import _generate_enemy_comp, _pick_difficulty
from src.datagen.rules import GameRules, TerrainSpec, load_rules


def comp_signature(comp: Composition) -> str:
    """Readable composition signature."""
    parts = [f"{n}x{comp[n]}" for n in sorted(comp) if comp[n] > 0]
    return " ".join(parts) if parts else "(empty)"


def dominant_unit(comp: Composition) -> str | None:
    """Unit with highest count in composition."""
    if not comp:
        return None
    return max(comp.keys(), key=lambda k: comp[k])


def analyze_unit_utilization(
    rules: GameRules,
    rng: random.Random,
    n_scenarios: int = 200,
) -> dict:
    """Check how often each unit appears in optimal/near-optimal solutions."""
    unit_names = sorted(rules.units.keys())
    terrain_names = sorted(rules.terrains.keys()) if rules.terrains else [None]

    # Count appearances in optimal, top-5%, top-10%
    in_optimal: Counter = Counter()
    in_top5: Counter = Counter()
    in_top10: Counter = Counter()
    optimal_count_sum: dict[str, int] = defaultdict(int)
    total = 0

    for _ in range(n_scenarios):
        budget_gold = rng.randint(rules.budget_gold_min, rules.budget_gold_max)
        budget_mana = rng.randint(rules.budget_mana_min, rules.budget_mana_max)
        terrain_name = rng.choice(terrain_names)
        terrain = rules.terrains.get(terrain_name) if terrain_name else None
        difficulty = _pick_difficulty(rng, "balanced")
        enemy = _generate_enemy_comp(rng, rules, budget_gold, budget_mana, difficulty)

        comps = enumerate_compositions(rules, budget_gold, budget_mana)
        if len(comps) <= 1:
            continue
        scored = score_all_compositions(comps, enemy, rules, terrain)
        if not scored:
            continue

        total += 1
        opt_comp, opt_score = scored[0]

        for name in unit_names:
            if opt_comp.get(name, 0) > 0:
                in_optimal[name] += 1
                optimal_count_sum[name] += opt_comp[name]

        # Top 5% and 10% by score
        threshold_5 = opt_score * 0.95
        threshold_10 = opt_score * 0.90
        for comp, sc in scored:
            if sc >= threshold_5:
                for name in unit_names:
                    if comp.get(name, 0) > 0:
                        in_top5[name] += 1
            if sc >= threshold_10:
                for name in unit_names:
                    if comp.get(name, 0) > 0:
                        in_top10[name] += 1

    return {
        "total": total,
        "in_optimal": {n: in_optimal[n] for n in unit_names},
        "in_top5": {n: in_top5[n] for n in unit_names},
        "in_top10": {n: in_top10[n] for n in unit_names},
        "avg_count_in_optimal": {
            n: round(optimal_count_sum[n] / max(in_optimal[n], 1), 2)
            for n in unit_names
        },
    }


def analyze_counter_effectiveness(
    rules: GameRules,
    rng: random.Random,
    n_scenarios: int = 100,
) -> dict:
    """Check if counters actually shift optimal composition.

    For each counter pair (A beats B), compare optimal comp when
    enemy has lots of B vs. enemy has none of B.
    """
    unit_names = sorted(rules.units.keys())
    terrain_names = sorted(rules.terrains.keys()) if rules.terrains else [None]

    results = {}
    for counter_unit, targets in rules.counters.items():
        for target in targets:
            # Generate scenarios where enemy is heavy on target
            counter_appears_heavy = 0
            counter_appears_light = 0
            counter_count_heavy = 0
            counter_count_light = 0
            n_heavy = 0
            n_light = 0

            for _ in range(n_scenarios):
                budget_gold = rng.randint(rules.budget_gold_min, rules.budget_gold_max)
                budget_mana = rng.randint(rules.budget_mana_min, rules.budget_mana_max)
                terrain_name = rng.choice(terrain_names)
                terrain = rules.terrains.get(terrain_name) if terrain_name else None

                comps = enumerate_compositions(rules, budget_gold, budget_mana)
                if len(comps) <= 1:
                    continue

                # Heavy: enemy is mostly target unit
                target_spec = rules.units[target]
                max_count = budget_gold // target_spec.cost_gold
                if target_spec.cost_mana > 0:
                    max_count = min(max_count, budget_mana // target_spec.cost_mana)
                if max_count < 2:
                    continue

                enemy_heavy = {n: 0 for n in unit_names}
                enemy_heavy[target] = max_count

                scored_h = score_all_compositions(comps, enemy_heavy, rules, terrain)
                if scored_h:
                    n_heavy += 1
                    opt = scored_h[0][0]
                    if opt.get(counter_unit, 0) > 0:
                        counter_appears_heavy += 1
                        counter_count_heavy += opt[counter_unit]

                # Light: enemy has no target unit, random other
                others = [n for n in unit_names if n != target]
                picked = rng.choice(others)
                picked_spec = rules.units[picked]
                max_c = budget_gold // picked_spec.cost_gold
                if picked_spec.cost_mana > 0:
                    max_c = min(max_c, budget_mana // picked_spec.cost_mana)
                if max_c < 1:
                    continue

                enemy_light = {n: 0 for n in unit_names}
                enemy_light[picked] = max_c

                scored_l = score_all_compositions(comps, enemy_light, rules, terrain)
                if scored_l:
                    n_light += 1
                    opt = scored_l[0][0]
                    if opt.get(counter_unit, 0) > 0:
                        counter_appears_light += 1
                        counter_count_light += opt[counter_unit]

            if n_heavy > 0 and n_light > 0:
                results[f"{counter_unit} beats {target}"] = {
                    "heavy_rate": round(counter_appears_heavy / n_heavy, 3),
                    "light_rate": round(counter_appears_light / n_light, 3),
                    "heavy_avg_count": round(counter_count_heavy / max(n_heavy, 1), 2),
                    "light_avg_count": round(counter_count_light / max(n_light, 1), 2),
                    "n_heavy": n_heavy,
                    "n_light": n_light,
                    "shift": round(
                        counter_appears_heavy / n_heavy
                        - counter_appears_light / n_light, 3
                    ),
                }

    return results


def analyze_terrain_impact(
    rules: GameRules,
    rng: random.Random,
    n_scenarios: int = 100,
) -> dict:
    """Check if terrain changes the optimal answer.

    Same enemy + budget, different terrain → how often does optimal differ?
    """
    terrain_names = sorted(rules.terrains.keys())
    if len(terrain_names) < 2:
        return {"note": "Not enough terrains to compare"}

    changed_count = 0
    total = 0
    terrain_pair_changes: Counter = Counter()
    terrain_pair_total: Counter = Counter()

    for _ in range(n_scenarios):
        budget_gold = rng.randint(rules.budget_gold_min, rules.budget_gold_max)
        budget_mana = rng.randint(rules.budget_mana_min, rules.budget_mana_max)
        difficulty = _pick_difficulty(rng, "balanced")
        enemy = _generate_enemy_comp(rng, rules, budget_gold, budget_mana, difficulty)

        comps = enumerate_compositions(rules, budget_gold, budget_mana)
        if len(comps) <= 1:
            continue

        optimals: dict[str, Composition] = {}
        for t_name in terrain_names:
            terrain = rules.terrains[t_name]
            scored = score_all_compositions(comps, enemy, rules, terrain)
            if scored:
                optimals[t_name] = scored[0][0]

        if len(optimals) < 2:
            continue

        total += 1
        sigs = {t: comp_signature(c) for t, c in optimals.items()}
        unique_opts = len(set(sigs.values()))
        if unique_opts > 1:
            changed_count += 1

        # Pairwise comparison
        t_list = sorted(optimals.keys())
        for i in range(len(t_list)):
            for j in range(i + 1, len(t_list)):
                pair = f"{t_list[i]} vs {t_list[j]}"
                terrain_pair_total[pair] += 1
                if sigs[t_list[i]] != sigs[t_list[j]]:
                    terrain_pair_changes[pair] += 1

    pair_rates = {}
    for pair in terrain_pair_total:
        pair_rates[pair] = round(
            terrain_pair_changes[pair] / terrain_pair_total[pair], 3,
        )

    return {
        "total": total,
        "any_terrain_changes_optimal": changed_count,
        "rate": round(changed_count / max(total, 1), 3),
        "pairwise_change_rates": pair_rates,
    }


def analyze_synergy_utilization(
    rules: GameRules,
    rng: random.Random,
    n_scenarios: int = 200,
) -> dict:
    """Check if synergy thresholds are reached in optimal solutions."""
    terrain_names = sorted(rules.terrains.keys()) if rules.terrains else [None]

    synergy_triggered: Counter = Counter()
    total = 0

    for _ in range(n_scenarios):
        budget_gold = rng.randint(rules.budget_gold_min, rules.budget_gold_max)
        budget_mana = rng.randint(rules.budget_mana_min, rules.budget_mana_max)
        terrain_name = rng.choice(terrain_names)
        terrain = rules.terrains.get(terrain_name) if terrain_name else None
        difficulty = _pick_difficulty(rng, "balanced")
        enemy = _generate_enemy_comp(rng, rules, budget_gold, budget_mana, difficulty)

        comps = enumerate_compositions(rules, budget_gold, budget_mana)
        if len(comps) <= 1:
            continue
        scored = score_all_compositions(comps, enemy, rules, terrain)
        if not scored:
            continue

        total += 1
        opt_comp = scored[0][0]

        for syn in rules.synergies:
            if opt_comp.get(syn.unit, 0) >= syn.threshold:
                synergy_triggered[syn.name] += 1

    return {
        "total": total,
        "synergy_rates": {
            syn.name: {
                "unit": syn.unit,
                "threshold": syn.threshold,
                "triggered": synergy_triggered[syn.name],
                "rate": round(synergy_triggered[syn.name] / max(total, 1), 3),
            }
            for syn in rules.synergies
        },
    }


def analyze_enemy_sensitivity(
    rules: GameRules,
    rng: random.Random,
    n_scenarios: int = 100,
) -> dict:
    """Check if different enemies produce different optimal compositions.

    Same budget/terrain, different enemy → how often does the answer change?
    This is the core question: does the model need to REASON about the enemy,
    or can it memorize a fixed answer per budget/terrain?
    """
    terrain_names = sorted(rules.terrains.keys()) if rules.terrains else [None]
    unit_names = sorted(rules.units.keys())

    changed_count = 0
    total = 0
    score_gap_sum = 0.0

    for _ in range(n_scenarios):
        budget_gold = rng.randint(rules.budget_gold_min, rules.budget_gold_max)
        budget_mana = rng.randint(rules.budget_mana_min, rules.budget_mana_max)
        terrain_name = rng.choice(terrain_names)
        terrain = rules.terrains.get(terrain_name) if terrain_name else None

        comps = enumerate_compositions(rules, budget_gold, budget_mana)
        if len(comps) <= 1:
            continue

        # Generate two different enemies
        enemy1 = _generate_enemy_comp(
            rng, rules, budget_gold, budget_mana,
            _pick_difficulty(rng, "balanced"),
        )
        enemy2 = _generate_enemy_comp(
            rng, rules, budget_gold, budget_mana,
            _pick_difficulty(rng, "balanced"),
        )

        scored1 = score_all_compositions(comps, enemy1, rules, terrain)
        scored2 = score_all_compositions(comps, enemy2, rules, terrain)
        if not scored1 or not scored2:
            continue

        total += 1
        opt1 = scored1[0][0]
        opt2 = scored2[0][0]

        if comp_signature(opt1) != comp_signature(opt2):
            changed_count += 1

        # How bad is using the wrong optimal?
        # Score of opt1 against enemy2
        opt1_vs_enemy2 = None
        for comp, sc in scored2:
            if comp == opt1:
                opt1_vs_enemy2 = sc
                break
        if opt1_vs_enemy2 is not None:
            gap = (scored2[0][1] - opt1_vs_enemy2) / max(scored2[0][1], 1e-9)
            score_gap_sum += gap

    return {
        "total": total,
        "different_optimal": changed_count,
        "rate": round(changed_count / max(total, 1), 3),
        "avg_cross_penalty": round(score_gap_sum / max(total, 1), 4),
    }


def analyze_decision_entropy(
    rules: GameRules,
    rng: random.Random,
    n_scenarios: int = 200,
) -> dict:
    """Measure how many 'good enough' answers exist per scenario.

    High entropy = many valid choices = more reasoning needed.
    Low entropy = one dominant choice = memorization suffices.
    """
    terrain_names = sorted(rules.terrains.keys()) if rules.terrains else [None]

    within_5pct: list[int] = []
    within_10pct: list[int] = []
    unique_5pct: list[int] = []

    for _ in range(n_scenarios):
        budget_gold = rng.randint(rules.budget_gold_min, rules.budget_gold_max)
        budget_mana = rng.randint(rules.budget_mana_min, rules.budget_mana_max)
        terrain_name = rng.choice(terrain_names)
        terrain = rules.terrains.get(terrain_name) if terrain_name else None
        difficulty = _pick_difficulty(rng, "balanced")
        enemy = _generate_enemy_comp(rng, rules, budget_gold, budget_mana, difficulty)

        comps = enumerate_compositions(rules, budget_gold, budget_mana)
        if len(comps) <= 1:
            continue
        scored = score_all_compositions(comps, enemy, rules, terrain)
        if not scored:
            continue

        opt_score = scored[0][1]
        t5 = opt_score * 0.95
        t10 = opt_score * 0.90

        n5 = sum(1 for _, sc in scored if sc >= t5)
        n10 = sum(1 for _, sc in scored if sc >= t10)
        sigs_5 = len(set(
            comp_signature(c) for c, sc in scored if sc >= t5
        ))

        within_5pct.append(n5)
        within_10pct.append(n10)
        unique_5pct.append(sigs_5)

    return {
        "total": len(within_5pct),
        "within_5pct": {
            "mean": round(sum(within_5pct) / max(len(within_5pct), 1), 1),
            "min": min(within_5pct) if within_5pct else 0,
            "max": max(within_5pct) if within_5pct else 0,
        },
        "within_10pct": {
            "mean": round(sum(within_10pct) / max(len(within_10pct), 1), 1),
            "min": min(within_10pct) if within_10pct else 0,
            "max": max(within_10pct) if within_10pct else 0,
        },
        "unique_within_5pct": {
            "mean": round(sum(unique_5pct) / max(len(unique_5pct), 1), 1),
            "min": min(unique_5pct) if unique_5pct else 0,
            "max": max(unique_5pct) if unique_5pct else 0,
        },
    }


def main() -> None:
    """Run all game design analyses."""
    parser = argparse.ArgumentParser(
        description="Game design health check for Phase 2 rules",
    )
    parser.add_argument("--rules", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rules = load_rules(args.rules)

    print("=" * 60)
    print("GAME DESIGN HEALTH CHECK")
    print("=" * 60)
    print(f"Rules: {args.rules}, Seed: {args.seed}")
    print(f"Units: {sorted(rules.units.keys())}")
    print(f"Budget: gold {rules.budget_gold_min}~{rules.budget_gold_max}, "
          f"mana {rules.budget_mana_min}~{rules.budget_mana_max}")
    print()

    # Unit stats summary
    print("--- Unit Stats ---")
    print(f"{'Unit':<10} {'Gold':>4} {'Mana':>4} {'HP':>4} {'ATK':>4} "
          f"{'ATK/g':>6} {'HP/g':>6} {'Role':<8}")
    for name in sorted(rules.units.keys()):
        u = rules.units[name]
        atk_per_g = round(u.atk / u.cost_gold, 2)
        hp_per_g = round(u.hp / u.cost_gold, 2)
        print(f"{name:<10} {u.cost_gold:>4} {u.cost_mana:>4} {u.hp:>4} "
              f"{u.atk:>4} {atk_per_g:>6} {hp_per_g:>6} {u.role:<8}")
    print()

    # 1. Unit utilization
    print("=" * 60)
    print("1. UNIT UTILIZATION (N=200)")
    print("=" * 60)
    rng = random.Random(args.seed)
    util = analyze_unit_utilization(rules, rng, 200)
    print(f"Scenarios analyzed: {util['total']}")
    print(f"\n{'Unit':<10} {'In optimal':>10} {'Rate':>8} "
          f"{'Avg count':>10} {'In top5%':>10} {'In top10%':>10}")
    for name in sorted(rules.units.keys()):
        opt_ct = util['in_optimal'][name]
        rate = round(opt_ct / max(util['total'], 1), 3)
        avg = util['avg_count_in_optimal'][name]
        t5 = util['in_top5'][name]
        t10 = util['in_top10'][name]
        marker = " [!]" if rate < 0.1 else ""
        print(f"{name:<10} {opt_ct:>10} {rate:>8.1%} "
              f"{avg:>10} {t5:>10} {t10:>10}{marker}")
    print()

    # 2. Counter effectiveness
    print("=" * 60)
    print("2. COUNTER EFFECTIVENESS (N=30 per pair)")
    print("=" * 60)
    rng = random.Random(args.seed + 1)
    counters = analyze_counter_effectiveness(rules, rng, 30)
    print(f"\n{'Pair':<28} {'Heavy':>8} {'Light':>8} {'Shift':>8} "
          f"{'HeavyAvg':>8} {'LightAvg':>8}")
    effective_pairs = 0
    for pair, data in sorted(counters.items()):
        marker = " [+]" if data['shift'] > 0.15 else (
            " [-]" if data['shift'] < 0.0 else ""
        )
        if data['shift'] > 0.10:
            effective_pairs += 1
        print(f"{pair:<28} {data['heavy_rate']:>8.1%} {data['light_rate']:>8.1%} "
              f"{data['shift']:>+8.1%} {data['heavy_avg_count']:>8} "
              f"{data['light_avg_count']:>8}{marker}")
    print(f"\nEffective counters (shift > 10%): "
          f"{effective_pairs}/{len(counters)}")
    print()

    # 3. Terrain impact
    print("=" * 60)
    print("3. TERRAIN IMPACT (N=100)")
    print("=" * 60)
    rng = random.Random(args.seed + 2)
    terrain = analyze_terrain_impact(rules, rng, 100)
    print(f"Scenarios: {terrain['total']}")
    print(f"Terrain changes optimal: {terrain['any_terrain_changes_optimal']}/"
          f"{terrain['total']} ({terrain['rate']:.1%})")
    print(f"\nPairwise change rates:")
    for pair, rate in sorted(terrain['pairwise_change_rates'].items()):
        marker = " [+]" if rate > 0.3 else (" [-]" if rate < 0.1 else "")
        print(f"  {pair:<25} {rate:.1%}{marker}")
    print()

    # 4. Synergy utilization
    print("=" * 60)
    print("4. SYNERGY UTILIZATION (N=200)")
    print("=" * 60)
    rng = random.Random(args.seed + 3)
    synergy = analyze_synergy_utilization(rules, rng, 200)
    print(f"Scenarios: {synergy['total']}")
    for name, data in synergy['synergy_rates'].items():
        marker = " [+]" if data['rate'] > 0.2 else (
            " [-]" if data['rate'] < 0.05 else ""
        )
        print(f"  {name:<20} ({data['unit']} >= {data['threshold']}): "
              f"{data['triggered']}/{synergy['total']} ({data['rate']:.1%}){marker}")
    print()

    # 5. Enemy sensitivity
    print("=" * 60)
    print("5. ENEMY SENSITIVITY (N=100)")
    print("=" * 60)
    rng = random.Random(args.seed + 4)
    sensitivity = analyze_enemy_sensitivity(rules, rng, 100)
    print(f"Scenarios: {sensitivity['total']}")
    print(f"Different enemy → different optimal: "
          f"{sensitivity['different_optimal']}/{sensitivity['total']} "
          f"({sensitivity['rate']:.1%})")
    print(f"Avg cross-penalty (using wrong optimal): "
          f"{sensitivity['avg_cross_penalty']:.4f}")
    if sensitivity['rate'] < 0.5:
        print("  [!] Low sensitivity: enemy composition doesn't matter much")
        print("      → Model can memorize per budget/terrain, no need to reason about enemy")
    else:
        print("  [+] High sensitivity: model must reason about enemy composition")
    print()

    # 6. Decision entropy
    print("=" * 60)
    print("6. DECISION ENTROPY (N=200)")
    print("=" * 60)
    rng = random.Random(args.seed + 5)
    entropy = analyze_decision_entropy(rules, rng, 200)
    print(f"Scenarios: {entropy['total']}")
    print(f"Compositions within 5% of optimal: "
          f"mean={entropy['within_5pct']['mean']}, "
          f"range=[{entropy['within_5pct']['min']}, "
          f"{entropy['within_5pct']['max']}]")
    print(f"Compositions within 10% of optimal: "
          f"mean={entropy['within_10pct']['mean']}, "
          f"range=[{entropy['within_10pct']['min']}, "
          f"{entropy['within_10pct']['max']}]")
    print(f"Unique comps within 5%: "
          f"mean={entropy['unique_within_5pct']['mean']}, "
          f"range=[{entropy['unique_within_5pct']['min']}, "
          f"{entropy['unique_within_5pct']['max']}]")

    # Overall verdict
    print()
    print("=" * 60)
    print("OVERALL VERDICT")
    print("=" * 60)

    issues: list[str] = []
    strengths: list[str] = []

    # Check unit utilization
    dead_units = [
        n for n in sorted(rules.units.keys())
        if util['in_optimal'].get(n, 0) / max(util['total'], 1) < 0.05
    ]
    if dead_units:
        issues.append(f"Dead units (< 5% in optimal): {dead_units}")

    dominant_units = [
        n for n in sorted(rules.units.keys())
        if util['in_optimal'].get(n, 0) / max(util['total'], 1) > 0.8
    ]
    if dominant_units:
        issues.append(f"Dominant units (> 80% in optimal): {dominant_units}")

    if effective_pairs < len(counters) / 2:
        issues.append(
            f"Counters mostly ineffective: only {effective_pairs}/"
            f"{len(counters)} pairs shift composition > 10%"
        )
    else:
        strengths.append(f"Counter system working: {effective_pairs}/"
                         f"{len(counters)} pairs effective")

    if terrain['rate'] < 0.3:
        issues.append(f"Terrain rarely changes optimal ({terrain['rate']:.0%})")
    else:
        strengths.append(f"Terrain impacts decisions ({terrain['rate']:.0%})")

    if sensitivity['rate'] < 0.5:
        issues.append(
            f"Low enemy sensitivity ({sensitivity['rate']:.0%}) "
            "— memorization may suffice"
        )
    else:
        strengths.append(
            f"Enemy composition matters ({sensitivity['rate']:.0%})"
        )

    print("\nStrengths:")
    for s in strengths:
        print(f"  [+] {s}")
    print("\nIssues:")
    for issue in issues:
        print(f"  [!] {issue}")

    if not issues:
        print("  No major issues found")


if __name__ == "__main__":
    main()
