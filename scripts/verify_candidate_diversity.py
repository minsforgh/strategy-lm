"""Verify candidate pool diversity for disposition redesign.

Questions to answer (from exp-006 doc, lines 172-176):
1. Size and composition diversity of the 70% candidate pool
2. damage_dealt / hp_remaining distribution within candidates
3. Overlap: damage_dealt rank 1 == score_ratio rank 1?
4. (Added) defensive hp_remaining rank 1 diversity

Usage:
    conda activate unsloth_env
    python scripts/verify_candidate_diversity.py --rules configs/rules/unit_rules.yaml
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datagen.engine import (
    Composition,
    _build_side_state,
    _compute_atk_synergy_mults,
    _precompute_atk_table,
    _remove_dead,
    _resolve_attacks,
    _apply_damage,
    _total_hp,
    _MAX_ROUNDS,
    comp_stat_sums,
    enumerate_compositions,
    score_all_compositions,
)
from src.datagen.generator import _generate_enemy_comp, _pick_difficulty
from src.datagen.rules import GameRules, TerrainSpec, load_rules


def simulate_detailed(
    player_comp: Composition,
    enemy_comp: Composition,
    rules: GameRules,
    terrain: TerrainSpec | None = None,
) -> dict[str, float]:
    """Run combat and return detailed metrics.

    Returns:
        Dict with keys: score, damage_dealt, hp_remaining, initial_enemy_hp.
    """
    total_player = sum(c for c in player_comp.values() if c > 0)
    total_enemy = sum(c for c in enemy_comp.values() if c > 0)
    if total_player == 0 or total_enemy == 0:
        return {
            "score": 0.0, "damage_dealt": 0.0,
            "hp_remaining": 0.0, "initial_enemy_hp": 0.0,
        }

    player_state = _build_side_state(player_comp, rules)
    enemy_state = _build_side_state(enemy_comp, rules)

    initial_player_hp = _total_hp(player_state)
    initial_enemy_hp = _total_hp(enemy_state)

    atk_table = _precompute_atk_table(rules, terrain)
    synergies = rules.synergies

    for _ in range(_MAX_ROUNDS):
        if not player_state or not enemy_state:
            break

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

    damage_dealt = initial_enemy_hp - surviving_enemy_hp
    hp_remaining = surviving_player_hp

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

    return {
        "score": score,
        "damage_dealt": damage_dealt,
        "hp_remaining": hp_remaining,
        "initial_enemy_hp": initial_enemy_hp,
    }


def comp_signature(comp: Composition) -> str:
    """Create a readable signature for a composition."""
    parts = []
    for name in sorted(comp.keys()):
        if comp[name] > 0:
            parts.append(f"{name}x{comp[name]}")
    return " ".join(parts) if parts else "(empty)"


def analyze_scenario(
    rules: GameRules,
    enemy_comp: Composition,
    budget_gold: int,
    budget_mana: int,
    terrain: TerrainSpec | None,
    terrain_name: str | None,
    threshold: float = 0.7,
) -> dict:
    """Analyze a single scenario's candidate pool."""
    valid_comps = enumerate_compositions(rules, budget_gold, budget_mana)
    if len(valid_comps) <= 1:
        return {"skipped": True, "reason": "<=1 valid comp"}

    scored = score_all_compositions(valid_comps, enemy_comp, rules, terrain)
    if not scored:
        return {"skipped": True, "reason": "no scored comps"}

    optimal_comp, optimal_score = scored[0]
    min_score = optimal_score * threshold

    candidates = [
        (comp, score) for comp, score in scored if score >= min_score
    ]

    # Detailed simulation for all candidates
    detailed: list[dict] = []
    for comp, score in candidates:
        sim = simulate_detailed(comp, enemy_comp, rules, terrain)
        atk_sum, hp_sum = comp_stat_sums(comp, rules)
        detailed.append({
            "comp": comp,
            "score": score,
            "damage_dealt": sim["damage_dealt"],
            "hp_remaining": sim["hp_remaining"],
            "base_atk_sum": atk_sum,
            "base_hp_sum": hp_sum,
        })

    # Rank by each metric
    by_score = sorted(detailed, key=lambda x: -x["score"])
    by_damage = sorted(detailed, key=lambda x: -x["damage_dealt"])
    by_hp_remaining = sorted(detailed, key=lambda x: -x["hp_remaining"])
    by_base_atk = sorted(detailed, key=lambda x: -x["base_atk_sum"])
    by_base_hp = sorted(detailed, key=lambda x: -x["base_hp_sum"])

    # Unique compositions
    unique_sigs = set(comp_signature(d["comp"]) for d in detailed)

    # Top compositions for each criterion
    top_score_comp = comp_signature(by_score[0]["comp"])
    top_damage_comp = comp_signature(by_damage[0]["comp"])
    top_hp_remaining_comp = comp_signature(by_hp_remaining[0]["comp"])
    top_base_atk_comp = comp_signature(by_base_atk[0]["comp"])
    top_base_hp_comp = comp_signature(by_base_hp[0]["comp"])

    # Overlap checks
    damage_eq_score = (top_damage_comp == top_score_comp)
    hp_rem_eq_score = (top_hp_remaining_comp == top_score_comp)
    base_atk_eq_damage = (top_base_atk_comp == top_damage_comp)

    # Spread: how many unique comps appear in top 5 of each metric
    top5_damage_unique = len(set(
        comp_signature(d["comp"]) for d in by_damage[:5]
    ))
    top5_hp_rem_unique = len(set(
        comp_signature(d["comp"]) for d in by_hp_remaining[:5]
    ))

    # Damage/hp_remaining distribution stats
    damages = [d["damage_dealt"] for d in detailed]
    hp_rems = [d["hp_remaining"] for d in detailed]
    base_atks = [d["base_atk_sum"] for d in detailed]
    base_hps = [d["base_hp_sum"] for d in detailed]

    def stats(vals: list[float]) -> dict:
        if not vals:
            return {"min": 0, "max": 0, "mean": 0, "spread": 0}
        mn, mx = min(vals), max(vals)
        mean = sum(vals) / len(vals)
        return {
            "min": round(mn, 1),
            "max": round(mx, 1),
            "mean": round(mean, 1),
            "spread": round(mx - mn, 1),
        }

    return {
        "skipped": False,
        "total_valid": len(valid_comps),
        "candidate_count": len(candidates),
        "candidate_ratio": round(len(candidates) / len(valid_comps), 3),
        "unique_comps": len(unique_sigs),
        "terrain": terrain_name or "none",
        "enemy_summary": comp_signature(enemy_comp),
        "budget": f"{budget_gold}g/{budget_mana}m",
        "optimal_score": round(optimal_score, 4),
        "top_score": top_score_comp,
        "top_damage": top_damage_comp,
        "top_hp_remaining": top_hp_remaining_comp,
        "top_base_atk": top_base_atk_comp,
        "top_base_hp": top_base_hp_comp,
        "damage_eq_score": damage_eq_score,
        "hp_rem_eq_score": hp_rem_eq_score,
        "base_atk_eq_damage": base_atk_eq_damage,
        "top5_damage_unique": top5_damage_unique,
        "top5_hp_rem_unique": top5_hp_rem_unique,
        "damage_stats": stats(damages),
        "hp_rem_stats": stats(hp_rems),
        "base_atk_stats": stats(base_atks),
        "base_hp_stats": stats(base_hps),
    }


def main() -> None:
    """Run candidate diversity analysis."""
    parser = argparse.ArgumentParser(
        description="Verify candidate pool diversity for disposition redesign",
    )
    parser.add_argument(
        "--rules", type=str, required=True, help="Path to unit_rules.yaml",
    )
    parser.add_argument(
        "--num-scenarios", type=int, default=20,
        help="Number of scenarios to sample (default: 20)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.7,
        help="Score threshold ratio (default: 0.7)",
    )
    args = parser.parse_args()

    rules = load_rules(args.rules)
    rng = random.Random(args.seed)

    terrain_names = sorted(rules.terrains.keys()) if rules.terrains else [None]

    print(f"=== Candidate Pool Diversity Analysis ===")
    print(f"Rules: {args.rules}")
    print(f"Scenarios: {args.num_scenarios}, Seed: {args.seed}")
    print(f"Threshold: {args.threshold}")
    print()

    results: list[dict] = []
    # Counters for aggregation
    damage_eq_score_count = 0
    hp_rem_eq_score_count = 0
    base_atk_eq_damage_count = 0
    total_analyzed = 0

    # Track top comp frequency (is it always the same?)
    top_damage_comps: Counter = Counter()
    top_hp_rem_comps: Counter = Counter()
    top_base_atk_comps: Counter = Counter()
    top_base_hp_comps: Counter = Counter()

    for i in range(args.num_scenarios):
        budget_gold = rng.randint(rules.budget_gold_min, rules.budget_gold_max)
        budget_mana = rng.randint(rules.budget_mana_min, rules.budget_mana_max)
        terrain_name = rng.choice(terrain_names)
        terrain = rules.terrains.get(terrain_name) if terrain_name else None
        difficulty = _pick_difficulty(rng, "balanced")

        enemy_comp = _generate_enemy_comp(
            rng, rules, budget_gold, budget_mana, difficulty,
        )

        result = analyze_scenario(
            rules, enemy_comp, budget_gold, budget_mana,
            terrain, terrain_name, args.threshold,
        )

        if result["skipped"]:
            print(f"  Scenario {i+1:2d}: SKIPPED ({result['reason']})")
            continue

        total_analyzed += 1
        results.append(result)

        if result["damage_eq_score"]:
            damage_eq_score_count += 1
        if result["hp_rem_eq_score"]:
            hp_rem_eq_score_count += 1
        if result["base_atk_eq_damage"]:
            base_atk_eq_damage_count += 1

        top_damage_comps[result["top_damage"]] += 1
        top_hp_rem_comps[result["top_hp_remaining"]] += 1
        top_base_atk_comps[result["top_base_atk"]] += 1
        top_base_hp_comps[result["top_base_hp"]] += 1

        r = result
        print(f"  Scenario {i+1:2d}: {r['budget']}, {r['terrain']}, "
              f"enemy={r['enemy_summary']}")
        print(f"    Valid: {r['total_valid']}, "
              f"Candidates(70%): {r['candidate_count']} "
              f"({r['candidate_ratio']:.1%}), "
              f"Unique: {r['unique_comps']}")
        print(f"    Top score:    {r['top_score']}")
        print(f"    Top damage:   {r['top_damage']}  "
              f"(== score? {r['damage_eq_score']})")
        print(f"    Top HP rem:   {r['top_hp_remaining']}  "
              f"(== score? {r['hp_rem_eq_score']})")
        print(f"    Top base ATK: {r['top_base_atk']}  "
              f"(== top damage? {r['base_atk_eq_damage']})")
        print(f"    Top base HP:  {r['top_base_hp']}")
        print(f"    Damage spread: {r['damage_stats']}")
        print(f"    HP rem spread: {r['hp_rem_stats']}")
        print()

    if total_analyzed == 0:
        print("No scenarios analyzed.")
        return

    # === AGGREGATE SUMMARY ===
    print("=" * 60)
    print("AGGREGATE SUMMARY")
    print("=" * 60)
    print()

    # Q1: Candidate pool size and diversity
    avg_candidates = sum(r["candidate_count"] for r in results) / total_analyzed
    avg_ratio = sum(r["candidate_ratio"] for r in results) / total_analyzed
    avg_unique = sum(r["unique_comps"] for r in results) / total_analyzed
    print(f"Q1. Candidate pool (70% threshold)")
    print(f"  Avg candidates: {avg_candidates:.1f}")
    print(f"  Avg ratio of total: {avg_ratio:.1%}")
    print(f"  Avg unique compositions: {avg_unique:.1f}")
    print()

    # Q2: Distribution spread
    avg_dmg_spread = sum(
        r["damage_stats"]["spread"] for r in results
    ) / total_analyzed
    avg_hp_spread = sum(
        r["hp_rem_stats"]["spread"] for r in results
    ) / total_analyzed
    avg_atk_spread = sum(
        r["base_atk_stats"]["spread"] for r in results
    ) / total_analyzed
    avg_hp_stat_spread = sum(
        r["base_hp_stats"]["spread"] for r in results
    ) / total_analyzed
    print(f"Q2. Distribution spread within candidates")
    print(f"  Avg damage_dealt spread: {avg_dmg_spread:.1f}")
    print(f"  Avg hp_remaining spread: {avg_hp_spread:.1f}")
    print(f"  Avg base_atk_sum spread: {avg_atk_spread:.1f}")
    print(f"  Avg base_hp_sum spread:  {avg_hp_stat_spread:.1f}")
    print()

    # Q3: Overlap rates
    print(f"Q3. Overlap rates (N={total_analyzed})")
    print(f"  damage_dealt #1 == score_ratio #1: "
          f"{damage_eq_score_count}/{total_analyzed} "
          f"({damage_eq_score_count/total_analyzed:.1%})")
    print(f"  hp_remaining #1 == score_ratio #1: "
          f"{hp_rem_eq_score_count}/{total_analyzed} "
          f"({hp_rem_eq_score_count/total_analyzed:.1%})")
    print(f"  base_atk #1 == damage_dealt #1:    "
          f"{base_atk_eq_damage_count}/{total_analyzed} "
          f"({base_atk_eq_damage_count/total_analyzed:.1%})")
    print()

    # Q4: Top comp frequency — is it always the same?
    print(f"Q4. Top composition diversity (how many unique 'best' comps)")
    print(f"  Top damage comps:   {len(top_damage_comps)} unique across "
          f"{total_analyzed} scenarios")
    for comp, count in top_damage_comps.most_common(5):
        print(f"    {comp}: {count}x ({count/total_analyzed:.0%})")
    print()
    print(f"  Top HP remaining comps: {len(top_hp_rem_comps)} unique across "
          f"{total_analyzed} scenarios")
    for comp, count in top_hp_rem_comps.most_common(5):
        print(f"    {comp}: {count}x ({count/total_analyzed:.0%})")
    print()
    print(f"  Top base ATK comps: {len(top_base_atk_comps)} unique across "
          f"{total_analyzed} scenarios")
    for comp, count in top_base_atk_comps.most_common(5):
        print(f"    {comp}: {count}x ({count/total_analyzed:.0%})")
    print()
    print(f"  Top base HP comps:  {len(top_base_hp_comps)} unique across "
          f"{total_analyzed} scenarios")
    for comp, count in top_base_hp_comps.most_common(5):
        print(f"    {comp}: {count}x ({count/total_analyzed:.0%})")

    # Key insight summary
    print()
    print("=" * 60)
    print("KEY INSIGHTS")
    print("=" * 60)
    if base_atk_eq_damage_count / total_analyzed > 0.8:
        print("  [!] base_atk #1 ≈ damage_dealt #1 -> "
              "simulation-based aggressive won't help much")
    else:
        print("  [+] base_atk #1 != damage_dealt #1 often -> "
              "simulation-based aggressive adds diversity")

    if damage_eq_score_count / total_analyzed > 0.8:
        print("  [!] damage_dealt #1 ≈ score #1 -> "
              "aggressive ≈ balanced risk")
    else:
        print("  [+] damage_dealt #1 != score #1 often -> "
              "aggressive can diverge from balanced")

    if len(top_damage_comps) <= 2:
        print("  [!] Top damage comp has very low diversity -> "
              "may produce another fixed template")
    else:
        print(f"  [+] Top damage comp has {len(top_damage_comps)} variants -> "
              "conditional diversity possible")

    if len(top_hp_rem_comps) <= 2:
        print("  [!] Top HP remaining comp has very low diversity -> "
              "defensive may also be fixed template")
    else:
        print(f"  [+] Top HP remaining comp has {len(top_hp_rem_comps)} "
              "variants -> defensive diversity OK")


if __name__ == "__main__":
    main()
