"""Verify kill speed (rounds to win) as aggressive axis.

Hypothesis: within the 70% candidate pool, rounds-to-win varies meaningfully
and creates a genuine aggressive(fast kill) vs defensive(high HP) tradeoff.

Usage:
    conda activate unsloth_env
    python scripts/verify_kill_speed.py --rules configs/rules/unit_rules.yaml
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


def simulate_with_rounds(
    player_comp: Composition,
    enemy_comp: Composition,
    rules: GameRules,
    terrain: TerrainSpec | None = None,
) -> dict[str, float]:
    """Run combat and return rounds, hp_remaining, score."""
    total_player = sum(c for c in player_comp.values() if c > 0)
    total_enemy = sum(c for c in enemy_comp.values() if c > 0)
    if total_player == 0 or total_enemy == 0:
        return {"score": 0.0, "rounds": _MAX_ROUNDS, "hp_remaining": 0.0}

    player_state = _build_side_state(player_comp, rules)
    enemy_state = _build_side_state(enemy_comp, rules)
    initial_player_hp = _total_hp(player_state)

    atk_table = _precompute_atk_table(rules, terrain)
    synergies = rules.synergies

    rounds_used = 0
    for r in range(_MAX_ROUNDS):
        if not player_state or not enemy_state:
            break
        rounds_used = r + 1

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
        score = 1.0 - (surviving_enemy_hp / (surviving_enemy_hp + 1e-9))
        # Use original formula
        initial_enemy_hp_total = _total_hp(_build_side_state(enemy_comp, rules))
        score = 1.0 - (surviving_enemy_hp / initial_enemy_hp_total)
    elif not player_alive and not enemy_alive:
        score = 1.0
    else:
        ratio = surviving_player_hp / (surviving_player_hp + surviving_enemy_hp)
        score = ratio * 2.0

    return {
        "score": score,
        "rounds": rounds_used,
        "hp_remaining": surviving_player_hp,
    }


def comp_signature(comp: Composition) -> str:
    """Readable composition signature."""
    parts = [f"{n}x{comp[n]}" for n in sorted(comp) if comp[n] > 0]
    return " ".join(parts) if parts else "(empty)"


def main() -> None:
    """Analyze kill speed distribution within candidate pools."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--rules", type=str, required=True)
    parser.add_argument("--num-scenarios", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.7)
    args = parser.parse_args()

    rules = load_rules(args.rules)
    rng = random.Random(args.seed)
    terrain_names = sorted(rules.terrains.keys()) if rules.terrains else [None]

    print("=== Kill Speed (Rounds) Analysis ===")
    print(f"Scenarios: {args.num_scenarios}, Seed: {args.seed}, "
          f"Threshold: {args.threshold}")
    print()

    # Aggregate trackers
    all_round_spreads: list[int] = []
    fastest_eq_optimal_count = 0
    slowest_eq_most_hp_count = 0
    fastest_neq_slowest_count = 0
    total_analyzed = 0
    tradeoff_exists_count = 0  # fastest kill has LESS hp than slowest kill

    fastest_comps: Counter = Counter()
    most_hp_comps: Counter = Counter()

    for i in range(args.num_scenarios):
        budget_gold = rng.randint(rules.budget_gold_min, rules.budget_gold_max)
        budget_mana = rng.randint(rules.budget_mana_min, rules.budget_mana_max)
        terrain_name = rng.choice(terrain_names)
        terrain = rules.terrains.get(terrain_name) if terrain_name else None
        difficulty = _pick_difficulty(rng, "balanced")
        enemy_comp = _generate_enemy_comp(
            rng, rules, budget_gold, budget_mana, difficulty,
        )

        valid_comps = enumerate_compositions(rules, budget_gold, budget_mana)
        if len(valid_comps) <= 1:
            continue

        scored = score_all_compositions(valid_comps, enemy_comp, rules, terrain)
        if not scored:
            continue

        optimal_comp, optimal_score = scored[0]
        min_score = optimal_score * args.threshold
        candidates = [
            (comp, sc) for comp, sc in scored if sc >= min_score
        ]

        # Simulate all candidates
        results: list[dict] = []
        for comp, sc in candidates:
            sim = simulate_with_rounds(comp, enemy_comp, rules, terrain)
            results.append({
                "comp": comp,
                "score": sc,
                "rounds": sim["rounds"],
                "hp_remaining": sim["hp_remaining"],
            })

        total_analyzed += 1

        # Sort by different criteria
        by_rounds_asc = sorted(results, key=lambda x: (x["rounds"], -x["score"]))
        by_hp_desc = sorted(results, key=lambda x: (-x["hp_remaining"], -x["score"]))
        by_score = sorted(results, key=lambda x: -x["score"])

        fastest = by_rounds_asc[0]
        most_hp = by_hp_desc[0]
        optimal = by_score[0]

        rounds_list = [r["rounds"] for r in results]
        hp_list = [r["hp_remaining"] for r in results]
        min_rounds, max_rounds = min(rounds_list), max(rounds_list)
        round_spread = max_rounds - min_rounds
        all_round_spreads.append(round_spread)

        # Unique rounds values
        unique_rounds = sorted(set(rounds_list))

        fastest_sig = comp_signature(fastest["comp"])
        most_hp_sig = comp_signature(most_hp["comp"])
        optimal_sig = comp_signature(optimal["comp"])

        fastest_comps[fastest_sig] += 1
        most_hp_comps[most_hp_sig] += 1

        if fastest_sig == optimal_sig:
            fastest_eq_optimal_count += 1
        if most_hp_sig == comp_signature(by_hp_desc[0]["comp"]):
            slowest_eq_most_hp_count += 1
        if fastest_sig != most_hp_sig:
            fastest_neq_slowest_count += 1

        # Tradeoff check: does fastest kill have LESS hp than most-hp comp?
        tradeoff = fastest["hp_remaining"] < most_hp["hp_remaining"]
        if tradeoff:
            tradeoff_exists_count += 1

        print(f"Scenario {i+1:2d}: {budget_gold}g/{budget_mana}m, "
              f"{terrain_name}, enemy={comp_signature(enemy_comp)}")
        print(f"  Candidates: {len(candidates)}, "
              f"Rounds range: {min_rounds}~{max_rounds} (spread={round_spread}), "
              f"Unique rounds: {unique_rounds}")
        print(f"  Fastest kill:  {fastest_sig}  "
              f"({fastest['rounds']}r, HP={fastest['hp_remaining']:.1f}, "
              f"score={fastest['score']:.3f})")
        print(f"  Most HP left:  {most_hp_sig}  "
              f"({most_hp['rounds']}r, HP={most_hp['hp_remaining']:.1f}, "
              f"score={most_hp['score']:.3f})")
        print(f"  Optimal:       {optimal_sig}  "
              f"({optimal['rounds']}r, HP={optimal['hp_remaining']:.1f}, "
              f"score={optimal['score']:.3f})")
        print(f"  Tradeoff (fastest HP < most HP)? {tradeoff}  "
              f"(gap: {most_hp['hp_remaining'] - fastest['hp_remaining']:.1f})")

        # Show round distribution
        round_counts = Counter(rounds_list)
        dist_parts = [f"{r}r:{c}" for r, c in sorted(round_counts.items())]
        print(f"  Round distribution: {', '.join(dist_parts)}")
        print()

    if total_analyzed == 0:
        print("No scenarios analyzed.")
        return

    # Summary
    print("=" * 60)
    print("AGGREGATE SUMMARY")
    print("=" * 60)

    avg_spread = sum(all_round_spreads) / total_analyzed
    print(f"\nRound spread: avg={avg_spread:.1f}, "
          f"min={min(all_round_spreads)}, max={max(all_round_spreads)}")
    print(f"Fastest kill == optimal: {fastest_eq_optimal_count}/{total_analyzed} "
          f"({fastest_eq_optimal_count/total_analyzed:.0%})")
    print(f"Fastest != most HP: {fastest_neq_slowest_count}/{total_analyzed} "
          f"({fastest_neq_slowest_count/total_analyzed:.0%})")
    print(f"Tradeoff exists (fastest has less HP): "
          f"{tradeoff_exists_count}/{total_analyzed} "
          f"({tradeoff_exists_count/total_analyzed:.0%})")

    print(f"\nFastest kill comps: {len(fastest_comps)} unique")
    for comp, count in fastest_comps.most_common(5):
        print(f"  {comp}: {count}x")

    print(f"\nMost HP comps: {len(most_hp_comps)} unique")
    for comp, count in most_hp_comps.most_common(5):
        print(f"  {comp}: {count}x")

    # Verdict
    print()
    print("=" * 60)
    print("VERDICT")
    print("=" * 60)
    if avg_spread >= 2.0 and tradeoff_exists_count / total_analyzed >= 0.6:
        print("[+] Kill speed creates a meaningful aggressive/defensive axis")
        print("    Rounds vary enough, and faster kills come at HP cost")
    elif avg_spread >= 1.0:
        print("[~] Kill speed has SOME variation but may not be sufficient")
        print("    Consider combining with other metrics")
    else:
        print("[-] Kill speed does NOT vary meaningfully")
        print("    Game system redesign likely needed for aggressive axis")


if __name__ == "__main__":
    main()
