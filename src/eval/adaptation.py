"""Adaptation metric: does turn 2 output change when turn 1 context differs?

Generates paired scenarios with identical turn 2 conditions (enemy, budget,
terrain) but different turn 1 outcomes (survivors). Runs inference and
measures what fraction of pairs produce DIFFERENT turn 2 outputs.

Usage:
    python scripts/evaluate_adaptation.py \
        --model models/exp_016/adapter \
        --rules configs/rules/unit_rules.yaml \
        --output models/exp_016/results/adaptation_eval.json \
        --num-pairs 500 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from src.datagen.engine import (
    enumerate_compositions,
    merge_army,
    score_all_compositions,
    score_combat_with_survivors,
    survivors_to_comp,
)
from src.datagen.generator import (
    _format_turn2_user_prompt,
    _format_user_prompt,
    _generate_enemy_comp,
    _pick_difficulty,
    build_system_prompt,
)
from src.datagen.rules import load_rules
from src.eval.evaluate import (
    generate_responses_batch,
    load_model,
    parse_response,
)
from src.eval.statistics import (
    cohens_h,
    interpret_cohens_h,
    mcnemar_test,
    rate_report,
)


def generate_pair(
    rng: random.Random,
    rules,
    scenario_id: int,
) -> dict[str, Any] | None:
    """Generate a pair of scenarios with same turn 2 conditions.

    Both scenarios share: turn 2 enemy + budget + terrain.
    They differ in: turn 1 enemy/budget, resulting in different survivors.

    Returns:
        Dict with two scenario variants (A, B) sharing turn 2 state,
        or None if valid pair couldn't be generated.
    """
    gold_min, gold_max = rules.budget_gold_min, rules.budget_gold_max
    mana_min, mana_max = rules.budget_mana_min, rules.budget_mana_max

    # Fixed turn 2 conditions
    terrain_name = (
        rng.choice(sorted(rules.terrains.keys())) if rules.terrains else None
    )
    terrain = rules.terrains.get(terrain_name) if terrain_name else None
    budget_gold_t2 = rng.randint(gold_min, gold_max)
    budget_mana_t2 = (
        rng.randint(mana_min, mana_max) if rules.budget_mana_max > 0 else 0
    )
    difficulty_t2 = _pick_difficulty(rng, "balanced")
    enemy_comp_t2 = _generate_enemy_comp(
        rng, rules, budget_gold_t2, budget_mana_t2, difficulty_t2,
    )

    # Generate two different turn 1 scenarios
    variants: list[dict[str, Any]] = []
    attempts = 0
    while len(variants) < 2 and attempts < 20:
        attempts += 1
        budget_gold_t1 = rng.randint(gold_min, gold_max)
        budget_mana_t1 = (
            rng.randint(mana_min, mana_max)
            if rules.budget_mana_max > 0
            else 0
        )
        difficulty_t1 = _pick_difficulty(rng, "balanced")
        enemy_comp_t1 = _generate_enemy_comp(
            rng, rules, budget_gold_t1, budget_mana_t1, difficulty_t1,
        )

        # Get optimal turn 1 composition
        valid_comps = enumerate_compositions(
            rules, budget_gold_t1, budget_mana_t1,
        )
        if len(valid_comps) <= 1:
            continue
        scored = score_all_compositions(
            valid_comps, enemy_comp_t1, rules, terrain,
        )
        if not scored:
            continue

        turn1_comp = {
            n: scored[0].comp.get(n, 0) for n in sorted(rules.units.keys())
        }

        # Simulate turn 1
        score_t1, rounds_t1, _, surv_state = score_combat_with_survivors(
            turn1_comp, enemy_comp_t1, rules, terrain,
        )
        survivors = survivors_to_comp(surv_state)

        # Skip total wipes
        if not survivors or sum(survivors.values()) == 0:
            continue

        variants.append({
            "turn1_enemy": enemy_comp_t1,
            "turn1_budget": budget_gold_t1,
            "turn1_budget_mana": budget_mana_t1,
            "turn1_comp": turn1_comp,
            "turn1_score": score_t1,
            "turn1_rounds": rounds_t1,
            "turn1_survivors": {
                n: survivors.get(n, 0) for n in sorted(rules.units.keys())
            },
        })

    if len(variants) < 2:
        return None

    # Ensure the two variants actually differ in survivors
    surv_a = variants[0]["turn1_survivors"]
    surv_b = variants[1]["turn1_survivors"]
    if surv_a == surv_b:
        return None

    return {
        "id": f"pair_{scenario_id:05d}",
        "shared_turn2": {
            "enemy_comp": enemy_comp_t2,
            "budget": budget_gold_t2,
            "budget_mana": budget_mana_t2,
            "terrain": terrain_name,
        },
        "variant_a": variants[0],
        "variant_b": variants[1],
    }


def build_variant_prompt(
    pair: dict[str, Any],
    variant_key: str,
    disposition: str,
    rules,
    tokenizer,
) -> str:
    """Build the full 2-turn prompt for one variant."""
    variant = pair[variant_key]
    shared = pair["shared_turn2"]
    terrain_name = shared["terrain"]
    terrain = rules.terrains.get(terrain_name) if terrain_name else None

    sys_content = build_system_prompt(rules, disposition)
    user1_content = _format_user_prompt(
        variant["turn1_enemy"],
        variant["turn1_budget"],
        variant["turn1_budget_mana"],
        rules, terrain_name, terrain,
    )
    assistant1_content = _format_assistant_response(
        variant["turn1_comp"], rules,
    )
    user2_content = _format_turn2_user_prompt(
        variant["turn1_score"],
        variant["turn1_rounds"],
        {n: v for n, v in variant["turn1_survivors"].items() if v > 0},
        variant["turn1_comp"],
        shared["enemy_comp"],
        shared["budget"],
        shared["budget_mana"],
        rules,
    )

    messages = [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": user1_content},
        {"role": "assistant", "content": assistant1_content},
        {"role": "user", "content": user2_content},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )


def _format_assistant_response(comp, rules) -> str:
    """Format produce_units() call (matches generator.py)."""
    unit_names = sorted(rules.units.keys())
    args = ", ".join(f"{name}={comp.get(name, 0)}" for name in unit_names)
    return f"produce_units({args})"


def _swap_turn1(
    pair: dict[str, Any], other_pair: dict[str, Any],
) -> dict[str, Any]:
    """Replace pair's turn 1 with turn 1 from unrelated other_pair.

    Both variants of the returned pair get turn 1 from other_pair's
    variants. Turn 2 conditions are kept from original pair.
    """
    return {
        "id": pair["id"] + "_shuffled",
        "shared_turn2": pair["shared_turn2"],
        "variant_a": other_pair["variant_a"],
        "variant_b": other_pair["variant_b"],
    }


def _identical_turn1(
    pair: dict[str, Any], dummy: dict[str, Any],
) -> dict[str, Any]:
    """Replace both variants' turn 1 with the SAME dummy turn 1.

    After this, variant A and variant B have identical turn 1 context
    but same turn 2 conditions. A reasonable model should output the
    same turn 2 composition for both.
    """
    return {
        "id": pair["id"] + "_identical",
        "shared_turn2": pair["shared_turn2"],
        "variant_a": dummy,
        "variant_b": dummy,
    }


def run_adaptation_eval(
    model_path: str,
    rules_path: str,
    output_path: str,
    num_pairs: int = 500,
    seed: int = 42,
    batch_size: int = 16,
    disposition: str = "balanced",
) -> dict[str, Any]:
    """Run adaptation evaluation.

    Args:
        model_path: Path to adapter.
        rules_path: Path to unit rules.
        output_path: Path to save results JSON.
        num_pairs: Number of paired scenarios to evaluate.
        seed: Random seed.
        batch_size: Inference batch size.
        disposition: Disposition key to use.

    Returns:
        Adaptation results summary.
    """
    rules = load_rules(rules_path)
    model, tokenizer = load_model(model_path)

    # Generate pairs
    print(f"Generating {num_pairs} paired scenarios...")
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = num_pairs * 5
    while len(pairs) < num_pairs and attempts < max_attempts:
        attempts += 1
        p = generate_pair(rng, rules, len(pairs) + 1)
        if p is not None:
            pairs.append(p)
    print(f"  Generated {len(pairs)} pairs ({attempts} attempts)")

    # Build 3 condition variants of each pair:
    # - Treatment: original (real turn 1, different survivors)
    # - Control-shuffle: turn 1 replaced with turn 1 from unrelated pair
    # - Control-identical: both variants share SAME dummy turn 1
    rng_shuf = random.Random(seed + 1)
    shuffle_order = list(range(len(pairs)))
    rng_shuf.shuffle(shuffle_order)

    treatment_pairs = pairs
    shuffled_pairs = [
        _swap_turn1(pairs[i], pairs[shuffle_order[i]])
        for i in range(len(pairs))
    ]
    identical_pairs = [
        _identical_turn1(pairs[i], pairs[i]["variant_a"])
        for i in range(len(pairs))
    ]

    def _eval_condition(cond_pairs: list[dict[str, Any]], name: str) -> dict[str, Any]:
        prompts_a = [
            build_variant_prompt(p, "variant_a", disposition, rules, tokenizer)
            for p in cond_pairs
        ]
        prompts_b = [
            build_variant_prompt(p, "variant_b", disposition, rules, tokenizer)
            for p in cond_pairs
        ]
        print(f"[{name}] Running inference on {len(cond_pairs) * 2} prompts...")
        responses_a = generate_responses_batch(
            model, tokenizer, prompts_a, batch_size=batch_size,
        )
        responses_b = generate_responses_batch(
            model, tokenizer, prompts_b, batch_size=batch_size,
        )

        per_pair: list[dict[str, Any]] = []
        n_valid = 0
        n_different = 0
        for p, resp_a, resp_b in zip(cond_pairs, responses_a, responses_b):
            parsed_a = parse_response(resp_a, rules)
            parsed_b = parse_response(resp_b, rules)
            both_valid = parsed_a is not None and parsed_b is not None
            different = both_valid and parsed_a != parsed_b
            if both_valid:
                n_valid += 1
                if different:
                    n_different += 1
            per_pair.append({
                "id": p["id"],
                "turn2_out_a": parsed_a,
                "turn2_out_b": parsed_b,
                "both_valid": both_valid,
                "different": different,
            })

        report = rate_report(n_different, n_valid) if n_valid > 0 else None
        return {
            "name": name,
            "num_pairs": len(cond_pairs),
            "num_both_valid": n_valid,
            "num_different_outputs": n_different,
            "different_rate": round(n_different / n_valid, 4) if n_valid > 0 else 0.0,
            "ci_95": (
                [round(report.ci_low, 4), round(report.ci_high, 4)]
                if report is not None else None
            ),
            "ci_method": "wilson",
            "details": per_pair,
        }

    treat = _eval_condition(treatment_pairs, "treatment")
    shuf = _eval_condition(shuffled_pairs, "control_shuffle")
    ident = _eval_condition(identical_pairs, "control_identical")

    # Treatment vs Shuffle paired comparison (McNemar + Cohen's h)
    # Align pairs by id and keep only those with both_valid=True in both conds.
    treat_by_id = {d["id"]: d for d in treat["details"]}
    shuf_by_id = {d["id"].replace("_shuffled", ""): d for d in shuf["details"]}
    paired_usable: list[tuple[bool, bool]] = []
    for pid, t_d in treat_by_id.items():
        s_d = shuf_by_id.get(pid)
        if s_d is None:
            continue
        if not (t_d["both_valid"] and s_d["both_valid"]):
            continue
        paired_usable.append((bool(t_d["different"]), bool(s_d["different"])))

    # b: treatment=different AND shuffle=not_different
    b = sum(1 for t, s in paired_usable if t and not s)
    # c: treatment=not_different AND shuffle=different
    c = sum(1 for t, s in paired_usable if not t and s)
    mc = mcnemar_test(b, c)

    # Cohen's h uses the marginal rates (valid-population rates)
    p_t = treat["different_rate"]
    p_s = shuf["different_rate"]
    h = cohens_h(p_t, p_s)

    treatment_vs_shuffle = {
        "n_paired_usable": len(paired_usable),
        "mcnemar": mc.as_dict(),
        "cohens_h": {
            "value": round(h, 4),
            "bucket": interpret_cohens_h(h),
            "note": "Cohen (1988): <0.2 trivial, ~0.2 small, ~0.5 medium, >=0.8 large",
        },
        "net_effect_pp": round((p_t - p_s) * 100, 2),
    }

    summary = {
        "eval_mode": "adaptation_with_controls",
        "disposition": disposition,
        "num_pairs_generated": len(pairs),
        "treatment": {
            k: v for k, v in treat.items() if k != "details"
        },
        "control_shuffle": {
            k: v for k, v in shuf.items() if k != "details"
        },
        "control_identical": {
            k: v for k, v in ident.items() if k != "details"
        },
        "treatment_vs_shuffle": treatment_vs_shuffle,
        "target": 0.5,
        "details": {
            "treatment": treat["details"],
            "control_shuffle": shuf["details"],
            "control_identical": ident["details"],
        },
    }

    output_path_p = Path(output_path)
    output_path_p.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved: {output_path}")
    print(f"Pairs generated: {len(pairs)}")
    print("")

    def _fmt(name: str, rep: dict[str, Any]) -> str:
        rate = rep["different_rate"]
        ci = rep.get("ci_95")
        ci_str = f" [{ci[0]:.1%}, {ci[1]:.1%}]" if ci else ""
        return (
            f"  {name:42s} {rate:.1%}{ci_str}  "
            f"(k={rep['num_different_outputs']}/n={rep['num_both_valid']})"
        )

    print(_fmt("Treatment (real different turn 1):", treat))
    print(_fmt("Control-shuffle (unrelated turn 1):", shuf))
    print(_fmt("Control-identical (same dummy turn 1):", ident))
    print("")
    print(f"  Treatment vs Shuffle:")
    print(f"    net effect       = {treatment_vs_shuffle['net_effect_pp']:+.2f}pp")
    print(f"    McNemar ({mc.method}) b={b}, c={c}, p = {mc.p_value:.4f}")
    print(f"    Cohen's h        = {h:+.4f} ({interpret_cohens_h(h)})")
    print("")
    print(f"  Interpretation:")
    print(f"    Treatment >> Shuffle (h medium+, p<0.05) -> meaning is absorbed")
    print(f"    Treatment ~ Shuffle  (h trivial/small)   -> only text-level sensitivity")
    print(f"    Identical ~ 0% required for valid comparison (greedy decode)")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate adaptation: does turn 2 change with turn 1 context?",
    )
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--rules", default="configs/rules/unit_rules.yaml", type=str)
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument("--num-pairs", default=500, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument(
        "--disposition", default="balanced", type=str,
        choices=["aggressive", "balanced", "defensive"],
    )
    args = parser.parse_args()

    run_adaptation_eval(
        model_path=args.model,
        rules_path=args.rules,
        output_path=args.output,
        num_pairs=args.num_pairs,
        seed=args.seed,
        batch_size=args.batch_size,
        disposition=args.disposition,
    )


if __name__ == "__main__":
    main()
