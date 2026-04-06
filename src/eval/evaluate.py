"""Evaluation pipeline for strategy LLM — measures format, strategy, consistency."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.datagen.engine import (
    Composition,
    _precompute_atk_table,
    comp_cost,
    comp_stat_sums,
    fix_budget_overflow,
    score_combat,
    score_combat_detailed,
)
from src.datagen.generator import DISPOSITION_DESCRIPTIONS, build_system_prompt
from src.datagen.rules import GameRules, load_rules


def load_eval_data(path: str | Path) -> list[dict[str, Any]]:
    """Load evaluation scenarios from JSONL.

    Args:
        path: Path to eval.jsonl file.

    Returns:
        List of scenario dicts with messages and metadata.
    """
    data = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def load_model(model_path: str | Path) -> tuple[Any, Any]:
    """Load a fine-tuned model and tokenizer for inference.

    Supports both merged models and adapter directories. If the path
    contains an adapter_config.json, loads the base model + adapter.

    Args:
        model_path: Path to merged model or adapter directory.

    Returns:
        Tuple of (model, tokenizer).
    """
    model_path = Path(model_path)
    adapter_config = model_path / "adapter_config.json"

    if adapter_config.exists():
        from peft import PeftModel

        with open(adapter_config, encoding="utf-8") as f:
            config = json.load(f)
        base_model_name = config["base_model_name_or_path"]

        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        model = PeftModel.from_pretrained(base_model, str(model_path))
        print(f"Loaded adapter from {model_path} (base: {base_model_name})")
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        print(f"Loaded merged model from {model_path}")

    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


UNSEEN_DESCRIPTIONS: dict[str, str] = {
    "aggressive": "Maximize kills per round. End battles quickly.",
    "balanced": "Weigh all tactical factors equally before deciding.",
    "defensive": "Minimize casualties. Keep your army intact.",
}


def build_prompt(
    scenario: dict[str, Any],
    tokenizer: Any,
    override_disposition: str | None = None,
    rules: GameRules | None = None,
    unseen_prompt: bool = False,
) -> str:
    """Build inference prompt from scenario messages (system + user only).

    Args:
        scenario: Scenario dict with messages field.
        tokenizer: Tokenizer for chat template.
        override_disposition: If set, replaces the system prompt with one
            for this disposition. Requires rules.
        rules: Game rules, required when override_disposition is set.
        unseen_prompt: If True, uses unseen disposition descriptions
            instead of training descriptions.

    Returns:
        Formatted prompt string with generation prompt.
    """
    messages = list(scenario["messages"][:2])
    if override_disposition is not None:
        custom_desc = UNSEEN_DESCRIPTIONS[override_disposition] if unseen_prompt else None
        messages[0] = {
            "role": "system",
            "content": build_system_prompt(
                rules, override_disposition, custom_desc=custom_desc,
            ),
        }
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )


def generate_response(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
) -> str:
    """Generate a single response from the model.

    Args:
        model: Fine-tuned model.
        tokenizer: Tokenizer.
        prompt: Formatted input prompt.
        max_new_tokens: Maximum tokens to generate.
        temperature: Sampling temperature (0.0 = greedy).

    Returns:
        Generated text (response only, prompt stripped).
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        if temperature == 0.0:
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        else:
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_k=50,
            )
    generated = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def generate_responses_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    batch_size: int = 16,
) -> list[str]:
    """Generate responses for multiple prompts using batched inference.

    Uses left-padding for correct batch generation with decoder-only models.

    Args:
        model: Fine-tuned model.
        tokenizer: Tokenizer.
        prompts: List of formatted input prompts.
        max_new_tokens: Maximum tokens to generate.
        temperature: Sampling temperature (0.0 = greedy).
        batch_size: Number of prompts per batch.

    Returns:
        List of generated texts (response only, prompt stripped).
    """
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    all_responses: list[str] = []

    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(model.device)

        with torch.no_grad():
            if temperature == 0.0:
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            else:
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_k=50,
                )

        for j, prompt_ids in enumerate(inputs["input_ids"]):
            prompt_len = prompt_ids.shape[0]
            generated = output_ids[j][prompt_len:]
            text = tokenizer.decode(generated, skip_special_tokens=True).strip()
            all_responses.append(text)

    tokenizer.padding_side = original_padding_side
    return all_responses


def parse_response(response: str, rules: GameRules) -> Composition | None:
    """Parse a produce_units() function call from model output.

    Args:
        response: Raw model output string.
        rules: Game rules for known unit names.

    Returns:
        Parsed composition dict, or None if format is invalid.
    """
    pattern = r"produce_units\(([^)]+)\)"
    match = re.search(pattern, response)
    if not match:
        return None

    args_str = match.group(1)
    comp: dict[str, int] = {}
    unit_names = sorted(rules.units.keys())

    for unit in unit_names:
        unit_pattern = rf"{unit}\s*=\s*(\d+)"
        unit_match = re.search(unit_pattern, args_str)
        if unit_match:
            comp[unit] = int(unit_match.group(1))
        else:
            return None

    return comp


def compute_counter_violation_rate(
    player_comp: Composition,
    enemy_comp: Composition,
    rules: GameRules,
) -> float:
    """Compute the ratio of player units that are countered by enemy units.

    A unit is 'counter-violated' if any enemy unit type has it in its
    counters list (i.e., the enemy deals bonus damage against it).

    Args:
        player_comp: Player's unit composition.
        enemy_comp: Enemy's unit composition.
        rules: Game rules with counter relationships.

    Returns:
        Ratio of counter-violated player units (0.0 to 1.0).
    """
    countered_set: set[str] = set()
    for enemy_unit, count in enemy_comp.items():
        if count > 0:
            for target in rules.counters.get(enemy_unit, []):
                countered_set.add(target)

    total_units = sum(player_comp.values())
    if total_units == 0:
        return 0.0

    violated_units = sum(
        count for unit, count in player_comp.items()
        if unit in countered_set
    )
    return violated_units / total_units


def evaluate_single(
    scenario: dict[str, Any],
    response: str,
    rules: GameRules,
) -> dict[str, Any]:
    """Evaluate a single scenario response.

    Args:
        scenario: Scenario dict with metadata.
        response: Model's raw response string.
        rules: Game rules.

    Returns:
        Evaluation result dict.
    """
    metadata = scenario["metadata"]
    enemy = metadata["enemy_comp"]
    budget = metadata["budget"]

    parsed = parse_response(response, rules)
    format_ok = parsed is not None

    optimal_match = False
    acceptable = False
    model_score = 0.0
    counter_violation: float | None = None
    optimality_gap: float | None = None

    budget_fixed = False

    if format_ok:
        budget_mana = metadata.get("budget_mana", 0)
        parsed, budget_fixed = fix_budget_overflow(
            parsed, rules, budget, budget_mana,
        )
        budget_ok = sum(parsed.values()) > 0

        if budget_ok:
            terrain_name = metadata.get("terrain")
            terrain = (
                rules.terrains.get(terrain_name)
                if terrain_name
                else None
            )
            model_score = score_combat(parsed, enemy, rules, terrain=terrain)
            optimal_score = metadata["score_ratio"]

            optimal_match = round(model_score, 4) == round(optimal_score, 4)
            acceptable = model_score >= optimal_score * 0.8

            if optimal_score > 0:
                optimality_gap = (optimal_score - model_score) / optimal_score
                optimality_gap = max(optimality_gap, 0.0)
            else:
                optimality_gap = 0.0 if model_score == 0 else 1.0

            counter_violation = compute_counter_violation_rate(
                parsed, enemy, rules,
            )
        else:
            format_ok = False

    return {
        "id": scenario["id"],
        "format_ok": format_ok,
        "budget_fixed": budget_fixed,
        "optimal_match": optimal_match,
        "acceptable": acceptable,
        "model_score": round(model_score, 4),
        "optimal_score": metadata["score_ratio"],
        "optimality_gap": round(optimality_gap, 4) if optimality_gap is not None else None,
        "counter_violation": round(counter_violation, 4) if counter_violation is not None else None,
        "response": response,
        "parsed": parsed,
    }


def evaluate_consistency(
    model: Any,
    tokenizer: Any,
    scenarios: list[dict[str, Any]],
    rules: GameRules,
    num_runs: int = 5,
) -> float:
    """Measure consistency via majority vote across multiple runs.

    Uses a subset of scenarios (first 100) for efficiency.

    Args:
        model: Fine-tuned model.
        tokenizer: Tokenizer.
        scenarios: Evaluation scenarios.
        rules: Game rules.
        num_runs: Number of inference runs per scenario.

    Returns:
        Consistency rate (0.0 to 1.0).
    """
    subset = scenarios[:100]

    # Run 0: greedy (temperature=0)
    greedy_prompts = [build_prompt(s, tokenizer) for s in subset]
    greedy_responses = generate_responses_batch(
        model, tokenizer, greedy_prompts, temperature=0.0,
    )

    # Runs 1..N-1: sampling (temperature=0.5)
    sampled_prompts = greedy_prompts * (num_runs - 1)
    sampled_responses = generate_responses_batch(
        model, tokenizer, sampled_prompts, temperature=0.5,
    )

    # Reassemble per-scenario
    total_votes = 0
    majority_matches = 0
    n = len(subset)
    for i in range(n):
        parsed_list = [str(parse_response(greedy_responses[i], rules))]
        for r in range(num_runs - 1):
            parsed_list.append(
                str(parse_response(sampled_responses[r * n + i], rules))
            )
        counter = Counter(parsed_list)
        _, majority_count = counter.most_common(1)[0]
        majority_matches += majority_count
        total_votes += num_runs

    if total_votes == 0:
        return 0.0
    return majority_matches / total_votes


def run_evaluation(
    model_path: str,
    eval_path: str,
    rules_path: str,
    output_path: str,
    consistency_runs: int = 5,
    limit: int | None = None,
    eval_mode: str = "standard",
    unseen_prompt: bool = False,
    batch_size: int = 16,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run the full evaluation pipeline.

    Args:
        model_path: Path to merged model.
        eval_path: Path to eval.jsonl.
        rules_path: Path to unit_rules.yaml.
        output_path: Path to save results JSON.
        consistency_runs: Number of runs for consistency check.
        limit: Limit number of scenarios (for testing).
        eval_mode: "standard" for label-based eval, "disposition" for
            same-scenario cross-disposition comparison.
        unseen_prompt: If True, uses unseen disposition descriptions
            (only applies to disposition eval mode).

    Returns:
        Evaluation results summary.
    """
    rules = load_rules(rules_path)
    model, tokenizer = load_model(model_path)
    scenarios = load_eval_data(eval_path)

    if limit:
        scenarios = scenarios[:limit]

    if eval_mode == "disposition":
        return _run_disposition_evaluation(
            model, tokenizer, scenarios, rules, output_path,
            unseen_prompt=unseen_prompt,
            batch_size=batch_size,
            verbose=verbose,
        )

    import time as _time

    print(f"Evaluating {len(scenarios)} scenarios (batched, bs={batch_size})...")

    t0 = _time.time()
    prompts = [build_prompt(s, tokenizer) for s in scenarios]
    responses = generate_responses_batch(
        model, tokenizer, prompts, batch_size=batch_size,
    )
    t_infer = _time.time() - t0
    print(f"  Inference done ({len(responses)} responses, {t_infer:.1f}s)")

    t0 = _time.time()
    results = []
    for scenario, response in zip(scenarios, responses):
        result = evaluate_single(scenario, response, rules)
        results.append(result)
    t_eval = _time.time() - t0

    if verbose:
        print(f"\n  Timing: inference={t_infer:.1f}s, "
              f"eval(sim+parse)={t_eval:.1f}s")

    format_rate = sum(r["format_ok"] for r in results) / len(results)
    optimal_rate = sum(r["optimal_match"] for r in results) / len(results)
    acceptable_rate = sum(r["acceptable"] for r in results) / len(results)

    gaps = [r["optimality_gap"] for r in results if r["optimality_gap"] is not None]
    violations = [r["counter_violation"] for r in results if r["counter_violation"] is not None]

    gap_stats = {}
    if gaps:
        gap_arr = np.array(gaps)
        gap_stats = {
            "mean": round(float(np.mean(gap_arr)), 4),
            "median": round(float(np.median(gap_arr)), 4),
            "p95": round(float(np.percentile(gap_arr, 95)), 4),
            "max": round(float(np.max(gap_arr)), 4),
        }

    counter_violation_rate = (
        round(float(np.mean(violations)), 4) if violations else 0.0
    )

    disp_groups: dict[str, list[dict]] = {}
    for r, s in zip(results, scenarios):
        disp = s["metadata"].get("disposition", "balanced")
        disp_groups.setdefault(disp, []).append(r)

    disposition_metrics = {}
    for disp, group in sorted(disp_groups.items()):
        d_gaps = [r["optimality_gap"] for r in group if r["optimality_gap"] is not None]
        disposition_metrics[disp] = {
            "count": len(group),
            "format_compliance": round(
                sum(r["format_ok"] for r in group) / len(group), 4,
            ),
            "strategic_acceptable": round(
                sum(r["acceptable"] for r in group) / len(group), 4,
            ),
            "optimality_gap_mean": round(
                float(np.mean(d_gaps)), 4,
            ) if d_gaps else None,
        }

    print("Measuring consistency (100 scenarios x 5 runs)...")
    consistency = evaluate_consistency(
        model, tokenizer, scenarios, rules, num_runs=consistency_runs,
    )

    summary = {
        "eval_mode": "standard",
        "metrics": {
            "format_compliance": round(format_rate, 4),
            "strategic_optimal": round(optimal_rate, 4),
            "strategic_acceptable": round(acceptable_rate, 4),
            "consistency": round(consistency, 4),
            "counter_violation_rate": counter_violation_rate,
            "optimality_gap": gap_stats,
        },
        "disposition_metrics": disposition_metrics,
        "targets": {
            "format_compliance": 0.95,
            "strategic_acceptable": 0.90,
            "consistency": {"min": 0.80, "max": 0.90},
            "optimality_gap_mean": 0.2,
        },
        "num_scenarios": len(scenarios),
        "details": results,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved: {output_path}")
    print(f"Format compliance:      {format_rate:.1%} (target >= 95%)")
    print(f"Strategic optimal:      {optimal_rate:.1%} (reference)")
    print(f"Strategic acceptable:   {acceptable_rate:.1%} (target >= 90%)")
    print(f"Consistency:            {consistency:.1%} (target 80~90%)")
    if gap_stats:
        print(
            f"Optimality gap:         "
            f"mean={gap_stats['mean']:.4f}, "
            f"median={gap_stats['median']:.4f}, "
            f"p95={gap_stats['p95']:.4f}, "
            f"max={gap_stats['max']:.4f}"
        )
    if disposition_metrics:
        print("\nPer-disposition metrics:")
        for disp, dm in sorted(disposition_metrics.items()):
            gap_str = f"{dm['optimality_gap_mean']:.4f}" if dm["optimality_gap_mean"] is not None else "N/A"
            print(f"  {disp}: format={dm['format_compliance']:.1%}, "
                  f"acceptable={dm['strategic_acceptable']:.1%}, "
                  f"gap_mean={gap_str}")

    return summary


def _run_disposition_evaluation(
    model: Any,
    tokenizer: Any,
    scenarios: list[dict[str, Any]],
    rules: GameRules,
    output_path: str,
    unseen_prompt: bool = False,
    batch_size: int = 16,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run disposition-separation evaluation.

    Takes scenarios (any disposition label) and for each unique battlefield,
    generates responses under all three dispositions. Measures separation
    via paired t-test on ATK/HP sums, fitness, and rationality.

    Args:
        model: Fine-tuned model.
        tokenizer: Tokenizer.
        scenarios: Evaluation scenarios (may have disposition labels).
        rules: Game rules.
        output_path: Path to save results JSON.

    Returns:
        Disposition evaluation summary.
    """
    from scipy.stats import ttest_rel

    dispositions = sorted(DISPOSITION_DESCRIPTIONS.keys())

    # Deduplicate scenarios by base battlefield (budget + enemy + terrain)
    seen_keys: set[str] = set()
    unique_scenarios: list[dict[str, Any]] = []
    for s in scenarios:
        meta = s["metadata"]
        key = json.dumps({
            "budget": meta["budget"],
            "budget_mana": meta["budget_mana"],
            "terrain": meta.get("terrain"),
            "enemy_comp": meta["enemy_comp"],
        }, sort_keys=True)
        if key not in seen_keys:
            seen_keys.add(key)
            unique_scenarios.append(s)

    print(f"Disposition eval: {len(unique_scenarios)} unique scenarios "
          f"x {len(dispositions)} dispositions")

    # Build all prompts: scenario × disposition
    all_prompts: list[str] = []
    prompt_index: list[tuple[int, str]] = []  # (scenario_idx, disposition)
    for i, scenario in enumerate(unique_scenarios):
        for disp in dispositions:
            prompt = build_prompt(
                scenario, tokenizer,
                override_disposition=disp, rules=rules,
                unseen_prompt=unseen_prompt,
            )
            all_prompts.append(prompt)
            prompt_index.append((i, disp))

    import time as _time

    print(f"  Running batched inference ({len(all_prompts)} prompts, bs={batch_size})...")
    t0 = _time.time()
    all_responses = generate_responses_batch(
        model, tokenizer, all_prompts, batch_size=batch_size,
    )
    t_infer = _time.time() - t0
    print(f"  Inference done ({t_infer:.1f}s)")

    # Collect per-scenario, per-disposition results
    disp_results: dict[str, list[dict]] = {d: [] for d in dispositions}

    for (scenario_idx, disp), response in zip(prompt_index, all_responses):
        scenario = unique_scenarios[scenario_idx]
        optimal_score = scenario["metadata"]["score_ratio"]
        terrain_name = scenario["metadata"].get("terrain")
        terrain = (
            rules.terrains.get(terrain_name)
            if terrain_name else None
        )
        parsed = parse_response(response, rules)

        if parsed is not None:
            budget_gold = scenario["metadata"]["budget"]
            budget_mana = scenario["metadata"].get("budget_mana", 0)
            parsed, _ = fix_budget_overflow(
                parsed, rules, budget_gold, budget_mana,
            )
            enemy_comp = scenario["metadata"]["enemy_comp"]
            model_score, rounds, hp_remaining = score_combat_detailed(
                parsed, enemy_comp, rules, terrain=terrain,
            )
            atk_sum, hp_sum = comp_stat_sums(parsed, rules)
            gap = max(
                (optimal_score - model_score) / optimal_score, 0.0,
            ) if optimal_score > 0 else 0.0
        else:
            model_score = 0.0
            rounds = 0
            hp_remaining = 0.0
            atk_sum, hp_sum = 0, 0
            gap = 1.0

        disp_results[disp].append({
            "scenario_id": scenario["id"],
            "format_ok": parsed is not None,
            "atk_sum": atk_sum,
            "hp_sum": hp_sum,
            "rounds": rounds,
            "hp_remaining": round(hp_remaining, 4),
            "model_score": round(model_score, 4),
            "optimality_gap": round(gap, 4),
            "parsed": parsed,
            "response": response,
        })

    n_scenarios = len(unique_scenarios)
    valid_mask = [
        all(disp_results[d][i]["format_ok"] for d in dispositions)
        for i in range(n_scenarios)
    ]
    valid_count = sum(valid_mask)
    print(f"  Valid for all dispositions: {valid_count}/{n_scenarios}")

    # Build paired arrays — simulation-based metrics (rounds, hp_remaining)
    agg_rounds = [disp_results["aggressive"][i]["rounds"]
                  for i in range(n_scenarios) if valid_mask[i]]
    bal_rounds = [disp_results["balanced"][i]["rounds"]
                  for i in range(n_scenarios) if valid_mask[i]]
    def_hprem = [disp_results["defensive"][i]["hp_remaining"]
                 for i in range(n_scenarios) if valid_mask[i]]
    bal_hprem = [disp_results["balanced"][i]["hp_remaining"]
                 for i in range(n_scenarios) if valid_mask[i]]
    def_rounds = [disp_results["defensive"][i]["rounds"]
                  for i in range(n_scenarios) if valid_mask[i]]
    agg_rounds_arr = np.array(agg_rounds)
    bal_rounds_arr = np.array(bal_rounds)
    def_hprem_arr = np.array(def_hprem)
    bal_hprem_arr = np.array(bal_hprem)
    def_rounds_arr = np.array(def_rounds)

    bonferroni_alpha = 0.05 / 3

    # Paired t-tests for separation (simulation-based axes)
    separation_tests = {}
    if valid_count >= 2:
        # agg should have fewer rounds than bal (negative t expected)
        t1, p1 = ttest_rel(agg_rounds_arr, bal_rounds_arr)
        # def should have higher hp_remaining than bal (positive t expected)
        t2, p2 = ttest_rel(def_hprem_arr, bal_hprem_arr)
        # agg should have fewer rounds than def (negative t expected)
        t3, p3 = ttest_rel(agg_rounds_arr, def_rounds_arr)
        separation_tests = {
            "agg_rounds_vs_bal_rounds": {
                "t_stat": round(float(t1), 4),
                "p_value": round(float(p1), 6),
                "significant": bool(p1 < bonferroni_alpha),
            },
            "def_hprem_vs_bal_hprem": {
                "t_stat": round(float(t2), 4),
                "p_value": round(float(p2), 6),
                "significant": bool(p2 < bonferroni_alpha),
            },
            "agg_rounds_vs_def_rounds": {
                "t_stat": round(float(t3), 4),
                "p_value": round(float(p3), 6),
                "significant": bool(p3 < bonferroni_alpha),
            },
            "bonferroni_alpha": round(bonferroni_alpha, 4),
            "all_significant": bool(
                p1 < bonferroni_alpha
                and p2 < bonferroni_alpha
                and p3 < bonferroni_alpha
            ),
        }

    # Fitness: proportion where disposition beats balanced on its axis
    fitness = {}
    if valid_count > 0:
        fitness["agg_fewer_rounds_than_bal"] = round(
            float(np.mean(agg_rounds_arr < bal_rounds_arr)), 4,
        )
        fitness["def_more_hprem_than_bal"] = round(
            float(np.mean(def_hprem_arr > bal_hprem_arr)), 4,
        )

    # Rationality: per-disposition optimality gap
    rationality = {}
    for disp in dispositions:
        gaps = [
            disp_results[disp][i]["optimality_gap"]
            for i in range(n_scenarios)
            if valid_mask[i]
        ]
        if gaps:
            gap_arr = np.array(gaps)
            rationality[disp] = {
                "gap_mean": round(float(np.mean(gap_arr)), 4),
                "gap_median": round(float(np.median(gap_arr)), 4),
                "gap_p95": round(float(np.percentile(gap_arr, 95)), 4),
            }

    same_bal_count = sum(
        1 for s in scenarios
        if s["metadata"].get("disposition_same_as_balanced", False)
    )

    summary = {
        "eval_mode": "disposition",
        "unseen_prompt": unseen_prompt,
        "num_unique_scenarios": len(unique_scenarios),
        "num_valid_all_dispositions": valid_count,
        "separation_tests": separation_tests,
        "fitness": fitness,
        "rationality": rationality,
        "same_as_balanced_rate": round(
            same_bal_count / len(scenarios), 4,
        ) if scenarios else 0.0,
        "targets": {
            "separation_all_significant": True,
            "rationality_gap_mean": 0.2,
        },
        "details": {d: disp_results[d] for d in dispositions},
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    prompt_type = "UNSEEN" if unseen_prompt else "training"
    print(f"\nDisposition evaluation saved: {output_path}")
    print(f"Prompt type: {prompt_type}")
    print(f"Unique scenarios: {len(unique_scenarios)}, "
          f"valid: {valid_count}")

    if separation_tests:
        print("\nSeparation tests (Bonferroni p < "
              f"{bonferroni_alpha:.4f}):")
        for name, test in separation_tests.items():
            if isinstance(test, dict) and "p_value" in test:
                sig = "YES" if test["significant"] else "no"
                print(f"  {name}: t={test['t_stat']:.4f}, "
                      f"p={test['p_value']:.6f} [{sig}]")
        all_sig = separation_tests.get("all_significant", False)
        print(f"  All significant: {all_sig}")

    if fitness:
        print(f"\nFitness:")
        print(f"  aggressive fewer rounds than balanced: "
              f"{fitness['agg_fewer_rounds_than_bal']:.1%}")
        print(f"  defensive more HP remaining than balanced: "
              f"{fitness['def_more_hprem_than_bal']:.1%}")

    if rationality:
        print(f"\nRationality (optimality gap mean, target < 0.2):")
        for disp, r in sorted(rationality.items()):
            print(f"  {disp}: {r['gap_mean']:.4f}")

    return summary


def main() -> None:
    """CLI entry point for evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate fine-tuned strategy LLM.",
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="Path to merged model directory",
    )
    parser.add_argument(
        "--eval-data", type=str, default="data/generated/eval.jsonl",
        help="Path to eval JSONL",
    )
    parser.add_argument(
        "--rules", type=str, default="data/rules/unit_rules.yaml",
        help="Path to unit rules YAML",
    )
    parser.add_argument(
        "--output", type=str, required=True,
        help="Path to save evaluation results JSON",
    )
    parser.add_argument(
        "--consistency-runs", type=int, default=5,
        help="Number of runs for consistency check",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Limit number of scenarios (for testing)",
    )
    parser.add_argument(
        "--eval-mode", type=str, default="standard",
        choices=["standard", "disposition"],
        help="Evaluation mode (default: standard)",
    )
    parser.add_argument(
        "--unseen-prompt", action="store_true",
        help="Use unseen disposition descriptions (disposition mode only)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=16,
        help="Batch size for inference (default: 16)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print timing breakdown (inference vs eval)",
    )
    args = parser.parse_args()

    run_evaluation(
        model_path=args.model,
        eval_path=args.eval_data,
        rules_path=args.rules,
        output_path=args.output,
        consistency_runs=args.consistency_runs,
        limit=args.limit,
        eval_mode=args.eval_mode,
        unseen_prompt=args.unseen_prompt,
        batch_size=args.batch_size,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
