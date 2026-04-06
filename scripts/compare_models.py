"""Compare 270M vs 1B model evaluation results.

Usage:
    python scripts/compare_models.py \
        --baseline models/exp_007/results/standard_eval.json \
        --target models/exp_XXX/results/standard_eval.json \
        --baseline-disp models/exp_007/results/disposition_eval.json \
        --target-disp models/exp_XXX/results/disposition_eval.json \
        [--baseline-unseen models/exp_007/results/unseen_disposition_eval.json] \
        [--target-unseen models/exp_XXX/results/unseen_disposition_eval.json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def load_json(path: str) -> dict[str, Any]:
    """Load a JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _pct(val: float) -> str:
    """Format as percentage string."""
    return f"{val * 100:.1f}%"


def _fmt(val: float, decimals: int = 4) -> str:
    """Format a float."""
    return f"{val:.{decimals}f}"


def compare_standard(baseline: dict, target: dict) -> None:
    """Compare standard evaluation metrics."""
    bm = baseline["metrics"]
    tm = target["metrics"]

    print("\n## Standard Evaluation")
    print("| Metric | Baseline (270M) | Target (1B) | Delta |")
    print("|--------|----------------|-------------|-------|")

    pairs = [
        ("Format compliance", "format_compliance", _pct),
        ("Strategic acceptable", "strategic_acceptable", _pct),
        ("Consistency", "consistency", _pct),
    ]
    for label, key, fmt in pairs:
        bv, tv = bm[key], tm[key]
        delta = tv - bv
        sign = "+" if delta >= 0 else ""
        print(f"| {label} | {fmt(bv)} | {fmt(tv)} | {sign}{delta * 100:.1f}%p |")

    # Optimality gap
    bg, tg = bm.get("optimality_gap", {}), tm.get("optimality_gap", {})
    if bg and tg:
        for stat in ["mean", "median", "p95"]:
            bv, tv = bg.get(stat, 0), tg.get(stat, 0)
            sign = "+" if tv - bv >= 0 else ""
            print(f"| Gap {stat} | {_fmt(bv)} | {_fmt(tv)} | {sign}{_fmt(tv - bv)} |")

    # Per-disposition
    bd = baseline.get("disposition_metrics", {})
    td = target.get("disposition_metrics", {})
    if bd and td:
        print("\n### Per-disposition")
        print("| Disposition | Metric | Baseline | Target | Delta |")
        print("|-------------|--------|----------|--------|-------|")
        for disp in ["aggressive", "balanced", "defensive"]:
            if disp in bd and disp in td:
                for key, label in [
                    ("format_compliance", "format"),
                    ("strategic_acceptable", "acceptable"),
                    ("optimality_gap_mean", "gap_mean"),
                ]:
                    bv = bd[disp].get(key, 0)
                    tv = td[disp].get(key, 0)
                    if bv is None or tv is None:
                        continue
                    delta = tv - bv
                    sign = "+" if delta >= 0 else ""
                    print(f"| {disp} | {label} | {_fmt(bv)} | {_fmt(tv)} | {sign}{_fmt(delta)} |")


def compare_disposition(baseline: dict, target: dict) -> None:
    """Compare disposition evaluation metrics."""
    print("\n## Disposition Evaluation (Training Prompt)")

    # Separation tests
    bs = baseline.get("separation_tests", {})
    ts = target.get("separation_tests", {})

    print("| Test | Baseline t-stat | Target t-stat | Both sig? |")
    print("|------|----------------|---------------|-----------|")
    for key in ["agg_rounds_vs_bal_rounds", "def_hprem_vs_bal_hprem", "agg_rounds_vs_def_rounds"]:
        bt = bs.get(key, {})
        tt = ts.get(key, {})
        if bt and tt:
            both = "YES" if bt.get("significant") and tt.get("significant") else "no"
            print(f"| {key} | {bt.get('t_stat', 'N/A')} | {tt.get('t_stat', 'N/A')} | {both} |")

    # Fitness
    bf = baseline.get("fitness", {})
    tf = target.get("fitness", {})
    if bf and tf:
        print("\n| Fitness | Baseline | Target |")
        print("|---------|----------|--------|")
        for key in sorted(bf.keys()):
            bv = bf.get(key, 0)
            tv = tf.get(key, 0)
            print(f"| {key} | {_pct(bv)} | {_pct(tv)} |")

    # Rationality
    br = baseline.get("rationality", {})
    tr = target.get("rationality", {})
    if br and tr:
        print("\n| Disposition | Baseline gap_mean | Target gap_mean |")
        print("|-------------|-------------------|-----------------|")
        for disp in ["aggressive", "balanced", "defensive"]:
            bv = br.get(disp, {}).get("gap_mean", 0)
            tv = tr.get(disp, {}).get("gap_mean", 0)
            print(f"| {disp} | {_fmt(bv)} | {_fmt(tv)} |")


def compare_unseen(baseline: dict, target: dict) -> None:
    """Compare unseen prompt evaluation with z-test for identical output rate."""
    print("\n## Unseen Prompt Evaluation (KEY TEST)")

    bs = baseline.get("separation_tests", {})
    ts = target.get("separation_tests", {})

    print("| Test | Baseline t-stat | Target t-stat | Both sig? |")
    print("|------|----------------|---------------|-----------|")
    for key in ["agg_rounds_vs_bal_rounds", "def_hprem_vs_bal_hprem", "agg_rounds_vs_def_rounds"]:
        bt = bs.get(key, {})
        tt = ts.get(key, {})
        if bt and tt:
            both = "YES" if bt.get("significant") and tt.get("significant") else "no"
            print(f"| {key} | {bt.get('t_stat', 'N/A')} | {tt.get('t_stat', 'N/A')} | {both} |")

    # Compute identical output rate from details
    for label, data in [("Baseline", baseline), ("Target", target)]:
        details = data.get("details", {})
        agg = details.get("aggressive", [])
        bal = details.get("balanced", [])
        if not agg or not bal:
            continue
        n = min(len(agg), len(bal))
        same_count = sum(
            1 for i in range(n)
            if agg[i].get("parsed") == bal[i].get("parsed")
        )
        print(f"\n{label} agg==bal identical output: {same_count}/{n} ({same_count / n * 100:.1f}%)")

    # Z-test for proportion difference
    agg_b = baseline.get("details", {}).get("aggressive", [])
    bal_b = baseline.get("details", {}).get("balanced", [])
    agg_t = target.get("details", {}).get("aggressive", [])
    bal_t = target.get("details", {}).get("balanced", [])

    if agg_b and bal_b and agg_t and bal_t:
        n1 = min(len(agg_b), len(bal_b))
        n2 = min(len(agg_t), len(bal_t))
        x1 = sum(1 for i in range(n1) if agg_b[i].get("parsed") == bal_b[i].get("parsed"))
        x2 = sum(1 for i in range(n2) if agg_t[i].get("parsed") == bal_t[i].get("parsed"))

        p1 = x1 / n1
        p2 = x2 / n2
        p_pool = (x1 + x2) / (n1 + n2)

        if p_pool > 0 and p_pool < 1:
            se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
            z = (p1 - p2) / se if se > 0 else 0
            print(f"\nZ-test (identical output rate): z={z:.2f}")
            print(f"  Baseline: {_pct(p1)} ({x1}/{n1})")
            print(f"  Target:   {_pct(p2)} ({x2}/{n2})")
            if abs(z) > 1.96:
                print(f"  Significant difference (p < 0.05)")
            else:
                print(f"  No significant difference")


def compare_qualitative(baseline_disp: dict, target_disp: dict) -> None:
    """Show side-by-side outputs for known failure scenarios."""
    # Scenarios where 270M failed (from exp_007 analysis)
    failure_ids = [
        "scenario_12664",  # agg Golem -> slower
        "scenario_13802",  # agg dropped Mag -> score loss
        "scenario_14776",  # def empty output
    ]

    print("\n## Qualitative Comparison (Known Failure Cases)")

    for sid in failure_ids:
        print(f"\n### {sid}")
        for label, data in [("270M", baseline_disp), ("1B", target_disp)]:
            details = data.get("details", {})
            for disp in ["aggressive", "balanced", "defensive"]:
                entries = details.get(disp, [])
                match = [e for e in entries if e.get("scenario_id") == sid]
                if match:
                    e = match[0]
                    comp_str = ", ".join(
                        f"{k[0].upper()}{v}" for k, v in sorted(e.get("parsed", {}).items())
                        if v > 0
                    ) if e.get("parsed") else "EMPTY"
                    print(f"  {label} {disp}: {comp_str} | "
                          f"score={e.get('model_score', 0):.3f} "
                          f"rounds={e.get('rounds', '?')} "
                          f"hp={e.get('hp_remaining', '?')}")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Compare 270M vs 1B model evaluation results.",
    )
    parser.add_argument("--baseline", required=True, help="Baseline standard eval JSON")
    parser.add_argument("--target", required=True, help="Target standard eval JSON")
    parser.add_argument("--baseline-disp", help="Baseline disposition eval JSON")
    parser.add_argument("--target-disp", help="Target disposition eval JSON")
    parser.add_argument("--baseline-unseen", help="Baseline unseen prompt eval JSON")
    parser.add_argument("--target-unseen", help="Target unseen prompt eval JSON")
    args = parser.parse_args()

    baseline_std = load_json(args.baseline)
    target_std = load_json(args.target)
    compare_standard(baseline_std, target_std)

    if args.baseline_disp and args.target_disp:
        baseline_disp = load_json(args.baseline_disp)
        target_disp = load_json(args.target_disp)
        compare_disposition(baseline_disp, target_disp)
        compare_qualitative(baseline_disp, target_disp)

    if args.baseline_unseen and args.target_unseen:
        baseline_unseen = load_json(args.baseline_unseen)
        target_unseen = load_json(args.target_unseen)
        compare_unseen(baseline_unseen, target_unseen)


if __name__ == "__main__":
    main()
