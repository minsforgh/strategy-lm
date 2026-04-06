"""
Memorization vs Generalization Analysis for exp_007.

Checks whether the model memorized training data or learned to generalize.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def comp_to_key(comp: dict) -> tuple:
    """Convert a composition dict to a hashable key."""
    return tuple(sorted(comp.items()))


def scenario_base_key(meta: dict) -> str:
    """Create a base key from enemy_comp + budget + budget_mana + terrain."""
    return json.dumps({
        "enemy_comp": meta["enemy_comp"],
        "budget": meta["budget"],
        "budget_mana": meta["budget_mana"],
        "terrain": meta["terrain"],
    }, sort_keys=True)


def load_jsonl(path: str) -> list[dict]:
    data = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def main():
    base = Path("/home/mins/strategy-lm")

    # Load data
    print("Loading data...")
    train_data = load_jsonl(base / "data/generated/train.jsonl")
    eval_data = load_jsonl(base / "data/generated/eval.jsonl")
    with open(base / "models/exp_007/results/standard_eval.json") as f:
        eval_results = json.load(f)

    # Build eval lookup: id -> metadata
    eval_lookup = {item["id"]: item["metadata"] for item in eval_data}

    # Build train indexes
    # 1. disposition -> set of all disposition_comps for that disposition
    train_disp_comps: dict[str, set[tuple]] = defaultdict(set)
    # 2. (base_key, disposition) -> set of disposition_comps
    train_scenario_comps: dict[tuple, set[tuple]] = defaultdict(set)
    # 3. all comps across entire training set
    all_train_comps: set[tuple] = set()

    for item in train_data:
        meta = item["metadata"]
        disp = meta["disposition"]
        comp_key = comp_to_key(meta["disposition_comp"])
        train_disp_comps[disp].add(comp_key)
        bkey = scenario_base_key(meta)
        train_scenario_comps[(bkey, disp)].add(comp_key)
        all_train_comps.add(comp_key)

    print(f"Train: {len(train_data)} items")
    print(f"Eval: {len(eval_data)} items")
    print(f"Eval results: {len(eval_results['details'])} items")
    print(f"Unique train comps: {len(all_train_comps)}")
    print()

    # Process eval results
    # Filter to format_ok with parsed output
    valid_details = [
        d for d in eval_results["details"]
        if d["format_ok"] and d["parsed"] is not None
    ]
    print(f"Valid (format_ok + parsed) eval results: {len(valid_details)}")
    print()

    # =============================================
    # Analysis 1: Training data disposition match rate
    # =============================================
    disp_match = 0
    disp_total = 0
    for det in valid_details:
        sid = det["id"]
        if sid not in eval_lookup:
            continue
        meta = eval_lookup[sid]
        disp = meta["disposition"]
        model_comp = comp_to_key(det["parsed"])
        disp_total += 1
        if model_comp in train_disp_comps[disp]:
            disp_match += 1

    disp_match_rate = disp_match / disp_total if disp_total > 0 else 0

    # =============================================
    # Analysis 2: Exact scenario match rate
    # =============================================
    exact_match = 0
    exact_total = 0
    for det in valid_details:
        sid = det["id"]
        if sid not in eval_lookup:
            continue
        meta = eval_lookup[sid]
        disp = meta["disposition"]
        bkey = scenario_base_key(meta)
        model_comp = comp_to_key(det["parsed"])
        exact_total += 1
        if model_comp in train_scenario_comps.get((bkey, disp), set()):
            exact_match += 1

    exact_match_rate = exact_match / exact_total if exact_total > 0 else 0

    # =============================================
    # Analysis 3: Novel compositions
    # =============================================
    novel_examples = []
    novel_count = 0
    novel_acceptable = 0
    for det in valid_details:
        model_comp = comp_to_key(det["parsed"])
        if model_comp not in all_train_comps:
            novel_count += 1
            if det["acceptable"]:
                novel_acceptable += 1
            if len(novel_examples) < 10:
                sid = det["id"]
                meta = eval_lookup.get(sid, {})
                novel_examples.append({
                    "id": sid,
                    "disposition": meta.get("disposition", "?"),
                    "enemy": meta.get("enemy_comp", {}),
                    "budget": meta.get("budget", "?"),
                    "terrain": meta.get("terrain", "?"),
                    "model_comp": det["parsed"],
                    "model_score": det["model_score"],
                    "optimal_score": det["optimal_score"],
                    "gap": det["optimality_gap"],
                    "acceptable": det["acceptable"],
                })

    novel_rate = novel_count / len(valid_details) if valid_details else 0
    novel_acc_rate = novel_acceptable / novel_count if novel_count > 0 else 0

    # =============================================
    # Analysis 4: Different but acceptable
    # =============================================
    diff_acceptable = []
    diff_acc_count = 0
    diff_better_count = 0
    diff_total = 0  # different from train answer for same scenario+disposition
    for det in valid_details:
        sid = det["id"]
        if sid not in eval_lookup:
            continue
        meta = eval_lookup[sid]
        disp = meta["disposition"]
        bkey = scenario_base_key(meta)
        model_comp = comp_to_key(det["parsed"])
        train_comps = train_scenario_comps.get((bkey, disp), set())

        if not train_comps:
            continue  # no matching train scenario

        if model_comp not in train_comps:
            diff_total += 1
            if det["acceptable"]:
                diff_acc_count += 1
                # Check if model score > disposition_score_ratio from train
                # We compare against optimal_score * 0.8 threshold but also
                # check if model found a better answer than train's disposition_comp
                train_score = meta.get("disposition_score_ratio", meta.get("score_ratio", 0))
                if det["model_score"] > train_score:
                    diff_better_count += 1
                if len(diff_acceptable) < 5:
                    diff_acceptable.append({
                        "id": sid,
                        "disposition": disp,
                        "terrain": meta.get("terrain", "?"),
                        "budget": meta.get("budget", "?"),
                        "train_comp": dict(list(train_comps)[0]),  # show one
                        "train_score": train_score,
                        "model_comp": det["parsed"],
                        "model_score": det["model_score"],
                        "gap": det["optimality_gap"],
                    })

    diff_acc_rate = diff_acc_count / diff_total if diff_total > 0 else 0
    diff_better_rate = diff_better_count / diff_acc_count if diff_acc_count > 0 else 0

    # =============================================
    # Print results
    # =============================================
    print("=" * 70)
    print("MEMORIZATION vs GENERALIZATION ANALYSIS — exp_007")
    print("=" * 70)

    print()
    print("## Analysis 1: Disposition-level Comp Match Rate")
    print(f"모델 출력이 동일 성향 학습 데이터의 편성 set에 존재하는 비율")
    print(f"| Metric | Value |")
    print(f"|--------|-------|")
    print(f"| Match count | {disp_match} / {disp_total} |")
    print(f"| Match rate | {disp_match_rate:.1%} |")
    print()
    print(f"→ {'높음: 학습 데이터의 편성 패턴을 주로 재사용' if disp_match_rate > 0.8 else '낮음: 학습 데이터에 없는 편성도 생성'}")

    print()
    print("## Analysis 2: Exact Scenario Match Rate")
    print(f"같은 시나리오(적+예산+지형) + 같은 성향에서 학습 정답과 정확히 일치")
    print(f"| Metric | Value |")
    print(f"|--------|-------|")
    print(f"| Exact match count | {exact_match} / {exact_total} |")
    print(f"| Exact match rate | {exact_match_rate:.1%} |")
    print()
    if exact_match_rate > 0.8:
        print(f"→ 높음 ({exact_match_rate:.1%}): 시나리오별 정답 암기 가능성 높음")
    elif exact_match_rate > 0.5:
        print(f"→ 중간 ({exact_match_rate:.1%}): 부분적 암기 + 부분적 일반화")
    else:
        print(f"→ 낮음 ({exact_match_rate:.1%}): 시나리오별 암기보다 패턴 학습에 가까움")

    print()
    print("## Analysis 3: Novel Compositions (학습 데이터에 없는 새 편성)")
    print(f"| Metric | Value |")
    print(f"|--------|-------|")
    print(f"| Novel count | {novel_count} / {len(valid_details)} |")
    print(f"| Novel rate | {novel_rate:.1%} |")
    print(f"| Novel & acceptable | {novel_acceptable} / {novel_count} |")
    print(f"| Novel acceptable rate | {novel_acc_rate:.1%} |")
    print()
    if novel_count > 0:
        print("### Novel Composition Examples")
        print(f"| # | ID | Disp | Terrain | Budget | Model Comp (nonzero) | Score | Gap | OK |")
        print(f"|---|-----|------|---------|--------|---------------------|-------|-----|-----|")
        for i, ex in enumerate(novel_examples):
            nonzero = {k: v for k, v in ex["model_comp"].items() if v > 0}
            print(f"| {i+1} | {ex['id'][-20:]} | {ex['disposition'][:3]} | {ex['terrain']} | {ex['budget']} | {nonzero} | {ex['model_score']:.3f} | {ex['gap']:.3f} | {'Y' if ex['acceptable'] else 'N'} |")

    print()
    print("## Analysis 4: Different but Acceptable (다른 편성인데 괜찮은 경우)")
    print(f"| Metric | Value |")
    print(f"|--------|-------|")
    print(f"| Different from train answer | {diff_total} |")
    print(f"| Different & acceptable | {diff_acc_count} ({diff_acc_rate:.1%}) |")
    print(f"| Model found BETTER answer | {diff_better_count} ({diff_better_rate:.1%} of acceptable) |")
    print()
    if diff_acceptable:
        print("### Examples: Different but Acceptable")
        print(f"| # | ID | Disp | Train Comp (nonzero) | Train Score | Model Comp (nonzero) | Model Score | Gap |")
        print(f"|---|----|------|---------------------|-------------|---------------------|-------------|-----|")
        for i, ex in enumerate(diff_acceptable):
            t_nz = {k: v for k, v in ex["train_comp"].items() if v > 0}
            m_nz = {k: v for k, v in ex["model_comp"].items() if v > 0}
            better = " ★" if ex["model_score"] > ex["train_score"] else ""
            print(f"| {i+1} | {ex['id'][-20:]} | {ex['disposition'][:3]} | {t_nz} | {ex['train_score']:.3f} | {m_nz} | {ex['model_score']:.3f}{better} | {ex['gap']:.3f} |")

    # Summary
    print()
    print("=" * 70)
    print("## Summary")
    print("=" * 70)
    print(f"| 질문 | 지표 | 값 | 해석 |")
    print(f"|------|------|-----|------|")
    print(f"| 성향별 편성 재사용? | Disp match rate | {disp_match_rate:.1%} | {'암기 경향' if disp_match_rate > 0.8 else '일반화 경향'} |")
    print(f"| 시나리오별 정답 암기? | Exact match rate | {exact_match_rate:.1%} | {'암기' if exact_match_rate > 0.8 else '부분 암기' if exact_match_rate > 0.5 else '패턴 학습'} |")
    print(f"| 새로운 편성 생성? | Novel rate | {novel_rate:.1%} | {'창의적' if novel_rate > 0.1 else '보수적'} |")
    print(f"| 새 편성의 품질? | Novel acceptable | {novel_acc_rate:.1%} | {'품질 유지' if novel_acc_rate > 0.7 else '품질 저하'} |")
    print(f"| 다른 답인데 괜찮은? | Diff & acceptable | {diff_acc_rate:.1%} | {'일반화 증거' if diff_acc_rate > 0.5 else ''} |")
    print(f"| 학습보다 나은 답? | Better than train | {diff_better_rate:.1%} | {'일반화 강력 증거' if diff_better_rate > 0.1 else ''} |")


if __name__ == "__main__":
    main()
