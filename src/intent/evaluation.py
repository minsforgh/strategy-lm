"""3-tier evaluation for SPEC-015 Option D.

Tier 1: Intent extraction (LLM only) — does model output JSON fall
        within anchor's constraints?
Tier 2: Intent → composition (Simulator) — sanity check that simulator
        respects intent (deterministic; usually trivially passes).
Tier 3: End-to-end NL → composition (combined system) — qualitative.

Plus baselines:
    - random intent
    - always neutral (default Intent())
    - keyword parser
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from src.intent.schema import (
    SYNERGY_NAMES,
    UNIT_NAMES,
    Intent,
    constraints_from_dict,
    intent_satisfies_constraints,
    parse_intent_json,
    sample_intent_in_constraints,
)


# ---------------------------------------------------------------------------
# Tier 1: intent extraction valid
# ---------------------------------------------------------------------------


@dataclass
class IntentEvalResult:
    """Per-item evaluation result (one model output vs anchor constraints)."""

    item_id: str
    source: str
    text: str
    raw_output: str
    parsed_intent: dict[str, Any] | None
    constraints: dict[str, Any]
    parse_ok: bool
    pass_constraints: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "source": self.source,
            "text": self.text,
            "raw_output": self.raw_output,
            "parsed_intent": self.parsed_intent,
            "constraints": self.constraints,
            "parse_ok": self.parse_ok,
            "pass_constraints": self.pass_constraints,
        }


def evaluate_intent_extraction(
    items: list[dict[str, Any]],
    predict_fn: Callable[[str], str],
) -> list[IntentEvalResult]:
    """Apply ``predict_fn`` (NL → JSON string) to each item and check.

    ``items`` are the eval entries from ``load_eval_sources`` (must include
    ``id``, ``text``, ``constraints``, ``source``).
    """
    results: list[IntentEvalResult] = []
    for item in items:
        constraints = constraints_from_dict(item["constraints"])
        raw = predict_fn(item["text"])
        parse_ok = False
        intent: Intent | None = None
        parsed_dict: dict[str, Any] | None = None
        try:
            intent = parse_intent_json(raw)
            parsed_dict = intent.to_dict()
            parse_ok = True
        except Exception:
            intent = None
        pass_c = (
            parse_ok and intent is not None
            and intent_satisfies_constraints(intent, constraints)
        )
        results.append(IntentEvalResult(
            item_id=item["id"],
            source=item.get("source", ""),
            text=item["text"],
            raw_output=raw,
            parsed_intent=parsed_dict,
            constraints=item["constraints"],
            parse_ok=parse_ok,
            pass_constraints=pass_c,
        ))
    return results


def aggregate_results(
    results: list[IntentEvalResult],
) -> dict[str, Any]:
    """Aggregate pass rates overall and by source."""
    n = len(results)
    n_parse = sum(1 for r in results if r.parse_ok)
    n_pass = sum(1 for r in results if r.pass_constraints)
    by_source: dict[str, list[IntentEvalResult]] = {}
    for r in results:
        by_source.setdefault(r.source, []).append(r)

    agg: dict[str, Any] = {
        "n_total": n,
        "parse_rate": round(n_parse / n, 4) if n else 0.0,
        "pass_rate": round(n_pass / n, 4) if n else 0.0,
        "by_source": {},
    }
    for src, group in by_source.items():
        ng = len(group)
        np_ = sum(1 for r in group if r.parse_ok)
        npass = sum(1 for r in group if r.pass_constraints)
        agg["by_source"][src] = {
            "n": ng,
            "parse_rate": round(np_ / ng, 4) if ng else 0.0,
            "pass_rate": round(npass / ng, 4) if ng else 0.0,
        }
    # Per-field accuracy: count how often each constrained field passed
    field_total: Counter = Counter()
    field_pass: Counter = Counter()
    for r in results:
        if not r.parse_ok or r.parsed_intent is None:
            continue
        c = constraints_from_dict(r.constraints)
        intent = parse_intent_json(r.raw_output)
        for fld, _ in c.stance.items():
            field_total[f"stance.{fld}"] += 1
            if intent_satisfies_constraints(intent, _single_constraint(c, "stance", fld)):
                field_pass[f"stance.{fld}"] += 1
        for fld in c.targeting:
            field_total[f"targeting.{fld}"] += 1
            if intent_satisfies_constraints(intent, _single_constraint(c, "targeting", fld)):
                field_pass[f"targeting.{fld}"] += 1
        for fld in c.composition:
            field_total[f"composition.{fld}"] += 1
            if intent_satisfies_constraints(intent, _single_constraint(c, "composition", fld)):
                field_pass[f"composition.{fld}"] += 1
    field_acc = {
        k: round(field_pass[k] / field_total[k], 4)
        for k in field_total
    }
    agg["per_field_accuracy"] = field_acc
    return agg


def _single_constraint(c, category, field):
    """Return a copy of ``c`` keeping only one (category, field) constraint."""
    from src.intent.schema import IntentConstraints
    out = IntentConstraints()
    if category == "stance" and field in c.stance:
        out.stance[field] = c.stance[field]
    elif category == "targeting" and field in c.targeting:
        out.targeting[field] = c.targeting[field]
    elif category == "composition" and field in c.composition:
        out.composition[field] = c.composition[field]
    return out


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def baseline_neutral(text: str) -> str:
    """Always emit empty intent JSON."""
    return "{}"


def baseline_random_factory(seed: int = 42) -> Callable[[str], str]:
    """Create a random-intent baseline (random fields populated)."""
    rng = random.Random(seed)

    def predict(text: str) -> str:
        intent = Intent()
        # Roll for each field independently
        if rng.random() < 0.5:
            intent.aggression = rng.random()
        if rng.random() < 0.4:
            intent.preserve_units = rng.random()
        if rng.random() < 0.3:
            intent.priority_units = [rng.choice(UNIT_NAMES)]
        if rng.random() < 0.3:
            intent.favor_units = [rng.choice(UNIT_NAMES)]
        if rng.random() < 0.2:
            intent.use_synergy = [rng.choice(SYNERGY_NAMES)]
        return json.dumps(intent.to_dict(), ensure_ascii=False)
    return predict


# Keyword parser — Korean tactical vocabulary mapping
_KEYWORD_RULES: list[tuple[str, dict[str, Any]]] = [
    # Stance: aggression
    ("공격", {"stance.aggression": 0.85, "stance.burst_focus": 0.6}),
    ("공세", {"stance.aggression": 0.8}),
    ("강하", {"stance.aggression": 0.8}),
    ("강공", {"stance.aggression": 0.85}),
    ("밀어", {"stance.aggression": 0.7}),
    ("burst", {"stance.burst_focus": 0.85}),
    ("속전속결", {"stance.burst_focus": 0.85, "stance.aggression": 0.7}),
    ("빨리", {"stance.burst_focus": 0.7}),
    ("빠르", {"stance.burst_focus": 0.7}),
    ("초반", {"stance.burst_focus": 0.7}),
    ("한 방", {"stance.burst_focus": 0.85}),
    # Stance: defense / preserve
    ("수비", {"stance.aggression": 0.2, "stance.preserve_units": 0.7}),
    ("방어", {"stance.aggression": 0.2, "stance.preserve_units": 0.7}),
    ("신중", {"stance.aggression": 0.2, "stance.risk_tolerance": 0.2}),
    ("보수", {"stance.aggression": 0.2, "stance.risk_tolerance": 0.2}),
    ("안전", {"stance.aggression": 0.2, "stance.risk_tolerance": 0.2}),
    ("조심", {"stance.preserve_units": 0.7}),
    ("보존", {"stance.preserve_units": 0.7}),
    ("천천히", {"stance.burst_focus": 0.15, "stance.aggression": 0.3}),
    ("장기", {"stance.burst_focus": 0.15}),
    ("버티", {"stance.aggression": 0.15, "stance.preserve_units": 0.7}),
    ("손실 최소", {"stance.preserve_units": 0.85}),
    ("손실 적게", {"stance.preserve_units": 0.85}),
    # Risk
    ("리스크", {"stance.risk_tolerance": 0.7}),
    ("위험", {"stance.risk_tolerance": 0.7}),
    ("무리", {"stance.risk_tolerance": 0.7}),
    # Targeting
    ("마법사", {"targeting.priority_units": ["mage"]}),
    ("메이지", {"targeting.priority_units": ["mage"]}),
    ("힐러", {"targeting.priority_units": ["healer"]}),
    ("어쌔신", {"targeting.priority_units": ["assassin"]}),
    ("암살자", {"targeting.priority_units": ["assassin"]}),
    ("기병", {"targeting.priority_units": ["cavalry"]}),
    # Composition: favor
    ("기병 위주", {"composition.favor_units": ["cavalry"]}),
    ("archer 위주", {"composition.favor_units": ["archer"]}),
    ("골렘 위주", {"composition.favor_units": ["golem"]}),
    ("골렘", {"composition.favor_units": ["golem"]}),
    ("전사", {"composition.favor_units": ["warrior"]}),
    ("warrior", {"composition.favor_units": ["warrior"]}),
    # Synergy
    ("시너지", {"composition.use_synergy": ["mixed_arms"]}),
    ("charge", {"composition.use_synergy": ["cavalry_charge"]}),
    ("formation", {"composition.use_synergy": ["archer_formation"]}),
    # Terrain
    ("지형", {"composition.leverage_terrain": True}),
    # Diversity
    ("다양", {"composition.diversity": 0.8}),
]


def baseline_keyword(text: str) -> str:
    """Simple keyword-matching parser. Lower bound on what NL ability adds."""
    intent_dict: dict[str, Any] = {}

    def _set(path: str, value: Any) -> None:
        cat, _, fld = path.partition(".")
        intent_dict.setdefault(cat, {})
        if isinstance(value, list) and fld in intent_dict[cat]:
            intent_dict[cat][fld] = list(set(intent_dict[cat][fld] + value))
        else:
            intent_dict[cat][fld] = value

    text_lower = text.lower()
    for keyword, mapping in _KEYWORD_RULES:
        if keyword in text or keyword in text_lower:
            for k, v in mapping.items():
                _set(k, v)
    return json.dumps(intent_dict, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Tier 2: simulator round-trip
# ---------------------------------------------------------------------------


def evaluate_simulator_satisfaction(
    items: list[dict[str, Any]],
    enemy_comp: dict[str, int] | None = None,
    budget_gold: int = 20,
    budget_mana: int = 8,
    rules_path: str = "configs/rules/unit_rules_v2.1.yaml",
    samples: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Sample intents from each item's constraints, run simulator, check
    that output composition is consistent with intent.

    Returns aggregate pass rate. Mostly a sanity check (deterministic
    given simulator weights).
    """
    from src.datagen.rules import load_rules
    from src.intent.simulator import find_intent_satisfying_comp

    rules = load_rules(rules_path)
    if enemy_comp is None:
        enemy_comp = {"warrior": 2, "mage": 1, "cavalry": 1}

    rng = random.Random(seed)
    n_total = 0
    n_pass = 0
    failures = []
    for item in items:
        c = constraints_from_dict(item["constraints"])
        for _ in range(samples):
            intent = sample_intent_in_constraints(c, rng)
            comp, _, _ = find_intent_satisfying_comp(
                intent, enemy_comp, budget_gold, budget_mana, rules,
            )
            n_total += 1
            ok = _comp_consistent_with_intent(comp, intent)
            if ok:
                n_pass += 1
            else:
                failures.append({
                    "item_id": item["id"],
                    "intent": intent.to_dict(),
                    "comp": comp,
                })
    return {
        "n_total": n_total,
        "n_pass": n_pass,
        "pass_rate": round(n_pass / n_total, 4) if n_total else 0.0,
        "failures_sample": failures[:10],
    }


def _comp_consistent_with_intent(comp: dict, intent: Intent) -> bool:
    """Hard-constraint check: intent.exclude_units actually excluded."""
    for u in intent.exclude_units:
        if comp.get(u, 0) > 0:
            return False
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Run intent extraction evaluation (Tier 1 + baselines).",
    )
    parser.add_argument("--eval-jsonl", required=True,
                        help="Path to eval JSONL produced by data.py")
    parser.add_argument("--adapter-path", default=None,
                        help="LoRA adapter path (None = baselines only)")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--baselines", action="store_true",
                        help="Include baseline comparisons")
    args = parser.parse_args()

    items = []
    with open(args.eval_jsonl, encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            meta = data.get("meta", {})
            items.append({
                "id": meta.get("source_id", ""),
                "source": meta.get("source", ""),
                "text": data["messages"][1]["content"],
                "constraints": meta.get("constraints", {}),
            })

    report: dict[str, Any] = {}

    if args.baselines:
        report["baselines"] = {}
        for name, fn in (
            ("neutral", baseline_neutral),
            ("random", baseline_random_factory(seed=42)),
            ("keyword", baseline_keyword),
        ):
            results = evaluate_intent_extraction(items, fn)
            report["baselines"][name] = aggregate_results(results)

    if args.adapter_path:
        from src.eval.evaluate import generate_responses_batch, load_model

        model, tokenizer = load_model(args.adapter_path)

        def predict(text: str) -> str:
            from src.intent.data import SYSTEM_PROMPT
            prompt = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            outs = generate_responses_batch(
                model, tokenizer, [prompt], max_new_tokens=160,
                temperature=0.0, batch_size=1,
            )
            return outs[0]

        results = evaluate_intent_extraction(items, predict)
        report["llm"] = aggregate_results(results)
        report["llm_per_item"] = [r.as_dict() for r in results]

    report["simulator_sanity"] = evaluate_simulator_satisfaction(items)

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({k: v for k, v in report.items() if k != "llm_per_item"},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
