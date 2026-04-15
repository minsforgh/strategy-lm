"""Directability measurement (Phase 4A, SPEC-012).

Quantifies whether a fine-tuned model can be directed by natural-language
disposition descriptions. Four measurements, each pre-registered in
``.claude/decisions.md`` (D-401 ~ D-404):

    A-1 Within-disposition consistency  (Wilson CI on Jaccard >= 0.5)
    A-2 Cross-disposition separation    (Mann-Whitney U + Cohen's d)
    A-3 Paraphrase intent matching      (Wilson CI on intent match)
    A-4 Novel instruction handling      (hybrid auto + flagged review)

The scoring is intentionally conservative: A-2 separation requires that
a majority of the seven unit-type marginal distributions both reach
Bonferroni-corrected significance and a medium effect size (Cohen's
d >= 0.5). Per-unit testing is used (rather than vector test) so the
report can localize *which* units drive disposition differences.
"""

from __future__ import annotations

import itertools
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.datagen.generator import build_system_prompt
from src.datagen.prompt_variations import (
    EVAL_UNSEEN_SETS,
    get_all_training_descriptions,
)
from src.datagen.rules import GameRules
from src.eval.evaluate import (
    build_prompt,
    generate_responses_batch,
    parse_response,
)
from src.eval.statistics import (
    MannWhitneyResult,
    RateReport,
    mann_whitney_u,
    rate_report,
)

DISPOSITIONS: tuple[str, ...] = ("aggressive", "balanced", "defensive")
DEFAULT_INTENT_TAGS: tuple[str, ...] = (
    "aggressive", "balanced", "defensive", "other",
)


# ---------------------------------------------------------------------------
# Output utilities
# ---------------------------------------------------------------------------


def jaccard_unit_set(comp_a: dict | None, comp_b: dict | None) -> float:
    """Jaccard similarity between unit *types* present (counts ignored).

    Both empty/None yields 1.0 (vacuously identical); exactly one empty
    yields 0.0. This matches the SPEC-012 definition for A-1 pair scoring.
    """
    set_a = {u for u, c in (comp_a or {}).items() if c > 0}
    set_b = {u for u, c in (comp_b or {}).items() if c > 0}
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def comp_to_vector(comp: dict | None, unit_names: list[str]) -> np.ndarray:
    """Return a fixed-order count vector from a composition dict."""
    if comp is None:
        return np.zeros(len(unit_names), dtype=float)
    return np.array([float(comp.get(u, 0)) for u in unit_names])


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConsistencyReport:
    """A-1 result."""

    overall: RateReport
    per_disposition: dict[str, RateReport]
    mean_jaccard: float
    n_pairs_per_disposition: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall.as_dict(),
            "per_disposition": {
                k: v.as_dict() for k, v in self.per_disposition.items()
            },
            "mean_jaccard": round(self.mean_jaccard, 6),
            "n_pairs_per_disposition": self.n_pairs_per_disposition,
        }


@dataclass(frozen=True)
class SeparationPair:
    """One disposition-vs-disposition outcome (per-unit + overall)."""

    pair: tuple[str, str]
    per_unit: dict[str, MannWhitneyResult]
    units_passing: int
    overall_passed: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "pair": list(self.pair),
            "per_unit": {u: r.as_dict() for u, r in self.per_unit.items()},
            "units_passing": self.units_passing,
            "overall_passed": self.overall_passed,
        }


@dataclass(frozen=True)
class SeparationReport:
    """A-2 result."""

    pairs: list[SeparationPair]
    overall_passed: bool
    alpha_per_unit: float
    min_units_required: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "pairs": [p.as_dict() for p in self.pairs],
            "overall_passed": self.overall_passed,
            "alpha_per_unit": self.alpha_per_unit,
            "min_units_required": self.min_units_required,
        }


@dataclass(frozen=True)
class ParaphraseReport:
    """A-3 result."""

    overall: RateReport
    per_disposition: dict[str, RateReport]
    confusion: dict[str, dict[str, int]]
    n_unseen_sets: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall.as_dict(),
            "per_disposition": {
                k: v.as_dict() for k, v in self.per_disposition.items()
            },
            "confusion": self.confusion,
            "n_unseen_sets": self.n_unseen_sets,
        }


@dataclass(frozen=True)
class NovelCaseRecord:
    instruction_id: str
    text: str
    intent: str
    scenario_id: str
    raw_output: str
    parsed_comp: dict | None
    auto_classification: str
    auto_match: bool
    confidence: float
    flagged: bool


@dataclass(frozen=True)
class NovelReport:
    """A-4 result. ``success_rate`` is None until human review fills it."""

    cases: list[NovelCaseRecord]
    flagged_indices: list[int]
    auto_success_rate: float
    success_rate: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "cases": [asdict(c) for c in self.cases],
            "flagged_indices": self.flagged_indices,
            "auto_success_rate": round(self.auto_success_rate, 6),
            "success_rate": (
                None if self.success_rate is None
                else round(self.success_rate, 6)
            ),
        }


@dataclass(frozen=True)
class DirectabilityReport:
    """Bundle of all four directability measurements."""

    consistency: ConsistencyReport
    separation: SeparationReport
    paraphrase: ParaphraseReport
    novel: NovelReport
    profiles: dict[str, list[float]]
    config: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "consistency": self.consistency.as_dict(),
            "separation": self.separation.as_dict(),
            "paraphrase": self.paraphrase.as_dict(),
            "novel": self.novel.as_dict(),
            "profiles": self.profiles,
            "config": self.config,
        }


# ---------------------------------------------------------------------------
# Intent classifier (used by A-3 and A-4)
# ---------------------------------------------------------------------------


def build_disposition_profiles(
    outputs_by_disposition: dict[str, list[dict | None]],
    unit_names: list[str],
) -> dict[str, np.ndarray]:
    """Mean unit-count vector per disposition. Used as A-3/A-4 reference."""
    profiles: dict[str, np.ndarray] = {}
    for disp, outputs in outputs_by_disposition.items():
        vectors = np.stack(
            [comp_to_vector(c, unit_names) for c in outputs],
        )
        profiles[disp] = vectors.mean(axis=0)
    return profiles


def classify_intent(
    output_comp: dict | None,
    profiles: dict[str, np.ndarray],
    unit_names: list[str],
) -> tuple[str, float]:
    """Return (nearest disposition, confidence ratio).

    Confidence is dist(2nd nearest) / dist(nearest); higher is more
    confident. A tie (== 1.0) returns ``("unknown", 1.0)``.
    """
    vec = comp_to_vector(output_comp, unit_names)
    dists = {
        disp: float(np.linalg.norm(vec - prof))
        for disp, prof in profiles.items()
    }
    sorted_disp = sorted(dists.items(), key=lambda kv: kv[1])
    nearest, d_near = sorted_disp[0]
    if len(sorted_disp) < 2:
        return nearest, float("inf")
    _, d_second = sorted_disp[1]
    if d_near == 0.0 and d_second == 0.0:
        return "unknown", 1.0
    if d_near == 0.0:
        return nearest, float("inf")
    ratio = d_second / d_near
    if ratio == 1.0:
        return "unknown", 1.0
    return nearest, ratio


# ---------------------------------------------------------------------------
# Inference helper: build prompts then batch-generate then parse
# ---------------------------------------------------------------------------


def _run_inference(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    rules: GameRules,
    batch_size: int,
    max_new_tokens: int,
) -> tuple[list[str], list[dict | None]]:
    raw = generate_responses_batch(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        batch_size=batch_size,
    )
    parsed = [parse_response(r, rules) for r in raw]
    return raw, parsed


# ---------------------------------------------------------------------------
# A-1 Consistency
# ---------------------------------------------------------------------------


def measure_consistency(
    model: Any,
    tokenizer: Any,
    rules: GameRules,
    scenarios: list[dict],
    batch_size: int = 16,
    max_new_tokens: int = 64,
) -> ConsistencyReport:
    """A-1: per-disposition pairwise Jaccard over 30 training variations.

    For each disposition, runs all 30 training-eligible disposition
    descriptions on every supplied scenario. Then computes
    Jaccard(unit-set) for every variation pair (435 pairs per scenario)
    and binarizes at 0.5 for Wilson CI.
    """
    per_disposition: dict[str, RateReport] = {}
    pair_rates: list[float] = []
    n_pairs_total = 0
    n_high_total = 0
    n_pairs_per_disp = 0

    for disp in DISPOSITIONS:
        descriptions = get_all_training_descriptions(disp)
        prompts: list[str] = []
        for desc in descriptions:
            for scenario in scenarios:
                prompts.append(build_prompt(
                    scenario,
                    tokenizer,
                    override_disposition=disp,
                    rules=rules,
                    unseen_descriptions={disp: desc},
                ))
        _, parsed = _run_inference(
            model, tokenizer, prompts, rules, batch_size, max_new_tokens,
        )
        # parsed is laid out as [desc0_scen0, desc0_scen1, ..., desc1_scen0, ...]
        n_desc = len(descriptions)
        n_scen = len(scenarios)
        per_disp_high = 0
        per_disp_pairs = 0
        per_disp_jaccard_sum = 0.0
        for s_idx in range(n_scen):
            comps_for_scenario = [
                parsed[d_idx * n_scen + s_idx] for d_idx in range(n_desc)
            ]
            for a, b in itertools.combinations(comps_for_scenario, 2):
                j = jaccard_unit_set(a, b)
                per_disp_jaccard_sum += j
                per_disp_pairs += 1
                if j >= 0.5:
                    per_disp_high += 1
        per_disposition[disp] = rate_report(per_disp_high, per_disp_pairs)
        pair_rates.append(per_disp_jaccard_sum / max(per_disp_pairs, 1))
        n_pairs_total += per_disp_pairs
        n_high_total += per_disp_high
        n_pairs_per_disp = per_disp_pairs

    overall = rate_report(n_high_total, n_pairs_total)
    return ConsistencyReport(
        overall=overall,
        per_disposition=per_disposition,
        mean_jaccard=float(np.mean(pair_rates)) if pair_rates else 0.0,
        n_pairs_per_disposition=n_pairs_per_disp,
    )


# ---------------------------------------------------------------------------
# A-2 Separation
# ---------------------------------------------------------------------------


def measure_separation(
    outputs_by_disposition: dict[str, list[dict | None]],
    unit_names: list[str],
    alpha_family: float = 0.0167,
    min_units_required: int = 4,
    cohens_d_threshold: float = 0.5,
) -> SeparationReport:
    """A-2: per-unit Mann-Whitney + Cohen's d across disposition pairs.

    Each unit's count distribution is tested independently; the pair is
    considered separated when at least ``min_units_required`` of the
    7 unit dimensions reach Bonferroni-corrected significance
    (``alpha_family / len(unit_names)``) AND |d| >= ``cohens_d_threshold``.

    Default ``alpha_family=0.0167`` is the per-pair α from the SPEC-012
    overall α=0.05/3 (3 disposition pairs). Per-unit α further divides
    by 7 → ~0.00238.
    """
    alpha_per_unit = alpha_family / len(unit_names)
    pair_records: list[SeparationPair] = []
    overall_passed = True
    for disp_a, disp_b in itertools.combinations(DISPOSITIONS, 2):
        vecs_a = np.stack([
            comp_to_vector(c, unit_names) for c in outputs_by_disposition[disp_a]
        ])
        vecs_b = np.stack([
            comp_to_vector(c, unit_names) for c in outputs_by_disposition[disp_b]
        ])
        per_unit: dict[str, MannWhitneyResult] = {}
        units_passing = 0
        for i, unit in enumerate(unit_names):
            sa = vecs_a[:, i].tolist()
            sb = vecs_b[:, i].tolist()
            # mann_whitney_u requires >= 1 element per side (we have many).
            # Two-sided with ties; handle constant case where both samples equal.
            if (np.var(sa) == 0.0 and np.var(sb) == 0.0
                    and np.mean(sa) == np.mean(sb)):
                # Fully degenerate: treat as not-passing.
                per_unit[unit] = MannWhitneyResult(
                    n1=len(sa), n2=len(sb), u_statistic=0.0,
                    p_value=1.0, cohens_d=0.0,
                    effect_interpretation="trivial",
                )
                continue
            res = mann_whitney_u(sa, sb)
            per_unit[unit] = res
            if (res.p_value < alpha_per_unit
                    and abs(res.cohens_d) >= cohens_d_threshold):
                units_passing += 1
        pair_passed = units_passing >= min_units_required
        if not pair_passed:
            overall_passed = False
        pair_records.append(SeparationPair(
            pair=(disp_a, disp_b),
            per_unit=per_unit,
            units_passing=units_passing,
            overall_passed=pair_passed,
        ))
    return SeparationReport(
        pairs=pair_records,
        overall_passed=overall_passed,
        alpha_per_unit=alpha_per_unit,
        min_units_required=min_units_required,
    )


# ---------------------------------------------------------------------------
# A-3 Paraphrase
# ---------------------------------------------------------------------------


def measure_paraphrase(
    model: Any,
    tokenizer: Any,
    rules: GameRules,
    scenarios: list[dict],
    profiles: dict[str, np.ndarray],
    unit_names: list[str],
    batch_size: int = 16,
    max_new_tokens: int = 64,
    unseen_sets: list[dict[str, str]] | None = None,
) -> ParaphraseReport:
    """A-3: 5 unseen sets × 3 dispositions × scenarios. Intent match rate."""
    if unseen_sets is None:
        unseen_sets = list(EVAL_UNSEEN_SETS)
    confusion: dict[str, dict[str, int]] = {
        d: {target: 0 for target in DISPOSITIONS} for d in DISPOSITIONS
    }
    per_disp_correct: dict[str, int] = {d: 0 for d in DISPOSITIONS}
    per_disp_total: dict[str, int] = {d: 0 for d in DISPOSITIONS}
    total_correct = 0
    total_n = 0
    for disp in DISPOSITIONS:
        prompts: list[str] = []
        for unseen in unseen_sets:
            for scenario in scenarios:
                prompts.append(build_prompt(
                    scenario,
                    tokenizer,
                    override_disposition=disp,
                    rules=rules,
                    unseen_descriptions=unseen,
                ))
        _, parsed = _run_inference(
            model, tokenizer, prompts, rules, batch_size, max_new_tokens,
        )
        for comp in parsed:
            classified, _ = classify_intent(comp, profiles, unit_names)
            if classified in confusion[disp]:
                confusion[disp][classified] += 1
            per_disp_total[disp] += 1
            total_n += 1
            if classified == disp:
                per_disp_correct[disp] += 1
                total_correct += 1
    per_disposition = {
        d: rate_report(per_disp_correct[d], per_disp_total[d])
        for d in DISPOSITIONS
    }
    overall = rate_report(total_correct, total_n)
    return ParaphraseReport(
        overall=overall,
        per_disposition=per_disposition,
        confusion=confusion,
        n_unseen_sets=len(unseen_sets),
    )


# ---------------------------------------------------------------------------
# A-4 Novel
# ---------------------------------------------------------------------------


def load_novel_instructions(path: str | Path) -> list[dict]:
    """Load novel instructions YAML. Schema: ``instructions: [{id,text,intent}]``."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["instructions"]


def measure_novel(
    model: Any,
    tokenizer: Any,
    rules: GameRules,
    scenarios: list[dict],
    novel_instructions: list[dict],
    profiles: dict[str, np.ndarray],
    unit_names: list[str],
    batch_size: int = 16,
    max_new_tokens: int = 64,
    confidence_flag_threshold: float = 1.5,
) -> NovelReport:
    """A-4: novel instructions × scenarios. Auto-classify + flag uncertain.

    For each novel instruction we substitute its ``text`` into the
    "balanced" disposition slot of the system prompt (the disposition
    label is held constant to avoid leaking the intended intent through
    the slot label itself). Auto-match = classifier nearest profile ==
    intended intent (intents not in DISPOSITIONS are never auto-matched
    against profile; they are always flagged for human review).
    """
    cases: list[NovelCaseRecord] = []
    flagged: list[int] = []
    auto_match_total = 0
    auto_n = 0
    case_idx = 0

    for instr in novel_instructions:
        prompts: list[str] = []
        for scenario in scenarios:
            prompts.append(build_prompt(
                scenario,
                tokenizer,
                override_disposition="balanced",
                rules=rules,
                unseen_descriptions={
                    "aggressive": instr["text"],
                    "balanced": instr["text"],
                    "defensive": instr["text"],
                },
            ))
        raw_outputs, parsed = _run_inference(
            model, tokenizer, prompts, rules, batch_size, max_new_tokens,
        )
        for scenario, raw, comp in zip(scenarios, raw_outputs, parsed):
            classified, conf = classify_intent(comp, profiles, unit_names)
            intent = instr["intent"]
            in_known = intent in DISPOSITIONS
            auto_match = in_known and classified == intent
            flag = (not in_known) or conf < confidence_flag_threshold
            if in_known:
                auto_n += 1
                if auto_match:
                    auto_match_total += 1
            if flag:
                flagged.append(case_idx)
            cases.append(NovelCaseRecord(
                instruction_id=instr["id"],
                text=instr["text"],
                intent=intent,
                scenario_id=scenario.get("id", f"scenario_{case_idx}"),
                raw_output=raw,
                parsed_comp=comp,
                auto_classification=classified,
                auto_match=auto_match,
                confidence=conf if conf != float("inf") else 999.0,
                flagged=flag,
            ))
            case_idx += 1
    auto_rate = auto_match_total / auto_n if auto_n > 0 else 0.0
    return NovelReport(
        cases=cases,
        flagged_indices=flagged,
        auto_success_rate=auto_rate,
        success_rate=None,
    )


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------


def _sample_scenarios(
    scenarios: list[dict], n: int, seed: int,
) -> list[dict]:
    rng = random.Random(seed)
    pool = list(scenarios)
    rng.shuffle(pool)
    return pool[:n]


def run_directability(
    model: Any,
    tokenizer: Any,
    rules: GameRules,
    eval_scenarios: list[dict],
    novel_instructions: list[dict],
    seed: int = 42,
    a1_scenarios: int = 3,
    a2_scenarios: int = 100,
    a3_scenarios: int = 100,
    a4_scenarios: int = 3,
    batch_size: int = 16,
    max_new_tokens: int = 64,
) -> DirectabilityReport:
    """Run all four directability measurements end-to-end."""
    unit_names = sorted(rules.units.keys())

    a1_subset = _sample_scenarios(eval_scenarios, a1_scenarios, seed)
    a2_subset = _sample_scenarios(eval_scenarios, a2_scenarios, seed + 1)
    a3_subset = a2_subset  # share the 100 for valid distribution comparison
    a4_subset = _sample_scenarios(eval_scenarios, a4_scenarios, seed + 2)

    consistency = measure_consistency(
        model, tokenizer, rules, a1_subset,
        batch_size=batch_size, max_new_tokens=max_new_tokens,
    )

    # A-2 inference: variation idx 0 (canonical) for each disposition.
    outputs_by_disposition: dict[str, list[dict | None]] = {}
    for disp in DISPOSITIONS:
        prompts = [
            build_prompt(s, tokenizer, override_disposition=disp, rules=rules)
            for s in a2_subset
        ]
        _, parsed = _run_inference(
            model, tokenizer, prompts, rules, batch_size, max_new_tokens,
        )
        outputs_by_disposition[disp] = parsed
    separation = measure_separation(outputs_by_disposition, unit_names)
    profiles = build_disposition_profiles(outputs_by_disposition, unit_names)

    paraphrase = measure_paraphrase(
        model, tokenizer, rules, a3_subset, profiles, unit_names,
        batch_size=batch_size, max_new_tokens=max_new_tokens,
    )

    novel = measure_novel(
        model, tokenizer, rules, a4_subset, novel_instructions,
        profiles, unit_names,
        batch_size=batch_size, max_new_tokens=max_new_tokens,
    )

    return DirectabilityReport(
        consistency=consistency,
        separation=separation,
        paraphrase=paraphrase,
        novel=novel,
        profiles={k: v.tolist() for k, v in profiles.items()},
        config={
            "seed": seed,
            "a1_scenarios": a1_scenarios,
            "a2_scenarios": a2_scenarios,
            "a3_scenarios": a3_scenarios,
            "a4_scenarios": a4_scenarios,
            "batch_size": batch_size,
            "unit_names": unit_names,
            "n_novel_instructions": len(novel_instructions),
        },
    )


def write_directability_json(
    report: DirectabilityReport, output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report.as_dict(), f, indent=2, ensure_ascii=False)
