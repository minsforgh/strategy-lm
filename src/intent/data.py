"""Build SFT training/eval data for intent extraction (SPEC-015).

Loads anchor/paraphrase/composite YAML files, samples concrete intents
from the constraint ranges, and writes a JSONL of chat-format examples
ready for ``src.training.train``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import yaml

from src.intent.schema import (
    SYNERGY_NAMES,
    UNIT_NAMES,
    constraints_from_dict,
    intent_satisfies_constraints,
    sample_intent_in_constraints,
)

SYSTEM_PROMPT = (
    "You translate Korean tactical instructions into structured intent JSON.\n"
    "\n"
    "Schema:\n"
    "- stance: aggression, risk_tolerance, preserve_units, burst_focus "
    "(each 0.0-1.0, omit if not specified)\n"
    "- targeting: priority_units (list), avoid_engaging (list)\n"
    "- composition: favor_units (list), exclude_units (list), "
    "use_synergy (list), leverage_terrain (bool), diversity (0.0-1.0)\n"
    "\n"
    f"Unit names: {', '.join(UNIT_NAMES)}\n"
    f"Synergy names: {', '.join(SYNERGY_NAMES)}\n"
    "\n"
    "Output JSON only. Omit fields not implied by the instruction."
)


def load_training_sources(
    anchors_paths: list[str | Path],
    paraphrase_paths: list[str | Path] | None = None,
    composite_paths: list[str | Path] | None = None,
) -> list[dict[str, Any]]:
    """Load training-eligible entries from one or more YAML files per type.

    Anchors can come from multiple files (v1 + v2). Paraphrases inherit
    constraints from their anchor (across all anchor files). Composites
    with ``split: "train"`` are included.

    Returns dicts with: ``id``, ``text``, ``constraints``.
    """
    by_id: dict[str, dict] = {}
    items: list[dict[str, Any]] = []

    for ap in anchors_paths:
        raw = yaml.safe_load(Path(ap).read_text(encoding="utf-8"))
        for a in raw["anchors"]:
            by_id[a["id"]] = a
            items.append(a)

    if paraphrase_paths:
        for pp in paraphrase_paths:
            raw = yaml.safe_load(Path(pp).read_text(encoding="utf-8"))
            for p in raw["paraphrases"]:
                anchor = by_id[p["anchor_id"]]
                items.append({
                    "id": f"{p['anchor_id']}__para__"
                          f"{len([i for i in items if i.get('id', '').startswith(p['anchor_id'] + '__para')])}",
                    "text": p["text"],
                    "constraints": anchor["constraints"],
                })

    if composite_paths:
        for cp in composite_paths:
            raw = yaml.safe_load(Path(cp).read_text(encoding="utf-8"))
            for c in raw["composites"]:
                if c.get("split") != "train":
                    continue
                items.append({
                    "id": c["id"],
                    "text": c["text"],
                    "constraints": c["constraints"],
                })

    return items


def load_eval_sources(
    composite_paths: list[str | Path],
    holdout_path: str | Path,
) -> list[dict[str, Any]]:
    """Load evaluation entries (composite_test from all composite files +
    held-out)."""
    items: list[dict[str, Any]] = []
    for cp in composite_paths:
        comp = yaml.safe_load(Path(cp).read_text(encoding="utf-8"))
        for c in comp["composites"]:
            if c.get("split") != "test":
                continue
            items.append({
                "id": c["id"],
                "text": c["text"],
                "constraints": c["constraints"],
                "source": "composite_test",
            })
    ho = yaml.safe_load(Path(holdout_path).read_text(encoding="utf-8"))
    for h in ho["heldout"]:
        items.append({
            "id": h["id"],
            "text": h["text"],
            "constraints": h["constraints"],
            "source": "heldout",
        })
    return items


def build_sft_example(
    text: str,
    intent_dict: dict[str, Any],
) -> dict[str, Any]:
    """Wrap (text, intent JSON) into a chat-format example for SFT."""
    intent_json = json.dumps(intent_dict, ensure_ascii=False)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
            {"role": "assistant", "content": intent_json},
        ],
    }


def expand_with_range_sampling(
    items: list[dict[str, Any]],
    samples_per_item: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """For each item, sample ``samples_per_item`` concrete intents.

    Range-labeled training data → multiple SFT targets per item, each
    sampled uniformly from the constraint range. This teaches the model
    that the acceptable region (not a single point) is the target.

    Returns a list of SFT examples (with ``messages`` chat format).
    """
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []
    for item in items:
        c = constraints_from_dict(item["constraints"])
        for k in range(samples_per_item):
            intent = sample_intent_in_constraints(c, rng)
            assert intent_satisfies_constraints(intent, c), \
                f"sample violation for {item['id']} at k={k}"
            ex = build_sft_example(item["text"], intent.to_dict())
            ex["meta"] = {
                "source_id": item["id"],
                "sample_idx": k,
            }
            examples.append(ex)
    return examples


def write_jsonl(records: list[dict[str, Any]], output_path: str | Path) -> None:
    """Write a list of records as JSON-lines."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_intent_dataset(
    anchors_paths: list[str | Path],
    paraphrase_paths: list[str | Path],
    composite_paths: list[str | Path],
    holdout_path: str | Path,
    output_dir: str | Path,
    samples_per_item: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """End-to-end: load sources → sample → write train.jsonl + eval.jsonl + meta.

    Multiple anchor/paraphrase/composite files are supported (e.g., v1 + v2).
    """
    output_dir = Path(output_dir)

    train_items = load_training_sources(
        anchors_paths, paraphrase_paths, composite_paths,
    )
    eval_items = load_eval_sources(composite_paths, holdout_path)

    train_examples = expand_with_range_sampling(
        train_items, samples_per_item=samples_per_item, seed=seed,
    )
    # For evaluation we keep a single deterministic representative target
    # (sampled with seed offset to differ from training) AND keep the
    # constraints so eval can compare model output against the *region*.
    rng_eval = random.Random(seed + 1)
    eval_records: list[dict[str, Any]] = []
    for item in eval_items:
        c = constraints_from_dict(item["constraints"])
        intent = sample_intent_in_constraints(c, rng_eval)
        ex = build_sft_example(item["text"], intent.to_dict())
        ex["meta"] = {
            "source_id": item["id"],
            "source": item["source"],
            "constraints": item["constraints"],
        }
        eval_records.append(ex)

    write_jsonl(train_examples, output_dir / "train.jsonl")
    write_jsonl(eval_records, output_dir / "eval.jsonl")

    manifest = {
        "n_train_items": len(train_items),
        "samples_per_item": samples_per_item,
        "n_train_examples": len(train_examples),
        "n_eval_items": len(eval_items),
        "n_eval_examples": len(eval_records),
        "seed": seed,
        "sources": {
            "anchors": [str(p) for p in anchors_paths],
            "paraphrases": [str(p) for p in paraphrase_paths],
            "composite": [str(p) for p in composite_paths],
            "holdout": str(holdout_path),
        },
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Build intent SFT training/eval JSONL.",
    )
    parser.add_argument("--anchors", action="append", required=True,
                        help="Repeatable: anchor YAML files (v1, v2, ...).")
    parser.add_argument("--paraphrase", action="append", required=True,
                        help="Repeatable: paraphrase YAML files.")
    parser.add_argument("--composite", action="append", required=True,
                        help="Repeatable: composite YAML files.")
    parser.add_argument("--holdout", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--samples-per-item", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = build_intent_dataset(
        args.anchors, args.paraphrase, args.composite, args.holdout,
        args.output_dir, args.samples_per_item, args.seed,
    )
    print(json.dumps(manifest, indent=2))
