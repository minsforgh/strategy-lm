"""Train/test data leakage tests for intent extraction (SPEC-015).

Enforces:
1. No exact text overlap between train and test sets.
2. No normalized overlap (lowercase + whitespace stripped).
3. Substring leaks > 15 chars are flagged (long substrings = real leak risk;
   short shared phrases like '어쌔신 빼' are acceptable since they have
   their own intent and the test composite still requires generalization).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

V1_ANCHORS = Path("configs/intent_anchors_v1.yaml")
V1_PARAPHRASE = Path("configs/intent_paraphrase_v1.yaml")
V1_COMPOSITE = Path("configs/intent_composite_v1.yaml")
V1_HOLDOUT = Path("configs/intent_holdout_v1.yaml")

# v2 (added when expansion is done; tests skip if files don't exist yet)
V2_ANCHORS = Path("configs/intent_anchors_v2.yaml")
V2_PARAPHRASE = Path("configs/intent_paraphrase_v2.yaml")
V2_COMPOSITE = Path("configs/intent_composite_v2.yaml")

# v3 (intent_005 weak-field reinforcement)
V3_ANCHORS = Path("configs/intent_anchors_v3.yaml")
V3_PARAPHRASE = Path("configs/intent_paraphrase_v3.yaml")
V3_COMPOSITE = Path("configs/intent_composite_v3.yaml")

# v4 (intent_009 vocab + multi-field augmentation)
V4_ANCHORS = Path("configs/intent_anchors_v4.yaml")
V4_PARAPHRASE = Path("configs/intent_paraphrase_v4.yaml")

SUBSTRING_FLAG_LEN = 15  # substrings ≥ this many chars trigger a failure


def _read_yaml(path: Path) -> dict | None:
    if not path.exists():
        return None
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _collect_train_texts() -> set[str]:
    texts: set[str] = set()
    for path, key, item_key in [
        (V1_ANCHORS,    "anchors",     "text"),
        (V1_PARAPHRASE, "paraphrases", "text"),
        (V2_ANCHORS,    "anchors",     "text"),
        (V2_PARAPHRASE, "paraphrases", "text"),
        (V3_ANCHORS,    "anchors",     "text"),
        (V3_PARAPHRASE, "paraphrases", "text"),
        (V4_ANCHORS,    "anchors",     "text"),
        (V4_PARAPHRASE, "paraphrases", "text"),
    ]:
        data = _read_yaml(path)
        if data is None:
            continue
        for x in data[key]:
            texts.add(x[item_key].strip())

    # Composites with split: "train"
    for path in (V1_COMPOSITE, V2_COMPOSITE, V3_COMPOSITE):
        data = _read_yaml(path)
        if data is None:
            continue
        for x in data["composites"]:
            if x.get("split") == "train":
                texts.add(x["text"].strip())
    return texts


def _collect_test_texts() -> set[str]:
    texts: set[str] = set()
    for path in (V1_COMPOSITE, V2_COMPOSITE, V3_COMPOSITE):
        data = _read_yaml(path)
        if data is None:
            continue
        for x in data["composites"]:
            if x.get("split") == "test":
                texts.add(x["text"].strip())
    data = _read_yaml(V1_HOLDOUT)
    if data is not None:
        for x in data["heldout"]:
            texts.add(x["text"].strip())
    return texts


def _normalize(s: str) -> str:
    return "".join(s.lower().split())


def test_no_exact_text_overlap() -> None:
    train = _collect_train_texts()
    test = _collect_test_texts()
    overlap = train & test
    assert not overlap, (
        f"Exact train/test text overlap found ({len(overlap)} items). "
        f"Examples: {list(overlap)[:5]}"
    )


def test_no_normalized_overlap() -> None:
    train = _collect_train_texts()
    test = _collect_test_texts()
    train_norm = {_normalize(t): t for t in train}
    test_norm = {_normalize(t): t for t in test}
    overlap = set(train_norm) & set(test_norm)
    if overlap:
        examples = []
        for n in list(overlap)[:5]:
            examples.append((train_norm[n], test_norm[n]))
        pytest.fail(
            f"Normalized overlap ({len(overlap)} items): {examples}",
        )


def test_no_long_substring_leak() -> None:
    """Test text contains a >=SUBSTRING_FLAG_LEN char substring of a train text
    (or vice versa) → flag as potential memorization."""
    train = _collect_train_texts()
    test = _collect_test_texts()
    leaks = []
    for tt in test:
        for tr in train:
            if tt == tr:
                continue
            if len(tt) >= SUBSTRING_FLAG_LEN and tt in tr:
                leaks.append(("test_in_train", tt, tr))
                break
            if len(tr) >= SUBSTRING_FLAG_LEN and tr in tt:
                leaks.append(("train_in_test", tr, tt))
                break
    if leaks:
        examples = leaks[:5]
        pytest.fail(
            f"Long substring leaks (>= {SUBSTRING_FLAG_LEN} chars): "
            f"{len(leaks)} found. Examples: {examples}",
        )


def test_train_and_test_nonempty() -> None:
    """Sanity check: data files present and parsed."""
    assert _collect_train_texts(), "no training texts found"
    assert _collect_test_texts(), "no test texts found"
