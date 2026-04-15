"""Tests for intent vector schema (SPEC-015)."""

from __future__ import annotations

import json
import random

import pytest
import yaml

from src.intent.schema import (
    Intent,
    IntentConstraints,
    constraints_from_dict,
    intent_satisfies_constraints,
    parse_intent_json,
    sample_intent_in_constraints,
    validate_intent_dict,
)


# --- Intent dataclass --------------------------------------------------------


def test_intent_default_is_empty() -> None:
    i = Intent()
    assert i.to_dict() == {}


def test_intent_to_dict_omits_unset() -> None:
    i = Intent(aggression=0.7, priority_units=["mage"])
    d = i.to_dict()
    assert d == {
        "stance": {"aggression": 0.7},
        "targeting": {"priority_units": ["mage"]},
    }


def test_intent_get_dotted() -> None:
    i = Intent(aggression=0.5, favor_units=["archer"])
    assert i.get("stance.aggression") == 0.5
    assert i.get("composition.favor_units") == ["archer"]
    assert i.get("stance.burst_focus") is None
    assert i.get("targeting.priority_units") is None  # empty list -> None


# --- parse_intent_json -------------------------------------------------------


def test_parse_basic_json() -> None:
    text = '{"stance": {"aggression": 0.8}, "targeting": {"priority_units": ["mage"]}}'
    i = parse_intent_json(text)
    assert i.aggression == 0.8
    assert i.priority_units == ["mage"]


def test_parse_strips_code_fence() -> None:
    text = '```json\n{"stance": {"aggression": 0.5}}\n```'
    i = parse_intent_json(text)
    assert i.aggression == 0.5


def test_parse_clamps_out_of_range() -> None:
    text = '{"stance": {"aggression": 1.5, "preserve_units": -0.2}}'
    i = parse_intent_json(text)
    assert i.aggression == 1.0
    assert i.preserve_units == 0.0


def test_parse_drops_unknown_units() -> None:
    text = '{"targeting": {"priority_units": ["mage", "dragon", "warrior"]}}'
    i = parse_intent_json(text)
    assert i.priority_units == ["mage", "warrior"]


def test_parse_drops_unknown_synergy() -> None:
    text = '{"composition": {"use_synergy": ["cavalry_charge", "fake_synergy"]}}'
    i = parse_intent_json(text)
    assert i.use_synergy == ["cavalry_charge"]


def test_parse_ignores_unknown_fields() -> None:
    text = '{"stance": {"aggression": 0.5, "made_up": 99}, "fake_cat": {}}'
    i = parse_intent_json(text)
    assert i.aggression == 0.5


# --- validation --------------------------------------------------------------


def test_validate_clean() -> None:
    d = {
        "stance": {"aggression": 0.7},
        "targeting": {"priority_units": ["mage"]},
        "composition": {"diversity": 0.6, "leverage_terrain": True},
    }
    assert validate_intent_dict(d) == []


def test_validate_out_of_range() -> None:
    errs = validate_intent_dict({"stance": {"aggression": 1.5}})
    assert any("out of [0,1]" in e for e in errs)


def test_validate_unknown_unit() -> None:
    errs = validate_intent_dict({"targeting": {"priority_units": ["dragon"]}})
    assert any("unknown unit" in e for e in errs)


def test_validate_bool_required() -> None:
    errs = validate_intent_dict({"composition": {"leverage_terrain": "yes"}})
    assert any("must be bool" in e for e in errs)


# --- constraints -------------------------------------------------------------


def test_constraints_from_dict_basic() -> None:
    raw = {
        "stance.aggression": [0.7, 1.0],
        "targeting.priority_units": {"required_present": ["mage"]},
        "composition.leverage_terrain": True,
    }
    c = constraints_from_dict(raw)
    assert c.stance == {"aggression": (0.7, 1.0)}
    assert c.targeting == {"priority_units": {"required_present": ["mage"]}}
    assert c.composition == {"leverage_terrain": True}


def test_constraint_pass_continuous() -> None:
    c = constraints_from_dict({"stance.aggression": [0.5, 1.0]})
    assert intent_satisfies_constraints(Intent(aggression=0.7), c)
    assert intent_satisfies_constraints(Intent(aggression=0.5), c)
    assert intent_satisfies_constraints(Intent(aggression=1.0), c)


def test_constraint_fail_continuous_below() -> None:
    c = constraints_from_dict({"stance.aggression": [0.5, 1.0]})
    assert not intent_satisfies_constraints(Intent(aggression=0.4), c)


def test_constraint_fail_continuous_missing() -> None:
    c = constraints_from_dict({"stance.aggression": [0.5, 1.0]})
    assert not intent_satisfies_constraints(Intent(), c)


def test_constraint_required_present() -> None:
    c = constraints_from_dict({
        "targeting.priority_units": {"required_present": ["mage"]},
    })
    assert intent_satisfies_constraints(
        Intent(priority_units=["mage", "warrior"]), c,
    )
    assert not intent_satisfies_constraints(
        Intent(priority_units=["warrior"]), c,
    )


def test_constraint_required_absent() -> None:
    c = constraints_from_dict({
        "composition.exclude_units": {"required_present": ["mage"]},
    })
    # exclude_units is a "favor list" of units to exclude -> required_present="mage" means
    # the LLM must explicitly emit ["mage"] in exclude_units
    assert intent_satisfies_constraints(Intent(exclude_units=["mage"]), c)
    assert not intent_satisfies_constraints(Intent(exclude_units=[]), c)


def test_constraint_required_present_any() -> None:
    c = constraints_from_dict({
        "targeting.priority_units": {"required_present_any": ["mage", "assassin"]},
    })
    assert intent_satisfies_constraints(Intent(priority_units=["mage"]), c)
    assert intent_satisfies_constraints(Intent(priority_units=["assassin"]), c)
    assert not intent_satisfies_constraints(Intent(priority_units=["warrior"]), c)


def test_constraint_bool() -> None:
    c = constraints_from_dict({"composition.leverage_terrain": True})
    assert intent_satisfies_constraints(Intent(leverage_terrain=True), c)
    assert not intent_satisfies_constraints(Intent(leverage_terrain=False), c)


# --- sample_intent_in_constraints --------------------------------------------


def test_sample_continuous_in_range() -> None:
    rng = random.Random(0)
    c = constraints_from_dict({"stance.aggression": [0.6, 0.9]})
    for _ in range(20):
        i = sample_intent_in_constraints(c, rng)
        assert 0.6 <= i.aggression <= 0.9


def test_sample_required_present_included() -> None:
    rng = random.Random(0)
    c = constraints_from_dict({
        "targeting.priority_units": {"required_present": ["mage", "healer"]},
    })
    i = sample_intent_in_constraints(c, rng)
    assert "mage" in i.priority_units and "healer" in i.priority_units


def test_sample_satisfies_its_own_constraints() -> None:
    """Round-trip property: sample then check should always pass."""
    rng = random.Random(42)
    c = constraints_from_dict({
        "stance.aggression": [0.0, 0.4],
        "stance.preserve_units": [0.5, 1.0],
        "targeting.priority_units": {"required_present": ["mage"]},
        "composition.use_synergy": {
            "required_present_any": ["arcane_resonance", "shield_wall"],
        },
        "composition.leverage_terrain": True,
    })
    for _ in range(50):
        i = sample_intent_in_constraints(c, rng)
        assert intent_satisfies_constraints(i, c), i.to_dict()


# --- end-to-end: load all 100 anchors, sample each, validate ----------------


def test_all_anchors_loadable_and_satisfiable() -> None:
    """Every anchor in v1 yaml: parses, samples produce valid intents."""
    with open("configs/intent_anchors_v1.yaml", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    anchors = data["anchors"]
    assert len(anchors) == 100
    rng = random.Random(0)
    for a in anchors:
        c = constraints_from_dict(a["constraints"])
        # Sample 3 times and verify each satisfies its own constraints
        for _ in range(3):
            i = sample_intent_in_constraints(c, rng)
            assert intent_satisfies_constraints(i, c), \
                f"anchor {a['id']} sample failed: {i.to_dict()}"
            # Also: the dict roundtrip is JSON-serializable
            json.dumps(i.to_dict())


def test_all_anchors_constraints_well_formed() -> None:
    """Every anchor's constraints should validate as a well-formed intent."""
    with open("configs/intent_anchors_v1.yaml", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    rng = random.Random(0)
    for a in data["anchors"]:
        c = constraints_from_dict(a["constraints"])
        sample = sample_intent_in_constraints(c, rng)
        errs = validate_intent_dict(sample.to_dict())
        assert errs == [], f"anchor {a['id']}: validation errors {errs}"
