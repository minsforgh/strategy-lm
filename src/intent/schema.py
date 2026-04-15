"""Intent vector schema for SPEC-015 (Option D).

Two related types:
  - ``Intent``: a concrete intent vector emitted by the LLM. Fields the
    LLM didn't specify are absent (None / empty list / False default).
  - ``IntentConstraints``: an anchor's labeling — describes the
    *acceptable region* of intents for a given NL phrase. Fields the
    anchor doesn't specify are unconstrained.

Categories (3): stance / targeting / composition.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any

# Canonical unit and synergy names. Kept in sync with unit_rules_v2.1.yaml.
# Centralized here so intent validation doesn't require loading rules.
UNIT_NAMES: tuple[str, ...] = (
    "warrior", "archer", "cavalry", "mage", "assassin", "golem", "healer",
)
SYNERGY_NAMES: tuple[str, ...] = (
    "cavalry_charge", "arcane_resonance", "shield_wall",
    "archer_formation", "golem_fortress", "healer_chorus", "mixed_arms",
)

# Field paths used in anchor constraints (dot notation).
STANCE_FIELDS: tuple[str, ...] = (
    "stance.aggression", "stance.risk_tolerance",
    "stance.preserve_units", "stance.burst_focus",
)
LIST_FIELDS: tuple[str, ...] = (
    "targeting.priority_units", "targeting.avoid_engaging",
    "composition.favor_units", "composition.exclude_units",
    "composition.use_synergy",
)
BOOL_FIELDS: tuple[str, ...] = (
    "composition.leverage_terrain",
)
CONTINUOUS_FIELDS: tuple[str, ...] = STANCE_FIELDS + (
    "composition.diversity",
)


@dataclass
class Intent:
    """A concrete intent vector emitted by the LLM (or written by hand).

    Fields not specified by the producer should remain at their default
    (None for continuous, empty list for lists, False for bool).
    """

    # stance
    aggression: float | None = None
    risk_tolerance: float | None = None
    preserve_units: float | None = None
    burst_focus: float | None = None
    # targeting
    priority_units: list[str] = field(default_factory=list)
    avoid_engaging: list[str] = field(default_factory=list)
    # composition
    favor_units: list[str] = field(default_factory=list)
    exclude_units: list[str] = field(default_factory=list)
    use_synergy: list[str] = field(default_factory=list)
    leverage_terrain: bool = False
    diversity: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a nested dict, omitting unspecified fields."""
        d: dict[str, Any] = {}
        stance: dict[str, float] = {}
        for k in ("aggression", "risk_tolerance",
                  "preserve_units", "burst_focus"):
            v = getattr(self, k)
            if v is not None:
                stance[k] = round(float(v), 4)
        if stance:
            d["stance"] = stance
        targeting: dict[str, list[str]] = {}
        if self.priority_units:
            targeting["priority_units"] = list(self.priority_units)
        if self.avoid_engaging:
            targeting["avoid_engaging"] = list(self.avoid_engaging)
        if targeting:
            d["targeting"] = targeting
        composition: dict[str, Any] = {}
        if self.favor_units:
            composition["favor_units"] = list(self.favor_units)
        if self.exclude_units:
            composition["exclude_units"] = list(self.exclude_units)
        if self.use_synergy:
            composition["use_synergy"] = list(self.use_synergy)
        if self.leverage_terrain:
            composition["leverage_terrain"] = True
        if self.diversity is not None:
            composition["diversity"] = round(float(self.diversity), 4)
        if composition:
            d["composition"] = composition
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    def get(self, dotted_path: str) -> Any:
        """Lookup by dotted path (e.g. 'stance.aggression'). None if absent."""
        cat, _, fld = dotted_path.partition(".")
        if cat == "stance":
            return getattr(self, fld, None)
        if cat == "targeting":
            return getattr(self, fld, None) or None
        if cat == "composition":
            v = getattr(self, fld, None)
            if isinstance(v, list) and not v:
                return None
            if v is False:
                return None
            return v
        return None


def parse_intent_json(text: str) -> Intent:
    """Parse a JSON string emitted by the LLM into an Intent.

    Tolerates extra whitespace and surrounding ```json fences. Unknown
    fields are silently ignored. Out-of-range continuous values are
    clamped to [0, 1]. Unknown unit/synergy names in lists are dropped.
    """
    text = text.strip()
    if text.startswith("```"):
        # Strip code fences
        text = text.split("\n", 1)[-1] if "\n" in text else text
        text = text.rsplit("```", 1)[0].strip()
    data = json.loads(text)
    return _intent_from_dict(data)


def _intent_from_dict(data: dict[str, Any]) -> Intent:
    intent = Intent()
    stance = data.get("stance") or {}
    for fld in ("aggression", "risk_tolerance",
                "preserve_units", "burst_focus"):
        v = stance.get(fld)
        if v is not None:
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            setattr(intent, fld, max(0.0, min(1.0, fv)))
    targeting = data.get("targeting") or {}
    intent.priority_units = _filter_units(targeting.get("priority_units"))
    intent.avoid_engaging = _filter_units(targeting.get("avoid_engaging"))
    composition = data.get("composition") or {}
    intent.favor_units = _filter_units(composition.get("favor_units"))
    intent.exclude_units = _filter_units(composition.get("exclude_units"))
    intent.use_synergy = _filter_synergies(composition.get("use_synergy"))
    intent.leverage_terrain = bool(composition.get("leverage_terrain", False))
    div = composition.get("diversity")
    if div is not None:
        try:
            intent.diversity = max(0.0, min(1.0, float(div)))
        except (TypeError, ValueError):
            pass
    return intent


def _filter_units(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [u for u in value if isinstance(u, str) and u in UNIT_NAMES]


def _filter_synergies(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [s for s in value if isinstance(s, str) and s in SYNERGY_NAMES]


def validate_intent_dict(data: dict[str, Any]) -> list[str]:
    """Return list of validation error messages (empty = valid)."""
    errors: list[str] = []
    for cat in data:
        if cat not in ("stance", "targeting", "composition"):
            errors.append(f"unknown category '{cat}'")
    stance = data.get("stance") or {}
    for fld in stance:
        if f"stance.{fld}" not in CONTINUOUS_FIELDS:
            errors.append(f"unknown stance field '{fld}'")
        else:
            v = stance[fld]
            try:
                fv = float(v)
                if not 0.0 <= fv <= 1.0:
                    errors.append(f"stance.{fld}={v} out of [0,1]")
            except (TypeError, ValueError):
                errors.append(f"stance.{fld}={v} not numeric")
    targeting = data.get("targeting") or {}
    for fld in targeting:
        if f"targeting.{fld}" not in LIST_FIELDS:
            errors.append(f"unknown targeting field '{fld}'")
        else:
            for u in targeting[fld] or []:
                if u not in UNIT_NAMES:
                    errors.append(f"targeting.{fld}: unknown unit '{u}'")
    composition = data.get("composition") or {}
    for fld in composition:
        full = f"composition.{fld}"
        if full == "composition.diversity":
            v = composition[fld]
            try:
                fv = float(v)
                if not 0.0 <= fv <= 1.0:
                    errors.append(f"{full}={v} out of [0,1]")
            except (TypeError, ValueError):
                errors.append(f"{full}={v} not numeric")
        elif full == "composition.leverage_terrain":
            if not isinstance(composition[fld], bool):
                errors.append(f"{full} must be bool")
        elif full == "composition.use_synergy":
            for s in composition[fld] or []:
                if s not in SYNERGY_NAMES:
                    errors.append(f"{full}: unknown synergy '{s}'")
        elif full in LIST_FIELDS:
            for u in composition[fld] or []:
                if u not in UNIT_NAMES:
                    errors.append(f"{full}: unknown unit '{u}'")
        else:
            errors.append(f"unknown composition field '{fld}'")
    return errors


# ---------------------------------------------------------------------------
# Constraints (anchor labels)
# ---------------------------------------------------------------------------


@dataclass
class IntentConstraints:
    """Acceptable-region label for an anchor.

    Each field is a constraint or None (= unconstrained).

    Continuous fields: tuple ``(low, high)`` with both in [0, 1].
    List fields: dict with optional keys
        ``required_present``: list[str] — must all be in the intent's list
        ``required_absent``: list[str] — none may appear
        ``required_present_any``: list[str] — at least one must be present
    Bool field: exact bool required.
    """

    stance: dict[str, tuple[float, float]] = field(default_factory=dict)
    targeting: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    composition: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for cat_name, cat in (
            ("stance", self.stance),
            ("targeting", self.targeting),
            ("composition", self.composition),
        ):
            if not cat:
                continue
            d: dict[str, Any] = {}
            for k, v in cat.items():
                if isinstance(v, tuple):
                    d[k] = list(v)
                else:
                    d[k] = v
            out[cat_name] = d
        return out


def constraints_from_dict(raw: dict[str, Any]) -> IntentConstraints:
    """Parse a flat dotted-key dict (anchor YAML format) into IntentConstraints.

    Anchor YAML uses keys like ``stance.aggression: [0.7, 1.0]`` or
    ``targeting.priority_units: {required_present: ['mage']}``. Categories
    aren't nested in the anchor file for terseness.
    """
    c = IntentConstraints()
    for key, value in raw.items():
        cat, _, fld = key.partition(".")
        if cat == "stance":
            if isinstance(value, (list, tuple)) and len(value) == 2:
                c.stance[fld] = (float(value[0]), float(value[1]))
        elif cat == "targeting":
            if isinstance(value, dict):
                c.targeting[fld] = {
                    k: list(v) for k, v in value.items()
                    if k in ("required_present", "required_absent",
                             "required_present_any")
                }
        elif cat == "composition":
            if fld == "diversity":
                if isinstance(value, (list, tuple)) and len(value) == 2:
                    c.composition[fld] = (float(value[0]), float(value[1]))
            elif fld == "leverage_terrain":
                c.composition[fld] = bool(value)
            elif isinstance(value, dict):
                c.composition[fld] = {
                    k: list(v) for k, v in value.items()
                    if k in ("required_present", "required_absent",
                             "required_present_any")
                }
    return c


def intent_satisfies_constraints(
    intent: Intent, constraints: IntentConstraints,
) -> bool:
    """True iff ``intent`` falls within ``constraints``."""
    return not _constraint_violations(intent, constraints)


def _constraint_violations(
    intent: Intent, constraints: IntentConstraints,
) -> list[str]:
    violations: list[str] = []
    for fld, (lo, hi) in constraints.stance.items():
        v = getattr(intent, fld, None)
        if v is None:
            violations.append(f"stance.{fld}: missing (required in [{lo},{hi}])")
        elif not (lo <= v <= hi):
            violations.append(f"stance.{fld}={v} not in [{lo},{hi}]")
    for fld, rules in constraints.targeting.items():
        present = set(getattr(intent, fld, []) or [])
        for u in rules.get("required_present", []):
            if u not in present:
                violations.append(f"targeting.{fld}: missing required '{u}'")
        for u in rules.get("required_absent", []):
            if u in present:
                violations.append(f"targeting.{fld}: contains forbidden '{u}'")
        any_list = rules.get("required_present_any", [])
        if any_list and not (present & set(any_list)):
            violations.append(
                f"targeting.{fld}: requires any of {any_list}, got {sorted(present)}",
            )
    for fld, val in constraints.composition.items():
        if fld == "diversity":
            lo, hi = val
            v = intent.diversity
            if v is None:
                violations.append(f"composition.diversity: missing (required in [{lo},{hi}])")
            elif not (lo <= v <= hi):
                violations.append(f"composition.diversity={v} not in [{lo},{hi}]")
        elif fld == "leverage_terrain":
            if intent.leverage_terrain != val:
                violations.append(
                    f"composition.leverage_terrain={intent.leverage_terrain} != {val}",
                )
        else:
            present = set(getattr(intent, fld, []) or [])
            for u in val.get("required_present", []):
                if u not in present:
                    violations.append(f"composition.{fld}: missing required '{u}'")
            for u in val.get("required_absent", []):
                if u in present:
                    violations.append(f"composition.{fld}: contains forbidden '{u}'")
            any_list = val.get("required_present_any", [])
            if any_list and not (present & set(any_list)):
                violations.append(
                    f"composition.{fld}: requires any of {any_list}, got {sorted(present)}",
                )
    return violations


def sample_intent_in_constraints(
    constraints: IntentConstraints, rng: random.Random,
) -> Intent:
    """Sample a concrete Intent that satisfies the constraints.

    Used during training to convert a range-labeled anchor into a single
    SFT target. Continuous fields sampled uniformly from their range.
    List fields populated with required_present items + sample from
    required_present_any. Unconstrained fields left at default.
    """
    intent = Intent()
    for fld, (lo, hi) in constraints.stance.items():
        setattr(intent, fld, rng.uniform(lo, hi))
    for fld, rules in constraints.targeting.items():
        items = list(rules.get("required_present", []))
        any_list = rules.get("required_present_any", [])
        if any_list:
            items.append(rng.choice(any_list))
        # Deduplicate while preserving order
        seen: set[str] = set()
        items = [u for u in items if not (u in seen or seen.add(u))]
        setattr(intent, fld, items)
    for fld, val in constraints.composition.items():
        if fld == "diversity":
            lo, hi = val
            intent.diversity = rng.uniform(lo, hi)
        elif fld == "leverage_terrain":
            intent.leverage_terrain = bool(val)
        else:
            items = list(val.get("required_present", []))
            any_list = val.get("required_present_any", [])
            if any_list:
                items.append(rng.choice(any_list))
            seen2: set[str] = set()
            items = [u for u in items if not (u in seen2 or seen2.add(u))]
            setattr(intent, fld, items)
    return intent
