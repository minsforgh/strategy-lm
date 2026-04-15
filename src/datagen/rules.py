"""Game rules loader and data model for unit_rules.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class UnitSpec:
    """Specification for a single unit type.

    The optional ``abilities`` dict (Phase 2.1+) holds unit-specific
    combat mechanics. Recognized keys (engine-side):
        - ``volley_threshold``: int. If alive count >= threshold,
          unit gets one extra attack at round start.
        - ``charge_round1``: bool. ATK x2 in round 1.
        - ``armor_pierce_targets``: list[str]. Extra multiplier vs these.
        - ``armor_pierce_multiplier``: float. Extra multiplier value.
        - ``stealth_round1``: bool. Damage taken in round 1 is 0.
        - ``damage_reduction``: float in [0, 1]. Multiplies damage taken.
        - ``regen_per_round``: int. HP healed per healer to lowest-HP% ally.
    Empty dict means no abilities.
    """

    name: str
    cost_gold: int
    cost_mana: int
    hp: int
    atk: int
    role: str
    abilities: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TerrainSpec:
    """Specification for a terrain type."""

    name: str
    description: str
    bonuses: dict[str, float]


@dataclass(frozen=True)
class SynergySpec:
    """Specification for a synergy rule.

    Phase 2.0 fields (per-unit-type effects):
        - atk_bonus_pct: % ATK bonus to the named unit type.
        - hp_bonus_pct: % HP bonus (applied at battle start).

    Phase 2.1 fields (team-wide / cross-unit effects):
        - team_atk_bonus_pct: % ATK bonus applied to all units.
        - team_damage_reduction: fraction of damage reduced for all units
          (multiplicative with per-unit ``damage_reduction`` ability).
        - regen_amp: multiplier applied to per-healer regen (e.g. 0.5 = +50%).
        - requires_roles: optional list of unit roles that must each be
          present (count >= threshold). Used by mixed-arms style synergies;
          when set, ``unit`` should be ``"*"``.
    """

    name: str
    unit: str
    threshold: int
    atk_bonus_pct: float = 0.0
    hp_bonus_pct: float = 0.0
    team_atk_bonus_pct: float = 0.0
    team_damage_reduction: float = 0.0
    regen_amp: float = 0.0
    requires_roles: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class GameRules:
    """Complete game rules for a single phase."""

    units: dict[str, UnitSpec]
    counters: dict[str, list[str]]
    strong_multiplier: float
    budget_gold_min: int
    budget_gold_max: int
    budget_mana_min: int
    budget_mana_max: int
    terrains: dict[str, TerrainSpec] = field(default_factory=dict)
    synergies: list[SynergySpec] = field(default_factory=list)
    version: str = ""
    phase: int = 1


def _validate_raw(raw: dict[str, Any]) -> None:
    """Validate that required top-level keys exist."""
    phase = raw.get("metadata", {}).get("phase", 1)

    required_keys = ["metadata", "units", "counters", "combat"]
    for key in required_keys:
        if key not in raw:
            raise ValueError(f"Missing required key: {key}")

    if "version" not in raw["metadata"]:
        raise ValueError("Missing metadata.version")
    if "phase" not in raw["metadata"]:
        raise ValueError("Missing metadata.phase")

    if phase >= 2:
        if "resources" not in raw:
            raise ValueError("Phase 2+ requires 'resources' key")
        for res in ("gold", "mana"):
            if res not in raw["resources"]:
                raise ValueError(f"Missing resources.{res}")
            if "budget_range" not in raw["resources"][res]:
                raise ValueError(f"Missing resources.{res}.budget_range")
    else:
        if "resource" not in raw:
            raise ValueError("Phase 1 requires 'resource' key")
        if "budget_range" not in raw["resource"]:
            raise ValueError("Missing resource.budget_range")

    if "strong_multiplier" not in raw["combat"]:
        raise ValueError("Missing combat.strong_multiplier")


def _validate_counters(
    units: dict[str, UnitSpec], counters: dict[str, list[str]],
) -> None:
    """Validate that all counter references point to defined units."""
    unit_names = set(units.keys())
    for unit_name, targets in counters.items():
        if unit_name not in unit_names:
            raise ValueError(
                f"Counter key '{unit_name}' is not a defined unit"
            )
        for target in targets:
            if target not in unit_names:
                raise ValueError(
                    f"Counter target '{target}' (from '{unit_name}') "
                    f"is not a defined unit"
                )


def _validate_terrains(
    units: dict[str, UnitSpec], terrains: dict[str, TerrainSpec],
) -> None:
    """Validate that terrain bonus references point to defined units."""
    unit_names = set(units.keys())
    for terrain_name, spec in terrains.items():
        for unit_ref in spec.bonuses:
            if unit_ref not in unit_names:
                raise ValueError(
                    f"Terrain '{terrain_name}' references unknown unit "
                    f"'{unit_ref}'"
                )


def _validate_synergies(
    units: dict[str, UnitSpec], synergies: list[SynergySpec],
) -> None:
    """Validate that synergy references point to defined units.

    Accepts ``unit == "*"`` for team/cross-unit synergies (e.g., mixed_arms)
    that key off ``requires_roles`` instead of a single unit.
    """
    unit_names = set(units.keys())
    role_names = {u.role for u in units.values()}
    for syn in synergies:
        if syn.unit != "*" and syn.unit not in unit_names:
            raise ValueError(
                f"Synergy '{syn.name}' references unknown unit '{syn.unit}'"
            )
        if syn.threshold < 1:
            raise ValueError(
                f"Synergy '{syn.name}' threshold must be >= 1"
            )
        if syn.unit == "*" and not syn.requires_roles:
            raise ValueError(
                f"Synergy '{syn.name}' uses unit='*' but lacks requires_roles"
            )
        for r in syn.requires_roles:
            if r not in role_names:
                raise ValueError(
                    f"Synergy '{syn.name}' requires unknown role '{r}'"
                )


def _parse_units_phase1(raw_units: dict[str, Any]) -> dict[str, UnitSpec]:
    """Parse Phase 1 unit definitions (single cost field)."""
    units: dict[str, UnitSpec] = {}
    for name, spec in raw_units.items():
        units[name] = UnitSpec(
            name=name,
            cost_gold=int(spec["cost"]),
            cost_mana=0,
            hp=int(spec["hp"]),
            atk=int(spec["atk"]),
            role=str(spec["role"]),
        )
    return units


def _parse_units_phase2(raw_units: dict[str, Any]) -> dict[str, UnitSpec]:
    """Parse Phase 2/2.1 unit definitions (dual cost + optional abilities)."""
    units: dict[str, UnitSpec] = {}
    for name, spec in raw_units.items():
        units[name] = UnitSpec(
            name=name,
            cost_gold=int(spec["cost_gold"]),
            cost_mana=int(spec["cost_mana"]),
            hp=int(spec["hp"]),
            atk=int(spec["atk"]),
            role=str(spec["role"]),
            abilities=dict(spec.get("abilities", {})),
        )
    return units


def _parse_terrains(raw_terrains: dict[str, Any]) -> dict[str, TerrainSpec]:
    """Parse terrain definitions."""
    terrains: dict[str, TerrainSpec] = {}
    for name, spec in raw_terrains.items():
        terrains[name] = TerrainSpec(
            name=name,
            description=str(spec.get("description", "")),
            bonuses=dict(spec.get("bonuses", {})),
        )
    return terrains


def _parse_synergies(raw_synergies: list[dict[str, Any]]) -> list[SynergySpec]:
    """Parse synergy definitions (Phase 2.0 + 2.1 fields)."""
    synergies: list[SynergySpec] = []
    for spec in raw_synergies:
        synergies.append(SynergySpec(
            name=str(spec["name"]),
            unit=str(spec["unit"]),
            threshold=int(spec["threshold"]),
            atk_bonus_pct=float(spec.get("atk_bonus_pct", 0.0)),
            hp_bonus_pct=float(spec.get("hp_bonus_pct", 0.0)),
            team_atk_bonus_pct=float(spec.get("team_atk_bonus_pct", 0.0)),
            team_damage_reduction=float(spec.get("team_damage_reduction", 0.0)),
            regen_amp=float(spec.get("regen_amp", 0.0)),
            requires_roles=list(spec.get("requires_roles", [])),
        ))
    return synergies


def load_rules(path: str | Path) -> GameRules:
    """Load and validate game rules from a YAML file.

    Supports both Phase 1 (single resource, single cost) and
    Phase 2+ (dual resources, terrain, synergies) formats.

    Args:
        path: Path to the unit_rules.yaml file.

    Returns:
        Parsed and validated GameRules instance.

    Raises:
        FileNotFoundError: If the rules file does not exist.
        ValueError: If required fields are missing or invalid.
    """
    path = Path(path)
    try:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Rules file not found: {path}") from None

    _validate_raw(raw)

    phase = int(raw["metadata"]["phase"])

    if phase >= 2:
        units = _parse_units_phase2(raw["units"])
        gold_range = raw["resources"]["gold"]["budget_range"]
        mana_range = raw["resources"]["mana"]["budget_range"]
        terrains = _parse_terrains(raw.get("terrains", {}))
        synergies = _parse_synergies(raw.get("synergies", []))
    else:
        units = _parse_units_phase1(raw["units"])
        gold_range = raw["resource"]["budget_range"]
        mana_range = [0, 0]
        terrains = {}
        synergies = []

    counters: dict[str, list[str]] = {
        name: list(targets) for name, targets in raw["counters"].items()
    }

    _validate_counters(units, counters)
    _validate_terrains(units, terrains)
    _validate_synergies(units, synergies)

    return GameRules(
        units=units,
        counters=counters,
        strong_multiplier=float(raw["combat"]["strong_multiplier"]),
        budget_gold_min=int(gold_range[0]),
        budget_gold_max=int(gold_range[1]),
        budget_mana_min=int(mana_range[0]),
        budget_mana_max=int(mana_range[1]),
        terrains=terrains,
        synergies=synergies,
        version=str(raw["metadata"]["version"]),
        phase=phase,
    )
