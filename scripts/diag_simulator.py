"""Diagnose how much intent actually moves the simulator's choice.

No GPU/LLM needed — constructs Intent objects directly.
"""

from __future__ import annotations

from src.datagen.engine import enumerate_compositions, score_combat_detailed
from src.datagen.rules import load_rules
from src.intent.schema import Intent
from src.intent.simulator import find_intent_satisfying_comp

RULES = "configs/rules/unit_rules_v2.1.yaml"
ENEMY = {"warrior": 2, "mage": 1, "cavalry": 1}
GOLD, MANA = 20, 8


def clean(c):
    return {u: n for u, n in c.items() if n > 0}


def main() -> None:
    rules = load_rules(RULES)

    # 1) Combat-score landscape: is there one dominant comp?
    cands = enumerate_compositions(rules, GOLD, MANA)
    scored = []
    for comp in cands:
        base, rounds, hp = score_combat_detailed(comp, ENEMY, rules, None)
        scored.append((base, clean(comp)))
    scored.sort(reverse=True, key=lambda x: x[0])
    print(f"# candidate comps: {len(cands)}")
    print("top 6 by combat score:")
    for base, comp in scored[:6]:
        print(f"  base={base:.3f}  {comp}")
    spread = scored[0][0] - scored[5][0] if len(scored) >= 6 else 0
    print(f"gap top1-top6 combat score: {spread:.3f}\n")

    # 2) Sweep extreme intents — does the chosen comp change?
    trials = {
        "(none)": Intent(),
        "aggression=1.0": Intent(aggression=1.0),
        "preserve=1.0": Intent(preserve_units=1.0),
        "favor=golem": Intent(favor_units=["golem"]),
        "favor=archer": Intent(favor_units=["archer"]),
        "diversity=1.0": Intent(diversity=1.0),
        "synergy=shield_wall": Intent(use_synergy=["shield_wall"]),
        "exclude=cavalry (HARD)": Intent(exclude_units=["cavalry"]),
        "exclude=cavalry,assassin (HARD)": Intent(exclude_units=["cavalry", "assassin"]),
        "favor=golem + risk=1.0": Intent(favor_units=["golem"], risk_tolerance=1.0),
    }
    print("intent sweep (same enemy/budget):")
    for label, it in trials.items():
        comp, base, isc = find_intent_satisfying_comp(
            it, ENEMY, GOLD, MANA, rules,
        )
        print(f"  {label:34s} -> base={base:.2f} intent={isc:.2f}  {clean(comp)}")


if __name__ == "__main__":
    main()
