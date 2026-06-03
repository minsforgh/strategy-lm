"""Showcase: how the chosen composition adapts to (intent x enemy x terrain).

No GPU/LLM needed — uses hand-built Intents (= what the LLM extracts).
Demonstrates that intent steers the simulator consistently across scenarios.
"""

from __future__ import annotations

from src.datagen.rules import load_rules
from src.intent.schema import Intent
from src.intent.simulator import find_intent_satisfying_comp

RULES = "configs/rules/unit_rules_v2.1.yaml"
GOLD, MANA = 20, 8


def clean(c):
    return ", ".join(f"{u}×{n}" for u, n in sorted(c.items()) if n > 0)


def main() -> None:
    rules = load_rules(RULES)
    terrains = rules.terrains

    # --- Demo 1: same "지형 활용" command adapts to the map ----------------
    print("=" * 72)
    print("DEMO 1  같은 명령 '지형을 활용해' → 맵마다 다른 편성")
    print("=" * 72)
    enemy = {"warrior": 2, "mage": 1, "cavalry": 1}
    intent = Intent(leverage_terrain=True)
    for tname in ("plains", "forest", "mountain", "river"):
        terr = terrains[tname]
        comp, base, isc = find_intent_satisfying_comp(
            intent, enemy, GOLD, MANA, rules, terrain=terr,
        )
        buffed = [u for u, m in terr.bonuses.items() if m > 1.0] or ["-"]
        print(f"  {tname:8s} (버프:{','.join(buffed):20s}) -> {clean(comp)}")

    # --- Demo 2: same "적 X 끊어" command adapts to the enemy -------------
    print("\n" + "=" * 72)
    print("DEMO 2  '적 OO부터 끊어' → 적 구성에 따라 카운터 편성")
    print("=" * 72)
    enemies = {
        "마법사 다수": {"mage": 3, "warrior": 1},
        "기병 러시": {"cavalry": 4},
        "탱커 골렘": {"golem": 2, "healer": 1},
    }
    for ename, ecomp in enemies.items():
        # priority = the enemy's main threat
        threat = max(ecomp, key=ecomp.get)
        intent = Intent(priority_units=[threat])
        comp, base, isc = find_intent_satisfying_comp(
            intent, ecomp, GOLD, MANA, rules,
        )
        print(f"  적[{ename:8s}]={ecomp}  명령:'{threat} 끊어' -> {clean(comp)}")

    # --- Demo 3: command variety on a fixed scenario ----------------------
    print("\n" + "=" * 72)
    print("DEMO 3  같은 전장, 명령만 바꿈 (적=warrior2,mage1,cavalry1 / plains)")
    print("=" * 72)
    enemy = {"warrior": 2, "mage": 1, "cavalry": 1}
    cmds = {
        "(명령 없음)": Intent(),
        "공격적으로 속전속결": Intent(aggression=0.9, burst_focus=0.9),
        "기병 위주 돌격": Intent(favor_units=["cavalry"], use_synergy=["cavalry_charge"]),
        "골렘으로 버텨": Intent(favor_units=["golem"], preserve_units=0.9),
        "최대한 다양하게": Intent(diversity=0.9),
        "마법사 빼고 가자": Intent(exclude_units=["mage", "assassin"]),
    }
    for label, it in cmds.items():
        comp, base, isc = find_intent_satisfying_comp(it, enemy, GOLD, MANA, rules)
        print(f"  {label:18s} -> base={base:.2f}  {clean(comp)}")


if __name__ == "__main__":
    main()
