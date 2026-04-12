"""Strategy-LM Interactive Demo — 성향별 유닛 편성 비교."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import gradio as gr

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datagen.engine import (
    enumerate_compositions,
    score_combat_detailed,
    _build_side_state,
)
from src.datagen.rules import load_rules

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
MODEL = None
TOKENIZER = None
RULES = None

PRESETS = [
    {
        "name": "혼합 적군 (mountain, hard)",
        "enemy": {"cavalry": 1, "golem": 1, "healer": 1, "mage": 1},
        "budget": 24, "budget_mana": 8, "terrain": "mountain",
    },
    {
        "name": "마법사 중심 (mountain, medium)",
        "enemy": {"golem": 1, "mage": 2},
        "budget": 24, "budget_mana": 8, "terrain": "mountain",
    },
    {
        "name": "혼합 적군 (forest, hard)",
        "enemy": {"cavalry": 1, "golem": 1, "healer": 1, "mage": 1},
        "budget": 25, "budget_mana": 9, "terrain": "forest",
    },
    {
        "name": "암살자+기병 (plains, medium)",
        "enemy": {"assassin": 2, "cavalry": 2},
        "budget": 24, "budget_mana": 5, "terrain": "plains",
    },
    {
        "name": "궁수+전사 대군 (plains, medium)",
        "enemy": {"archer": 5, "warrior": 4},
        "budget": 22, "budget_mana": 9, "terrain": "plains",
    },
]

DISPOSITIONS = {
    "aggressive": "Prioritize high damage output. Favor offensive units over tanks and healers.",
    "balanced": "Find the optimal balance between offense and defense.",
    "defensive": "Prioritize survivability. Favor tanks and healers to outlast the enemy.",
}

UNIT_ORDER = ["archer", "assassin", "cavalry", "golem", "healer", "mage", "warrior"]


def load_model(model_path: str) -> None:
    """Load model and tokenizer."""
    global MODEL, TOKENIZER
    if MODEL is not None:
        return

    try:
        from unsloth import FastLanguageModel

        MODEL, TOKENIZER = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=512,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(MODEL)
    except Exception:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        config_path = Path(model_path) / "adapter_config.json"
        with open(config_path) as f:
            config = json.load(f)
        base_name = config["base_model_name_or_path"]

        TOKENIZER = AutoTokenizer.from_pretrained(model_path)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_name, device_map="auto",
        )
        MODEL = PeftModel.from_pretrained(base_model, model_path)
        MODEL.eval()


def build_prompt(
    enemy_comp: dict,
    budget: int,
    budget_mana: int,
    terrain: str,
    disposition: str,
) -> list[dict]:
    """Build chat messages for model input."""
    disp_desc = DISPOSITIONS[disposition]

    system_msg = (
        f"You are a strategy game AI advisor.\n"
        f"Play style: {disposition} -- {disp_desc}\n\n"
        f"Available function:\n"
        f"produce_units({', '.join(f'{u}: int' for u in UNIT_ORDER)}) "
        f"-> Produces the specified number of each unit type."
    )

    # Enemy string
    enemy_parts = []
    for u in UNIT_ORDER:
        cnt = enemy_comp.get(u, 0)
        if cnt > 0:
            enemy_parts.append(f"{u} x{cnt}")
    enemy_str = ", ".join(enemy_parts)

    # Unit costs
    cost_parts = []
    for u in UNIT_ORDER:
        spec = RULES.units[u]
        cost_str = f"{u}={spec.cost_gold}g"
        if spec.cost_mana > 0:
            cost_str += f"+{spec.cost_mana}m"
        cost_parts.append(cost_str)

    # Counters
    counter_parts = []
    for attacker, targets in sorted(RULES.counters.items()):
        for target in sorted(targets):
            counter_parts.append(f"{attacker} beats {target}")

    # Terrain — must match training data format: "mountain (golem ATK x1.3, warrior ATK x1.2)"
    terrain_spec = RULES.terrains.get(terrain) if RULES.terrains else None
    if terrain_spec and terrain_spec.bonuses:
        bonus_parts = [
            f"{u} ATK x{m}" for u, m in sorted(terrain_spec.bonuses.items())
        ]
        terrain_desc = f"{terrain} ({', '.join(bonus_parts)})" if bonus_parts else f"{terrain} (no bonuses)"
    else:
        terrain_desc = f"{terrain} (no bonuses)"

    # Synergies
    synergy_parts = []
    if RULES.synergies:
        for syn in RULES.synergies:
            if syn.atk_bonus_pct > 0:
                synergy_parts.append(
                    f"{syn.threshold}+ {syn.unit}: {syn.unit} ATK +{int(syn.atk_bonus_pct*100)}%"
                )
            if syn.hp_bonus_pct > 0:
                synergy_parts.append(
                    f"{syn.threshold}+ {syn.unit}: {syn.unit} HP +{int(syn.hp_bonus_pct*100)}%"
                )

    user_msg = (
        f"Enemy composition: {enemy_str}\n"
        f"Your budget: {budget} gold, {budget_mana} mana\n"
        f"Unit costs: {', '.join(cost_parts)}\n"
        f"Terrain: {terrain_desc}\n"
        f"Counters: {', '.join(counter_parts)}\n"
        f"Synergies: {', '.join(synergy_parts)}"
    )

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def parse_response(response: str) -> dict | None:
    """Parse produce_units() call from model response."""
    import re

    match = re.search(r"produce_units\(([^)]+)\)", response)
    if not match:
        return None

    result = {}
    for unit in UNIT_ORDER:
        m = re.search(rf"{unit}\s*=\s*(\d+)", match.group(1))
        if m:
            result[unit] = int(m.group(1))
        else:
            return None
    return result


def generate_one(messages: list[dict]) -> tuple[str, float]:
    """Generate model response, return (text, inference_time_ms)."""
    import torch

    prompt = TOKENIZER.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = TOKENIZER(prompt, return_tensors="pt").to(MODEL.device)

    start = time.perf_counter()
    with torch.no_grad():
        outputs = MODEL.generate(
            **inputs,
            max_new_tokens=64,
            temperature=1e-7,
            do_sample=False,
        )
    elapsed = (time.perf_counter() - start) * 1000

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response = TOKENIZER.decode(new_tokens, skip_special_tokens=True).strip()
    return response, elapsed


def generate_batch(messages_list: list[list[dict]]) -> list[tuple[str, float]]:
    """Generate responses for multiple message lists in a single batch.

    Uses left-padding for batch inference. Returns list of (text, time_ms)
    where time_ms is total batch time divided equally.
    """
    import torch

    prompts = [
        TOKENIZER.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
        )
        for msgs in messages_list
    ]

    # Left-pad for batch generation
    orig_side = TOKENIZER.padding_side
    TOKENIZER.padding_side = "left"
    if TOKENIZER.pad_token is None:
        TOKENIZER.pad_token = TOKENIZER.eos_token

    inputs = TOKENIZER(
        prompts, return_tensors="pt", padding=True,
    ).to(MODEL.device)
    prompt_len = inputs["input_ids"].shape[1]

    TOKENIZER.padding_side = orig_side

    start = time.perf_counter()
    with torch.no_grad():
        outputs = MODEL.generate(
            **inputs,
            max_new_tokens=64,
            temperature=1e-7,
            do_sample=False,
        )
    total_ms = (time.perf_counter() - start) * 1000
    per_ms = total_ms / len(messages_list)

    results = []
    for i in range(len(messages_list)):
        new_tokens = outputs[i][prompt_len:]
        text = TOKENIZER.decode(new_tokens, skip_special_tokens=True).strip()
        results.append((text, per_ms))

    return results


def compute_optimal(
    enemy_comp: dict, budget: int, budget_mana: int, terrain: str,
) -> tuple[dict, float, int, float]:
    """Compute optimal composition via brute-force simulation."""
    terrain_spec = RULES.terrains.get(terrain) if RULES.terrains else None

    all_comps = enumerate_compositions(RULES, budget, budget_mana)
    best_comp, best_score, best_rounds, best_hp = None, -1, 0, 0

    for comp in all_comps:
        score, rounds, hp_rem = score_combat_detailed(
            comp, enemy_comp, RULES, terrain_spec,
        )
        if score > best_score or (score == best_score and hp_rem > best_hp):
            best_comp, best_score, best_rounds, best_hp = comp, score, rounds, hp_rem

    return best_comp, best_score, best_rounds, best_hp


def format_comp(comp: dict | None) -> str:
    """Format composition as readable string."""
    if comp is None:
        return "(파싱 실패)"
    parts = []
    for u in UNIT_ORDER:
        cnt = comp.get(u, 0)
        if cnt > 0:
            parts.append(f"{u} x{cnt}")
    return ", ".join(parts) if parts else "(없음)"


def run_inference(
    preset_idx: int | None,
    custom_enemy: str,
    budget_gold: int,
    budget_mana: int,
    terrain: str,
) -> str:
    """Run 3-disposition inference and return HTML results."""
    # Determine scenario
    if preset_idx is not None and 0 <= preset_idx < len(PRESETS):
        p = PRESETS[preset_idx]
        enemy_comp = dict(p["enemy"])
        budget = p["budget"]
        b_mana = p["budget_mana"]
        terr = p["terrain"]
    else:
        # Parse custom enemy
        enemy_comp = {u: 0 for u in UNIT_ORDER}
        for part in custom_enemy.split(","):
            part = part.strip().lower()
            for u in UNIT_ORDER:
                if u in part:
                    import re
                    m = re.search(r"(\d+)", part)
                    if m:
                        enemy_comp[u] = int(m.group(1))
        budget = budget_gold
        b_mana = budget_mana
        terr = terrain

    # Fill missing enemy units with 0
    for u in UNIT_ORDER:
        enemy_comp.setdefault(u, 0)

    # Compute optimal
    opt_comp, opt_score, opt_rounds, opt_hp = compute_optimal(
        enemy_comp, budget, b_mana, terr,
    )
    opt_init_hp = 0
    if opt_comp:
        opt_side = _build_side_state(opt_comp, RULES)
        opt_init_hp = sum(sum(hps) for hps in opt_side.values())
    opt_hp_ratio = opt_hp / opt_init_hp if opt_init_hp > 0 else 0

    # Run 3 dispositions via batch inference
    disp_keys = ["aggressive", "balanced", "defensive"]
    messages_list = [
        build_prompt(enemy_comp, budget, b_mana, terr, disp)
        for disp in disp_keys
    ]
    batch_results = generate_batch(messages_list)

    results = {}
    total_time = 0
    for disp, (response, elapsed) in zip(disp_keys, batch_results):
        parsed = parse_response(response)

        # Simulate model's composition
        m_score, m_rounds, m_hp, m_init_hp = 0, 0, 0, 0
        if parsed and sum(parsed.values()) > 0:
            terrain_spec = RULES.terrains.get(terr) if RULES.terrains else None
            m_score, m_rounds, m_hp = score_combat_detailed(
                parsed, enemy_comp, RULES, terrain_spec,
            )
            side_state = _build_side_state(parsed, RULES)
            m_init_hp = sum(sum(hps) for hps in side_state.values())

        gap = max((opt_score - m_score) / opt_score, 0.0) if opt_score > 0 else 0
        hp_ratio = m_hp / m_init_hp if m_init_hp > 0 else 0
        results[disp] = {
            "response": response,
            "parsed": parsed,
            "score": m_score,
            "rounds": m_rounds,
            "hp_remaining": m_hp,
            "hp_init": m_init_hp,
            "hp_ratio": hp_ratio,
            "gap": gap,
            "time_ms": elapsed,
        }
        total_time += elapsed

    # Build HTML output
    enemy_str = format_comp(enemy_comp)

    disp_labels = {
        "aggressive": ("공격적", "#f85149"),
        "balanced": ("균형", "#d29922"),
        "defensive": ("방어적", "#58a6ff"),
    }

    html = f"""
    <div style="font-family: 'Segoe UI', sans-serif; color: #c9d1d9; max-width: 800px;">
      <div style="background: #21262d; padding: 12px 16px; border-radius: 8px 8px 0 0; border: 1px solid #30363d;">
        <div style="display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;">
          <div><b style="color: #8b949e;">적군:</b> {enemy_str}</div>
          <div><b style="color: #8b949e;">예산:</b> {budget}g / {b_mana}m</div>
          <div><b style="color: #8b949e;">지형:</b> {terr}</div>
          <div><b style="color: #8b949e;">추론 시간:</b> {total_time:.0f}ms (3회)</div>
        </div>
      </div>
      <table style="width: 100%; border-collapse: collapse; background: #161b22; border: 1px solid #30363d; border-top: none; font-size: 0.9em;">
        <tr style="background: #0d2818;">
          <td style="padding: 8px; color: #3fb950; font-weight: 600;">최적해</td>
          <td style="padding: 8px; color: #3fb950;">{format_comp(opt_comp)}</td>
          <td style="padding: 8px; color: #3fb950; text-align: center;">Score {opt_score:.3f}</td>
          <td style="padding: 8px; color: #3fb950; text-align: center;">{opt_rounds}R</td>
          <td style="padding: 8px; color: #3fb950; text-align: center;">생존 {opt_hp_ratio:.0%}</td>
          <td style="padding: 8px; color: #3fb950; text-align: center;">-</td>
        </tr>"""

    for disp in ["aggressive", "balanced", "defensive"]:
        r = results[disp]
        label, color = disp_labels[disp]
        gap = r["gap"]
        gap_color = "#3fb950" if gap <= 0.01 else "#d29922" if gap <= 0.1 else "#f85149"

        # Check differences from optimal
        comp_str = format_comp(r["parsed"])
        if r["parsed"] and opt_comp:
            diffs = []
            for u in UNIT_ORDER:
                mc = r["parsed"].get(u, 0)
                oc = opt_comp.get(u, 0)
                if mc != oc:
                    diff = mc - oc
                    sign = "+" if diff > 0 else ""
                    diffs.append(f"{u} {sign}{diff}")
            diff_str = f"<span style='color:#8b949e;font-size:0.8em;'> ({', '.join(diffs)})</span>" if diffs else ""
        else:
            diff_str = ""

        html += f"""
        <tr style="border-top: 1px solid #21262d;">
          <td style="padding: 8px; color: {color}; font-weight: 600;">{label}</td>
          <td style="padding: 8px;">{comp_str}{diff_str}</td>
          <td style="padding: 8px; text-align: center;">{r['score']:.3f}</td>
          <td style="padding: 8px; text-align: center;">{r['rounds']}R</td>
          <td style="padding: 8px; text-align: center;">생존 {r['hp_ratio']:.0%}</td>
          <td style="padding: 8px; text-align: center; color: {gap_color};">Gap {gap:.1%}</td>
        </tr>"""

    html += """
      </table>
    </div>"""

    return html


def on_preset_click(idx: int):
    """Handle preset button click."""
    p = PRESETS[idx]
    enemy_str = ", ".join(
        f"{u} x{c}" for u, c in sorted(p["enemy"].items()) if c > 0
    )
    return run_inference(idx, enemy_str, p["budget"], p["budget_mana"], p["terrain"])


def _generate_random_scenario() -> tuple[dict, int, int, str]:
    """Generate a random scenario (enemy, budget_gold, budget_mana, terrain).

    Ensures enemy is strong enough to create meaningful tradeoffs:
    - 2~4 unit types, total 4~8 units
    - Budget is tightened relative to enemy strength
    """
    units = list(RULES.units.keys())
    n_types = random.randint(2, 4)
    chosen = random.sample(units, n_types)
    enemy = {}
    total = 0
    for u in chosen:
        cnt = random.randint(1, 3)
        enemy[u] = cnt
        total += cnt

    # Ensure minimum 4 total enemy units
    while total < 4:
        u = random.choice(chosen)
        enemy[u] += 1
        total += 1

    # Tighten budget relative to enemy strength (not too generous)
    budget = random.randint(16, 24)
    b_mana = random.randint(4, 8)
    terrains = list(RULES.terrains.keys()) if RULES.terrains else ["plains"]
    terrain = random.choice(terrains)
    return enemy, budget, b_mana, terrain


def on_random_click():
    """Generate random scenario with quality filter and run inference.

    Filters: opt_score must be in [1.2, 1.8] — winnable but not trivial.
    Too high means enemy is too weak (gap always 0).
    """
    max_attempts = 15
    min_opt_score = 1.2
    max_opt_score = 1.8

    for _ in range(max_attempts):
        enemy, budget, b_mana, terrain = _generate_random_scenario()
        for u in UNIT_ORDER:
            enemy.setdefault(u, 0)
        _, opt_score, _, _ = compute_optimal(enemy, budget, b_mana, terrain)
        if min_opt_score <= opt_score <= max_opt_score:
            break

    return run_inference(
        None,
        ", ".join(f"{u} x{c}" for u, c in enemy.items()),
        budget, b_mana, terrain,
    )


def _build_app() -> gr.Blocks:
    """Build the Gradio app properly."""
    with gr.Blocks(
        title="Strategy-LM Demo",
    ) as app:
        gr.Markdown(
            "# Strategy-LM Demo\n"
            "전장 상황과 성향(공격적/균형/방어적) 프롬프트에 따라 "
            "파인튜닝된 LLM이 다른 유닛 편성을 출력합니다.\n\n"
            "프리셋을 선택하거나 랜덤 시나리오를 생성해 보세요."
        )

        output_html = gr.HTML(
            value="<div style='color:#8b949e;text-align:center;padding:40px;font-family:sans-serif;'>"
            "프리셋을 선택하거나 랜덤 버튼을 클릭하세요</div>",
        )

        gr.Markdown("### 프리셋 시나리오")
        with gr.Row():
            for i, p in enumerate(PRESETS):
                btn = gr.Button(p["name"], scale=1)
                btn.click(
                    fn=lambda idx=i: on_preset_click(idx),
                    outputs=[output_html],
                )

        with gr.Row():
            random_btn = gr.Button(
                "랜덤 시나리오 생성", variant="primary", scale=2,
            )
            random_btn.click(fn=on_random_click, outputs=[output_html])

        gr.Markdown(
            "<br>\n\n"
            "*최적해는 규칙 엔진이 모든 가능한 편성을 시뮬레이션하여 계산한 결과입니다. "
            "Gap은 최적 대비 모델 편성의 성능 손실률입니다.*"
        )

    return app


def main():
    """Entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Strategy-LM Demo")
    parser.add_argument(
        "--model",
        default="models/exp_012/adapter",
        help="Path to model adapter",
    )
    parser.add_argument(
        "--rules",
        default="configs/rules/unit_rules.yaml",
        help="Path to game rules YAML",
    )
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    global RULES
    RULES = load_rules(args.rules)

    print(f"Loading model from {args.model}...")
    load_model(args.model)
    print("Model loaded.")

    app = _build_app()
    app.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
