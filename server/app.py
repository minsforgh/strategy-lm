import torch
from fastapi import FastAPI
from pydantic import BaseModel
from src.eval.evaluate import load_model
from src.datagen.rules import load_rules
from src.datagen.engine import score_combat_with_trace
from src.intent.data import SYSTEM_PROMPT
from src.intent.schema import parse_intent_json
from src.intent.simulator import find_intent_satisfying_comp

app = FastAPI()

print("모델 로딩 중... (~10초)")
MODEL, TOKENIZER = load_model("experiments/intent_009/model/exp_001/adapter")
TOKENIZER.padding_side = "left"
RULES = load_rules("configs/rules/unit_rules_v2.1.yaml")
print("모델 로드 완료!")

ENEMY = {"cavalry": 3, "archer": 2, "mage": 1}
BUDGET_GOLD = 20
BUDGET_MANA = 8


@app.get("/")
def health():
    return {"status": "ok"}


class Command(BaseModel):
    text: str
    enemy: dict[str, int] | None = None
    budget_gold: int | None = None
    budget_mana: int | None = None
    terrain: str | None = None


@app.post("/command")
def command(cmd: Command):
    # 0. 전장 설정: 요청에 있으면 사용, 없으면 기본값
    enemy = cmd.enemy or ENEMY
    gold = cmd.budget_gold or BUDGET_GOLD
    mana = cmd.budget_mana or BUDGET_MANA
    terrain = RULES.terrains.get(cmd.terrain) if cmd.terrain else None

    # 1. 자연어 → intent (LLM)
    prompt = TOKENIZER.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": cmd.text},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = TOKENIZER(prompt, return_tensors="pt").to(MODEL.device)
    with torch.no_grad():
        out = MODEL.generate(**inputs, max_new_tokens=160, do_sample=False)
    raw = TOKENIZER.decode(
        out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )
    intent = parse_intent_json(raw)

    # 2. intent → 편성 (시뮬레이터)
    comp, base_score, intent_score = find_intent_satisfying_comp(
        intent, enemy, gold, mana, RULES, terrain=terrain,
    )
    comp = {u: n for u, n in comp.items() if n > 0}

    # 3. 전투 (기존 엔진 + 라운드별 trace)
    score, rounds, hp_remaining, survivors, trace = score_combat_with_trace(
        comp, enemy, RULES, terrain=terrain,
    )
    survivor_counts = {u: len(hps) for u, hps in survivors.items() if hps}

    return {
        "text": cmd.text,
        "intent": intent.to_dict(),
        "composition": comp,
        "enemy": enemy,
        "battle": {
            "rounds": rounds,
            "player_win": hp_remaining > 0,
            "player_hp_remaining": round(hp_remaining, 1),
            "survivors": survivor_counts,
            "trace": trace,
        },
    }
