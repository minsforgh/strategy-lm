"""Interactive playground: type a Korean tactical command, see the
LLM intent JSON and the simulator's chosen composition.

Usage:
    conda run -n unsloth_env python -m scripts.try_intent          # interactive
    conda run -n unsloth_env python -m scripts.try_intent "공격적으로 가자"  # one-shot
"""

from __future__ import annotations

import json
import sys
import time

import torch

from src.datagen.rules import load_rules
from src.eval.evaluate import load_model
from src.intent.data import SYSTEM_PROMPT
from src.intent.schema import parse_intent_json
from src.intent.simulator import find_intent_satisfying_comp

ADAPTER = "experiments/intent_009/model/exp_001/adapter"
RULES = "configs/rules/unit_rules_v2.1.yaml"
ENEMY = {"warrior": 2, "mage": 1, "cavalry": 1}
BUDGET_GOLD = 20
BUDGET_MANA = 8


def main() -> None:
    print("모델 로딩 중... (최초 1회, ~10초)")
    model, tokenizer = load_model(ADAPTER)
    tokenizer.padding_side = "left"
    rules = load_rules(RULES)
    print(f"준비 완료. 적 편성(고정)={ENEMY}, 예산 gold={BUDGET_GOLD} mana={BUDGET_MANA}\n")

    def run(text: str) -> None:
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        in_len = inputs["input_ids"].shape[1]
        t = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        dt = time.perf_counter() - t
        raw = tokenizer.decode(out[0][in_len:], skip_special_tokens=True).strip()

        print(f"  [LLM intent JSON]  ({dt:.1f}s)")
        try:
            intent = parse_intent_json(raw)
            print("   " + json.dumps(intent.to_dict(), ensure_ascii=False))
        except Exception as e:
            print(f"   (파싱 실패: {e})\n   raw: {raw}")
            return

        try:
            comp, base_score, intent_score = find_intent_satisfying_comp(
                intent, ENEMY, BUDGET_GOLD, BUDGET_MANA, rules,
            )
            comp_clean = {u: n for u, n in comp.items() if n > 0}
            print(f"\n  [Simulator 컴프]  전투점수={base_score:.1f} 의도점수={intent_score:.2f}")
            print(f"   {comp_clean}")
        except Exception as e:
            print(f"   (시뮬레이터 오류: {e})")
        print()

    if len(sys.argv) > 1 and sys.argv[1].startswith("@"):
        # Batch mode: read one sentence per line from a file.
        path = sys.argv[1][1:]
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                print(f"> {line}")
                run(line)
        return

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        print(f"> {text}")
        run(text)
        return

    print("문장을 입력하세요 (빈 줄 또는 'q' 입력 시 종료):")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text or text.lower() == "q":
            break
        run(text)
    print("종료.")


if __name__ == "__main__":
    main()
