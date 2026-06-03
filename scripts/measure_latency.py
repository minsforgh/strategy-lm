"""Measure single-inference latency of the intent_009 model.

Loads base + adapter, runs warm-up, then times N single-prompt
inferences on held-out instructions. Reports load time, per-call
latency distribution, output token counts, and tokens/sec.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch

from src.eval.evaluate import load_model
from src.intent.data import SYSTEM_PROMPT

ADAPTER = "experiments/intent_009/model/exp_001/adapter"
EVAL = "experiments/intent_009/data/eval.jsonl"
N = 10
MAX_NEW_TOKENS = 160


def main() -> None:
    texts = []
    with open(EVAL, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            texts.append(d["messages"][1]["content"])
    texts = texts[:N + 1]  # +1 for warm-up

    t0 = time.perf_counter()
    model, tokenizer = load_model(ADAPTER)
    load_s = time.perf_counter() - t0
    tokenizer.padding_side = "left"

    def run(text: str):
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
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
            )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        out_len = out.shape[1] - in_len
        gen = tokenizer.decode(out[0][in_len:], skip_special_tokens=True)
        return dt, in_len, out_len, gen

    # Warm-up (not counted)
    run(texts[0])

    rows = []
    for text in texts[1:]:
        dt, in_len, out_len, gen = run(text)
        rows.append((dt, in_len, out_len))
        print(f"  {dt:5.2f}s  in={in_len:3d}tok out={out_len:3d}tok  "
              f"{out_len/dt:5.1f} tok/s  | {gen[:60].replace(chr(10),' ')}")

    lat = [r[0] for r in rows]
    outs = [r[2] for r in rows]
    tps = [r[2] / r[0] for r in rows]
    print("\n===== SUMMARY =====")
    print(f"base+adapter load time : {load_s:.1f}s (one-time)")
    print(f"n inferences           : {len(rows)}")
    print(f"latency  min/median/mean/max : "
          f"{min(lat):.2f} / {statistics.median(lat):.2f} / "
          f"{statistics.mean(lat):.2f} / {max(lat):.2f} s")
    print(f"output tokens median   : {int(statistics.median(outs))} "
          f"(range {min(outs)}-{max(outs)})")
    print(f"throughput median      : {statistics.median(tps):.1f} tok/s")
    print(f"max_new_tokens cap      : {MAX_NEW_TOKENS}")


if __name__ == "__main__":
    main()
