"""Analyze step_timing.jsonl logs from C3 reproduction runs.

Summarizes per-epoch step time distribution and memory growth so we can
distinguish the three hypotheses: allocator fragmentation, kernel
slowdown, and CPU-side dataloader stall.

Usage::

    python scripts/analyze_step_timing.py \\
        experiments/c3_repro_001/model/exp_001/step_timing.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log_path", type=str)
    args = parser.parse_args()

    path = Path(args.log_path)
    if not path.exists():
        print(f"Not found: {path}", file=sys.stderr)
        return 1

    entries: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    if not entries:
        print("Empty log")
        return 1

    # Group by integer epoch bin
    by_epoch: dict[int, list[dict]] = defaultdict(list)
    for e in entries:
        ep = int(e.get("epoch", 0))
        by_epoch[ep].append(e)

    print(f"Log: {path}  ({len(entries)} entries)")
    print(f"{'epoch':>6} {'n':>5} {'step_min':>10} {'step_med':>10} "
          f"{'step_max':>10} {'alloc_med':>10} {'reserv_med':>10} "
          f"{'frag_med':>10}")
    for ep in sorted(by_epoch):
        rows = by_epoch[ep]
        st = [r["step_time_s"] for r in rows]
        al = [r.get("allocated_gb", 0.0) for r in rows]
        rs = [r.get("reserved_gb", 0.0) for r in rows]
        fr = [r.get("fragmentation_gb", 0.0) for r in rows]
        print(f"{ep:>6} {len(rows):>5} "
              f"{min(st):>10.3f} {median(st):>10.3f} {max(st):>10.3f} "
              f"{median(al):>10.3f} {median(rs):>10.3f} "
              f"{median(fr):>10.3f}")

    # Post-eval window analysis — first 50 steps immediately after each
    # epoch boundary (heuristic: epoch increments by ~1.0 between boundaries)
    print()
    print("Post-epoch-boundary windows (first 50 logged steps in each new epoch):")
    for ep in sorted(by_epoch)[1:]:
        rows = by_epoch[ep][:50]
        if not rows:
            continue
        st = [r["step_time_s"] for r in rows]
        print(f"  epoch {ep} onset: median={median(st):.3f}s "
              f"max={max(st):.3f}s mean={mean(st):.3f}s (n={len(st)})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
