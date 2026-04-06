"""Generate HTML report comparing model outputs across 3 dispositions for random scenarios."""

import json
import random
import sys
from pathlib import Path


def load_eval_metadata(eval_path: str) -> dict:
    """Load eval data metadata indexed by scenario base ID."""
    scenarios = {}
    with open(eval_path) as f:
        for line in f:
            d = json.loads(line)
            sid = d["id"].rsplit("_", 1)[0]  # scenario_12001
            disp = d["metadata"]["disposition"]
            if sid not in scenarios:
                scenarios[sid] = {
                    "budget": d["metadata"]["budget"],
                    "budget_mana": d["metadata"]["budget_mana"],
                    "terrain": d["metadata"]["terrain"],
                    "enemy_comp": d["metadata"]["enemy_comp"],
                    "optimal_comp": d["metadata"]["optimal_comp"],
                    "optimal_score": d["metadata"]["score_ratio"],
                    "difficulty": d["metadata"]["difficulty"],
                    "dispositions": {},
                }
            scenarios[sid]["dispositions"][disp] = {
                "comp": d["metadata"]["disposition_comp"],
                "rounds": d["metadata"]["disposition_rounds"],
                "hp_remaining": d["metadata"]["disposition_hp_remaining"],
                "score": d["metadata"]["disposition_score_ratio"],
                "same_as_balanced": d["metadata"]["disposition_same_as_balanced"],
            }
    return scenarios


def load_model_outputs(disp_eval_path: str) -> dict:
    """Load model outputs from disposition eval, indexed by scenario base ID."""
    with open(disp_eval_path) as f:
        data = json.load(f)

    outputs = {}
    for disp, details in data["details"].items():
        for item in details:
            sid = item["scenario_id"].rsplit("_", 1)[0]
            if sid not in outputs:
                outputs[sid] = {}
            outputs[sid][disp] = {
                "parsed": item.get("parsed"),
                "format_ok": item.get("format_ok", False),
                "rounds": item.get("rounds"),
                "hp_remaining": item.get("hp_remaining"),
                "model_score": item.get("model_score"),
                "optimality_gap": item.get("optimality_gap"),
                "response": item.get("response", ""),
            }
    return outputs


def comp_to_str(comp: dict) -> str:
    """Format composition as readable string, only non-zero units."""
    parts = []
    for unit, count in sorted(comp.items()):
        if count > 0:
            parts.append(f"{unit} x{count}")
    return ", ".join(parts) if parts else "(none)"


def comp_to_cells(comp: dict, reference: dict, units: list) -> str:
    """Generate table cells for composition, highlighting differences from reference."""
    cells = []
    for u in units:
        val = comp.get(u, 0) if comp else 0
        ref_val = reference.get(u, 0)
        if comp is None:
            cells.append(f'<td class="na">-</td>')
        elif val != ref_val:
            diff = val - ref_val
            sign = "+" if diff > 0 else ""
            cells.append(
                f'<td class="diff">{val} <span class="delta">({sign}{diff})</span></td>'
            )
        else:
            cells.append(f"<td>{val}</td>")
    return "".join(cells)


def generate_html(
    scenarios: dict,
    model_outputs: dict,
    sample_ids: list,
    output_path: str,
    exp_name: str,
) -> None:
    """Generate the HTML report."""
    units = ["warrior", "archer", "cavalry", "mage", "assassin", "golem", "healer"]

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<title>{exp_name} — 시나리오별 성향 출력 비교</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: 'Segoe UI', -apple-system, sans-serif; background: #0d1117; color: #c9d1d9; padding: 20px; }}
h1 {{ color: #58a6ff; margin-bottom: 8px; font-size: 1.4em; }}
.subtitle {{ color: #8b949e; margin-bottom: 30px; font-size: 0.9em; }}
.scenario {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; margin-bottom: 20px; overflow: hidden; }}
.scenario-header {{ background: #21262d; padding: 12px 16px; border-bottom: 1px solid #30363d; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
.scenario-header h2 {{ font-size: 1em; color: #58a6ff; }}
.badge {{ display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 0.75em; font-weight: 600; }}
.badge-easy {{ background: #238636; color: #fff; }}
.badge-medium {{ background: #d29922; color: #000; }}
.badge-hard {{ background: #da3633; color: #fff; }}
.scenario-info {{ padding: 12px 16px; display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 8px; font-size: 0.85em; border-bottom: 1px solid #30363d; }}
.info-item {{ }}
.info-label {{ color: #8b949e; font-size: 0.8em; }}
.info-value {{ color: #e6edf3; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.82em; }}
th {{ background: #21262d; color: #8b949e; font-weight: 600; padding: 6px 8px; text-align: center; border-bottom: 1px solid #30363d; }}
td {{ padding: 6px 8px; text-align: center; border-bottom: 1px solid #21262d; }}
tr:hover {{ background: #1c2129; }}
.row-label {{ text-align: left; font-weight: 600; white-space: nowrap; }}
.row-optimal {{ background: #0d2818; }}
.row-optimal td {{ color: #3fb950; }}
.row-agg {{ }}
.row-agg .row-label {{ color: #f85149; }}
.row-bal .row-label {{ color: #d29922; }}
.row-def .row-label {{ color: #58a6ff; }}
.diff {{ background: #3b1d1d; color: #ffa198; font-weight: 600; }}
.delta {{ font-size: 0.8em; opacity: 0.7; }}
.na {{ color: #484f58; }}
.metrics {{ font-size: 0.8em; color: #8b949e; }}
.metrics .good {{ color: #3fb950; }}
.metrics .ok {{ color: #d29922; }}
.metrics .bad {{ color: #f85149; }}
.gap-bar {{ display: inline-block; height: 8px; border-radius: 4px; margin-left: 4px; vertical-align: middle; }}
.nav {{ position: fixed; bottom: 20px; right: 20px; display: flex; gap: 8px; z-index: 100; }}
.nav button {{ background: #21262d; color: #c9d1d9; border: 1px solid #30363d; padding: 8px 16px; border-radius: 6px; cursor: pointer; font-size: 0.9em; }}
.nav button:hover {{ background: #30363d; }}
.summary {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; margin-bottom: 20px; font-size: 0.85em; }}
.format-fail {{ background: #3b1d1d; }}
.format-fail td {{ color: #f85149; }}
</style>
</head>
<body>
<h1>{exp_name} — 시나리오별 3성향 출력 비교</h1>
<p class="subtitle">{len(sample_ids)}개 시나리오 랜덤 샘플. 최적해 대비 차이가 하이라이트됩니다. 빨간 셀 = 최적해와 다른 유닛 수.</p>
"""

    for idx, sid in enumerate(sample_ids):
        sc = scenarios.get(sid)
        mo = model_outputs.get(sid, {})
        if not sc:
            continue

        enemy_str = comp_to_str(sc["enemy_comp"])
        diff_class = f"badge-{sc['difficulty']}"

        html += f"""
<div class="scenario" id="s{idx}">
  <div class="scenario-header">
    <h2>#{idx+1} — {sid}</h2>
    <span class="badge {diff_class}">{sc['difficulty']}</span>
  </div>
  <div class="scenario-info">
    <div class="info-item"><span class="info-label">적군</span><br><span class="info-value">{enemy_str}</span></div>
    <div class="info-item"><span class="info-label">예산</span><br><span class="info-value">{sc['budget']}g / {sc['budget_mana']}m</span></div>
    <div class="info-item"><span class="info-label">지형</span><br><span class="info-value">{sc['terrain']}</span></div>
    <div class="info-item"><span class="info-label">최적 score</span><br><span class="info-value">{sc['optimal_score']:.3f}</span></div>
  </div>
  <table>
    <tr>
      <th style="text-align:left">성향</th>
"""
        for u in units:
            html += f"      <th>{u[:3].upper()}</th>\n"
        html += "      <th>Score</th><th>Rounds</th><th>HP잔여</th><th>Gap</th>\n    </tr>\n"

        # Optimal row
        opt = sc["optimal_comp"]
        html += f'    <tr class="row-optimal"><td class="row-label">최적해</td>'
        for u in units:
            html += f"<td>{opt.get(u, 0)}</td>"
        html += f"<td>{sc['optimal_score']:.3f}</td><td>-</td><td>-</td><td>0%</td></tr>\n"

        # Model output rows
        for disp, label, css in [
            ("aggressive", "AGG (모델)", "row-agg"),
            ("balanced", "BAL (모델)", "row-bal"),
            ("defensive", "DEF (모델)", "row-def"),
        ]:
            out = mo.get(disp)
            if out and out["format_ok"] and out["parsed"]:
                cells = comp_to_cells(out["parsed"], opt, units)
                score = out["model_score"] or 0
                gap = out["optimality_gap"] or 0
                rounds_val = out["rounds"] if out["rounds"] is not None else "-"
                hp_val = (
                    f"{out['hp_remaining']:.1f}"
                    if out["hp_remaining"] is not None
                    else "-"
                )

                if gap <= 0.01:
                    gap_class = "good"
                elif gap <= 0.1:
                    gap_class = "ok"
                else:
                    gap_class = "bad"

                gap_width = min(gap * 500, 100)
                gap_color = (
                    "#3fb950" if gap <= 0.01 else "#d29922" if gap <= 0.1 else "#f85149"
                )

                html += f'    <tr class="{css}"><td class="row-label">{label}</td>'
                html += cells
                html += f'<td>{score:.3f}</td><td>{rounds_val}</td><td>{hp_val}</td>'
                html += f'<td class="metrics {gap_class}">{gap:.1%}<span class="gap-bar" style="width:{gap_width}px;background:{gap_color}"></span></td>'
                html += "</tr>\n"
            elif out and not out["format_ok"]:
                html += f'    <tr class="{css} format-fail"><td class="row-label">{label}</td>'
                html += f'<td colspan="{len(units)+4}" style="text-align:left;font-size:0.8em">FORMAT FAIL: {out["response"][:80]}...</td>'
                html += "</tr>\n"
            else:
                html += f'    <tr class="{css}"><td class="row-label">{label}</td>'
                html += f'<td colspan="{len(units)+4}" class="na">데이터 없음</td></tr>\n'

        # Ground truth row (what model was trained on)
        html += '    <tr style="border-top:2px solid #30363d"><td colspan="100%" style="padding:4px 8px"><details><summary style="cursor:pointer;color:#8b949e;font-size:0.8em">학습 정답 보기</summary><table style="margin-top:4px">\n'
        html += "<tr><th style='text-align:left'>성향</th>"
        for u in units:
            html += f"<th>{u[:3].upper()}</th>"
        html += "<th>Rounds</th><th>HP잔여</th><th>Score</th></tr>\n"

        for disp in ["aggressive", "balanced", "defensive"]:
            gt = sc["dispositions"].get(disp)
            if gt:
                html += f"<tr><td style='text-align:left'>{disp[:3].upper()} (정답)</td>"
                for u in units:
                    html += f"<td>{gt['comp'].get(u, 0)}</td>"
                html += f"<td>{gt['rounds']}</td><td>{gt['hp_remaining']:.1f}</td><td>{gt['score']:.3f}</td></tr>\n"

        html += "</table></details></td></tr>\n"
        html += "  </table>\n</div>\n"

    html += """
<nav class="nav">
  <button onclick="window.scrollTo({top:0,behavior:'smooth'})">TOP</button>
</nav>
</body>
</html>"""

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Report generated: {output_path}")
    print(f"Scenarios: {len(sample_ids)}")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-data", default="data/generated/eval.jsonl")
    parser.add_argument("--disp-eval", required=True, help="Disposition eval JSON")
    parser.add_argument("--output", required=True, help="Output HTML path")
    parser.add_argument("--exp-name", default="exp_012 (1B, 10ep)")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Loading eval metadata...")
    scenarios = load_eval_metadata(args.eval_data)

    print("Loading model outputs...")
    model_outputs = load_model_outputs(args.disp_eval)

    # Find scenarios that have all 3 dispositions in model output
    valid_sids = [
        sid
        for sid in scenarios
        if sid in model_outputs
        and len(model_outputs[sid]) == 3
        and all(model_outputs[sid][d]["format_ok"] for d in ["aggressive", "balanced", "defensive"])
    ]
    print(f"Valid scenarios: {len(valid_sids)}")

    random.seed(args.seed)
    sample_ids = sorted(random.sample(valid_sids, min(args.n, len(valid_sids))))

    generate_html(scenarios, model_outputs, sample_ids, args.output, args.exp_name)


if __name__ == "__main__":
    main()
