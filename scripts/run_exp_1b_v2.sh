#!/bin/bash
# run_exp_1b_v2.sh — 1B v2 학습 + 평가 + 비교 자동 실행
# Usage: nohup bash scripts/run_exp_1b_v2.sh > exp_1b_v2_console.log 2>&1 &

set -e  # 에러 시 즉시 중단

CONDA_ENV="unsloth_env"
CONFIG="configs/training/train_config_1b_full_v2.yaml"
RULES="configs/rules/unit_rules.yaml"
EVAL_DATA="data/generated/eval.jsonl"
BASELINE_DIR="models/exp_007"

# ============================================================
# Step 1: Training
# ============================================================
echo "=== Step 1: Training ($(date)) ==="
conda run -n $CONDA_ENV python -m src.training.train --config $CONFIG

# 학습 완료 후 최신 exp 디렉토리 자동 탐색
EXP_DIR=$(ls -td models/exp_* | head -1)
EXP_ID=$(basename $EXP_DIR)
echo "Experiment directory: $EXP_DIR ($EXP_ID)"

# 학습 로그 출력
echo "--- Training Log ---"
cat $EXP_DIR/training_log.json
echo ""

# 결과 디렉토리 생성
mkdir -p $EXP_DIR/results

# ============================================================
# Step 2: Standard Eval
# ============================================================
echo "=== Step 2: Standard Eval ($(date)) ==="
conda run -n $CONDA_ENV python -m src.eval.evaluate \
  --model $EXP_DIR/adapter \
  --eval-data $EVAL_DATA \
  --rules $RULES \
  --output $EXP_DIR/results/standard_eval.json \
  --eval-mode standard --consistency-runs 5 --batch-size 16

# ============================================================
# Step 3: Disposition Eval
# ============================================================
echo "=== Step 3: Disposition Eval ($(date)) ==="
conda run -n $CONDA_ENV python -m src.eval.evaluate \
  --model $EXP_DIR/adapter \
  --eval-data $EVAL_DATA \
  --rules $RULES \
  --output $EXP_DIR/results/disposition_eval.json \
  --eval-mode disposition --batch-size 16

# ============================================================
# Step 4: Unseen Prompt Eval
# ============================================================
echo "=== Step 4: Unseen Prompt Eval ($(date)) ==="
conda run -n $CONDA_ENV python -m src.eval.evaluate \
  --model $EXP_DIR/adapter \
  --eval-data $EVAL_DATA \
  --rules $RULES \
  --output $EXP_DIR/results/unseen_disposition_eval.json \
  --eval-mode disposition --unseen-prompt --batch-size 16

# ============================================================
# Step 5: Compare with 270M baseline (exp_007)
# ============================================================
echo "=== Step 5: Compare with baseline ($(date)) ==="
conda run -n $CONDA_ENV python scripts/compare_models.py \
  --baseline $BASELINE_DIR/results/standard_eval.json \
  --target $EXP_DIR/results/standard_eval.json \
  --baseline-disp $BASELINE_DIR/results/disposition_eval.json \
  --target-disp $EXP_DIR/results/disposition_eval.json \
  --baseline-unseen $BASELINE_DIR/results/unseen_disposition_eval.json \
  --target-unseen $EXP_DIR/results/unseen_disposition_eval.json \
  | tee $EXP_DIR/results/comparison_270m.txt

# ============================================================
# Summary
# ============================================================
echo "=== Quick Summary ===" | tee $EXP_DIR/results/run_summary.txt
echo "Experiment: $EXP_ID" | tee -a $EXP_DIR/results/run_summary.txt
echo "Completed at: $(date)" | tee -a $EXP_DIR/results/run_summary.txt

# Training info
python3 -c "
import json, sys
with open('$EXP_DIR/training_log.json') as f:
    d = json.load(f)
print(f'Epochs configured: {d.get(\"epochs_configured\", \"N/A\")}')
print(f'Epochs completed: {d.get(\"epochs_completed\", \"N/A\")}')
print(f'Early stopped: {d.get(\"early_stopped\", \"N/A\")}')
print(f'Early stopped at epoch: {d.get(\"early_stopped_at_epoch\", \"N/A\")}')
print(f'Best checkpoint: {d.get(\"best_checkpoint\", \"N/A\")}')
print(f'Best eval loss: {d.get(\"best_eval_loss\", \"N/A\")}')
print(f'Final train loss: {d[\"train_loss\"]:.4f}')
print(f'Final eval loss: {d.get(\"eval_loss\", \"N/A\")}')
print()
print('Epoch-by-epoch:')
for em in d.get('epoch_metrics', []):
    print(f'  epoch {em[\"epoch\"]}: eval_loss={em[\"eval_loss\"]:.4f}')
" | tee -a $EXP_DIR/results/run_summary.txt

# Eval results
python3 -c "
import json
with open('$EXP_DIR/results/standard_eval.json') as f:
    d = json.load(f)
print(f'Format: {d.get(\"format_rate\", \"N/A\")}')
print(f'Acceptable: {d.get(\"acceptable_rate\", \"N/A\")}')
print(f'Consistency: {d.get(\"consistency_rate\", \"N/A\")}')
gap = d.get('gap_stats', {})
print(f'Gap mean: {gap.get(\"mean\", \"N/A\")}')
" | tee -a $EXP_DIR/results/run_summary.txt

# Unseen prompt key metric
python3 -c "
import json
with open('$EXP_DIR/results/unseen_disposition_eval.json') as f:
    d = json.load(f)
sep = d.get('separation_tests', {})
for k, v in sep.items():
    if 'agg' in k and 'bal' in k and 'def' not in k:
        print(f'Unseen agg vs bal t-stat: {v.get(\"t_stat\", \"N/A\")}')
        break
" | tee -a $EXP_DIR/results/run_summary.txt

echo "" | tee -a $EXP_DIR/results/run_summary.txt
echo "=== DONE ===" | tee -a $EXP_DIR/results/run_summary.txt

# 완료 알림
notify-send "exp 1B v2 완료" "결과 확인: $EXP_DIR/results/" 2>/dev/null || true
paplay /usr/share/sounds/freedesktop/stereo/complete.oga 2>/dev/null || true
