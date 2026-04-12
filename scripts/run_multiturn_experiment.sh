#!/bin/bash
# Multi-Turn Experiment — Full Pipeline (SPEC-011)
# Usage: bash scripts/run_multiturn_experiment.sh 2>&1 | tee multiturn_experiment.log

set -e

TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')
echo "========================================"
echo "Multi-Turn Experiment (Phase 3)"
echo "Started: $TIMESTAMP"
echo "========================================"

# ------------------------------------------------
# Step 1: 데이터 확인 (이미 생성됨)
# ------------------------------------------------
if [ -f "data/generated_multiturn/train.jsonl" ]; then
    TRAIN_ROWS=$(wc -l < data/generated_multiturn/train.jsonl)
    EVAL_ROWS=$(wc -l < data/generated_multiturn/eval.jsonl)
    echo "[Step 1/4] Data already exists: train=${TRAIN_ROWS}, eval=${EVAL_ROWS}"
else
    echo "[Step 1/4] Generating multi-turn training data..."
    python -m src.datagen.generator \
      --rules configs/rules/unit_rules.yaml \
      --count 15000 \
      --seed 42 \
      --train-ratio 0.8 \
      --prompt-diversity \
      --multi-turn \
      --workers 12 \
      --output-dir data/generated_multiturn/
fi
echo "========================================"

# ------------------------------------------------
# Step 2: 학습
# ------------------------------------------------
echo ""
echo "[Step 2/4] Training 270M model with multi-turn data..."
echo "  Config: configs/training/train_config_multiturn.yaml"
echo "  Eval strategy: epoch (4 evals total)"
echo ""

python -u -m src.training.train \
  --config configs/training/train_config_multiturn.yaml

EXP_DIR=$(ls -td models/exp_*/ 2>/dev/null | head -1)
EXP_DIR=${EXP_DIR%/}
echo ""
echo "[Step 2/4] Training complete. Experiment: $EXP_DIR"
echo "========================================"

# ------------------------------------------------
# Step 3: 멀티턴 평가
# ------------------------------------------------
echo ""
echo "[Step 3/4] Running multi-turn evaluation..."
echo ""

mkdir -p "$EXP_DIR/results"

python -u -m src.eval.evaluate \
  --model "$EXP_DIR/adapter" \
  --eval-data data/generated_multiturn/eval.jsonl \
  --rules configs/rules/unit_rules.yaml \
  --output "$EXP_DIR/results/multiturn_eval.json" \
  --eval-mode multi_turn \
  --batch-size 16

echo ""
echo "[Step 3/4] Multi-turn evaluation complete."
echo "========================================"

# ------------------------------------------------
# Step 4: 단일턴 회귀 체크
# ------------------------------------------------
echo ""
echo "[Step 4/4] Running single-turn regression check..."
echo ""

python -u -m src.eval.evaluate \
  --model "$EXP_DIR/adapter" \
  --eval-data data/generated_diverse/eval.jsonl \
  --rules configs/rules/unit_rules.yaml \
  --output "$EXP_DIR/results/singleturn_regression.json" \
  --eval-mode standard \
  --batch-size 16

echo ""
echo "[Step 4/4] Regression check complete."
echo "========================================"

# ------------------------------------------------
# 결과 요약
# ------------------------------------------------
TIMESTAMP_END=$(date '+%Y-%m-%d %H:%M:%S')
echo ""
echo "========================================"
echo "EXPERIMENT COMPLETE"
echo "Started:  $TIMESTAMP"
echo "Finished: $TIMESTAMP_END"
echo "Results:  $EXP_DIR/results/"
echo "========================================"
echo ""
echo "Files:"
ls -la "$EXP_DIR/results/"
