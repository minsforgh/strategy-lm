#!/bin/bash
# Prompt Diversity Experiment — Full Pipeline
# SPEC-010: unseen prompt 실패 원인 분리 (모델 크기 vs 데이터 다양성)
#
# Usage: bash scripts/run_diversity_experiment.sh 2>&1 | tee diversity_experiment.log

set -e

TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')
echo "========================================"
echo "Prompt Diversity Experiment"
echo "Started: $TIMESTAMP"
echo "========================================"

# ------------------------------------------------
# Step 1: 데이터 생성
# ------------------------------------------------
echo ""
echo "[Step 1/5] Generating diverse training data..."
echo "  15,000 scenarios x 3 dispositions x 30 prompt variations"
echo "  Expected: ~2 hours"
echo ""

python -m src.datagen.generator \
  --rules configs/rules/unit_rules.yaml \
  --count 15000 \
  --seed 42 \
  --train-ratio 0.8 \
  --prompt-diversity \
  --output-dir data/generated_diverse/

echo ""
echo "[Step 1/5] Data generation complete."
echo "========================================"

# ------------------------------------------------
# Step 2: 학습
# ------------------------------------------------
echo ""
echo "[Step 2/5] Training 270M model with diverse prompts..."
echo "  Config: configs/training/train_config_diversity.yaml"
echo "  Expected: ~2 hours"
echo ""

python -m src.training.train \
  --config configs/training/train_config_diversity.yaml

# 자동으로 부여된 exp ID 찾기
EXP_DIR=$(ls -td models/exp_*/ 2>/dev/null | head -1)
EXP_DIR=${EXP_DIR%/}
echo ""
echo "[Step 2/5] Training complete. Experiment: $EXP_DIR"
echo "========================================"

# ------------------------------------------------
# Step 3: Standard 평가
# ------------------------------------------------
echo ""
echo "[Step 3/5] Running standard evaluation..."
echo ""

mkdir -p "$EXP_DIR/results"

python -m src.eval.evaluate \
  --model "$EXP_DIR/adapter" \
  --eval-data data/generated_diverse/eval.jsonl \
  --rules configs/rules/unit_rules.yaml \
  --output "$EXP_DIR/results/standard_eval.json" \
  --eval-mode standard \
  --batch-size 16

echo ""
echo "[Step 3/5] Standard evaluation complete."
echo "========================================"

# ------------------------------------------------
# Step 4: Disposition 평가 (학습 프롬프트)
# ------------------------------------------------
echo ""
echo "[Step 4/5] Running disposition evaluation (training prompts)..."
echo ""

python -m src.eval.evaluate \
  --model "$EXP_DIR/adapter" \
  --eval-data data/generated_diverse/eval.jsonl \
  --rules configs/rules/unit_rules.yaml \
  --output "$EXP_DIR/results/disposition_eval.json" \
  --eval-mode disposition \
  --batch-size 16

echo ""
echo "[Step 4/5] Disposition evaluation complete."
echo "========================================"

# ------------------------------------------------
# Step 5: Unseen 평가 (5세트 전부)
# ------------------------------------------------
echo ""
echo "[Step 5/5] Running unseen prompt evaluation (5 sets)..."
echo "  This is the KEY TEST."
echo ""

python -m src.eval.evaluate \
  --model "$EXP_DIR/adapter" \
  --eval-data data/generated_diverse/eval.jsonl \
  --rules configs/rules/unit_rules.yaml \
  --output "$EXP_DIR/results/unseen_multi_eval.json" \
  --eval-mode disposition \
  --unseen-set all \
  --batch-size 16

echo ""
echo "[Step 5/5] Unseen evaluation complete."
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
echo ""
echo "Next: Compare with exp_007 (control) using /experiment-log"
