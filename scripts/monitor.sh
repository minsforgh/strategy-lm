#!/bin/bash
# Training monitor — 10초마다 진행 상황 출력
# Usage: bash scripts/monitor.sh

while true; do
    clear
    echo "========== Strategy-LM Monitor $(date '+%H:%M:%S') =========="
    echo ""

    # GPU 상태
    GPU_INFO=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits 2>/dev/null)
    if [ -n "$GPU_INFO" ]; then
        IFS=',' read -r UTIL MEM_USED MEM_TOTAL TEMP <<< "$GPU_INFO"
        echo "GPU: ${UTIL}% | VRAM: ${MEM_USED}/${MEM_TOTAL} MiB | ${TEMP}°C"
    fi
    echo ""

    # 현재 실행 중인 프로세스
    PROC=$(ps aux | grep -E "src\.(training|eval|datagen)" | grep python | grep -v grep | head -1)
    if [ -n "$PROC" ]; then
        CPU_TIME=$(echo "$PROC" | awk '{print $10}')
        CMD=$(echo "$PROC" | awk '{for(i=11;i<=NF;i++) printf "%s ", $i}')
        echo "Running: $CMD"
        echo "CPU time: $CPU_TIME"
    else
        echo "No active process"
    fi
    echo ""

    # 최신 experiment 디렉토리
    EXP_DIR=$(ls -td models/exp_*/ 2>/dev/null | head -1)
    if [ -n "$EXP_DIR" ]; then
        echo "Experiment: $EXP_DIR"

        # 체크포인트 확인
        CKPTS=$(ls -d ${EXP_DIR}checkpoints/checkpoint-* 2>/dev/null | wc -l)
        LATEST_CKPT=$(ls -td ${EXP_DIR}checkpoints/checkpoint-* 2>/dev/null | head -1)
        echo "Checkpoints: $CKPTS"
        if [ -n "$LATEST_CKPT" ]; then
            echo "Latest: $(basename $LATEST_CKPT) ($(stat -c '%y' $LATEST_CKPT 2>/dev/null | cut -d. -f1))"
        fi
        echo ""

        # training_log.json 있으면 결과 표시
        if [ -f "${EXP_DIR}training_log.json" ]; then
            echo "Training complete!"
            python3 -c "
import json
with open('${EXP_DIR}training_log.json') as f:
    d = json.load(f)
print(f'  Train loss: {d[\"train_loss\"]:.4f}')
print(f'  Eval loss: {d[\"eval_loss\"]:.4f}')
print(f'  Epochs: {d[\"epochs_completed\"]}')
print(f'  Runtime: {d[\"train_runtime_seconds\"]/3600:.1f}h')
" 2>/dev/null
        fi

        # adapter 있으면 표시
        if [ -d "${EXP_DIR}adapter" ]; then
            echo "Adapter saved: YES"
        fi

        # results 있으면 표시
        if [ -d "${EXP_DIR}results" ]; then
            echo ""
            echo "Results:"
            ls ${EXP_DIR}results/*.json 2>/dev/null | while read f; do
                echo "  $(basename $f)"
            done
        fi
    fi

    echo ""
    echo "=================================================="
    echo "Refresh in 10s (Ctrl+C to stop)"
    sleep 10
done
