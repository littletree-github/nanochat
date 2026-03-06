#!/bin/bash

# HF Trainer reimplementation of runs/miniseries.sh.
# Usage: bash huggingface/miniseries.sh [series_name]

set -euo pipefail

show_help() {
    cat <<'EOF'
HF miniseries training wrapper (nanochat dataloader + HF Trainer)

Usage:
  bash huggingface/miniseries.sh [series_name]

Common environment variables:
  SKIP_SETUP=1            Skip env/data/tokenizer setup
  NPROC_PER_NODE=1        Number of local processes for torchrun
  LOGGING_STEPS=1         HF logging interval (optimizer steps)
  MICRO_STEP_LOGS=0       0=quiet micro-step logs (default), 1=verbose
  ETA_SKIP_STEPS=5        Skip first N optimizer steps for ETA estimate
  ETA_WINDOW=20           Rolling window size for ETA estimate

Examples:
  SKIP_SETUP=1 NPROC_PER_NODE=1 bash huggingface/miniseries.sh
  SKIP_SETUP=1 NPROC_PER_NODE=1 LOGGING_STEPS=1 bash huggingface/miniseries.sh
  SKIP_SETUP=1 NPROC_PER_NODE=1 MICRO_STEP_LOGS=1 LOGGING_STEPS=1 bash huggingface/miniseries.sh
  SKIP_SETUP=1 NPROC_PER_NODE=1 ETA_SKIP_STEPS=10 ETA_WINDOW=30 bash huggingface/miniseries.sh
  SKIP_SETUP=1 NPROC_PER_NODE=1 bash huggingface/miniseries.sh mar05
EOF
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    show_help
    exit 0
fi

export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
mkdir -p "$NANOCHAT_BASE_DIR"

if [ -z "${SKIP_SETUP:-}" ]; then
    command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    [ -d ".venv" ] || uv venv
    uv sync --extra gpu
    source .venv/bin/activate

    python -m nanochat.dataset -n 1000
    python -m scripts.tok_train --max-chars=2000000000 --vocab-size=32768
else
    source .venv/bin/activate
fi

SERIES_NAME="${1:-${SERIES_NAME:-$(date +%b%d | tr '[:upper:]' '[:lower:]')}}"
DEPTHS=(12)
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
WANDB_RUN="${WANDB_RUN:-${SERIES_NAME}_hf_miniseries}"
LOGGING_STEPS="${LOGGING_STEPS:-1}"
HEARTBEAT_MICRO_STEPS="${HEARTBEAT_MICRO_STEPS:-1}"
HEARTBEAT_SECONDS="${HEARTBEAT_SECONDS:-10}"
MICRO_STEP_LOGS="${MICRO_STEP_LOGS:-0}"
ETA_SKIP_STEPS="${ETA_SKIP_STEPS:-5}"
ETA_WINDOW="${ETA_WINDOW:-20}"

RESULTS_DIR="$NANOCHAT_BASE_DIR/${SERIES_NAME}_hf_miniseries_results"
mkdir -p "$RESULTS_DIR"
RESULTS_FILE="$RESULTS_DIR/results.csv"

if [ ! -f "$RESULTS_FILE" ]; then
    echo "depth,model_dim,num_params,num_scaling_params,num_iterations,tokens_trained,param_data_ratio,val_bpb,core_score,train_time_sec" > "$RESULTS_FILE"
fi

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

log "=============================================="
log "${SERIES_NAME} HF Miniseries Training"
log "=============================================="

for d in "${DEPTHS[@]}"; do
    log "Training d=$d..."

    TAG="${SERIES_NAME}_hf_miniseries_d${d}"
    START_TIME=$(date +%s)

    if [ "$d" -ge 28 ]; then
        DEVICE_BATCH_SIZE=8
    elif [ "$d" -ge 20 ]; then
        DEVICE_BATCH_SIZE=16
    else
        DEVICE_BATCH_SIZE=8
    fi

    LOG_FILE="$RESULTS_DIR/${TAG}_train.log"
    CURRENT_BATCH_SIZE="$DEVICE_BATCH_SIZE"
    TRAIN_OK=0
    while [ "$CURRENT_BATCH_SIZE" -ge 1 ]; do
        log "  Launching with --device_batch_size=${CURRENT_BATCH_SIZE}"
        : > "$LOG_FILE"
        if stdbuf -oL -eL torchrun --standalone --nproc_per_node="$NPROC_PER_NODE" -m huggingface.train_base -- \
            --depth="$d" \
            --run="${WANDB_RUN}_d${d}" \
            --model_tag="${TAG}" \
            --core_metric_every=999999 \
            --core_metric_max_per_task=-1 \
            --save_every=-1 \
            --device_batch_size="$CURRENT_BATCH_SIZE" \
            --heartbeat_micro_steps="$HEARTBEAT_MICRO_STEPS" \
            --heartbeat_seconds="$HEARTBEAT_SECONDS" \
            --micro_step_logs="$MICRO_STEP_LOGS" \
            --eta_skip_steps="$ETA_SKIP_STEPS" \
            --eta_window="$ETA_WINDOW" \
            --output_dir="$NANOCHAT_BASE_DIR/hf_base_checkpoints/${TAG}" \
            --logging_steps="$LOGGING_STEPS" \
            --disable_tqdm=True \
            2>&1 | tee "$LOG_FILE"; then
            TRAIN_OK=1
            DEVICE_BATCH_SIZE="$CURRENT_BATCH_SIZE"
            break
        fi

        if grep -qiE "OutOfMemoryError|CUDA out of memory" "$LOG_FILE"; then
            NEXT_BATCH_SIZE=$((CURRENT_BATCH_SIZE / 2))
            if [ "$NEXT_BATCH_SIZE" -lt 1 ]; then
                break
            fi
            log "  OOM detected; retrying with --device_batch_size=${NEXT_BATCH_SIZE}"
            CURRENT_BATCH_SIZE="$NEXT_BATCH_SIZE"
        else
            log "  Non-OOM failure; see ${LOG_FILE}"
            break
        fi
    done

    if [ "$TRAIN_OK" -ne 1 ]; then
        log "Failed training d=$d after retries"
        exit 1
    fi

    END_TIME=$(date +%s)
    TRAIN_TIME=$((END_TIME - START_TIME))

    NUM_PARAMS=$(grep "Number of parameters:" "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | head -1 | tr -d ',')
    NUM_SCALING_PARAMS=$(grep "Number of parameters:" "$LOG_FILE" | tail -1 | grep -oP 'scaling: [\d,]+' | grep -oP '[\d,]+' | tr -d ',')
    NUM_ITERS=$(grep "Calculated number of iterations" "$LOG_FILE" | tail -1 | sed 's/.*: //' | tr -d ',')
    if [ -z "$NUM_ITERS" ]; then
        NUM_ITERS=$(grep "Using user-provided number of iterations" "$LOG_FILE" | tail -1 | sed 's/.*: //' | tr -d ',')
    fi
    if [ -z "$NUM_ITERS" ]; then
        NUM_ITERS=0
    fi
    TOKENS_TRAINED=$((NUM_ITERS * 524288))
    if [ -n "$NUM_SCALING_PARAMS" ] && [ "$NUM_SCALING_PARAMS" -gt 0 ]; then
        PARAM_DATA_RATIO=$(python -c "print(f'{$TOKENS_TRAINED / $NUM_SCALING_PARAMS:.2f}')")
    else
        PARAM_DATA_RATIO="nan"
    fi
    MODEL_DIM=$((d * 64))
    VAL_BPB=$(grep "Validation bpb:" "$LOG_FILE" | tail -1 | grep -oP '[\d.]+$')
    CORE_SCORE=$(grep "CORE metric:" "$LOG_FILE" | tail -1 | awk '{print $NF}')

    if [ -z "$CORE_SCORE" ]; then
        CORE_SCORE="0.0"
    fi
    if [ -z "$VAL_BPB" ]; then
        VAL_BPB="nan"
    fi

    log "  d=$d: device_batch_size=$DEVICE_BATCH_SIZE, params=$NUM_PARAMS, scaling=$NUM_SCALING_PARAMS, ratio=$PARAM_DATA_RATIO, bpb=$VAL_BPB, CORE=$CORE_SCORE, time=${TRAIN_TIME}s"

    echo "$d,$MODEL_DIM,$NUM_PARAMS,$NUM_SCALING_PARAMS,$NUM_ITERS,$TOKENS_TRAINED,$PARAM_DATA_RATIO,$VAL_BPB,$CORE_SCORE,$TRAIN_TIME" >> "$RESULTS_FILE"
done

log "=============================================="
log "${SERIES_NAME} HF Miniseries Complete!"
log "=============================================="
log "Results saved to: $RESULTS_FILE"
echo ""
echo "Results:"
column -t -s',' "$RESULTS_FILE"
