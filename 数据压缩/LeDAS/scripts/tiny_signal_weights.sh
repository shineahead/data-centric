#!/bin/bash

set -euo pipefail

SEEDS=(42 43 44)
RATIOS=(0.3 0.5 0.7)
GPUS=(4 5 6)
RUN_TIME=$(date +"%m%d,%H-%M-%S")
LOG_DIR="logs/tinyimagenet/signal_weights-${RUN_TIME}"

# Each CSV row records the weights present BEFORE the corresponding epoch.
# CSV includes sampled weights and expected_progress/hardness/forgetting columns.
# Companion .npy stores samples; _expected.npy stores Dirichlet expectations.
# Both arrays: columns progress, hardness, forgetting; rows zero-based epochs.
# CSV weights_used=0 marks warmup/full-data epochs without signal-based selection.
mkdir -p "${LOG_DIR}"
pids=()

# Finish the current batch before reusing GPUs; at most one job per GPU.
wait_batch() {
    local status=0
    local pid
    for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then
            status=1
        fi
    done
    pids=()
    if [ "${status}" -ne 0 ]; then
        echo "A signal-weight experiment failed; see logs in ${LOG_DIR}." >&2
        exit "${status}"
    fi
}

for ratio in "${RATIOS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        gpu="${GPUS[${#pids[@]}]}"
        echo "============== GPU ${gpu}, ratio=${ratio}, seed=${seed}, all modules enabled =============="

        CUDA_VISIBLE_DEVICES="${gpu}" python main.py \
            --ratio "${ratio}" \
            --dataset tinyimagenet \
            --model r50 \
            --seed "${seed}" \
            --log_dir "${LOG_DIR}" \
            --log_prefix signal_weights \
            --num_epoch 90 \
            --batch_size 256 \
            --max_lr 6.4 \
            --prune_method delta_loss \
            --use_hardness --use_progress --use_forgetting \
            --bandit_enabled --use_staleness \
            --signal_weights_output "${LOG_DIR}/weights_ratio${ratio}_seed${seed}.csv" \
            --lr 0.1 &
        pids+=("$!")

        if [ "${#pids[@]}" -eq "${#GPUS[@]}" ]; then
            wait_batch
        fi
    done
done
wait_batch
