#!/bin/bash

set -euo pipefail

SEED=42
RATIOS=(0.3 0.5 0.7)
GPUS=(1 2 3)
RUN_TIME=$(date +"%m%d,%H-%M-%S")
LOG_DIR="logs/tinyimagenet/module_ablation-${RUN_TIME}"

# Columns: name:adaptive bandit weights:staleness compensation.
# Without the bandit, use fixed progress/hardness/forgetting weights [1/3, 1/3, 1/3].
ABLATIONS=(
    "full:1:1"
    "no_adaptive_weights:0:1"
    "no_staleness:1:0"
)

mkdir -p "${LOG_DIR}"

for ablation in "${ABLATIONS[@]}"; do
    IFS=: read -r name adaptive_weights staleness <<< "${ablation}"
    module_args=()
    if [ "${adaptive_weights}" -eq 1 ]; then
        module_args+=(--bandit_enabled)
    else
        module_args+=(--no-bandit_enabled)
    fi
    if [ "${staleness}" -eq 1 ]; then
        module_args+=(--use_staleness)
    else
        module_args+=(--no-use_staleness)
    fi

    pids=()
    for i in "${!RATIOS[@]}"; do
        ratio="${RATIOS[$i]}"
        gpu="${GPUS[$i]}"
        echo "============== GPU ${gpu}, ${name}, ratio=${ratio}, seed=${SEED} =============="

        CUDA_VISIBLE_DEVICES="${gpu}" python main.py \
            --ratio "${ratio}" \
            --dataset tinyimagenet \
            --model r50 \
            --seed "${SEED}" \
            --log_dir "${LOG_DIR}" \
            --log_prefix "${name}" \
            --num_epoch 90 \
            --batch_size 256 \
            --max_lr 6.4 \
            --prune_method delta_loss \
            --use_hardness --use_progress --use_forgetting \
            "${module_args[@]}" \
            --lr 0.1 &
        pids+=("$!")
    done

    status=0
    for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then
            status=1
        fi
    done
    if [ "${status}" -ne 0 ]; then
        echo "A ${name} experiment failed; see logs in ${LOG_DIR}." >&2
        exit "${status}"
    fi
done
