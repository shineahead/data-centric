#!/bin/bash

set -e

# Run the first 18 CIFAR100 configurations; the last 3 run in tiny_ablation.sh.
SEED=42
RATIOS=(0.3 0.5 0.7)
GPUS=(1 2 3 4 5 6)
RUN_TIME=$(date +"%m%d,%H-%M")
LOG_DIR="logs/cifar100/ablation-${RUN_TIME}"

# Columns: H/P/F bitmask:hardness:progress:forgetting (1=enabled, 0=disabled).
ABLATIONS=(
    "100:1:0:0"
    "010:0:1:0"
    "001:0:0:1"
    "110:1:1:0"
    "101:1:0:1"
    "011:0:1:1"
    "111:1:1:1"
)

# Each GPU runs its assigned configurations serially without waiting for other GPUs.
num_gpus=${#GPUS[@]}
num_ratios=${#RATIOS[@]}
num_experiments=$((${#ABLATIONS[@]} * num_ratios - 3))
pids=()

for gpu_index in "${!GPUS[@]}"; do
    (
        gpu="${GPUS[$gpu_index]}"
        for ((experiment = gpu_index; experiment < num_experiments; experiment += num_gpus)); do
            ablation="${ABLATIONS[$((experiment / num_ratios))]}"
            ratio="${RATIOS[$((experiment % num_ratios))]}"
            IFS=: read -r name use_hardness use_progress use_forgetting <<< "${ablation}"
            signal_args=()
            if [ "${use_hardness}" -eq 1 ]; then
                signal_args+=(--use_hardness)
            else
                signal_args+=(--no-use_hardness)
            fi
            if [ "${use_progress}" -eq 1 ]; then
                signal_args+=(--use_progress)
            else
                signal_args+=(--no-use_progress)
            fi
            if [ "${use_forgetting}" -eq 1 ]; then
                signal_args+=(--use_forgetting)
            else
                signal_args+=(--no-use_forgetting)
            fi

            echo "============== GPU ${gpu}, ${name}, ratio=${ratio}, seed=${SEED} =============="
            mkdir -p "${LOG_DIR}"

            CUDA_VISIBLE_DEVICES="${gpu}" python main.py \
                --ratio "${ratio}" \
                --dataset cifar100 \
                --model r18 \
                --seed "${SEED}" \
                --log_dir "${LOG_DIR}" \
                --log_prefix "${name}" \
                --num_epoch 200 \
                --batch_size 128 \
                --prune_method delta_loss \
                "${signal_args[@]}" \
                --lr 0.1
        done
    ) &
    pids+=("$!")
done

for pid in "${pids[@]}"; do
    wait "${pid}"
done
