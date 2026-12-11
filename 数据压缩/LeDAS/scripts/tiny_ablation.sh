#!/bin/bash

set -e

# Run all 21 Tiny configurations plus the last 3 CIFAR100 configurations.
SEED=42
RATIOS=(0.3 0.5 0.7)
GPUS=(0 1 2 3 4 5 6 7)
RUN_TIME=$(date +"%m%d,%H-%M")
LOG_DIR="logs/tinyimagenet/ablation-${RUN_TIME}"
CIFAR100_LOG_DIR="logs/cifar100/ablation-${RUN_TIME}"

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
num_tiny_experiments=$((${#ABLATIONS[@]} * num_ratios))
num_cifar100_experiments=3
# CIFAR100 configurations 18-20: H+P+F (111) at ratios 0.3/0.5/0.7.
cifar100_start=$((num_tiny_experiments - num_cifar100_experiments))
num_experiments=$((num_tiny_experiments + num_cifar100_experiments))
pids=()

for gpu_index in "${!GPUS[@]}"; do
    (
        gpu="${GPUS[$gpu_index]}"
        for ((experiment = gpu_index; experiment < num_experiments; experiment += num_gpus)); do
            if ((experiment < num_tiny_experiments)); then
                configuration=${experiment}
                dataset=tinyimagenet
                model=r50
                num_epoch=90
                batch_size=256
                log_dir="${LOG_DIR}"
                dataset_args=(--max_lr 6.4)
            else
                configuration=$((cifar100_start + experiment - num_tiny_experiments))
                dataset=cifar100
                model=r18
                num_epoch=200
                batch_size=128
                log_dir="${CIFAR100_LOG_DIR}"
                dataset_args=()
            fi
            ablation="${ABLATIONS[$((configuration / num_ratios))]}"
            ratio="${RATIOS[$((configuration % num_ratios))]}"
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

            echo "============== GPU ${gpu}, ${dataset}, ${name}, ratio=${ratio}, seed=${SEED} =============="
            mkdir -p "${log_dir}"

            CUDA_VISIBLE_DEVICES="${gpu}" python main.py \
                --ratio "${ratio}" \
                --dataset "${dataset}" \
                --model "${model}" \
                --seed "${SEED}" \
                --log_dir "${log_dir}" \
                --log_prefix "${name}" \
                --num_epoch "${num_epoch}" \
                --batch_size "${batch_size}" \
                "${dataset_args[@]}" \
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
