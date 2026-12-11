#!/bin/bash

set -e

SEEDS=(42)
RATIOS=(1)
GPUS=(1)
RUN_TIME=$(date +"%m%d,%H-%M-%S")
PRUNE_METHOD="random"
LOG_DIR="logs/tinyimagenet/full_loss-${RUN_TIME}"

mkdir -p "${LOG_DIR}"

for seed in "${SEEDS[@]}"; do
    echo "============== ${seed} =============="

    for i in "${!RATIOS[@]}"; do
        ratio="${RATIOS[$i]}"
        gpu="${GPUS[$i]}"

        CUDA_VISIBLE_DEVICES="${gpu}" python main.py \
            --ratio "${ratio}" \
            --dataset tinyimagenet \
            --model r50 \
            --seed "${seed}" \
            --log_dir "${LOG_DIR}" \
            --num_epoch 90 \
            --batch_size 256 \
            --max_lr 6.4 \
            --prune_method "${PRUNE_METHOD}" \
            --lr 0.1 \
            --loss_output "${LOG_DIR}/loss_seed${seed}.npy" &
    done

    wait
done
