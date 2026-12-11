#!/bin/bash

set -e

SEEDS=(1024 114514 20020704 3404 42 100 2048 256 4096 512)
RATIOS=(0.3 0.5 0.7)
GPUS=(1 2 3)
RUN_TIME=$(date +"%m%d,%H-%M-%S")
PRUNE_METHOD="delta_loss"
LOG_DIR="logs/cifar100/${PRUNE_METHOD}-${RUN_TIME}"

mkdir -p "${LOG_DIR}"

for seed in "${SEEDS[@]}"; do
    echo "============== ${seed} =============="

    for i in "${!RATIOS[@]}"; do
        ratio="${RATIOS[$i]}"
        gpu="${GPUS[$i]}"

        CUDA_VISIBLE_DEVICES="${gpu}" python main.py \
            --ratio "${ratio}" \
            --dataset cifar100 \
            --model r18 \
            --seed "${seed}" \
            --log_dir "${LOG_DIR}" \
            --num_epoch 200 \
            --batch_size 128 \
            --prune_method "${PRUNE_METHOD}" \
            --lr 0.1 &
    done

    wait
done
