#!/bin/bash
# python -m venv pytorch --system-site-packages
# ps aux | grep "main.py"
# pkill -f "python main.py"

# export PPU_HOME=/usr/local/PPU_SDK
# export PPU_SDK=/usr/local/PPU_SDK
# export LD_LIBRARY_PATH=/usr/local/PPU_SDK/lib:$LD_LIBRARY_PATH
# export PPU_CUDA_LIB_DIR=/usr/local/PPU_SDK/CUDA_SDK/targets/x86_64-linux/lib
# export LD_LIBRARY_PATH=$PPU_CUDA_LIB_DIR:/usr/local/PPU_SDK/lib:$LD_LIBRARY_PATH
#
# source ~/pytorch/bin/activate

SEEDS=(42)
RATIOS=(0.3)
GPUS=(6)
RUN_TIME=$(date +"%m%d,%H-%M-%S")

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
            --run_time "${RUN_TIME}" \
            --num_epoch 90 \
            --batch_size 256 \
            --max_lr 6.4 \
            --lr 0.1
    done

    wait
done
