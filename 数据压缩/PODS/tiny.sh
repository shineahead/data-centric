#!/bin/bash
#SBATCH --gpus=1
#SBATCH --ntasks=1

echo "============== 42 =============="
CUDA_VISIBLE_DEVICES=2 python train.py --ratio 0.3 \
--seed 42 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.3_90epoch_42.log" &

CUDA_VISIBLE_DEVICES=3 python train.py --ratio 0.5 \
--seed 42 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.5_90epoch_42.log" &

CUDA_VISIBLE_DEVICES=4 python train.py --ratio 0.7 \
--seed 42 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.7_90epoch_42.log" &

wait

echo "============== 1024 =============="
CUDA_VISIBLE_DEVICES=2 python train.py --ratio 0.3 \
--seed 1024 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.3_90epoch_1024.log" &

CUDA_VISIBLE_DEVICES=3 python train.py --ratio 0.5 \
--seed 1024 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.5_90epoch_1024.log" &

CUDA_VISIBLE_DEVICES=4 python train.py --ratio 0.7 \
--seed 1024 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.7_90epoch_1024.log" &

wait

echo "============== 3407 =============="
CUDA_VISIBLE_DEVICES=2 python train.py --ratio 0.3 \
--seed 3407 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.3_90epoch_3407.log" &

CUDA_VISIBLE_DEVICES=3 python train.py --ratio 0.5 \
--seed 3407 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.5_90epoch_3407.log" &

CUDA_VISIBLE_DEVICES=4 python train.py --ratio 0.7 \
--seed 3407 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.7_90epoch_3407.log" &

wait

echo "============== 114514 =============="
CUDA_VISIBLE_DEVICES=2 python train.py --ratio 0.3 \
--seed 114514 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.3_90epoch_114514.log" &

CUDA_VISIBLE_DEVICES=3 python train.py --ratio 0.5 \
--seed 114514 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.5_90epoch_114514.log" &

CUDA_VISIBLE_DEVICES=4 python train.py --ratio 0.7 \
--seed 114514 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.7_90epoch_114514.log" &

wait

echo "============== 20020704 =============="
CUDA_VISIBLE_DEVICES=2 python train.py --ratio 0.3 \
--seed 20020704 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.3_90epoch_20020704.log" &

CUDA_VISIBLE_DEVICES=3 python train.py --ratio 0.5 \
--seed 20020704 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.5_90epoch_20020704.log" &

CUDA_VISIBLE_DEVICES=4 python train.py --ratio 0.7 \
--seed 20020704 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.7_90epoch_20020704.log" &

wait
