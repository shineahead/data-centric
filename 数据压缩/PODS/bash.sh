

echo "============== random =============="
CUDA_VISIBLE_DEVICES=2 python train.py --ratio 0.3 \
--seed 42 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.3_90epoch_42_random.log"

#CUDA_VISIBLE_DEVICES=3 python train.py --ratio 0.5 \
#--seed 42 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.5_90epoch_42_random.log" &
#
#CUDA_VISIBLE_DEVICES=4 python train.py --ratio 0.7 \
#--seed 42 --epoch 90 --batch_size 256 --lr 6.4 | tee "logs/$(date +'%m-%d_%H-%M')_0.7_90epoch_42_random.log" &
#
