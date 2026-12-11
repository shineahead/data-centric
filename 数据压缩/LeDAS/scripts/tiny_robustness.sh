#!/bin/bash

# Current delta-loss method: TinyImageNet/ResNet50, 20% training perturbation,
# selection ratios 20%/30%, and a clean validation set (four experiments/seed).
# DATASET_PATH may point to the datasets parent or tiny-imagenet-200 itself.
# Example: DATASET_PATH=/path/to/datasets bash scripts/tiny_robustness.sh
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "${SCRIPT_DIR}/.."

SEEDS=(42)
RATIOS=(0.2 0.3)
GPUS=(1 2)
MODES=(noisy corrupted)
NOISE_RATIO=0.2
SEED_DATASET=42
DATASET_PATH="${DATASET_PATH:-/nas/ganhai/datasets}"
PRUNE_METHOD="${PRUNE_METHOD:-delta_loss}"
RUN_TIME=$(date +"%Y%m%d-%H%M%S")
LOG_ROOT="${LOG_ROOT:-logs/tinyimagenet/robustness-${PRUNE_METHOD}-${RUN_TIME}}"
PYTHON="${PYTHON:-python}"

# Keep the existing method's two full-data warmup epochs and delta=0.875:
# ratio controls retention during pruning, followed by full-data training.
for seed in "${SEEDS[@]}"; do
    for mode in "${MODES[@]}"; do
        pids=()
        for i in "${!RATIOS[@]}"; do
            ratio="${RATIOS[$i]}"
            gpu="${GPUS[$i]}"
            log_dir="${LOG_ROOT}/${mode}/ratio${ratio}/seed${seed}"
            mkdir -p "${log_dir}"
            echo "============== ${mode}, ratio=${ratio}, noise=${NOISE_RATIO}, seed=${seed}, GPU=${gpu} =============="

            CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" main.py \
                --dataset tinyimagenet \
                --dataset_path "${DATASET_PATH}" \
                --noise_mode "${mode}" \
                --noise_ratio "${NOISE_RATIO}" \
                --seed_dataset "${SEED_DATASET}" \
                --model r50 \
                --seed "${seed}" \
                --ratio "${ratio}" \
                --delta 0.875 \
                --prune_method "${PRUNE_METHOD}" \
                --use_hardness --use_progress --use_forgetting \
                --bandit_enabled --use_staleness \
                --num_epoch 90 \
                --batch_size 256 \
                --max_lr 6.4 \
                --lr 0.1 \
                --log_dir "${log_dir}" \
                --log_prefix "${mode}" \
                --results_output "${log_dir}/result.json" &
            pids+=("$!")
        done
        status=0
        for pid in "${pids[@]}"; do
            if ! wait "${pid}"; then
                status=1
            fi
        done
        if [ "${status}" -ne 0 ]; then
            echo "A robustness experiment failed; see ${LOG_ROOT}." >&2
            exit "${status}"
        fi
    done
done

"${PYTHON}" - "${LOG_ROOT}" <<'PY'
import csv
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
fields = ['noise_mode', 'selection_ratio', 'seed', 'noise_ratio', 'seed_dataset',
          'prune_method', 'best_test_accuracy', 'last_test_accuracy', 'best_epoch']
with (root / 'summary.csv').open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    for path in sorted(root.glob('*/*/*/result.json')):
        result = json.loads(path.read_text())
        writer.writerow({field: result[field] for field in fields})
        print(f"{result['noise_mode']:9s} ratio={result['selection_ratio']:.1f} "
              f"seed={result['seed']} best_accuracy={result['best_test_accuracy']:.2f}%")
print(f'Saved summary: {root / "summary.csv"}')
PY
