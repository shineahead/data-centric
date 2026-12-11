#!/bin/bash

# CLIP retains 80% ONCE; delta-loss then retains 20%/30% of that pool during
# pruning (about 16%/24% of the original set). Warmup/final epochs also use
# only the CLIP-filtered pool. Validation is never CLIP-filtered or perturbed.
# Example: DATASET_PATH=/path/to/datasets bash scripts/tiny_clip_delta_robustness.sh
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "${SCRIPT_DIR}/.."

SEEDS=(42)
RATIOS=(0.2 0.3)
GPUS=(1 2)
MODES=(noisy corrupted)
DATASET_PATH="${DATASET_PATH:-/nas/ganhai/datasets}"
PYTHON="${PYTHON:-python}"
RUN_TIME=$(date +"%Y%m%d-%H%M%S")
LOG_ROOT="${LOG_ROOT:-logs/tinyimagenet/clip_delta_robustness-${RUN_TIME}}"
CLIP_ROOT="${CLIP_ROOT:-/nas/yangsuorong/sufangjian/Experiment-Noisy-Samples/Experiment-Noisy-Samples}"
CLIP_TEXT_ADAPTER="${CLIP_TEXT_ADAPTER-${CLIP_ROOT}/ckpt/tiny/corrupted_0.1_adapater_text_0.001.pth}"
CLIP_IMAGE_ADAPTER="${CLIP_IMAGE_ADAPTER-${CLIP_ROOT}/ckpt/tiny/corrupted_0.1_adapater_img_0.001.pth}"
CLIP_KEEP_RATIO="${CLIP_KEEP_RATIO:-0.8}"

CLIP_PRETRAINED=/nas/yangsuorong/sufangjian/Experiment-Noisy-Samples/Experiment-Noisy-Samples/clip_model/open_clip_model.safetensors
CLIP_FORCE_QUICK_GELU=1

common_args=(
    --dataset tinyimagenet --dataset_path "${DATASET_PATH}"
    --noise_ratio 0.2 --seed_dataset 42
    --model r50 --num_epoch 90 --batch_size 256 --max_lr 6.4 --lr 0.1
    --prune_method delta_loss --delta 0.875
    --use_hardness --use_progress --use_forgetting --bandit_enabled --use_staleness
    --clip_prefilter --clip_keep_ratio "${CLIP_KEEP_RATIO}"
    --clip_model "${CLIP_MODEL:-ViT-B-32}" --clip_pretrained "${CLIP_PRETRAINED:-openai}"
)
if [ -n "${CLIP_TEXT_ADAPTER}" ]; then
    common_args+=(--clip_text_adapter "${CLIP_TEXT_ADAPTER}")
fi
if [ -n "${CLIP_IMAGE_ADAPTER}" ]; then
    common_args+=(--clip_image_adapter "${CLIP_IMAGE_ADAPTER}")
fi
if [ -n "${CLIP_DOWNLOAD_DIR:-}" ]; then
    common_args+=(--clip_download_dir "${CLIP_DOWNLOAD_DIR}")
fi
if [ "${CLIP_FORCE_QUICK_GELU:-0}" -eq 1 ]; then
    common_args+=(--clip_force_quick_gelu)
fi
if [ -n "${CLIP_TEXT_FEATURES:-}" ]; then
    common_args+=(--clip_text_features "${CLIP_TEXT_FEATURES}")
fi
if [ -n "${CLIP_CLASS_NAMES:-}" ]; then
    common_args+=(--clip_class_names "${CLIP_CLASS_NAMES}")
fi
if [ "${CLIP_FEATURES_ADAPTED:-1}" -eq 0 ]; then
    common_args+=(--no-clip_features_adapted)
fi

for mode in "${MODES[@]}"; do
    clip_args=(--noise_mode "${mode}" --clip_score_cache "${LOG_ROOT}/clip_cache/${mode}.npz")
    # Caches must correspond to this mode's image views and ImageFolder order.
    # Omit these variables to encode the actual training images with CLIP.
    image_features=""
    if [ "${mode}" = noisy ]; then
        image_features="${CLIP_NOISY_IMAGE_FEATURES:-}"
    else
        image_features="${CLIP_CORRUPTED_IMAGE_FEATURES:-}"
    fi
    if [ -n "${image_features}" ]; then
        clip_args+=(--clip_image_features "${image_features}")
    fi

    # Score each mode once before starting parallel classifier jobs.
    prepare_dir="${LOG_ROOT}/${mode}/clip_preparation"
    mkdir -p "${prepare_dir}"
    CUDA_VISIBLE_DEVICES="${GPUS[0]}" "${PYTHON}" main.py \
        "${common_args[@]}" "${clip_args[@]}" \
        --clip_prepare_only --seed "${SEEDS[0]}" --log_dir "${prepare_dir}"

    for seed in "${SEEDS[@]}"; do
        pids=()
        for i in "${!RATIOS[@]}"; do
            ratio="${RATIOS[$i]}"
            log_dir="${LOG_ROOT}/${mode}/ratio${ratio}/seed${seed}"
            mkdir -p "${log_dir}"
            echo "============== CLIP=${CLIP_KEEP_RATIO}, ${mode}, delta ratio=${ratio}, seed=${seed} =============="
            CUDA_VISIBLE_DEVICES="${GPUS[$i]}" "${PYTHON}" main.py \
                "${common_args[@]}" "${clip_args[@]}" \
                --ratio "${ratio}" --seed "${seed}" \
                --log_dir "${log_dir}" --log_prefix "clip_delta_${mode}" \
                --results_output "${log_dir}/result.json" &
            pids+=("$!")
        done
        status=0
        for pid in "${pids[@]}"; do
            if ! wait "${pid}"; then status=1; fi
        done
        if [ "${status}" -ne 0 ]; then
            echo "A CLIP + delta-loss experiment failed; see ${LOG_ROOT}." >&2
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
fields = ['noise_mode', 'clip_keep_ratio', 'selection_ratio', 'effective_selection_ratio',
          'seed', 'noise_ratio', 'seed_dataset', 'best_test_accuracy', 'last_test_accuracy', 'best_epoch']
with (root / 'summary.csv').open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    for path in sorted(root.glob('*/*/*/result.json')):
        result = json.loads(path.read_text())
        writer.writerow({field: result[field] for field in fields})
        print(f"{result['noise_mode']} CLIP={result['clip_keep_ratio']:.0%} "
              f"delta={result['selection_ratio']:.0%} original={result['effective_selection_ratio']:.0%} "
              f"best_accuracy={result['best_test_accuracy']:.2f}%")
print(f'Saved summary: {root / "summary.csv"}')
PY
