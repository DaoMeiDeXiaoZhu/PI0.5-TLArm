#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# TCB705 dual-arm EEF PI0.5 training script.
# Data: 30 Hz, 16-dim EEF quaternion(wxyz) state/action, global + left/right wrist cameras.
# This script does not modify the existing training scripts or LeRobot source code.
#
# Usage:
#   bash /data2/lz_tools/train_lz_lerobot_30hz.sh
#
# Useful overrides:
#   GPU_IDS=4,5 BATCH_SIZE=32 CHUNK_SIZE=50 STEPS=50000 \
#   bash /data2/lz_tools/train_lz_lerobot_30hz.sh

source ~/miniconda3/etc/profile.d/conda.sh
conda activate lerobot

DATASET_ROOT="${DATASET_ROOT:-/data2/lz_lerobot_data/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"
DATASET_REPO_ID="${DATASET_REPO_ID:-lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"
OUTPUT_DIR="${OUTPUT_DIR:-/data2/umi/outputs/pi05_finetune_lz_dualarm_cloth_30hz_$(date +%Y%m%d_%H%M%S)}"
JOB_NAME="${JOB_NAME:-pi05_tcb705_dualarm_cloth_30hz}"
POLICY_REPO_ID="${POLICY_REPO_ID:-local/pi05_tcb705_dualarm_cloth_30hz}"
GPU_IDS="${GPU_IDS:-4,5}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-8}"
CHUNK_SIZE="${CHUNK_SIZE:-50}"
N_ACTION_STEPS="${N_ACTION_STEPS:-50}"
STEPS="${STEPS:-50000}"
SAVE_FREQ="${SAVE_FREQ:-3000}"
LOG_FREQ="${LOG_FREQ:-100}"

if [[ ! -f "${DATASET_ROOT}/meta/info.json" ]]; then
  echo "Final LeRobot dataset not found: ${DATASET_ROOT}" >&2
  echo "The current in-progress candidate is:" >&2
  echo "  /data2/lz_lerobot_data/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340.incomplete" >&2
  echo "Wait until conversion finishes, then rename/complete it to the final path before training." >&2
  exit 1
fi

# Refuse to start if video files are missing. The current incomplete directory
# has parquet data but is missing most episode videos.
python - "${DATASET_ROOT}" <<'PY'
import json
import pathlib
import sys

import pyarrow.parquet as pq

root = pathlib.Path(sys.argv[1])
info = json.loads((root / "meta/info.json").read_text())
episode_files = sorted((root / "meta/episodes").rglob("*.parquet"))
if not episode_files:
    raise SystemExit(f"missing meta/episodes in {root}")

missing = []
for episode_file in episode_files:
    table = pq.read_table(episode_file)
    for episode_index, chunk_index, file_index in zip(
        table["episode_index"].to_pylist(),
        table["videos/observation.images.global/chunk_index"].to_pylist(),
        table["videos/observation.images.global/file_index"].to_pylist(),
    ):
        path = root / "videos" / "observation.images.global" / f"chunk-{chunk_index:03d}" / f"file-{file_index:03d}.mp4"
        if not path.is_file():
            missing.append((int(episode_index), str(path)))
    for episode_index, chunk_index, file_index in zip(
        table["episode_index"].to_pylist(),
        table["videos/observation.images.left_wrist/chunk_index"].to_pylist(),
        table["videos/observation.images.left_wrist/file_index"].to_pylist(),
    ):
        path = root / "videos" / "observation.images.left_wrist" / f"chunk-{chunk_index:03d}" / f"file-{file_index:03d}.mp4"
        if not path.is_file():
            missing.append((int(episode_index), str(path)))
    for episode_index, chunk_index, file_index in zip(
        table["episode_index"].to_pylist(),
        table["videos/observation.images.right_wrist/chunk_index"].to_pylist(),
        table["videos/observation.images.right_wrist/file_index"].to_pylist(),
    ):
        path = root / "videos" / "observation.images.right_wrist" / f"chunk-{chunk_index:03d}" / f"file-{file_index:03d}.mp4"
        if not path.is_file():
            missing.append((int(episode_index), str(path)))

if missing:
    shown = "\n".join(f"episode {episode}: {path}" for episode, path in missing[:10])
    raise SystemExit(f"{len(missing)} videos are missing, first 10:\n{shown}")

print(f"dataset video check passed: {info['total_episodes']} episodes, {info['total_frames']} frames")
PY

IFS=',' read -r -a GPU_ARRAY <<< "${GPU_IDS}"
NUM_PROCESSES="${#GPU_ARRAY[@]}"

echo "GPU_IDS=${GPU_IDS} NUM_PROCESSES=${NUM_PROCESSES}"
echo "BATCH_SIZE=${BATCH_SIZE} CHUNK_SIZE=${CHUNK_SIZE} N_ACTION_STEPS=${N_ACTION_STEPS}"
echo "DATASET_ROOT=${DATASET_ROOT}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"

CUDA_VISIBLE_DEVICES="${GPU_IDS}" HF_ENDPOINT=https://hf-mirror.com accelerate launch \
  --multi_gpu \
  --mixed_precision bf16 \
  --num_processes "${NUM_PROCESSES}" \
  "${SCRIPT_DIR}/train_lz_lerobot_patched.py" \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --dataset.return_uint8=true \
  --dataset.video_backend=torchcodec \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --output_dir="${OUTPUT_DIR}" \
  --job_name="${JOB_NAME}" \
  --batch_size="${BATCH_SIZE}" \
  --num_workers="${NUM_WORKERS}" \
  --policy.train_expert_only=false \
  --policy.freeze_vision_encoder=false \
  --policy.dtype=bfloat16 \
  --policy.use_amp=true \
  --policy.gradient_checkpointing=true \
  --policy.use_relative_actions=false \
  --policy.chunk_size="${CHUNK_SIZE}" \
  --policy.n_action_steps="${N_ACTION_STEPS}" \
  --wandb.enable=false \
  --policy.push_to_hub=false \
  --policy.repo_id="${POLICY_REPO_ID}" \
  --steps="${STEPS}" \
  --save_freq="${SAVE_FREQ}" \
  --log_freq="${LOG_FREQ}" \
  --tolerance_s=0.001
