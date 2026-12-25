#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${BASE_DIR}/../../.." && pwd)"
SOURCE_RUN="${SOURCE_RUN:-pi05_tcb705_dual_fold_shorts_clean_v1_relative_corrected_20k_20260719_130730}"

export MODE="${MODE:-smoke}"
export DATASET_ROOT="${DATASET_ROOT:-$ROOT_DIR/data/lerobot_v3/dual_arm_fold_shorts_joint_target_state16_top140_clean_v1}"
export POLICY_PATH="${POLICY_PATH:-$ROOT_DIR/outputs/lerobot/$SOURCE_RUN/checkpoints/020000/pretrained_model}"
export SAMPLE_WEIGHTING_TYPE=index_dimension_boost
export INDEX_BOOST_RANGES_PATH="${INDEX_BOOST_RANGES_PATH:-$DATASET_ROOT/meta/joint_limit_context50_weight_ranges.json}"
export INDEX_BOOST_FACTOR="${INDEX_BOOST_FACTOR:-4.0}"
export ACTION_DIM_BOOST_INDICES="${ACTION_DIM_BOOST_INDICES:-[3,6,11,14]}"
export INDEX_SAMPLING_RANGES_PATH=""
export RUN_NAME="${RUN_NAME:-pi05_tcb705_dual_fold_shorts_clean_v1_relative_limit_boost4_from20k_${MODE}_$(date +%Y%m%d_%H%M%S)}"

TRAIN_EPISODES="$DATASET_ROOT/meta/train_output_episode_ids.json"
VALIDATION_EPISODES="$DATASET_ROOT/meta/val_output_episode_ids.json"
if [[ ! -f "$INDEX_BOOST_RANGES_PATH" ]]; then
  /home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python \
    "$BASE_DIR/umi/build_joint_limit_weight_manifest.py" \
    --dataset-root "$DATASET_ROOT" \
    --train-episodes "$TRAIN_EPISODES" \
    --validation-episodes "$VALIDATION_EPISODES" \
    --output "$INDEX_BOOST_RANGES_PATH" \
    --context-frames 50
fi

INDEX_BOOST_RANGES_PATH="$INDEX_BOOST_RANGES_PATH" \
TRAIN_EPISODES="$TRAIN_EPISODES" \
VALIDATION_EPISODES="$VALIDATION_EPISODES" \
python3 - <<'PY'
import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


manifest = json.loads(Path(os.environ["INDEX_BOOST_RANGES_PATH"]).read_text(encoding="utf-8"))
train = Path(os.environ["TRAIN_EPISODES"])
validation = Path(os.environ["VALIDATION_EPISODES"])
if manifest.get("validation_leakage_frames") != 0:
    raise SystemExit("joint-limit weighting manifest has validation leakage")
if manifest.get("action_indices") != [3, 6, 11, 14]:
    raise SystemExit("joint-limit weighting manifest has unexpected action dimensions")
source = manifest.get("source_files", {})
if source.get("train_episodes_sha256") != sha256(train):
    raise SystemExit("joint-limit manifest training split hash mismatch")
if source.get("validation_episodes_sha256") != sha256(validation):
    raise SystemExit("joint-limit manifest validation split hash mismatch")
if not manifest.get("ranges") or not manifest.get("boosted_frames"):
    raise SystemExit("joint-limit weighting manifest is empty")
print("joint-limit relative boost gate passed")
print(f"boosted_frames   = {manifest['boosted_frames']}")
print(f"boosted_fraction = {manifest['boosted_fraction_of_train']:.6f}")
PY

exec "$BASE_DIR/train_pi05_lora_dual_arm_top140_clean_v1_relative_corrected.sh"
