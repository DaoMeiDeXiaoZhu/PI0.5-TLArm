#!/usr/bin/env bash
# Compare the current 721eff and 721joint checkpoints with one recorded frame.
# Usage: bash offline_predict_latest_models.sh EPISODE FRAME
# Example: bash offline_predict_latest_models.sh 0 300
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${BASE_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python}"
EPISODE="${1:?Usage: $0 EPISODE FRAME}"
FRAME="${2:?Usage: $0 EPISODE FRAME}"
HORIZON="${HORIZON:-50}"
TASK="${TASK:-Fold the shorts}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${ROOT_DIR}/cache/huggingface/paligemma-3b-pt-224}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${BASE_DIR}/offline_trajectory_reports/$(date +%Y%m%d_%H%M%S)_ep${EPISODE}_frame${FRAME}}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "PI0.5 Python not found: $PYTHON_BIN" >&2
  exit 2
fi
mkdir -p "$OUTPUT_ROOT"

run_model() {
  local kind="$1"
  local checkpoint="$2"
  local dataset_root="$3"
  local repo_id="$4"
  "$PYTHON_BIN" "$BASE_DIR/offline_predict_trajectory_dual_arm.py" \
    --model-kind "$kind" \
    --checkpoint "$checkpoint" \
    --dataset-root "$dataset_root" \
    --repo-id "$repo_id" \
    --episode "$EPISODE" \
    --frame "$FRAME" \
    --horizon "$HORIZON" \
    --task "$TASK" \
    --tokenizer-path "$TOKENIZER_PATH" \
    --output-dir "$OUTPUT_ROOT/$kind"
}

run_model \
  eef \
  "${EEF_CHECKPOINT:-/home/ubuntu/lz/721eff/040000/pretrained_model}" \
  "${EEF_DATASET_ROOT:-${ROOT_DIR}/data/lerobot_v3/dual_arm_fold_shorts_eef_quaternion_state16_top140_clean_v1}" \
  "${EEF_DATASET_REPO_ID:-local/dual_arm_fold_shorts_eef_quaternion_state16_top140_clean_v1}"
run_model \
  joint \
  "${JOINT_CHECKPOINT:-/home/ubuntu/lz/721joint/033000/pretrained_model}" \
  "${JOINT_DATASET_ROOT:-${ROOT_DIR}/data/lerobot_v3/dual_arm_fold_shorts_joint_target_state16_top140_clean_v1}" \
  "${JOINT_DATASET_REPO_ID:-local/tcb705_dual_fold_shorts_joint_target_state16_top140_clean_v1}"

echo "Both reports saved under: $OUTPUT_ROOT"
