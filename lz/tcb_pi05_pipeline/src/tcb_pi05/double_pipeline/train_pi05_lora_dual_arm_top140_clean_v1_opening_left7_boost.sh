#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${BASE_DIR}/../../.." && pwd)"
BASELINE_RUN="${BASELINE_RUN:-pi05_tcb705_dual_fold_shorts_clean_v1_absolute_20k_20260718_141553}"

export MODE="${MODE:-smoke}"
export DATASET_ROOT="${DATASET_ROOT:-$ROOT_DIR/data/lerobot_v3/dual_arm_fold_shorts_joint_target_state16_top140_clean_v1}"
export POLICY_PATH="${POLICY_PATH:-$ROOT_DIR/outputs/lerobot/$BASELINE_RUN/checkpoints/050000/pretrained_model}"
export INDEX_SAMPLING_RANGES_PATH=""
export INDEX_SAMPLING_TARGET_FRACTION=""
export SAMPLE_WEIGHTING_TYPE=index_dimension_boost
export INDEX_BOOST_RANGES_PATH="${INDEX_BOOST_RANGES_PATH:-$DATASET_ROOT/meta/opening_phase_weight_ranges.json}"
export INDEX_BOOST_FACTOR="${INDEX_BOOST_FACTOR:-4.0}"
export ACTION_DIM_BOOST_INDICES="${ACTION_DIM_BOOST_INDICES:-[0,1,2,3,4,5,6]}"
export RUN_NAME="${RUN_NAME:-pi05_tcb705_dual_fold_shorts_clean_v1_opening_left7_boost4_from50k_${MODE}_$(date +%Y%m%d_%H%M%S)}"

if [[ ! -f "$INDEX_BOOST_RANGES_PATH" ]]; then
  /home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python \
    "$BASE_DIR/umi/build_opening_phase_weight_manifest.py" \
    --dataset-root "$DATASET_ROOT" \
    --opening-frames 120
fi

exec "$BASE_DIR/train_pi05_lora_dual_arm_top140_clean_v1.sh"
