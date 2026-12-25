#!/usr/bin/env bash
# EEF policy with the VR-style continuous CuRobo IK worker.
# CuRobo remains responsible for FK/IK; self-collision is intentionally off.
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUROBO_ENABLED=true
export CUROBO_SELF_COLLISION=false
export VR_STYLE_IK=true
export POLICY_CONTRACT=eef
export BRIDGE_SCRIPT="${BASE_DIR}/src/tcb705_dual_sdk_infer/eef_direct_bridge.py"
export EEF_EXECUTION_BATCH=3
export DATASET_ROOT="${DATASET_ROOT:-/home/ubuntu/lz/tcb_pi05_pipeline/730/merged_lerobot_1334_global_crop_0_140_640_340}"
export DATASET_REPO_ID="${DATASET_REPO_ID:-local/pika_data_lerobot_v3_eef_contact_gripper_v2_stream_shards_2}"

exec "${BASE_DIR}/start_inference.sh" "$@"
