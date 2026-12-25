#!/usr/bin/env bash
# Keep the PI0.5 EEF policy resident on the GPU across rollout restarts.
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG:-${BASE_DIR}/config/default.json}"
POLICY_PYTHON="${POLICY_PYTHON:-/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python}"
CHECKPOINT="${CHECKPOINT:-}"
DATASET_ROOT="${DATASET_ROOT:-/home/ubuntu/lz/tcb_pi05_pipeline/730/merged_lerobot_1334_global_crop_0_140_640_340}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/pika_data_lerobot_v3_eef_contact_gripper_v2_stream_shards_2}"

[[ -x "$POLICY_PYTHON" ]] || { echo "Python not executable: $POLICY_PYTHON" >&2; exit 2; }
[[ -f "$CONFIG" ]] || { echo "Missing config: $CONFIG" >&2; exit 2; }
export PYTHONPATH="${BASE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
ARGS=("${BASE_DIR}/src/tcb705_dual_sdk_infer/policy_server.py" --config "$CONFIG" --contract eef --dataset-root "$DATASET_ROOT" --repo-id "$DATASET_REPO_ID")
[[ -n "$CHECKPOINT" ]] && ARGS+=(--checkpoint "$CHECKPOINT")

echo "Starting persistent EEF policy server; leave this terminal running."
exec "$POLICY_PYTHON" "${ARGS[@]}"
