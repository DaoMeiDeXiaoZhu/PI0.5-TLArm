#!/usr/bin/env bash
set -euo pipefail

# Absolute-action entry point.  The rollout implementation reads
# use_relative_actions from the selected checkpoint; this wrapper makes the
# checkpoint choice explicit and refuses a relative/delta checkpoint.
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${BASE_DIR}/../../.." && pwd)"

CHECKPOINT="${CHECKPOINT:-$ROOT_DIR/outputs/lerobot/pi05_tcb705_dual_fold_shorts_clean_v1_absolute_20k_20260718_141553/checkpoints/100000/pretrained_model}"
DATASET_ROOT="${DATASET_ROOT:-$ROOT_DIR/data/lerobot_v3/dual_arm_fold_shorts_joint_target_state16_top140_clean_v1}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/tcb705_dual_fold_shorts_joint_target_state16_top140_clean_v1}"

if [[ ! -f "$CHECKPOINT/config.json" ]]; then
  echo "Absolute-action checkpoint config not found: $CHECKPOINT/config.json" >&2
  exit 2
fi
if ! grep -q '"use_relative_actions"[[:space:]]*:[[:space:]]*false' "$CHECKPOINT/config.json"; then
  echo "Refusing to run: selected checkpoint is not absolute-action (use_relative_actions=false)." >&2
  echo "checkpoint=$CHECKPOINT" >&2
  exit 2
fi

export CHECKPOINT DATASET_ROOT DATASET_REPO_ID
export ACTION_MODE="absolute_joint_target"

echo "PI0.5 clean-v1 absolute-joint-target rollout"
echo "checkpoint          = $CHECKPOINT"
echo "action_mode         = absolute_joint_target (no delta reconstruction)"

exec "$BASE_DIR/infer_pi05_dual_arm_top140_clean_v1.sh" "$@"
