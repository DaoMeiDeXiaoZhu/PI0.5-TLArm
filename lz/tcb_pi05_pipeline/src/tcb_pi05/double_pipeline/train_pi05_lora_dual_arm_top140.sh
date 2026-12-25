#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${BASE_DIR}/../../.." && pwd)"

export DATASET_ROOT="${DATASET_ROOT:-$ROOT_DIR/data/lerobot_v3/dual_arm_fold_clothes_joint_target_state16_global_top140}"
export DATASET_REPO_ID="${DATASET_REPO_ID:-local/tcb705_dual_fold_clothes_joint_target_state16_global_top140}"
export RUN_NAME="${RUN_NAME:-pi05_tcb705_dual_fold_clothes_top140_${MODE:-full}_$(date +%Y%m%d_%H%M%S)}"

# Keep the first crop run on the proven absolute joint-target path. Set
# USE_RELATIVE_ACTIONS=true explicitly for a separate comparison run.
export MODE="${MODE:-full}"
export USE_RELATIVE_ACTIONS="${USE_RELATIVE_ACTIONS:-false}"

exec "$BASE_DIR/train_pi05_lora_dual_arm.sh"
