#!/usr/bin/env bash
# PI0.5 joint rollout with continuous gripper target-opening commands.
# It preserves the normal rollout safety gate; live gripper motion still needs
# APPLY_GRIPPER=true, DRY_RUN=false, and OFFLINE_GATE_PASSED=true.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GRIPPER_COMMAND_MODE=target_opening

exec "$SCRIPT_DIR/infer_pi05_dual_arm_joint_033k.sh" "$@"
