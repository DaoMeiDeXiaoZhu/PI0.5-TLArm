#!/usr/bin/env bash
# Real-robot test of the ANCHOR-encoding full fine-tune (from pi05_base, 39000-step plan, step 20000):
# LeRobot use_relative_actions=true, arm xyz+quat = action - state at chunk start, gripper absolute.
# Differences vs run_round2_006000_test.sh: LEROBOT_RELATIVE_ACTIONS=true (server re-anchors the RTC
# prefix to the current state), separate record dir / version tag. Use DAGGER_VR=true for takeover.
set -euo pipefail
export CHECKPOINT="${CHECKPOINT:-/home/ubuntu/pi05_anchor_base39k_step020000/pretrained_model}"
EXPECT_WEIGHTS_BYTES="${EXPECT_WEIGHTS_BYTES:-9354050752}"
[ "$(stat -c %s "$CHECKPOINT/model.safetensors")" = "$EXPECT_WEIGHTS_BYTES" ] || { echo "model.safetensors missing or incomplete (expect $EXPECT_WEIGHTS_BYTES bytes)" >&2; exit 1; }
for f in policy_preprocessor.json policy_postprocessor.json policy_preprocessor_step_3_normalizer_processor.safetensors policy_postprocessor_step_0_unnormalizer_processor.safetensors; do
  [ -s "$CHECKPOINT/$f" ] || { echo "missing $CHECKPOINT/$f" >&2; exit 1; }
done
export LEROBOT_RELATIVE_ACTIONS=true
export RL_POLICY_VERSION="${RL_POLICY_VERSION:-anchor_base39k_020000}"
exec bash /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer/run_test_finetuned_checkpoint.sh 2>&1 | tee /tmp/anchor_020000_test_run.log
