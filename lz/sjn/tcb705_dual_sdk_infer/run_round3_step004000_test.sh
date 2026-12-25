#!/usr/bin/env bash
# Real-robot test of the round-3 full fine-tune, step 4000 of 10000 (from the round-2 006000 ckpt; DAgger segments + top-30% v7-advantage success frames + VR 08-04/05). Absolute actions.
# Data goes to ~/rl_record_round3_004000 (kept separate). Same no-RL, no-Advantage-tag harness as run_round2_006000_test.sh.
set -euo pipefail
export CHECKPOINT=/home/ubuntu/pi05_round3_step004000/pretrained_model
EXPECT_WEIGHTS_BYTES=9354050752
[ "$(stat -c %s "$CHECKPOINT/model.safetensors")" = "$EXPECT_WEIGHTS_BYTES" ] || { echo "model.safetensors missing or incomplete (expect $EXPECT_WEIGHTS_BYTES bytes)" >&2; exit 1; }
export RL_POLICY_VERSION=round3_004000
exec bash /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer/run_test_finetuned_checkpoint.sh 2>&1 | tee /tmp/round3_004000_test_run.log
