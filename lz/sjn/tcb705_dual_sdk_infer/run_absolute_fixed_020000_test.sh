#!/usr/bin/env bash
# Real-robot test of the ABSOLUTE-action full fine-tune on the FIXED base-39k dataset (from pi05_base, step 20000 of 39000).
# Data goes to ~/rl_record_absolute_fixed_020000 (kept separate). Same no-RL, no-Advantage-tag harness as run_round2_006000_test.sh.
set -euo pipefail
export CHECKPOINT=/home/ubuntu/pi05_absolute_fixed_step020000/pretrained_model
EXPECT_WEIGHTS_BYTES=9354050752
[ "$(stat -c %s "$CHECKPOINT/model.safetensors")" = "$EXPECT_WEIGHTS_BYTES" ] || { echo "model.safetensors missing or incomplete (expect $EXPECT_WEIGHTS_BYTES bytes)" >&2; exit 1; }
export RL_POLICY_VERSION=absolute_fixed_020000
exec bash /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer/run_test_finetuned_checkpoint.sh 2>&1 | tee /tmp/absolute_fixed_020000_test_run.log
