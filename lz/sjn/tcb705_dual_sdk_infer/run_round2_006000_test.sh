#!/usr/bin/env bash
# Real-robot test of the round-2 full fine-tune, step 6000 (from the 39000-step base; trained on DAgger segments +
# top-30% full-MC-advantage success frames + 2x VR demos). Data goes to ~/rl_record_round2_006000 (kept separate).
# Same no-RL, no-Advantage-tag harness as run_finetune_v2_test.sh.
set -euo pipefail
export CHECKPOINT=/home/ubuntu/pi05_round2_step006000/pretrained_model
EXPECT_WEIGHTS_BYTES=9354050752
[ "$(stat -c %s "$CHECKPOINT/model.safetensors")" = "$EXPECT_WEIGHTS_BYTES" ] || { echo "model.safetensors missing or incomplete (expect $EXPECT_WEIGHTS_BYTES bytes)" >&2; exit 1; }
export RL_POLICY_VERSION=round2_006000
exec bash /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer/run_test_finetuned_checkpoint.sh 2>&1 | tee /tmp/round2_006000_test_run.log
