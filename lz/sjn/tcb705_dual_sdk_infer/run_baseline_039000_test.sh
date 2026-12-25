#!/usr/bin/env bash
# Short fixed wrapper to test the ORIGINAL 39000-step production checkpoint (pre-finetune baseline),
# for side-by-side comparison against run_finetune_v1_test.sh. Same no-RL, no-Advantage-tag harness.
set -euo pipefail
export CHECKPOINT=/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/badcase/039000/pretrained_model
export RL_POLICY_VERSION=baseline_039000
exec bash /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer/run_test_finetuned_checkpoint.sh 2>&1 | tee /tmp/baseline_039000_test_run.log
