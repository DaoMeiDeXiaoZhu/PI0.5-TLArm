#!/usr/bin/env bash
# Short fixed wrapper around run_test_finetuned_checkpoint.sh so the real-machine
# operator only needs to type a short command (avoids terminal paste line-wrap
# issues seen with the long CHECKPOINT=... one-liner).
set -euo pipefail
export CHECKPOINT=/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/rollout_finetune_v1_0930_1241/checkpoints/last/pretrained_model
exec bash /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer/run_test_finetuned_checkpoint.sh 2>&1 | tee /tmp/finetune_test_run.log
