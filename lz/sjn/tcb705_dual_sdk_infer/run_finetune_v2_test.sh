#!/usr/bin/env bash
# Short fixed wrapper to test the v2 fine-tuned checkpoint (trained 2026-09-30 on the remote server:
# 100 rollout-positive episodes + 40 demo episodes mixed in, action-expert-only SFT from the 39000-step
# base, 3300 steps). Same no-RL, no-Advantage-tag harness as run_finetune_v1_test.sh.
set -euo pipefail
export CHECKPOINT=/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/rollout_finetune_v2_remote/checkpoints/last/pretrained_model
export RL_POLICY_VERSION=finetune_v2
exec bash /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer/run_test_finetuned_checkpoint.sh 2>&1 | tee /tmp/finetune_v2_test_run.log
