#!/usr/bin/env bash
# Pi0.5 full_finetune_v1 step030000, official RTC inference on the real robot.
# Prereqs: cameras + grippers running, go_home_dual.sh done, no other SDK writer.
set -euo pipefail
cd /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer

DS=lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340

export CHECKPOINT=/home/ubuntu/pi05_full_finetune_v1_step030000/pretrained_model
export DATASET_ROOT=/home/ubuntu/lz/tcb_pi05_pipeline/data/raw/new_data/$DS
export DATASET_REPO_ID=local/$DS
export OFFLINE_GATE_PASSED=true
export DRY_RUN=false
export STEPS="${STEPS:-10000}"
export CONTROL_HZ=100
export SHOW_CAMERAS="${SHOW_CAMERAS:-false}"

exec ./start_inference_eef_official_rtc.sh
