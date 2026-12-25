#!/usr/bin/env bash
# Convenience launcher: badcase/039000 checkpoint, official RTC, with the numpy/scipy
# ABI mismatch fix (PYTHONNOUSERSITE=1 keeps the bridge on the system numpy 1.26.4
# that matches the system scipy 1.11.4, instead of the ~/.local numpy 2.5.3 that
# shadows it and breaks scipy.spatial.transform.Rotation).
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export PYTHONNOUSERSITE=1
export CHECKPOINT="${CHECKPOINT:-/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/badcase/039000/pretrained_model}"
export DATASET_ROOT="${DATASET_ROOT:-/home/ubuntu/lz/tcb_pi05_pipeline/data/raw/new_data/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"
export DATASET_REPO_ID="${DATASET_REPO_ID:-local/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"
export OFFLINE_GATE_PASSED="${OFFLINE_GATE_PASSED:-true}"
export DRY_RUN="${DRY_RUN:-false}"
export STEPS="${STEPS:-10000}"
export CONTROL_HZ="${CONTROL_HZ:-100}"
export SHOW_CAMERAS="${SHOW_CAMERAS:-true}"

exec "${BASE_DIR}/start_inference_eef_official_rtc.sh" "$@"
