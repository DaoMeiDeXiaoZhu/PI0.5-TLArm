#!/usr/bin/env bash
# Real-machine test of an arbitrary fine-tuned checkpoint (plain SFT, no RL machinery).
# Unlike run_stageC_online_rl.sh: no --weights-dir hot-reload, no forced Advantage-tag prompt
# (that tag is RECAP/RL-specific; a plain lerobot-train checkpoint was never trained with it).
#
#   CHECKPOINT=/path/to/pretrained_model bash run_test_finetuned_checkpoint.sh
#
# Records to a SEPARATE directory from the RL-era episodes (RL_RECORD_DIR_PATH below) with a
# distinguishing RL_POLICY_VERSION tag, so these results stay separate from ~/rl_record_stageC.
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${CHECKPOINT:?set CHECKPOINT to the fine-tuned checkpoint pretrained_model dir}"
export CHECKPOINT

RL_POLICY_VERSION="${RL_POLICY_VERSION:-finetune_v1}"
RL_RECORD_DIR_PATH="${RL_RECORD_DIR_PATH:-$HOME/rl_record_${RL_POLICY_VERSION}}"
mkdir -p "$RL_RECORD_DIR_PATH"
export RL_RECORD_DIR="$RL_RECORD_DIR_PATH"
export RL_POLICY_VERSION
export PYTHONNOUSERSITE=1

# Task text must match what THIS checkpoint was actually fine-tuned on (convert_real_rollouts_to_lerobot.py
# TASK="Fold the shorts"), not necessarily what the original 039000 base's default.json carries.
RL_TASK="${RL_TASK:-Fold the shorts}"
BASE_CONFIG="${BASE_CONFIG:-${BASE_DIR}/config/default.json}"
export CONFIG="${BASE_DIR}/config/finetune_test.generated.json"
python3 - "$BASE_CONFIG" "$CONFIG" "$RL_TASK" <<'PY'
import json, sys
src, dst, task = sys.argv[1:]
cfg = json.load(open(src))
cfg["policy"]["task"] = task
json.dump(cfg, open(dst, "w"), indent=2, ensure_ascii=False)
PY

export DATASET_ROOT="${DATASET_ROOT:-/home/ubuntu/lz/tcb_pi05_pipeline/data/raw/new_data/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"
export DATASET_REPO_ID="${DATASET_REPO_ID:-local/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"
export OFFLINE_GATE_PASSED="${OFFLINE_GATE_PASSED:-true}"
export DRY_RUN="${DRY_RUN:-false}"
export STEPS="${STEPS:-1000000}"
export CONTROL_HZ="${CONTROL_HZ:-100}"
export SHOW_CAMERAS="${SHOW_CAMERAS:-true}"
# PROMPT_ADVANTAGE intentionally left unset (start_inference.sh's own default is empty = no tag).

# DAgger real-time takeover (opt-in, off by default): DAGGER_VR=true to enable, same as run_stageC_online_rl.sh.
export DAGGER_VR="${DAGGER_VR:-false}"
export DAGGER_VR_HOST="${DAGGER_VR_HOST:-127.0.0.1}"
export DAGGER_VR_PORT="${DAGGER_VR_PORT:-17051}"

echo "=== testing fine-tuned checkpoint (plain SFT, no RL hot-reload) ===" >&2
echo "=== checkpoint: $CHECKPOINT ===" >&2
echo "=== prompt:     task='$RL_TASK', no Advantage tag (config: $CONFIG) ===" >&2
echo "=== episodes:   $RL_RECORD_DIR_PATH  (policy_version='$RL_POLICY_VERSION', kept separate from RL-era ~/rl_record_stageC) ===" >&2
echo "=== keys: 1=success 0=failure t=timeout | n=save+home(~15s) | s=start next | p=pause | ESC/q=quit ===" >&2

exec "${BASE_DIR}/start_inference_eef_official_rtc.sh" "$@"
