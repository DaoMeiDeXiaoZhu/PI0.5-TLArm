#!/usr/bin/env bash
# RL async mode, STAGE C: the full closed loop on the real robot.
#   fold once -> press 1/0/t to label -> press n (saves episode + goes home, ~15s) -> press s (start next fold)
# Every labeled episode is picked up by tools/upload_episodes.py (already running, --watch) and sent to the
# learner; the learner trains and pushes new weights every ~120s; tools/weight_receiver.py (already running)
# stores them; this bridge hot-reloads them at the next 'n'/episode boundary (--weights-dir).
#
#   bash run_stageC_online_rl.sh
#
# Preconditions (start these FIRST, separately - this script only starts the bridge+policy server):
#   1. remote learner+ingest running (tools/start_async_learner.sh on the training machine)
#   2. tools/weight_receiver.py running locally, watching WEIGHTS_DIR_PATH below
#   3. tools/upload_episodes.py --watch running locally, watching RL_RECORD_DIR_PATH below
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

WEIGHTS_DIR_PATH="${WEIGHTS_DIR_PATH:-$HOME/rl_weights_stageC}"
RL_RECORD_DIR_PATH="${RL_RECORD_DIR_PATH:-$HOME/rl_record_stageC}"
mkdir -p "$WEIGHTS_DIR_PATH" "$RL_RECORD_DIR_PATH"

export PYTHONNOUSERSITE=1
export WEIGHTS_DIR="$WEIGHTS_DIR_PATH"
export RL_RECORD_DIR="$RL_RECORD_DIR_PATH"
export RL_POLICY_VERSION="${RL_POLICY_VERSION:-v000}"
# The learner trains the actor on "..., Advantage: positive|negative;\nAction: " prompts; condition on "positive" here.
export PROMPT_ADVANTAGE="${PROMPT_ADVANTAGE:-positive}"
# Task text must equal the learner's policy.task (configs/tcb705_learner_async.json), which is also what the
# 039000 checkpoint was trained on. default.json is shared with production scripts, so override it in a copy.
RL_TASK="${RL_TASK:-Fold the shorts}"
BASE_CONFIG="${BASE_CONFIG:-${BASE_DIR}/config/default.json}"
export CONFIG="${BASE_DIR}/config/stageC_rl.generated.json"
python3 - "$BASE_CONFIG" "$CONFIG" "$RL_TASK" <<'PY'
import json, sys
src, dst, task = sys.argv[1:]
cfg = json.load(open(src))
cfg["policy"]["task"] = task
json.dump(cfg, open(dst, "w"), indent=2, ensure_ascii=False)
PY
export CHECKPOINT="${CHECKPOINT:-/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/badcase/039000/pretrained_model}"
export DATASET_ROOT="${DATASET_ROOT:-/home/ubuntu/lz/tcb_pi05_pipeline/data/raw/new_data/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"
export DATASET_REPO_ID="${DATASET_REPO_ID:-local/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"
export OFFLINE_GATE_PASSED="${OFFLINE_GATE_PASSED:-true}"
export DRY_RUN="${DRY_RUN:-false}"
export STEPS="${STEPS:-10000}"
export CONTROL_HZ="${CONTROL_HZ:-100}"
export SHOW_CAMERAS="${SHOW_CAMERAS:-true}"

# DAgger real-time takeover (opt-in, off by default): DAGGER_VR=true to enable. Needs
# ./run_dagger_vr_publisher.sh running separately (XR headset connected) publishing to the same
# host:port. Intervention steps get is_intervention=True automatically (eef_direct_bridge.py already
# wires dagger_takeover.human_owned() into the RL recorder) - no other flag needed for that part.
export DAGGER_VR="${DAGGER_VR:-false}"
export DAGGER_VR_HOST="${DAGGER_VR_HOST:-127.0.0.1}"
export DAGGER_VR_PORT="${DAGGER_VR_PORT:-17051}"

echo "=== STAGE C: full online RL loop ===" >&2
echo "=== weights:  $WEIGHTS_DIR_PATH ===" >&2
echo "=== prompt:   task='$RL_TASK' advantage='${PROMPT_ADVANTAGE:-<none>}' (config: $CONFIG) ===" >&2
echo "=== episodes: $RL_RECORD_DIR_PATH (uploaded by tools/upload_episodes.py --watch, must already be running) ===" >&2
echo "=== keys: 1=success 0=failure t=timeout | n=save+home(~15s) | s=start next | p=pause | ESC/q=quit ===" >&2
if [[ "$DAGGER_VR" == "true" || "$DAGGER_VR" == "1" ]]; then
  echo "=== DAgger VR takeover: ON (${DAGGER_VR_HOST}:${DAGGER_VR_PORT}) - run_dagger_vr_publisher.sh must be running ===" >&2
else
  echo "=== DAgger VR takeover: off (DAGGER_VR=true to enable) ===" >&2
fi

exec "${BASE_DIR}/start_inference_eef_official_rtc.sh" "$@"
