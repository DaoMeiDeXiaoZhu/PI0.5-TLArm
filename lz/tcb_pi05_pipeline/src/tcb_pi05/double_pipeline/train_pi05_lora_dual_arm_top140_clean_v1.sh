#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${BASE_DIR}/../../.." && pwd)"

export MODE="${MODE:-smoke}"
export DATASET_ROOT="${DATASET_ROOT:-$ROOT_DIR/data/lerobot_v3/dual_arm_fold_shorts_joint_target_state16_top140_clean_v1}"
export DATASET_REPO_ID="${DATASET_REPO_ID:-local/tcb705_dual_fold_shorts_joint_target_state16_top140_clean_v1}"
export RUN_NAME="${RUN_NAME:-pi05_tcb705_dual_fold_shorts_clean_v1_absolute_${MODE}_$(date +%Y%m%d_%H%M%S)}"
export NORMALIZATION_MAPPING='{"ACTION":"QUANTILES","STATE":"QUANTILES","VISUAL":"IDENTITY"}'
export USE_RELATIVE_ACTIONS=false

VALIDATION_REPORT="$DATASET_ROOT/meta/clean_v1_validation.json"
VAL_EPISODES_PATH="$DATASET_ROOT/meta/val_output_episode_ids.json"
GLOBAL_STATS_MANIFEST="$DATASET_ROOT/meta/global_stats_manifest.json"
for required in "$VALIDATION_REPORT" "$VAL_EPISODES_PATH" "$GLOBAL_STATS_MANIFEST"; do
  if [[ ! -f "$required" ]]; then
    echo "Required clean_v1 artifact is missing: $required" >&2
    exit 2
  fi
done

if ! VAL_EPISODES="$({
  VALIDATION_REPORT="$VALIDATION_REPORT" \
  VAL_EPISODES_PATH="$VAL_EPISODES_PATH" \
  GLOBAL_STATS_MANIFEST="$GLOBAL_STATS_MANIFEST" \
  python3 - <<'PY'
import json
import os

validation = json.load(open(os.environ["VALIDATION_REPORT"], encoding="utf-8"))
stats_manifest = json.load(open(os.environ["GLOBAL_STATS_MANIFEST"], encoding="utf-8"))
episodes = json.load(open(os.environ["VAL_EPISODES_PATH"], encoding="utf-8"))
if validation.get("passed") is not True:
    raise SystemExit("clean_v1 validation report did not pass")
if stats_manifest.get("written") is not True:
    raise SystemExit("global numeric statistics were not written")
if not episodes:
    raise SystemExit("validation output episode list is empty")
print(",".join(str(int(index)) for index in episodes))
PY
} 2>&1)"; then
  echo "$VAL_EPISODES" >&2
  exit 2
fi
export VAL_EPISODES

echo "clean_v1 training gate passed"
echo "task             = Fold the shorts"
echo "action contract  = absolute next-frame dual-arm joint target"
echo "normalization    = full-dataset QUANTILES"
echo "validation eps   = $VAL_EPISODES"

TRAIN_LOG_DIR="${TRAIN_LOG_DIR:-$ROOT_DIR/outputs/lerobot_logs}"
if [[ "${RESUME:-false}" == "true" && -z "${TRAIN_LOG:-}" ]]; then
  RESUME_LOG_SUFFIX="${RESUME_STEPS:-continued}"
  TRAIN_LOG="$TRAIN_LOG_DIR/${RUN_NAME}_resume_to_${RESUME_LOG_SUFFIX}_$(date +%Y%m%d_%H%M%S).log"
else
  TRAIN_LOG="${TRAIN_LOG:-$TRAIN_LOG_DIR/${RUN_NAME}.log}"
fi
mkdir -p "$TRAIN_LOG_DIR"
echo "training log     = $TRAIN_LOG"

"$BASE_DIR/train_pi05_lora_dual_arm.sh" 2>&1 | tee -a "$TRAIN_LOG"
