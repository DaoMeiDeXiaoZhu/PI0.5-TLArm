#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${BASE_DIR}/../../.." && pwd)"

export MODE="${MODE:-smoke}"
export DATASET_ROOT="${DATASET_ROOT:-$ROOT_DIR/data/lerobot_v3/dual_arm_fold_shorts_joint_target_state16_top140_clean_v1}"
export DATASET_REPO_ID="${DATASET_REPO_ID:-local/tcb705_dual_fold_shorts_joint_target_state16_top140_clean_v1}"
export RELATIVE_ACTION_STATS_PATH="${RELATIVE_ACTION_STATS_PATH:-$DATASET_ROOT/meta/relative_action_stats_train_chunk50_exclude_gripper.json}"
export RUN_NAME="${RUN_NAME:-pi05_tcb705_dual_fold_shorts_clean_v1_relative_corrected_${MODE}_$(date +%Y%m%d_%H%M%S)}"
export NORMALIZATION_MAPPING='{"ACTION":"QUANTILES","STATE":"QUANTILES","VISUAL":"IDENTITY"}'
export USE_RELATIVE_ACTIONS=true
export SAMPLE_WEIGHTING_TYPE="${SAMPLE_WEIGHTING_TYPE:-}"
export INDEX_SAMPLING_RANGES_PATH="${INDEX_SAMPLING_RANGES_PATH:-}"

VALIDATION_REPORT="$DATASET_ROOT/meta/clean_v1_validation.json"
TRAIN_EPISODES_PATH="$DATASET_ROOT/meta/train_output_episode_ids.json"
VAL_EPISODES_PATH="$DATASET_ROOT/meta/val_output_episode_ids.json"
for required in \
  "$VALIDATION_REPORT" \
  "$TRAIN_EPISODES_PATH" \
  "$VAL_EPISODES_PATH" \
  "$RELATIVE_ACTION_STATS_PATH"; do
  if [[ ! -f "$required" ]]; then
    echo "Required corrected-relative artifact is missing: $required" >&2
    exit 2
  fi
done

if ! VAL_EPISODES="$({
  VALIDATION_REPORT="$VALIDATION_REPORT" \
  TRAIN_EPISODES_PATH="$TRAIN_EPISODES_PATH" \
  VAL_EPISODES_PATH="$VAL_EPISODES_PATH" \
  RELATIVE_ACTION_STATS_PATH="$RELATIVE_ACTION_STATS_PATH" \
  python3 - <<'PY'
import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


validation_path = Path(os.environ["VALIDATION_REPORT"])
train_path = Path(os.environ["TRAIN_EPISODES_PATH"])
val_path = Path(os.environ["VAL_EPISODES_PATH"])
stats_path = Path(os.environ["RELATIVE_ACTION_STATS_PATH"])
validation = json.loads(validation_path.read_text(encoding="utf-8"))
train = [int(value) for value in json.loads(train_path.read_text(encoding="utf-8"))]
val = [int(value) for value in json.loads(val_path.read_text(encoding="utf-8"))]
stats = json.loads(stats_path.read_text(encoding="utf-8"))

if validation.get("passed") is not True:
    raise SystemExit("clean_v1 validation report did not pass")
if set(train) & set(val):
    raise SystemExit("training/validation episode leakage")
contract = stats.get("contract", {})
if contract.get("use_relative_actions") is not True:
    raise SystemExit("relative stats contract is not enabled")
if contract.get("chunk_size") != 50 or contract.get("exclude_joints") != ["gripper"]:
    raise SystemExit(f"unexpected relative stats contract: {contract}")
split = stats.get("split", {})
if split.get("train_episode_ids") != train or split.get("validation_leakage"):
    raise SystemExit("relative stats training split does not match current clean_v1 split")
source_files = stats.get("source_files", {})
if source_files.get("train_episodes_sha256") != sha256(train_path):
    raise SystemExit("relative stats were built from a different training episode list")
if source_files.get("validation_episodes_sha256") != sha256(val_path):
    raise SystemExit("relative stats were built from a different validation episode list")
print(",".join(str(index) for index in val))
PY
} 2>&1)"; then
  echo "$VAL_EPISODES" >&2
  exit 2
fi
export VAL_EPISODES

echo "clean_v1 corrected-relative training gate passed"
echo "task             = Fold the shorts"
echo "action contract  = joint deltas from current state; dual grippers remain absolute"
echo "normalization    = train-only relative ACTION QUANTILES + original STATE QUANTILES"
echo "limit segments   = retained; no raw actions or frames were deleted"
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
