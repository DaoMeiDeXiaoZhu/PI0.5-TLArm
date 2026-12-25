#!/usr/bin/env bash
set -euo pipefail

# PI0.5/PI05 LoRA training entry for the UMI dual-arm fold-clothes dataset.
# It keeps the single-arm training launcher logic, but accepts the dual-arm
# joint-target contract:
#   observation.state: 16 = left7 + left_gripper + right7 + right_gripper
#   action:            16 = next-frame dual-arm joint target

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${BASE_DIR}/../../.." && pwd)"
CONDA_SH="${CONDA_SH:-/home/ubuntu/miniconda3/etc/profile.d/conda.sh}"
LEROBOT_SRC="$ROOT_DIR/code/lerobot/src"
PI05_DEFAULT_NORMALIZATION_MAPPING='{"ACTION":"QUANTILES","STATE":"QUANTILES","VISUAL":"IDENTITY"}'

DATASET_ROOT_DEFAULT="$ROOT_DIR/data/lerobot_v3/dual_arm_fold_clothes_joint_target_state16"
DATASET_REPO_ID_DEFAULT="local/tcb705_dual_fold_clothes_joint_target_state16"
POLICY_PATH_DEFAULT="$ROOT_DIR/cache/huggingface/pi05_base_tcb705_dual_local"
OUTPUT_BASE_DEFAULT="$ROOT_DIR/outputs/lerobot"
HF_HOME_DEFAULT="$ROOT_DIR/cache/huggingface"
HF_LEROBOT_HOME_DEFAULT="$ROOT_DIR/data/lerobot_v3"
HF_DATASETS_CACHE_DEFAULT="$ROOT_DIR/cache/huggingface/datasets"

MODE="${MODE:-smoke}"              # smoke | formal_test | full
DATASET_ROOT="${DATASET_ROOT:-$DATASET_ROOT_DEFAULT}"
DATASET_REPO_ID="${DATASET_REPO_ID:-$DATASET_REPO_ID_DEFAULT}"
POLICY_PATH="${POLICY_PATH:-$POLICY_PATH_DEFAULT}"
OUTPUT_BASE="${OUTPUT_BASE:-$OUTPUT_BASE_DEFAULT}"
USE_WANDB="${USE_WANDB:-false}"
WANDB_PROJECT="${WANDB_PROJECT:-pi05_tcb705_dual_fold_clothes}"
SAVE_CHECKPOINT="${SAVE_CHECKPOINT:-true}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
RESUME="${RESUME:-false}"
RESUME_STEPS="${RESUME_STEPS:-}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"

case "$MODE" in
  smoke)
    STEPS_DEFAULT=20
    BATCH_SIZE_DEFAULT=1
    LOG_FREQ_DEFAULT=1
    SAVE_FREQ_DEFAULT=10
    ;;
  formal_test)
    STEPS_DEFAULT=1000
    BATCH_SIZE_DEFAULT=1
    LOG_FREQ_DEFAULT=10
    SAVE_FREQ_DEFAULT=100
    ;;
  full)
    STEPS_DEFAULT=100000
    BATCH_SIZE_DEFAULT=2
    LOG_FREQ_DEFAULT=10
    SAVE_FREQ_DEFAULT=5000
    ;;
  *)
    echo "Unsupported MODE: $MODE"
    echo "Use MODE=smoke, MODE=formal_test or MODE=full"
    exit 1
    ;;
esac

STEPS="${STEPS:-$STEPS_DEFAULT}"
BATCH_SIZE="${BATCH_SIZE:-$BATCH_SIZE_DEFAULT}"
LOG_FREQ="${LOG_FREQ:-$LOG_FREQ_DEFAULT}"
SAVE_FREQ="${SAVE_FREQ:-$SAVE_FREQ_DEFAULT}"
NUM_WORKERS="${NUM_WORKERS:-0}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
PERSISTENT_WORKERS="${PERSISTENT_WORKERS:-false}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-false}"
PEFT_R="${PEFT_R:-16}"
PEFT_ALPHA="${PEFT_ALPHA:-32}"
PEFT_TARGET_MODULES="${PEFT_TARGET_MODULES:-}"
POLICY_LR="${POLICY_LR:-2.5e-5}"
SCHEDULER_DECAY_LR="${SCHEDULER_DECAY_LR:-2.5e-6}"
N_OBS_STEPS="${N_OBS_STEPS:-1}"
OBS_STEP_STRIDE="${OBS_STEP_STRIDE:-1}"
CHUNK_SIZE="${CHUNK_SIZE:-50}"
N_ACTION_STEPS="${N_ACTION_STEPS:-50}"
# PI05 currently accepts one gripper index only. With weight=1.0 this does not
# change the loss; keep index valid and avoid left-only weighting for dual arms.
GRIPPER_ACTION_INDEX="${GRIPPER_ACTION_INDEX:-15}"
GRIPPER_LOSS_WEIGHT="${GRIPPER_LOSS_WEIGHT:-1.0}"
USE_RELATIVE_ACTIONS="${USE_RELATIVE_ACTIONS:-false}"
RELATIVE_ACTION_STATS_PATH="${RELATIVE_ACTION_STATS_PATH:-}"
DATASET_EPISODES="${DATASET_EPISODES:-}"
VAL_EPISODES="${VAL_EPISODES:-}"
NORMALIZATION_MAPPING="${NORMALIZATION_MAPPING:-$PI05_DEFAULT_NORMALIZATION_MAPPING}"
SAMPLE_WEIGHTING_TYPE="${SAMPLE_WEIGHTING_TYPE:-}"
INDEX_BOOST_RANGES_PATH="${INDEX_BOOST_RANGES_PATH:-}"
INDEX_BOOST_FACTOR="${INDEX_BOOST_FACTOR:-4.0}"
ACTION_DIM_BOOST_INDICES="${ACTION_DIM_BOOST_INDICES:-}"
INDEX_SAMPLING_RANGES_PATH="${INDEX_SAMPLING_RANGES_PATH:-}"
INDEX_SAMPLING_TARGET_FRACTION="${INDEX_SAMPLING_TARGET_FRACTION:-}"

if (( N_OBS_STEPS < 1 || OBS_STEP_STRIDE < 1 )); then
  echo "N_OBS_STEPS and OBS_STEP_STRIDE must both be positive."
  exit 2
fi
if (( N_ACTION_STEPS > CHUNK_SIZE )); then
  echo "N_ACTION_STEPS ($N_ACTION_STEPS) cannot exceed CHUNK_SIZE ($CHUNK_SIZE)."
  exit 2
fi
if [[ -n "$DATASET_EPISODES" && -n "$VAL_EPISODES" ]]; then
  echo "Set only one of DATASET_EPISODES (JSON list) or VAL_EPISODES (comma list)."
  exit 2
fi
if [[ -n "$SAMPLE_WEIGHTING_TYPE" && -n "$INDEX_SAMPLING_RANGES_PATH" ]]; then
  echo "SAMPLE_WEIGHTING_TYPE and INDEX_SAMPLING_RANGES_PATH cannot be enabled together."
  exit 2
fi
if [[ "$RESUME" != "true" && "$USE_RELATIVE_ACTIONS" == "true" ]]; then
  if [[ -z "$RELATIVE_ACTION_STATS_PATH" ]]; then
    echo "RELATIVE_ACTION_STATS_PATH is required when USE_RELATIVE_ACTIONS=true."
    exit 2
  fi
  if [[ ! -f "$RELATIVE_ACTION_STATS_PATH" ]]; then
    echo "Relative action stats file not found: $RELATIVE_ACTION_STATS_PATH"
    exit 2
  fi
elif [[ "$RESUME" != "true" && -n "$RELATIVE_ACTION_STATS_PATH" ]]; then
  echo "RELATIVE_ACTION_STATS_PATH requires USE_RELATIVE_ACTIONS=true."
  exit 2
fi
if [[ -n "$INDEX_SAMPLING_RANGES_PATH" ]]; then
  if [[ ! -f "$INDEX_SAMPLING_RANGES_PATH" ]]; then
    echo "INDEX_SAMPLING_RANGES_PATH not found: $INDEX_SAMPLING_RANGES_PATH"
    exit 2
  fi
  if [[ -z "$INDEX_SAMPLING_TARGET_FRACTION" ]]; then
    echo "INDEX_SAMPLING_TARGET_FRACTION is required when index sampling is enabled."
    exit 2
  fi
  INDEX_SAMPLING_TARGET_FRACTION_RAW="$INDEX_SAMPLING_TARGET_FRACTION" python - <<'PY'
import os

value = float(os.environ["INDEX_SAMPLING_TARGET_FRACTION_RAW"])
if not 0.0 < value < 1.0:
    raise SystemExit(f"INDEX_SAMPLING_TARGET_FRACTION must be between 0 and 1, got {value}")
PY
fi

NORMALIZATION_MAPPING="$(
NORMALIZATION_MAPPING_RAW="$NORMALIZATION_MAPPING" python - <<'PY'
import json
import os
import sys

raw = os.environ["NORMALIZATION_MAPPING_RAW"]
try:
    parsed = json.loads(raw)
except json.JSONDecodeError as exc:
    print(f"Invalid NORMALIZATION_MAPPING JSON: {raw!r}", file=sys.stderr)
    raise SystemExit(2) from exc
missing = {"ACTION", "STATE", "VISUAL"} - set(parsed)
if missing:
    raise SystemExit(f"NORMALIZATION_MAPPING missing keys: {sorted(missing)}")
print(json.dumps(parsed, separators=(",", ":")))
PY
)"

if [[ ! -f "$CONDA_SH" ]]; then
  echo "conda init script not found: $CONDA_SH"
  exit 1
fi
if [[ ! -d "$LEROBOT_SRC" ]]; then
  echo "LeRobot src not found: $LEROBOT_SRC"
  exit 1
fi
if [[ "$RESUME" != "true" ]]; then
  if [[ ! -d "$DATASET_ROOT/meta" ]]; then
    echo "Dataset root missing meta/: $DATASET_ROOT"
    echo "Convert HDF5 first with convert_to_lerobot_v3_joint_delta.py."
    exit 1
  fi
  if [[ ! -f "$POLICY_PATH/config.json" ]] || {
    [[ ! -f "$POLICY_PATH/model.safetensors" ]] &&
    [[ ! -f "$POLICY_PATH/adapter_model.safetensors" || ! -f "$POLICY_PATH/adapter_config.json" ]]
  }; then
    echo "PI0.5 policy or LoRA adapter is incomplete: $POLICY_PATH"
    exit 1
  fi

  DATASET_INFO="$DATASET_ROOT/meta/info.json" GRIPPER_ACTION_INDEX="$GRIPPER_ACTION_INDEX" python - <<'PY'
import json
import os

with open(os.environ["DATASET_INFO"], encoding="utf-8") as handle:
    info = json.load(handle)
features = info["features"]
state_shape = features.get("observation.state", {}).get("shape")
action_shape = features.get("action", {}).get("shape")
debug_joints_shape = features.get("debug.joints_rad", {}).get("shape")
if state_shape != [16] or action_shape != [16] or debug_joints_shape != [14]:
    raise SystemExit(
        "Unsupported dual-arm dataset contract: "
        f"observation.state={state_shape}, action={action_shape}, "
        f"debug.joints_rad={debug_joints_shape}; expected [16], [16], [14]"
    )
image_keys = sorted(key for key in features if key.startswith("observation.images."))
if not image_keys:
    raise SystemExit("Dataset has no observation.images.* features")
gripper_index = int(os.environ["GRIPPER_ACTION_INDEX"])
if not 0 <= gripper_index < 16:
    raise SystemExit(f"GRIPPER_ACTION_INDEX={gripper_index} out of range for action shape [16]")
print("Training dataset contract: dual_arm_joint_target_state16_action16")
print("Image features:", ", ".join(image_keys))
print("Total episodes:", info.get("total_episodes"))
PY

  if [[ -n "$VAL_EPISODES" ]]; then
    DATASET_EPISODES="$(
    DATASET_INFO="$DATASET_ROOT/meta/info.json" VAL_EPISODES_RAW="$VAL_EPISODES" python - <<'PY'
import json
import os

with open(os.environ["DATASET_INFO"], encoding="utf-8") as handle:
    total = int(json.load(handle)["total_episodes"])
validation = {
    int(value.strip())
    for value in os.environ["VAL_EPISODES_RAW"].split(",")
    if value.strip()
}
invalid = sorted(index for index in validation if index < 0 or index >= total)
if invalid:
    raise SystemExit(f"Validation episode indices out of range 0..{total - 1}: {invalid}")
training = [index for index in range(total) if index not in validation]
if not training:
    raise SystemExit("Validation split leaves no training episodes")
print(json.dumps(training, separators=(",", ":")))
PY
    )"
  fi
fi

mkdir -p "$OUTPUT_BASE" "$HF_HOME_DEFAULT" "$HF_DATASETS_CACHE_DEFAULT"

set +u
source "$CONDA_SH"
conda activate lerobot_pi05
set -u

export PYTHONPATH="$LEROBOT_SRC:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$HF_HOME_DEFAULT}"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$HF_LEROBOT_HOME_DEFAULT}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_DATASETS_CACHE_DEFAULT}"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES

DEVICE_AND_DTYPE="$(
python - <<'PY'
import torch
if torch.cuda.is_available():
    print("cuda bfloat16")
else:
    print("cpu float32")
PY
)"
DEVICE="$(awk '{print $1}' <<<"$DEVICE_AND_DTYPE")"
DTYPE="$(awk '{print $2}' <<<"$DEVICE_AND_DTYPE")"

RUN_NAME="${RUN_NAME:-pi05_tcb705_dual_fold_clothes_state16_30hz_${MODE}_$(date +%Y%m%d_%H%M%S)}"
RUN_OUTPUT="${RUN_OUTPUT:-$OUTPUT_BASE/$RUN_NAME}"
RESUME_CONFIG="${RESUME_CONFIG:-$RUN_OUTPUT/checkpoints/last/pretrained_model/train_config.json}"
if [[ "$RESUME" == "true" ]]; then
  if [[ ! -f "$RESUME_CONFIG" ]]; then
    echo "Resume config not found: $RESUME_CONFIG"
    echo "Set RUN_OUTPUT to an existing run directory, or set RESUME_CONFIG explicitly."
    exit 1
  fi
  if [[ -n "$RESUME_STEPS" ]]; then
    if [[ ! "$RESUME_STEPS" =~ ^[0-9]+$ ]] || (( RESUME_STEPS < 1 )); then
      echo "RESUME_STEPS must be a positive integer: $RESUME_STEPS"
      exit 2
    fi
    RESUME_STATE="$(dirname "$RESUME_CONFIG")/../training_state/training_step.json"
    if [[ ! -f "$RESUME_STATE" ]]; then
      echo "Resume training state not found: $RESUME_STATE"
      exit 1
    fi
    RESUME_CURRENT_STEP="$(
      RESUME_STATE="$RESUME_STATE" python - <<'PY'
import json
import os

with open(os.environ["RESUME_STATE"], encoding="utf-8") as handle:
    print(int(json.load(handle)["step"]))
PY
    )"
    if (( RESUME_STEPS <= RESUME_CURRENT_STEP )); then
      echo "RESUME_STEPS ($RESUME_STEPS) must be greater than the checkpoint step ($RESUME_CURRENT_STEP)."
      exit 2
    fi
    STEPS="$RESUME_STEPS"
  fi
elif [[ -e "$RUN_OUTPUT" ]]; then
  echo "Output directory already exists: $RUN_OUTPUT"
  exit 1
fi

DISPLAY_MODE="$MODE"
DISPLAY_BATCH_SIZE="$BATCH_SIZE"
if [[ "$RESUME" == "true" ]]; then
  DISPLAY_MODE="resume"
  DISPLAY_BATCH_SIZE="$(
    RESUME_CONFIG="$RESUME_CONFIG" python - <<'PY'
import json
import os

with open(os.environ["RESUME_CONFIG"], encoding="utf-8") as handle:
    print(int(json.load(handle)["batch_size"]))
PY
  )"
fi

echo "========================================================================"
echo "PI0.5 dual-arm fold-clothes LoRA training"
echo "ROOT_DIR        = $ROOT_DIR"
echo "MODE            = $DISPLAY_MODE"
echo "DATASET_ROOT    = $DATASET_ROOT"
echo "DATASET_REPO_ID = $DATASET_REPO_ID"
echo "POLICY_PATH     = $POLICY_PATH"
echo "RUN_OUTPUT      = $RUN_OUTPUT"
echo "RESUME          = $RESUME"
if [[ "$RESUME" == "true" ]]; then
  echo "RESUME_CONFIG   = $RESUME_CONFIG"
  if [[ -n "$RESUME_STEPS" ]]; then
    echo "RESUME_FROM     = $RESUME_CURRENT_STEP"
    echo "RESUME_TO       = $RESUME_STEPS"
  fi
fi
echo "DEVICE/DTYPE    = $DEVICE / $DTYPE"
echo "STEPS           = $STEPS"
echo "BATCH_SIZE      = $DISPLAY_BATCH_SIZE"
echo "N_OBS_STEPS     = $N_OBS_STEPS"
echo "CHUNK_SIZE      = $CHUNK_SIZE"
echo "N_ACTION_STEPS  = $N_ACTION_STEPS"
echo "GRIPPER_INDEX   = $GRIPPER_ACTION_INDEX"
echo "GRIPPER_LOSS_WT = $GRIPPER_LOSS_WEIGHT"
echo "REL_ACTIONS     = $USE_RELATIVE_ACTIONS"
if [[ -n "$RELATIVE_ACTION_STATS_PATH" ]]; then
  echo "REL_ACTION_STATS= $RELATIVE_ACTION_STATS_PATH"
fi
echo "NORM_MAPPING    = $NORMALIZATION_MAPPING"
if [[ -n "$SAMPLE_WEIGHTING_TYPE" ]]; then
  echo "SAMPLE_WEIGHT   = $SAMPLE_WEIGHTING_TYPE"
  if [[ "$SAMPLE_WEIGHTING_TYPE" == "index_boost" ]]; then
    echo "BOOST_RANGES    = $INDEX_BOOST_RANGES_PATH"
    echo "BOOST_FACTOR    = $INDEX_BOOST_FACTOR"
  elif [[ "$SAMPLE_WEIGHTING_TYPE" == "index_dimension_boost" ]]; then
    echo "BOOST_RANGES    = $INDEX_BOOST_RANGES_PATH"
    echo "BOOST_FACTOR    = $INDEX_BOOST_FACTOR"
    echo "BOOST_DIMS      = $ACTION_DIM_BOOST_INDICES"
  fi
fi
if [[ -n "$INDEX_SAMPLING_RANGES_PATH" ]]; then
  echo "INDEX_SAMPLING  = enabled"
  echo "SAMPLING_RANGES = $INDEX_SAMPLING_RANGES_PATH"
  echo "SAMPLING_TARGET = $INDEX_SAMPLING_TARGET_FRACTION"
fi
if [[ -n "$DATASET_EPISODES" ]]; then
  echo "TRAIN_EPISODES  = $DATASET_EPISODES"
else
  echo "TRAIN_EPISODES  = <all episodes>"
fi
echo "========================================================================"

if [[ "$PREFLIGHT_ONLY" == "true" ]]; then
  echo "Preflight passed; stopping before lerobot-train."
  exit 0
fi

if [[ "$RESUME" == "true" ]]; then
  TRAIN_ARGS=(
    --config_path="$RESUME_CONFIG"
    --resume=true
    --output_dir="$RUN_OUTPUT"
    --job_name="$RUN_NAME"
  )
  if [[ -n "$RESUME_STEPS" ]]; then
    TRAIN_ARGS+=(--steps="$RESUME_STEPS")
  fi
else
  TRAIN_ARGS=(
    --dataset.repo_id="$DATASET_REPO_ID"
    --dataset.root="$DATASET_ROOT"
    --policy.path="$POLICY_PATH"
    --policy.device="$DEVICE"
    --policy.dtype="$DTYPE"
    --policy.normalization_mapping="$NORMALIZATION_MAPPING"
    --policy.n_obs_steps="$N_OBS_STEPS"
    --policy.obs_step_stride="$OBS_STEP_STRIDE"
    --policy.chunk_size="$CHUNK_SIZE"
    --policy.n_action_steps="$N_ACTION_STEPS"
    --policy.gripper_action_index="$GRIPPER_ACTION_INDEX"
    --policy.gripper_loss_weight="$GRIPPER_LOSS_WEIGHT"
    --policy.use_relative_actions="$USE_RELATIVE_ACTIONS"
    --policy.optimizer_lr="$POLICY_LR"
    --policy.scheduler_decay_lr="$SCHEDULER_DECAY_LR"
    --policy.gradient_checkpointing="$GRADIENT_CHECKPOINTING"
    --policy.compile_model=false
    --policy.push_to_hub=false
    --output_dir="$RUN_OUTPUT"
    --job_name="$RUN_NAME"
    --wandb.enable="$USE_WANDB"
    --wandb.project="$WANDB_PROJECT"
    --save_checkpoint="$SAVE_CHECKPOINT"
    --save_freq="$SAVE_FREQ"
    --log_freq="$LOG_FREQ"
    --eval_freq=0
    --steps="$STEPS"
    --batch_size="$BATCH_SIZE"
    --num_workers="$NUM_WORKERS"
    --prefetch_factor="$PREFETCH_FACTOR"
    --persistent_workers="$PERSISTENT_WORKERS"
    --peft.method_type=LORA
    --peft.r="$PEFT_R"
    --peft.lora_alpha="$PEFT_ALPHA"
  )

  if [[ -n "$DATASET_EPISODES" ]]; then
    TRAIN_ARGS+=(--dataset.episodes="$DATASET_EPISODES")
  fi
  if [[ -n "$RELATIVE_ACTION_STATS_PATH" ]]; then
    TRAIN_ARGS+=(--relative_action_stats_path="$RELATIVE_ACTION_STATS_PATH")
  fi
  if [[ -n "$PEFT_TARGET_MODULES" ]]; then
    TRAIN_ARGS+=(--peft.target_modules="$PEFT_TARGET_MODULES")
  fi
fi

if [[ -n "$SAMPLE_WEIGHTING_TYPE" ]]; then
  TRAIN_ARGS+=(--sample_weighting.type="$SAMPLE_WEIGHTING_TYPE")
  if [[ "$SAMPLE_WEIGHTING_TYPE" == "index_boost" || "$SAMPLE_WEIGHTING_TYPE" == "index_dimension_boost" ]]; then
    if [[ ! -f "$INDEX_BOOST_RANGES_PATH" ]]; then
      echo "INDEX_BOOST_RANGES_PATH not found: $INDEX_BOOST_RANGES_PATH"
      exit 2
    fi
    TRAIN_ARGS+=(
      --sample_weighting.ranges_path="$INDEX_BOOST_RANGES_PATH"
      --sample_weighting.boost="$INDEX_BOOST_FACTOR"
    )
    if [[ "$SAMPLE_WEIGHTING_TYPE" == "index_dimension_boost" ]]; then
      if [[ -z "$ACTION_DIM_BOOST_INDICES" ]]; then
        echo "ACTION_DIM_BOOST_INDICES is required for index_dimension_boost."
        exit 2
      fi
      TRAIN_ARGS+=(--sample_weighting.action_indices="$ACTION_DIM_BOOST_INDICES")
    fi
  fi
fi

if [[ -n "$INDEX_SAMPLING_RANGES_PATH" ]]; then
  TRAIN_ARGS+=(
    --index_sampling.ranges_path="$INDEX_SAMPLING_RANGES_PATH"
    --index_sampling.target_fraction="$INDEX_SAMPLING_TARGET_FRACTION"
    --index_sampling.index_key=index
    --index_sampling.replacement=true
  )
fi

lerobot-train "${TRAIN_ARGS[@]}"
