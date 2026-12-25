#!/usr/bin/env bash
set -euo pipefail

# 新工程自有 PI0.5/PI05 LoRA 训练入口。
# 所有默认路径都指向 /home/ubuntu/lz/tcb_pi05_pipeline。

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONDA_SH="/home/ubuntu/miniconda3/etc/profile.d/conda.sh"
LEROBOT_SRC="$ROOT_DIR/code/lerobot/src"
PI05_DEFAULT_NORMALIZATION_MAPPING='{"ACTION":"QUANTILES","STATE":"QUANTILES","VISUAL":"IDENTITY"}'

DATASET_ROOT_DEFAULT="$ROOT_DIR/data/lerobot_v3/single_arm_joint_target_state8_smooth_gripper"
DATASET_REPO_ID_DEFAULT="local/tcb710_hdf5_joint_target_dual_d435_30hz_state8_smooth_gripper"
POLICY_PATH_DEFAULT="$ROOT_DIR/cache/huggingface/pi05_base_tcb710_local"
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
WANDB_PROJECT="${WANDB_PROJECT:-pi05_tcb710}"
SAVE_CHECKPOINT="${SAVE_CHECKPOINT:-true}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

case "$MODE" in
  smoke)
    STEPS_DEFAULT=20
    BATCH_SIZE_DEFAULT=1
    LOG_FREQ_DEFAULT=1
    SAVE_FREQ_DEFAULT=10
    POLICY_LR_DEFAULT="2.5e-5"
    SCHEDULER_DECAY_LR_DEFAULT="2.5e-6"
    ;;
  formal_test|full)
    STEPS_DEFAULT=1000
    BATCH_SIZE_DEFAULT=1
    LOG_FREQ_DEFAULT=10
    SAVE_FREQ_DEFAULT=100
    POLICY_LR_DEFAULT="2.5e-5"
    SCHEDULER_DECAY_LR_DEFAULT="2.5e-6"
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
POLICY_LR="${POLICY_LR:-$POLICY_LR_DEFAULT}"
SCHEDULER_DECAY_LR="${SCHEDULER_DECAY_LR:-$SCHEDULER_DECAY_LR_DEFAULT}"
N_OBS_STEPS="${N_OBS_STEPS:-1}"
OBS_STEP_STRIDE="${OBS_STEP_STRIDE:-1}"
CHUNK_SIZE="${CHUNK_SIZE:-50}"
N_ACTION_STEPS="${N_ACTION_STEPS:-50}"
GRIPPER_ACTION_INDEX="${GRIPPER_ACTION_INDEX:-7}"
GRIPPER_LOSS_WEIGHT="${GRIPPER_LOSS_WEIGHT:-1.0}"
DATASET_EPISODES="${DATASET_EPISODES:-}"
VAL_EPISODES="${VAL_EPISODES:-}"
HELD_OUT_EPISODES="${HELD_OUT_EPISODES:-}"
NORMALIZATION_MAPPING="${NORMALIZATION_MAPPING:-$PI05_DEFAULT_NORMALIZATION_MAPPING}"

if (( N_OBS_STEPS < 1 || OBS_STEP_STRIDE < 1 )); then
  echo "N_OBS_STEPS and OBS_STEP_STRIDE must both be positive."
  exit 2
fi

if (( N_ACTION_STEPS > CHUNK_SIZE )); then
  echo "N_ACTION_STEPS ($N_ACTION_STEPS) cannot exceed CHUNK_SIZE ($CHUNK_SIZE)."
  exit 2
fi

if (( GRIPPER_ACTION_INDEX < 0 )); then
  echo "GRIPPER_ACTION_INDEX must be non-negative for this dataset."
  exit 2
fi

GRIPPER_LOSS_WEIGHT="$(
GRIPPER_LOSS_WEIGHT_RAW="$GRIPPER_LOSS_WEIGHT" python - <<'PY'
import os

value = float(os.environ["GRIPPER_LOSS_WEIGHT_RAW"])
if value <= 0:
    raise SystemExit("GRIPPER_LOSS_WEIGHT must be positive")
print(value)
PY
)"

if [[ -n "$DATASET_EPISODES" && -n "$VAL_EPISODES" ]]; then
  echo "Set only one of DATASET_EPISODES (JSON list) or VAL_EPISODES (comma list)."
  exit 2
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
    expected = '{"ACTION":"QUANTILES","STATE":"QUANTILES","VISUAL":"IDENTITY"}'
    print(
        "Invalid NORMALIZATION_MAPPING JSON. Use exactly: "
        f"'{expected}'",
        file=sys.stderr,
    )
    print(f"Got: {raw!r}", file=sys.stderr)
    raise SystemExit(2) from exc

if not isinstance(parsed, dict):
    print("NORMALIZATION_MAPPING must decode to a JSON object/dict.", file=sys.stderr)
    print(f"Got: {raw!r}", file=sys.stderr)
    raise SystemExit(2)

required = {"ACTION", "STATE", "VISUAL"}
missing = sorted(required - set(parsed))
if missing:
    print(f"NORMALIZATION_MAPPING is missing keys: {missing}", file=sys.stderr)
    print(f"Got: {raw!r}", file=sys.stderr)
    raise SystemExit(2)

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

if [[ ! -d "$DATASET_ROOT/meta" ]]; then
  echo "Dataset root missing meta/: $DATASET_ROOT"
  exit 1
fi

DATASET_INFO="$DATASET_ROOT/meta/info.json" GRIPPER_ACTION_INDEX="$GRIPPER_ACTION_INDEX" python - <<'PY'
import json
import os

with open(os.environ["DATASET_INFO"], encoding="utf-8") as handle:
    features = json.load(handle)["features"]
state = features.get("observation.state") or {}
action = features.get("action") or {}
joint_target_joints = features.get("debug.joints_rad") or {}
eef_joints = features.get("debug.joints_deg") or {}
state_shape = state.get("shape")
action_shape = action.get("shape")
if state_shape == [8] and action_shape == [8] and joint_target_joints.get("shape") == [7]:
    contract = "joint_target_state8_action8"
elif state_shape == [10] and action_shape == [7] and eef_joints.get("shape") == [7]:
    contract = "eef_delta_state10_action7"
else:
    raise SystemExit(
        "Unsupported training dataset contract: "
        f"observation.state={state_shape}, action={action_shape}, "
        f"debug.joints_rad={joint_target_joints.get('shape')}, "
        f"debug.joints_deg={eef_joints.get('shape')}"
    )
gripper_index = int(os.environ["GRIPPER_ACTION_INDEX"])
if gripper_index >= int(action_shape[0]):
    raise SystemExit(f"GRIPPER_ACTION_INDEX={gripper_index} out of range for action shape {action_shape}")
print(f"Training dataset contract: {contract}")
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

if [[ ! -f "$POLICY_PATH/config.json" ]]; then
  echo "Policy config not found: $POLICY_PATH/config.json"
  exit 1
fi

if [[ ! -f "$POLICY_PATH/model.safetensors" ]]; then
  echo "Policy weights not found: $POLICY_PATH/model.safetensors"
  exit 1
fi

mkdir -p "$OUTPUT_BASE" "$HF_HOME_DEFAULT" "$HF_DATASETS_CACHE_DEFAULT"

source "$CONDA_SH"
conda activate lerobot_pi05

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

if [[ "$DEVICE" == "cpu" ]]; then
  echo "WARNING: CUDA is not available in this environment."
  echo "pi0.5/pi05 smoke train on CPU will be extremely slow."
fi

RUN_NAME="${RUN_NAME:-pi05_tcb710_joint_target_state8_30hz_${MODE}_$(date +%Y%m%d_%H%M%S)}"
RUN_OUTPUT="${RUN_OUTPUT:-$OUTPUT_BASE/$RUN_NAME}"

if [[ -e "$RUN_OUTPUT" ]]; then
  echo "Output directory already exists: $RUN_OUTPUT"
  echo "Set RUN_NAME or RUN_OUTPUT to a new path."
  exit 1
fi

echo "========================================================================"
echo "pi0.5/pi05 fine-tune launcher for TCB710 dataset"
echo "========================================================================"
echo "ROOT_DIR          = $ROOT_DIR"
echo "LEROBOT_SRC       = $LEROBOT_SRC"
echo "MODE              = $MODE"
echo "DATASET_ROOT      = $DATASET_ROOT"
echo "DATASET_REPO_ID   = $DATASET_REPO_ID"
echo "POLICY_PATH       = $POLICY_PATH"
echo "RUN_OUTPUT        = $RUN_OUTPUT"
echo "DEVICE            = $DEVICE"
echo "DTYPE             = $DTYPE"
echo "STEPS             = $STEPS"
echo "BATCH_SIZE        = $BATCH_SIZE"
echo "NUM_WORKERS       = $NUM_WORKERS"
echo "GRAD_CHECKPOINT   = $GRADIENT_CHECKPOINTING"
echo "PEFT_R            = $PEFT_R"
echo "PEFT_ALPHA        = $PEFT_ALPHA"
if [[ -n "$PEFT_TARGET_MODULES" ]]; then
  echo "PEFT_TARGETS      = $PEFT_TARGET_MODULES"
else
  echo "PEFT_TARGETS      = <policy default>"
fi
echo "POLICY_LR         = $POLICY_LR"
echo "SCHED_DECAY_LR    = $SCHEDULER_DECAY_LR"
echo "N_OBS_STEPS       = $N_OBS_STEPS"
echo "OBS_STEP_STRIDE   = $OBS_STEP_STRIDE dataset frames"
echo "CHUNK_SIZE        = $CHUNK_SIZE"
echo "N_ACTION_STEPS    = $N_ACTION_STEPS"
echo "GRIPPER_INDEX     = $GRIPPER_ACTION_INDEX"
echo "GRIPPER_LOSS_WT   = $GRIPPER_LOSS_WEIGHT"
if [[ -n "$DATASET_EPISODES" ]]; then
  echo "TRAIN_EPISODES    = $DATASET_EPISODES"
  if [[ -n "$HELD_OUT_EPISODES" ]]; then
    echo "HELD_OUT_EPISODES = $HELD_OUT_EPISODES"
  fi
else
  echo "TRAIN_EPISODES    = <all episodes>"
fi
echo "NORM_MAPPING      = $NORMALIZATION_MAPPING"
echo "========================================================================"
echo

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
  --policy.use_relative_actions=false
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

if [[ -n "$PEFT_TARGET_MODULES" ]]; then
  TRAIN_ARGS+=(--peft.target_modules="$PEFT_TARGET_MODULES")
fi

lerobot-train "${TRAIN_ARGS[@]}"
