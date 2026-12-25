#!/usr/bin/env bash
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate lerobot
cd /data2/lz_tools

DATASET_ROOT="/data2/lz_lerobot_data/lerobot_v3_eef_quaternion_v2_pi05_224_global_crop_0_140_640_340_organize8"
DATASET_REPO_ID="local/lz_v3_organize8"
OUTPUT_DIR="/data2/umi/outputs/pi05_tcb705_dualarm_cloth_30hz_organize8only_affine_$(date +%Y%m%d_%H%M%S)"
JOB_NAME="pi05_tcb705_dualarm_cloth_30hz_organize8only_affine"
POLICY_REPO_ID="local/pi05_tcb705_dualarm_cloth_30hz_organize8only_affine"
LOG="/data2/lz_tools/train_organize8only_affine_0909.log"
TFS_JSON='{"affine": {"weight": 1.0, "type": "RandomAffine", "kwargs": {"degrees": [-5.0, 5.0], "translate": [0.05, 0.05]}}}'

echo "=== launch at $(date '+%F %T') ===" | tee -a "${LOG}"
echo "OUTPUT_DIR=${OUTPUT_DIR}" | tee -a "${LOG}"
echo "tfs=${TFS_JSON}" | tee -a "${LOG}"

CUDA_VISIBLE_DEVICES=6,7 HF_ENDPOINT=https://hf-mirror.com setsid nohup accelerate launch \
  --multi_gpu --mixed_precision bf16 --num_processes 2 \
  train_lz_lerobot_patched.py \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --dataset.return_uint8=true \
  --dataset.video_backend=torchcodec \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.tfs="${TFS_JSON}" \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --output_dir="${OUTPUT_DIR}" \
  --job_name="${JOB_NAME}" \
  --batch_size=32 \
  --num_workers=8 \
  --policy.train_expert_only=false \
  --policy.freeze_vision_encoder=false \
  --policy.dtype=bfloat16 \
  --policy.use_amp=true \
  --policy.gradient_checkpointing=true \
  --policy.use_relative_actions=false \
  --policy.chunk_size=50 \
  --policy.n_action_steps=50 \
  --wandb.enable=false \
  --policy.push_to_hub=false \
  --policy.repo_id="${POLICY_REPO_ID}" \
  --steps=50000 \
  --save_freq=3000 \
  --log_freq=100 \
  --tolerance_s=0.001 \
  >> "${LOG}" 2>&1 &
disown
PID=$!
echo "started background pid ${PID}" | tee -a "${LOG}"
sleep 3
echo "launcher done, training detached via setsid" | tee -a "${LOG}"
