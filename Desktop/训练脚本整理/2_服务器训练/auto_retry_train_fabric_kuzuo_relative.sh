#!/bin/bash
# 织物TCB705新实验: 普通采集(全流程+错误恢复) + 裤头朝左, relative action(SE3合成),
# 夹爪+旋转loss权重x2, 完全从base模型重新训, 固定GPU4,5
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate lerobot

REPO_ID=local/lz_v3_fabric_final_relative
DATASET_ROOT=/data3/lz_lerobot_data/lerobot_v3_fabric_final_relative
JOB_NAME=pi05_tcb705_normal_kuzuo_relative_0912
OUTPUT_DIR=/data3/umi/outputs/${JOB_NAME}
LOG=/data3/train_retry_fabric_kuzuo_relative.log
RUNLOG=/data3/train_fabric_kuzuo_relative_attempt.log

attempt=0
race_retry_count=0
while true; do
  attempt=$((attempt+1))
  echo "=== [$(date '+%F %T')] 第 ${attempt} 次尝试 ===" | tee -a "$LOG"

  rm -rf "$OUTPUT_DIR"
  : > "$RUNLOG"

  setsid nohup env CUDA_VISIBLE_DEVICES=4,5 LEROBOT_IGNORE_EXISTING_OUTPUT_DIR=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 accelerate launch \
    --multi_gpu \
    --mixed_precision bf16 \
    --num_processes 2 \
    $(which lerobot-train) \
    --dataset.repo_id=${REPO_ID} \
    --dataset.root=${DATASET_ROOT} \
    --policy.type=pi05 \
    --policy.pretrained_path=lerobot/pi05_base \
    --policy.rot_loss_weight=2.0 \
    --policy.gripper_loss_weight=2.0 \
    --output_dir="$OUTPUT_DIR" \
    --job_name=${JOB_NAME} \
    --batch_size=32 \
    --policy.train_expert_only=false \
    --policy.dtype=bfloat16 \
    --policy.use_amp=true \
    --policy.gradient_checkpointing=true \
    --wandb.enable=false \
    --policy.push_to_hub=false \
    --policy.repo_id=local/${JOB_NAME} \
    --steps=50000 \
    --save_freq=10000 \
    --log_freq=100 \
    --seed=1000 \
    --num_workers=8 \
    --tolerance_s=0.001 >> "$RUNLOG" 2>&1 < /dev/null &
  disown
  TRAIN_PID=$!

  start_ts=$(date +%s)
  outcome=""

  while kill -0 "$TRAIN_PID" 2>/dev/null; do
    sleep 10
    elapsed=$(( $(date +%s) - start_ts ))

    if grep -qi "already exists and resume is False" "$RUNLOG"; then
      outcome="race_output_dir"; break
    fi
    if grep -qiE "CUDA error|RuntimeError.*CUDA|CUDA out of memory" "$RUNLOG"; then
      outcome="cuda_error"; break
    fi
    if grep -qiE "Traceback|ChildFailedError" "$RUNLOG" && [ "$elapsed" -gt 15 ]; then
      outcome="other_error"; break
    fi
    if grep -q "Start offline training" "$RUNLOG" && [ "$elapsed" -gt 300 ]; then
      util_sum=0
      idx=0
      for u in $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits); do
        if [ "$idx" = "4" ] || [ "$idx" = "5" ]; then util_sum=$((util_sum + u)); fi
        idx=$((idx+1))
      done
      if [ "$util_sum" -eq 0 ]; then outcome="hung"; break
      else outcome="success"; break
      fi
    fi
    if ! kill -0 "$TRAIN_PID" 2>/dev/null; then
      if grep -qiE "CUDA error|RuntimeError.*CUDA|Traceback|ChildFailedError" "$RUNLOG"; then
        outcome="cuda_error"
      else outcome="exited"; fi
      break
    fi
  done

  if [ "$outcome" = "success" ]; then
    echo "[$(date '+%F %T')] GPU 4,5 利用率>0, 训练正常, 停止自动重试" | tee -a "$LOG"
    break
  fi

  echo "[$(date '+%F %T')] 第 ${attempt} 次尝试判定为: ${outcome:-未知}, 终止本次训练进程" | tee -a "$LOG"
  pkill -9 -f "bin/lerobot-train --dataset.repo_id=${REPO_ID} .*job_name=${JOB_NAME}" 2>/dev/null
  kill -9 "$TRAIN_PID" 2>/dev/null

  if [ "$outcome" = "race_output_dir" ] && [ "$race_retry_count" -lt 5 ]; then
    race_retry_count=$((race_retry_count+1))
    echo "[$(date '+%F %T')] 输出目录竞态, 15s 后立刻重试 (${race_retry_count}/5)" | tee -a "$LOG"
    sleep 15
    continue
  fi
  race_retry_count=0

  now=$(date +%s)
  next_hour=$(( (now / 3600 + 1) * 3600 ))
  wait_sec=$(( next_hour - now ))
  echo "[$(date '+%F %T')] 等待 ${wait_sec}s 到下个整点再重试" | tee -a "$LOG"
  sleep "$wait_sec"
done
