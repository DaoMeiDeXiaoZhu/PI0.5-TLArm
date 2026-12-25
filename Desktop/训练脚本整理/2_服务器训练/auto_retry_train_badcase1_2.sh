#!/bin/bash
# 合并 badcase1+badcase2 后的新训练：只用 GPU 6,7
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate lerobot

REPO_ID=lerobot_exp4_pika_umi_11_30hz_plus_badcase0901_snackfix_plus_badcase1_2
DATA_ROOT=/data3/$REPO_ID
JOB_NAME=pi05_exp4_badcase1_2_0916
OUTPUT_DIR=/data3/pi05_finetune_badcase1_2_0916
LOG=/data3/train_retry_badcase1_2_0916.log
RUNLOG=/data3/train_badcase1_2_0916_attempt.log

attempt=0
race_retry_count=0
while true; do
  attempt=$((attempt+1))
  echo "=== [$(date '+%F %T')] 第 ${attempt} 次尝试 ===" | tee -a "$LOG"

  rm -rf "$OUTPUT_DIR"
  : > "$RUNLOG"

  setsid nohup env CUDA_VISIBLE_DEVICES=6,7 HF_ENDPOINT=https://hf-mirror.com accelerate launch \
    --multi_gpu \
    --mixed_precision bf16 \
    --num_processes 2 \
    $(which lerobot-train) \
    --dataset.repo_id="$REPO_ID" \
    --dataset.root="$DATA_ROOT" \
    --policy.type=pi05 \
    --policy.pretrained_path=lerobot/pi05_base \
    --output_dir="$OUTPUT_DIR" \
    --job_name="$JOB_NAME" \
    --batch_size=32 \
    --policy.train_expert_only=false \
    --policy.dtype=bfloat16 \
    --policy.use_amp=true \
    --policy.gradient_checkpointing=true \
    --wandb.enable=false \
    --policy.push_to_hub=false \
    --policy.repo_id=local/"$JOB_NAME" \
    --steps=50000 \
    --save_freq=10000 \
    --log_freq=100 \
    --tolerance_s=0.001 >> "$RUNLOG" 2>&1 < /dev/null &
  disown
  TRAIN_PID=$!

  start_ts=$(date +%s)
  outcome=""

  while kill -0 "$TRAIN_PID" 2>/dev/null; do
    sleep 10
    elapsed=$(( $(date +%s) - start_ts ))

    if grep -qi "already exists and resume is False" "$RUNLOG"; then
      outcome="race_output_dir"
      break
    fi

    if grep -qiE "CUDA error|RuntimeError.*CUDA|CUDA out of memory" "$RUNLOG"; then
      outcome="cuda_error"
      break
    fi

    if grep -qiE "Traceback|ChildFailedError" "$RUNLOG" && [ "$elapsed" -gt 15 ]; then
      outcome="other_error"
      break
    fi

    if grep -q "Start offline training" "$RUNLOG" && [ "$elapsed" -gt 300 ]; then
      # 只看 GPU 6,7 的利用率(GPU6 上还有别的用户的任务，不看全卡汇总以免误判)
      util_sum=0
      for u in $(nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '$1==6||$1==7{print $2}'); do
        util_sum=$((util_sum + u))
      done
      if [ "$util_sum" -eq 0 ]; then
        outcome="hung"
        break
      else
        outcome="success"
        break
      fi
    fi

    if ! kill -0 "$TRAIN_PID" 2>/dev/null; then
      if grep -qiE "CUDA error|RuntimeError.*CUDA|Traceback|ChildFailedError" "$RUNLOG"; then
        outcome="cuda_error"
      else
        outcome="exited"
      fi
      break
    fi
  done

  if [ "$outcome" = "success" ]; then
    echo "[$(date '+%F %T')] 检测到 GPU6/7 真正在跑（利用率>0），训练正常，停止自动重试" | tee -a "$LOG"
    break
  fi

  echo "[$(date '+%F %T')] 第 ${attempt} 次尝试判定为: ${outcome:-未知}，终止本次训练进程" | tee -a "$LOG"
  pkill -9 -f "bin/lerobot-train --dataset.repo_id=$REPO_ID" 2>/dev/null
  kill -9 "$TRAIN_PID" 2>/dev/null

  if [ "$outcome" = "race_output_dir" ] && [ "$race_retry_count" -lt 5 ]; then
    race_retry_count=$((race_retry_count+1))
    echo "[$(date '+%F %T')] 输出目录竞态，属于瞬时问题，15s 后立刻重试（第 ${race_retry_count}/5 次快速重试，不占用小时配额）" | tee -a "$LOG"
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
