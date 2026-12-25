#!/bin/bash
# 数据来源: 本地 8 个 today-reviewed 文件夹整合转换而成 (1151 episodes)
# 只改了 dataset.repo_id / dataset.root / output_dir / job_name / policy.repo_id
# 其余参数照抄 ~/桌面/数据处理/数据处理 里记录的原命令
conda activate lerobot
CUDA_VISIBLE_DEVICES=4,5,6,7 HF_ENDPOINT=https://hf-mirror.com accelerate launch \
     --multi_gpu \
     --mixed_precision bf16 \
     --num_processes 4 \
     $(which lerobot-train) \
     --dataset.repo_id=lerobot_reviewed_0806_15hz \
     --dataset.root=/data2/lerobot_reviewed_0806_15hz \
     --policy.type=pi05 \
     --policy.pretrained_path=lerobot/pi05_base \
     --output_dir=/data2/umi/outputs/pi05_finetune_0806_reviewed \
     --job_name=pi05_so101_reviewed_0806 \
     --batch_size=32 \
     --policy.train_expert_only=false \
     --policy.dtype=bfloat16 \
     --policy.use_amp=true \
     --policy.gradient_checkpointing=true \
     --wandb.enable=false \
     --policy.push_to_hub=false \
     --policy.repo_id=local/pi05_so101_reviewed_0806 \
     --steps=50000 \
     --save_freq=10000 \
     --log_freq=100 \
     --tolerance_s=0.001
