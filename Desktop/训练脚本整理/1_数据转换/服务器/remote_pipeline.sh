#!/bin/bash
# 服务器端: 下载三个中转文件 -> 解压 -> patch黑裤子prompt -> 转换0902/蓝裤子(delta action)
# -> 合并四个数据集 -> 用auto-retry模式启动训练(GPU4,5)
set -u
SRV_BP=/home/shujn/bin/BaiduPCS-Go
STAGE=/data3/fabric_kuzuo_staging
LOG=/data3/fabric_pipeline.log
mkdir -p "$STAGE"
echo "=== [$(date)] pipeline开始 ===" >> "$LOG"

download_one() {
  local fname=$1
  while true; do
    if [ -f "$STAGE/$fname" ]; then
      # 已存在就先跳过重下(rsync策略在上传时保证内容一致, 这里假设下过一次就够,
      # 如果需要强制重下, 手动删掉重跑)
      break
    fi
    OUT=$("$SRV_BP" download --saveto "$STAGE" "/training_data_relay/$fname" 2>&1)
    echo "$OUT" >> "$LOG"
    echo "$OUT" | grep -q "下载完成" && break
    sleep 30
  done
}

echo "[$(date)] 下载三个文件..." >> "$LOG"
download_one kuzuo_0902_filtered.tar
download_one kuzuo_blue_filtered.tar
download_one kuzuo_black_converted.tar
echo "[$(date)] 下载完成" >> "$LOG"

echo "[$(date)] 校验tar完整性..." >> "$LOG"
for f in kuzuo_0902_filtered.tar kuzuo_blue_filtered.tar kuzuo_black_converted.tar; do
  if ! tar -tf "$STAGE/$f" > /dev/null 2>&1; then
    echo "[$(date)] 错误: $f 校验失败, 中止pipeline" >> "$LOG"
    exit 1
  fi
done
echo "[$(date)] 三个tar都校验通过" >> "$LOG"

echo "[$(date)] 解压..." >> "$LOG"
mkdir -p /xndatab/lz_hdf5_data/shucai
tar -xf "$STAGE/kuzuo_0902_filtered.tar" -C /xndatab/lz_hdf5_data/shucai/
tar -xf "$STAGE/kuzuo_blue_filtered.tar" -C /xndatab/lz_hdf5_data/shucai/
mkdir -p /data3/lz_lerobot_data
tar -xf "$STAGE/kuzuo_black_converted.tar" -C /data3/lz_lerobot_data/
echo "[$(date)] 解压完成" >> "$LOG"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate lerobot

echo "[$(date)] patch黑裤子prompt文本..." >> "$LOG"
python3 /tmp/patch_task_text.py /data3/lz_lerobot_data/lerobot_v3_eef_quaternion_delta_waistband_left >> "$LOG" 2>&1

TASK_TEXT="Grasp both sides of the shorts, lift and align the fabric, then fold the shorts in half by bringing one side over to meet the other."

echo "[$(date)] 转换0902批次(delta action)..." >> "$LOG"
mapfile -t H0902 < <(find /xndatab/lz_hdf5_data/shucai/0-26-09-02 -name data.hdf5 | sort)
echo "0902共${#H0902[@]}个hdf5文件" >> "$LOG"
python3 /data2/lz_tools/convert_hdf5_to_lerobot_eef_pi05_224.py \
  --hdf5-path "${H0902[@]}" \
  --dataset-root /data3/lz_lerobot_data/lerobot_v3_kuzuo_0902 \
  --repo-id local/lz_v3_kuzuo_0902 \
  --action-mode delta \
  --task-override "$TASK_TEXT" \
  >> "$LOG" 2>&1
echo "[$(date)] 0902转换完成" >> "$LOG"

echo "[$(date)] 转换蓝裤子批次(delta action)..." >> "$LOG"
mapfile -t HBLUE < <(find "/xndatab/lz_hdf5_data/shucai/数采0-26-09-03_蓝裤子" -name data.hdf5 | sort)
echo "蓝裤子共${#HBLUE[@]}个hdf5文件" >> "$LOG"
python3 /data2/lz_tools/convert_hdf5_to_lerobot_eef_pi05_224.py \
  --hdf5-path "${HBLUE[@]}" \
  --dataset-root /data3/lz_lerobot_data/lerobot_v3_kuzuo_blue \
  --repo-id local/lz_v3_kuzuo_blue \
  --action-mode delta \
  --task-override "$TASK_TEXT" \
  >> "$LOG" 2>&1
echo "[$(date)] 蓝裤子转换完成" >> "$LOG"

echo "[$(date)] 合并四个数据集..." >> "$LOG"
python3 - >> "$LOG" 2>&1 << 'PYEOF'
from lerobot.datasets.aggregate import aggregate_datasets
aggregate_datasets(
    repo_ids=[
        "local/lz_v3_full_error_3to1_relative",
        "local/lz_v3_kuzuo_black",
        "local/lz_v3_kuzuo_0902",
        "local/lz_v3_kuzuo_blue",
    ],
    roots=[
        "/data2/lz_lerobot_data/lerobot_v3_fabric_normal_kuzuo_relative",
        "/data3/lz_lerobot_data/lerobot_v3_eef_quaternion_delta_waistband_left",
        "/data3/lz_lerobot_data/lerobot_v3_kuzuo_0902",
        "/data3/lz_lerobot_data/lerobot_v3_kuzuo_blue",
    ],
    aggr_repo_id="local/lz_v3_fabric_final_relative",
    aggr_root="/data3/lz_lerobot_data/lerobot_v3_fabric_final_relative",
)
print("MERGE_DONE")
PYEOF
echo "[$(date)] 合并完成: /data3/lz_lerobot_data/lerobot_v3_fabric_final_relative" >> "$LOG"

echo "[$(date)] 启动训练(GPU4,5, auto-retry模式)..." >> "$LOG"
bash /data3/auto_retry_train_fabric_kuzuo_relative.sh >> "$LOG" 2>&1 &
echo "[$(date)] 训练已在后台启动, pipeline脚本结束" >> "$LOG"
