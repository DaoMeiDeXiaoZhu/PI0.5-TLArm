#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Wrapper around train_lz_lerobot_30hz.sh.
# LeRobot multi-GPU startup has a known output-dir race: one rank creates the
# directory before another rank calls cfg.validate(). This retries automatically.

OUTPUT_DIR="${OUTPUT_DIR:-/data2/umi/outputs/pi05_finetune_lz_dualarm_cloth_30hz}"
RUN_LOG="${RUN_LOG:-/data2/train_lz_dualarm_cloth_retry.log}"
MAX_RETRIES="${MAX_RETRIES:-5}"
export OUTPUT_DIR

attempt=0
while true; do
  attempt=$((attempt + 1))
  rm -rf "${OUTPUT_DIR}"
  echo "=== attempt ${attempt}/${MAX_RETRIES} at $(date '+%F %T') ===" | tee "${RUN_LOG}"
  bash "${SCRIPT_DIR}/train_lz_lerobot_30hz.sh" 2>&1 | tee -a "${RUN_LOG}"
  rc=${PIPESTATUS[0]}

  if grep -q "already exists and resume is False" "${RUN_LOG}"; then
    echo "output-dir race detected; cleaning and retrying" | tee -a "${RUN_LOG}"
    if [ "${attempt}" -ge "${MAX_RETRIES}" ]; then
      echo "training failed after ${MAX_RETRIES} attempts due to output-dir race" >&2
      exit 1
    fi
    sleep 5
    continue
  fi

  exit "${rc}"
done
