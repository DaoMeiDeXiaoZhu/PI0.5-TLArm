#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
RAW_ROOT="${RAW_ROOT:-$SCRIPT_DIR/pika_data}"
SOURCE_TOP140="${SOURCE_TOP140:-$ROOT_DIR/data/lerobot_v3/dual_arm_fold_clothes_joint_target_state16_global_top140}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/data/lerobot_v3/dual_arm_fold_shorts_joint_target_state16_top140_clean_v1}"
REPO_ID="${REPO_ID:-local/tcb705_dual_fold_shorts_joint_target_state16_top140_clean_v1}"
AUDIT_DIR="${AUDIT_DIR:-$ROOT_DIR/src/tcb_pi05/double_pipeline/audit_reports/20260718_132644}"
REPORT_DIR="${REPORT_DIR:-$ROOT_DIR/src/tcb_pi05/double_pipeline/audit_reports/$(date +%Y%m%d_%H%M%S)_clean_v1_build}"

if [[ -e "$OUTPUT_ROOT" ]]; then
  echo "Refusing to overwrite existing output: $OUTPUT_ROOT" >&2
  exit 2
fi
if [[ ! -d "$RAW_ROOT" ]]; then
  echo "Raw dataset root not found: $RAW_ROOT" >&2
  exit 2
fi
if [[ ! -f "$AUDIT_DIR/joint_limit_runs.csv" ]]; then
  echo "Audit report is incomplete: $AUDIT_DIR" >&2
  exit 2
fi

mkdir -p "$REPORT_DIR"
LOG_PATH="$REPORT_DIR/build_clean_v1.log"

run_build() {
  echo "raw_root=$RAW_ROOT"
  echo "source_top140=$SOURCE_TOP140"
  echo "output_root=$OUTPUT_ROOT"
  echo "repo_id=$REPO_ID"
  echo "audit_dir=$AUDIT_DIR"
  echo "report_dir=$REPORT_DIR"

  python3 "$SCRIPT_DIR/build_clean_v1_from_top140.py" \
    --source-root "$SOURCE_TOP140" \
    --output-root "$OUTPUT_ROOT" \
    --source-map "$AUDIT_DIR/episode_source_and_onset.csv" \
    --repo-id "$REPO_ID" \
    --max-joint-step-deg 5.1 \
    --leading-motion-threshold-rad 1e-6 \
    --min-segment-transitions 50

  python3 "$SCRIPT_DIR/recompute_global_numeric_stats.py" \
    --dataset-root "$OUTPUT_ROOT" \
    --write

  python3 "$SCRIPT_DIR/create_clean_v1_split.py" \
    --dataset-root "$OUTPUT_ROOT" \
    --audit-dir "$AUDIT_DIR" \
    --val-source-count 40 \
    --min-limit-val-sources 8

  python3 "$SCRIPT_DIR/validate_clean_v1_dataset.py" \
    --dataset-root "$OUTPUT_ROOT" \
    --audit-dir "$AUDIT_DIR" \
    --max-joint-step-deg 5.1 \
    --min-segment-transitions 50

  cp "$OUTPUT_ROOT/meta/clean_v1_validation.json" "$REPORT_DIR/clean_v1_validation.json"
  cp "$OUTPUT_ROOT/meta/split_manifest.json" "$REPORT_DIR/split_manifest.json"
  echo "clean_v1 build and all quality gates completed"
}

run_build 2>&1 | tee "$LOG_PATH"
