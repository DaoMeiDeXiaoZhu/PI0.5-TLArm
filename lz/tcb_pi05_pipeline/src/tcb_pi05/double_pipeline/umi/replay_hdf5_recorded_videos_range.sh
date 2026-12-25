#!/usr/bin/env bash
# Play recorded videos from consecutive original HDF5 episodes.  This is
# intentionally video-only: it never adds --execute or publishes robot/gripper actions.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python}"
DATASET_DIR=""
START_EPISODE=""
END_EPISODE=""
FORWARD_ARGS=()

usage() {
  cat <<'EOF'
Usage:
  replay_hdf5_recorded_videos_range.sh \
    --dataset-dir pika_data/0-26-07-22 \
    --start-episode 0 --end-episode 20 --speed 10

Only the three recorded HDF5 videos are displayed. Missing episode folders are
reported and skipped. All remaining arguments (for example --max-video-fps 30)
are forwarded to replay_hdf5_joint_direct_sdk.py.
EOF
}

need_value() {
  if [[ $# -lt 2 || -z "${2:-}" ]]; then
    echo "Missing value for $1" >&2
    exit 2
  fi
}

while (($#)); do
  case "$1" in
    --dataset-dir)
      need_value "$@"
      DATASET_DIR="$2"
      shift 2
      ;;
    --start-episode|--episode-start)
      need_value "$@"
      START_EPISODE="$2"
      shift 2
      ;;
    --end-episode|--episode-end)
      need_value "$@"
      END_EPISODE="$2"
      shift 2
      ;;
    --execute)
      echo "This playlist is video-only and refuses --execute." >&2
      exit 2
      ;;
    --show-recorded-videos)
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      FORWARD_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$DATASET_DIR" || -z "$START_EPISODE" || -z "$END_EPISODE" ]]; then
  usage >&2
  exit 2
fi
if [[ ! "$START_EPISODE" =~ ^[0-9]+$ || ! "$END_EPISODE" =~ ^[0-9]+$ ]]; then
  echo "Episode bounds must be non-negative integers." >&2
  exit 2
fi
if ((START_EPISODE > END_EPISODE)); then
  echo "--start-episode must not exceed --end-episode." >&2
  exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python not found: $PYTHON_BIN" >&2
  exit 2
fi

if [[ "$DATASET_DIR" != /* ]]; then
  DATASET_DIR="$PWD/$DATASET_DIR"
fi
if [[ ! -d "$DATASET_DIR" ]]; then
  echo "Dataset directory not found: $DATASET_DIR" >&2
  exit 2
fi

played=0
for ((episode = START_EPISODE; episode <= END_EPISODE; episode++)); do
  hdf5_path="$DATASET_DIR/episode${episode}/data.hdf5"
  if [[ ! -f "$hdf5_path" ]]; then
    echo "[video playlist] skip missing episode${episode}: $hdf5_path" >&2
    continue
  fi
  echo "[video playlist] episode ${episode} (${played} completed)"
  "$PYTHON_BIN" "$SCRIPT_DIR/replay_hdf5_joint_direct_sdk.py" \
    --hdf5 "$hdf5_path" \
    --show-recorded-videos \
    --exit-on-video-close \
    "${FORWARD_ARGS[@]}"
  ((played += 1))
done

if ((played == 0)); then
  echo "No HDF5 episodes were found in the requested range." >&2
  exit 2
fi
echo "[video playlist] completed ${played} episode(s)."
