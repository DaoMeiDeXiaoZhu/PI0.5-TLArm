#!/usr/bin/env bash
# Convert a fold-clothes HDF5 episode folder to LeRobot v3 by opening
# NUM_SHARDS terminal windows in parallel, then auto-merging the result.
#
# LeRobotDataset writes must be serial (add_frame/save_episode append to one
# ordered file set), so a single process can only write one dataset at a
# time. To parallelize, this script splits the episode list into NUM_SHARDS
# disjoint groups and opens one terminal window per group, each running
# convert_to_lerobot_v3_eef_quaternion_2.py on its own shard -- then, once every
# window has finished, merges the shards into one final dataset with
# aggregate_lerobot_shards.py (a metadata/file-level merge; no re-decoding or
# re-encoding of video).
#
# Usage:
#   ./run_parallel_convert.sh <dataset_dir> [extra converter args...]
#
#   <dataset_dir>  umi pika_data root containing episode*/data.hdf5
#   extra args     forwarded verbatim to every shard, e.g.
#                  ./run_parallel_convert.sh /path/to/pika_data --gripper-close-tail-frames 15
#
# Output dataset root and repo id are auto-derived from <dataset_dir>'s name
# unless overridden:
#   DATASET_ROOT   default: <parent of dataset_dir>/<basename>_lerobot_v3_contact_gripper
#   REPO_ID        default: local/<basename>_contact_gripper
#
# Other optional env vars:
#   NUM_SHARDS            default 10
#   DECODE_WORKERS        per-shard camera decode threads, default nproc/NUM_SHARDS (min 1)
#   IMAGE_WRITER_THREADS  per-shard video encoder threads, default nproc/NUM_SHARDS (min 1)
#   PYTHON_BIN            default python3 (the converter re-execs into its own conda env anyway)
#   TERMINAL              force a backend: gnome-terminal | konsole | xfce4-terminal |
#                          xterm | tmux | none (none = background jobs, no visible
#                          windows/panes). Auto-detected if unset: a GUI terminal if
#                          $DISPLAY/$WAYLAND_DISPLAY is set, else tmux (typical for a
#                          headless SSH server) if installed, else none.

set -uo pipefail

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
    echo "usage: $0 <dataset_dir> [extra converter args...]" >&2
    exit 1
fi

DATASET_DIR="$(cd "$1" && pwd)" || { echo "not a directory: $1" >&2; exit 1; }
shift
EXTRA_ARGS=("$@")

NUM_SHARDS="${NUM_SHARDS:-10}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ "$NUM_SHARDS" -le 0 ]]; then
    echo "NUM_SHARDS must be positive" >&2
    exit 1
fi

BASENAME="$(basename "$DATASET_DIR")"
PARENT_DIR="$(dirname "$DATASET_DIR")"
DATASET_ROOT="${DATASET_ROOT:-${PARENT_DIR}/${BASENAME}_lerobot_v3_contact_gripper}"
REPO_ID="${REPO_ID:-local/${BASENAME}_contact_gripper}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONVERT_SCRIPT="${CONVERT_SCRIPT:-$SCRIPT_DIR/convert_to_lerobot_v3_eef_quaternion_2.py}"
AGGREGATE_SCRIPT="${AGGREGATE_SCRIPT:-$SCRIPT_DIR/aggregate_lerobot_shards.py}"

SHARDS_DIR="${DATASET_ROOT}_shards"
LOG_DIR="${SHARDS_DIR}/logs"
mkdir -p "$LOG_DIR"

NPROC="$(nproc)"
PER_SHARD_DEFAULT=$(( NPROC / NUM_SHARDS > 0 ? NPROC / NUM_SHARDS : 1 ))
DECODE_WORKERS="${DECODE_WORKERS:-$PER_SHARD_DEFAULT}"
IMAGE_WRITER_THREADS="${IMAGE_WRITER_THREADS:-$PER_SHARD_DEFAULT}"

pick_terminal() {
    if [[ -n "${TERMINAL:-}" ]]; then
        echo "$TERMINAL"
        return
    fi
    if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
        for candidate in gnome-terminal konsole xfce4-terminal xterm; do
            if command -v "$candidate" >/dev/null 2>&1; then
                echo "$candidate"
                return
            fi
        done
    fi
    if command -v tmux >/dev/null 2>&1; then
        echo tmux
        return
    fi
    echo none
}
TERMINAL_APP="$(pick_terminal)"
TMUX_SESSION="convert-$(echo "$BASENAME" | tr -c 'A-Za-z0-9_-' '-')"

echo "dataset_dir=$DATASET_DIR"
echo "final dataset_root=$DATASET_ROOT repo_id=$REPO_ID"
echo "num_shards=$NUM_SHARDS nproc=$NPROC decode_workers/shard=$DECODE_WORKERS image_writer_threads/shard=$IMAGE_WRITER_THREADS"
echo "shards_dir=$SHARDS_DIR logs=$LOG_DIR"
echo "terminal=$TERMINAL_APP"
case "$TERMINAL_APP" in
    none)
        echo "no terminal emulator / tmux found -- running shards as background jobs; watch with: tail -f ${LOG_DIR}/shard_*.log"
        ;;
    tmux)
        if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
            echo "tmux session $TMUX_SESSION already exists, killing the old one"
            tmux kill-session -t "$TMUX_SESSION"
        fi
        echo "tmux session: $TMUX_SESSION (attach any time with: tmux attach -t $TMUX_SESSION)"
        ;;
esac

# Write one self-contained runner script per shard (args safely quoted with
# printf %q) so the launch command handed to the terminal emulator is always
# just `bash <runner>`, regardless of which terminal emulator's quoting rules
# apply.
declare -a pids
declare -a tmux_targets
for ((i = 0; i < NUM_SHARDS; i++)); do
    shard_id="$(printf '%02d' "$i")"
    shard_root="${SHARDS_DIR}/shard_${shard_id}"
    shard_repo_id="${REPO_ID}_shard${shard_id}"
    log_file="${LOG_DIR}/shard_${shard_id}.log"
    status_file="${LOG_DIR}/shard_${shard_id}.status"
    runner="${LOG_DIR}/shard_${shard_id}.sh"
    rm -f "$status_file"

    cmd_arr=(
        "$PYTHON_BIN" "$CONVERT_SCRIPT"
        --dataset-dir "$DATASET_DIR"
        --dataset-root "$shard_root"
        --repo-id "$shard_repo_id"
        --num-shards "$NUM_SHARDS"
        --shard-index "$i"
        --decode-workers "$DECODE_WORKERS"
        --image-writer-threads "$IMAGE_WRITER_THREADS"
        "${EXTRA_ARGS[@]}"
    )
    {
        echo "#!/usr/bin/env bash"
        echo "set -uo pipefail"
        printf '%q ' "${cmd_arr[@]}"
        printf '2>&1 | tee %q\n' "$log_file"
        echo 'status=${PIPESTATUS[0]}'
        printf 'echo "$status" > %q\n' "$status_file"
        echo 'exit "$status"'
    } >"$runner"
    chmod +x "$runner"

    echo "launching shard $i/$NUM_SHARDS -> $shard_root (log: $log_file)"
    case "$TERMINAL_APP" in
        gnome-terminal)
            # --wait keeps this client process alive for exactly as long as the
            # window's command runs, which is also used below as a liveness check.
            gnome-terminal --wait --title="convert shard ${i}/${NUM_SHARDS}" -- bash "$runner" &
            pids[i]="$!"
            ;;
        konsole)
            konsole --nofork -p tabtitle="shard ${i}" -e bash "$runner" &
            pids[i]="$!"
            ;;
        xfce4-terminal)
            xfce4-terminal --disable-server --title="shard ${i}" -x bash "$runner" &
            pids[i]="$!"
            ;;
        xterm)
            xterm -T "shard ${i}" -e bash "$runner" &
            pids[i]="$!"
            ;;
        tmux)
            runner_q="$(printf '%q' "$runner")"
            if [[ "$i" -eq 0 ]]; then
                tmux new-session -d -s "$TMUX_SESSION" -n "shard-${i}" "bash $runner_q"
            else
                tmux new-window -t "$TMUX_SESSION" -n "shard-${i}" "bash $runner_q"
            fi
            tmux_targets[i]="${TMUX_SESSION}:shard-${i}"
            ;;
        none)
            bash "$runner" &
            pids[i]="$!"
            ;;
        *)
            echo "unknown TERMINAL=$TERMINAL_APP" >&2
            exit 1
            ;;
    esac
done

echo "waiting for $NUM_SHARDS shard conversion job(s) to finish (polling status files)..."
while true; do
    pending=0
    for ((i = 0; i < NUM_SHARDS; i++)); do
        shard_id="$(printf '%02d' "$i")"
        status_file="${LOG_DIR}/shard_${shard_id}.status"
        [[ -f "$status_file" ]] && continue
        # Detect a window/pane that vanished (crash, closed by hand) without
        # ever writing its status file, so we don't poll forever.
        if [[ "$TERMINAL_APP" == tmux ]]; then
            if ! tmux list-panes -t "${tmux_targets[i]}" >/dev/null 2>&1; then
                echo "$i: window/pane disappeared before finishing" >&2
                echo 127 >"$status_file"
                continue
            fi
        elif [[ -n "${pids[i]:-}" ]] && ! kill -0 "${pids[i]}" 2>/dev/null; then
            echo "$i: process exited before writing a status file" >&2
            echo 127 >"$status_file"
            continue
        fi
        pending=$((pending + 1))
    done
    [[ "$pending" -eq 0 ]] && break
    sleep 3
done

failed=0
for ((i = 0; i < NUM_SHARDS; i++)); do
    shard_id="$(printf '%02d' "$i")"
    status_file="${LOG_DIR}/shard_${shard_id}.status"
    if [[ "$(cat "$status_file")" == "0" ]]; then
        echo "shard $i: OK"
    else
        echo "shard $i: FAILED (see ${LOG_DIR}/shard_${shard_id}.log)"
        failed=1
    fi
done

if [[ "$failed" -ne 0 ]]; then
    echo "one or more shards failed; not merging. Fix the issue and re-run" \
        "(the converter resumes any partially-written shard root)." >&2
    exit 1
fi

echo "all shards converted, merging into $DATASET_ROOT"
"$PYTHON_BIN" "$AGGREGATE_SCRIPT" \
    --shards-dir "$SHARDS_DIR" \
    --num-shards "$NUM_SHARDS" \
    --aggr-root "$DATASET_ROOT" \
    --aggr-repo-id "$REPO_ID"

echo "done: merged dataset at $DATASET_ROOT"
echo "shard datasets kept at $SHARDS_DIR -- delete manually once you've verified the merged dataset"
