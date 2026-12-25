#!/usr/bin/env bash
# Start the ORIGINAL-style asynchronous online RL learner on the training machine (LAN 5090).
#   bash tools/start_async_learner.sh            # start fresh from the production actor + pretrained critic
#   bash tools/start_async_learner.sh resume     # continue from the newest checkpoint (actor + critic), and
#                                                # re-send the newest archived episodes to refill the online buffer
#   bash tools/start_async_learner.sh stop
# resume options: RESUME_CKPT=<checkpoint dir> (default: newest outputs/async_*/checkpoints/NNNNNNN),
#                 REPLAY=0 to skip re-sending archived episodes,
#                 RESET_ACTOR=1 to restore only the critic and restart the actor from the production weights.
# Robot side then runs:  tools/weight_receiver.py --learner <this-host>:50051 --weights-dir ~/rl_weights
#                        tools/upload_episodes.py ...  (recorded episodes -> this host's inbox)
set -u
# NOTE: ingest runs with --no-drain-weights, otherwise it would swallow the weight pushes meant for the robot.
ROOT=${RECAP_ROOT:-$HOME/recap_fork_rl}; CODE=$ROOT/code/lerobot_tcb705; STAMP=$(date +%m%d_%H%M); OUT=$ROOT/out/async_$STAMP
MODE=${1:-start}
kill_stale() {  # by numeric PID (pkill -f would match this very script)
  for pid in $(pgrep -f "lerobot.rl.learner_pi05" ; pgrep -f "lerobot.rl.ingest_episodes"); do [ "$pid" != "$$" ] && kill "$pid" 2>/dev/null; done
  sleep 5
  for pid in $(pgrep -f "lerobot.rl.learner_pi05" ; pgrep -f "lerobot.rl.ingest_episodes"); do [ "$pid" != "$$" ] && kill -9 "$pid" 2>/dev/null; done
}
kill_stale
[ "$MODE" = stop ] && { echo stopped; exit 0; }
case "$MODE" in start|resume) ;; *) echo "usage: $0 [start|resume|stop]" >&2; exit 2;; esac
mkdir -p "$OUT" "$ROOT/rl/inbox" "$ROOT/rl/archive"
cd "$CODE"; PY=$ROOT/venv/bin/python; export PYTHONPATH=$CODE/src TRANSFORMERS_OFFLINE=1
unset ALL_PROXY all_proxy
export HF_HUB_OFFLINE=1 LEARNER_SKIP_INITIAL_PUSH=1 LEARNER_SKIP_REPLAY_BUFFER_DUMP=1 LEARNER_SPILL_TRANSITIONS_TO_DISK=1 PYTHONUNBUFFERED=1
CONFIG=configs/tcb705_learner_async.json
REPLAY_INBOX=""
if [ "$MODE" = resume ]; then
  PREP_ARGS=(--outputs outputs --base-config "$CONFIG" --out "$OUT")
  [ -n "${RESUME_CKPT:-}" ] && PREP_ARGS+=(--checkpoint "$RESUME_CKPT")
  if [ "${REPLAY:-1}" != 0 ]; then
    REPLAY_INBOX=$OUT/replay_inbox
    PREP_ARGS+=(--archive "$ROOT/rl/archive" --replay-inbox "$REPLAY_INBOX")
  fi
  PREP=$($PY tools/prepare_resume.py "${PREP_ARGS[@]}") || { echo "resume preparation failed" >&2; exit 1; }
  echo "$PREP" | tee "$OUT/resume.txt"
  eval "$PREP"
  CONFIG=$RESUME_CONFIG
  if [ "${RESET_ACTOR:-0}" = 1 ]; then
    echo "actor: production weights (RESET_ACTOR=1; only the critic is restored)"
  else
    export LEARNER_INIT_ACTOR_TRAINABLE=$RESUME_ACTOR
  fi
fi
nohup $PY -u -m lerobot.rl.learner_pi05 --config_path="$CONFIG" --output_dir=outputs/async_$STAMP > "$OUT/learner.log" 2>&1 &
echo "learner PID $! -> $OUT/learner.log"
sleep 2
nohup $PY -u -m lerobot.rl.ingest_episodes --inbox "$ROOT/rl/inbox" --archive "$ROOT/rl/archive" --host 127.0.0.1 --port 50051 --no-drain-weights --poll 3 > "$OUT/ingest.log" 2>&1 &
echo "ingest PID $! -> $OUT/ingest.log"
if [ -n "$REPLAY_INBOX" ] && [ "${REPLAY_EPISODES:-0}" -gt 0 ]; then
  # Separate archive: the real one's seen_sha256.json would reject these as duplicates. Exits when done.
  nohup $PY -u -m lerobot.rl.ingest_episodes --inbox "$REPLAY_INBOX" --archive "$OUT/replay_archive" --host 127.0.0.1 --port 50051 --no-drain-weights --once --connect-timeout 1800 > "$OUT/replay_ingest.log" 2>&1 &
  echo "replay ingest PID $! ($REPLAY_EPISODES episodes, $REPLAY_STEPS steps) -> $OUT/replay_ingest.log"
fi
