#!/usr/bin/env bash
# Real-robot test of the cup-stacking (叠三个纸杯) full fine-tune: lerobot/pi05_base -> 1000 steps on 30 PIKA
# teleop episodes from 2026-11-10 (server: /data3/tcb_pi05_finetune_v2/cups_1110). Absolute EEF actions.
# Task text must match training: "Stack the three paper cups into one stack."
# Records go to ~/rl_record_cups_1110_001000 (+VERSION_SUFFIX). Gate review: AGENT_REVIEW=true AGENT_REVIEW_MODE=gate.
set -euo pipefail
export CHECKPOINT=/home/ubuntu/pi05_cups_1110_step001000
[ -f "$CHECKPOINT/model.safetensors" ] || { echo "model.safetensors missing: $CHECKPOINT" >&2; exit 1; }
export RL_POLICY_VERSION=cups_1110_001000
export RL_TASK="Stack the three paper cups into one stack."
[ -z "${VERSION_SUFFIX:-}" ] || export RL_POLICY_VERSION="${RL_POLICY_VERSION}${VERSION_SUFFIX}"

# Same camera handling as run_round4_step010000_test.sh: tledge-ui's preview makes the RealSense open fail (EBUSY).
UI_UNIT=tledge-ui.service
UI_WAS_ACTIVE=false
if systemctl --user is-active --quiet "$UI_UNIT"; then
  UI_WAS_ACTIVE=true
  echo "[camera] stopping $UI_UNIT for the run (restored on exit)" >&2
  systemctl --user stop "$UI_UNIT"
fi
restore_ui() {
  if [ "$UI_WAS_ACTIVE" = true ]; then
    UI_WAS_ACTIVE=false
    echo "[camera] restoring $UI_UNIT" >&2
    systemctl --user start "$UI_UNIT" || echo "[camera] failed to restart $UI_UNIT; run: systemctl --user start $UI_UNIT" >&2
  fi
}
trap restore_ui EXIT
trap 'exit 130' INT TERM

bash /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer/run_test_finetuned_checkpoint.sh 2>&1 | tee /tmp/cups_1110_001000_test_run.log
