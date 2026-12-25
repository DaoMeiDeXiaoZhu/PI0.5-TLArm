#!/usr/bin/env bash
# Real-robot test of the round-4 full fine-tune, final step 10000 (from the round-2 006000 ckpt; relabelled outcomes, v7 advantage thr +2.550, DAgger + top-30% + VR 08-04/05). Absolute actions.
# Data goes to ~/rl_record_round4_010000 (kept separate). Same no-RL, no-Advantage-tag harness as run_round2_006000_test.sh.
set -euo pipefail
export CHECKPOINT=/home/ubuntu/pi05_round4_step010000
EXPECT_WEIGHTS_BYTES=9354050752
[ "$(stat -c %s "$CHECKPOINT/model.safetensors")" = "$EXPECT_WEIGHTS_BYTES" ] || { echo "model.safetensors missing or incomplete (expect $EXPECT_WEIGHTS_BYTES bytes)" >&2; exit 1; }
export RL_POLICY_VERSION=round4_010000

# FAST33=1: ~/pi05_quant accelerated server (simple/Jacobian-free RTC, whole-pipeline CUDA graph, bf16 SigLIP, FP8 Gemma,
# AdaRMS cache, fused RMSNorm+FP8 quant). rtc_policy_server.py itself is untouched (POLICY_PYTHON shim patches it at import).
# Cold start builds the graph (~10 s warm cache, ~1 min cold torch.compile) before the server is ready. Records go to a separate dir.
if [ "${FAST33:-0}" = 1 ]; then
  export POLICY_PYTHON=/home/ubuntu/pi05_quant/policy_python_rtc.sh
  export RTC_FULL_JACOBIAN=0 RTC_GRAPH=fast RTC_FP8=gemma PI05_ADARMS_CACHE=1 PI05_FUSED_NORM=1
  export RL_POLICY_VERSION=round4_010000_fast33
  echo "[fast33] RTC_GRAPH=fast RTC_FP8=gemma PI05_ADARMS_CACHE=1 PI05_FUSED_NORM=1 -> ~/rl_record_${RL_POLICY_VERSION}" >&2
fi

# VERSION_SUFFIX=_speed12 etc.: keep records of different speed settings in separate ~/rl_record_<version> dirs.
[ -z "${VERSION_SUFFIX:-}" ] || export RL_POLICY_VERSION="${RL_POLICY_VERSION}${VERSION_SUFFIX}"

# tledge-ui's live preview opens/closes /dev/video10,14,16 ~4x/s, which makes the direct RealSense open fail with
# EBUSY (VIDIOC_S_FMT errno=16). Stop it for the run; restore it on exit only if it was running before.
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

bash /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer/run_test_finetuned_checkpoint.sh 2>&1 | tee /tmp/round4_010000_test_run.log
