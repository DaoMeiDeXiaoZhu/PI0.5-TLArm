#!/usr/bin/env bash
# A/B real-robot test of round2 step6000 (UNQUANTIZED bf16): MODE=simple (stock RTC) | MODE=full (full-Jacobian RTC).
# Optional GRAPH=none|exact|fast : CUDA-graph the whole inference (exact = bit-identical to eager; fast = graph+compile+bf16 SigLIP).
# Episodes go to ~/rl_record_round2_006000_rtc_<mode>[_graph<exact|fast>].
# Optional FP8=none|gemma : quantize the Gemma backbone to FP8 (requires GRAPH=exact|fast). Version tag gets suffix _fp8gemma.
# Usage: MODE=full GRAPH=exact bash run_round2_rtc_ab.sh
set -euo pipefail
MODE="${MODE:?set MODE=simple or MODE=full}"
case "$MODE" in simple) export RTC_FULL_JACOBIAN=0 ;; full) export RTC_FULL_JACOBIAN=1 ;; *) echo "MODE must be simple|full" >&2; exit 2 ;; esac
GRAPH="${GRAPH:-none}"
case "$GRAPH" in none) export RTC_GRAPH="" ;; exact|fast) export RTC_GRAPH="$GRAPH" ;; *) echo "GRAPH must be none|exact|fast" >&2; exit 2 ;; esac
FP8="${FP8:-none}"
case "$FP8" in none) export RTC_FP8="" ;; gemma) [ "$GRAPH" != none ] || { echo "FP8=gemma requires GRAPH=exact|fast" >&2; exit 2; }; export RTC_FP8=gemma ;; *) echo "FP8 must be none|gemma" >&2; exit 2 ;; esac
export POLICY_PYTHON=/home/ubuntu/pi05_quant/policy_python_rtc.sh
export CHECKPOINT=/home/ubuntu/pi05_round2_step006000/pretrained_model
EXPECT_WEIGHTS_BYTES=9354050752
[ "$(stat -c %s "$CHECKPOINT/model.safetensors")" = "$EXPECT_WEIGHTS_BYTES" ] || { echo "model.safetensors missing/incomplete" >&2; exit 1; }
export RL_POLICY_VERSION="round2_006000_rtc_${MODE}"; [ "$GRAPH" = none ] || RL_POLICY_VERSION="${RL_POLICY_VERSION}_graph${GRAPH}"; [ "$FP8" = none ] || RL_POLICY_VERSION="${RL_POLICY_VERSION}_fp8${FP8}"
echo "=== RTC A/B: MODE=$MODE GRAPH=$GRAPH FP8=$FP8 (RTC_FULL_JACOBIAN=$RTC_FULL_JACOBIAN) -> ~/rl_record_${RL_POLICY_VERSION} ===" >&2
exec bash /home/ubuntu/lz/sjn/tcb705_dual_sdk_infer/run_test_finetuned_checkpoint.sh 2>&1 | tee "/tmp/${RL_POLICY_VERSION}_run.log"
