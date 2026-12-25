#!/bin/bash
# interleaved A/B: each config 3 rounds, order rotated, reports min/p10/median of 300 replays
PY=/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python; cd ~/pi05_quant
declare -A C=( [A]="PI05_ADARMS_CACHE=0" [C]="PI05_ADARMS_CACHE=1 PI05_FUSED_NORM=1" [E]="PI05_ADARMS_CACHE=1 PI05_FUSED_NORM=1 PI05_W8_EXPERT=1" [F]="PI05_ADARMS_CACHE=1 PI05_FUSED_NORM=1 PI05_FP8_VISION=1 PI05_W8_EXPERT=1" )
for r in 1 2 3; do for k in A C E F; do
  echo -n "round$r $k: "; env ${C[$k]} $PY eval_rtc_graph.py --n 6 --out out/tmp_ab 2>&1 | grep BENCH
done; done
