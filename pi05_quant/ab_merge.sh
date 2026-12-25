#!/bin/bash
# Resumable interleaved C vs M (C + merged expert qkv/gate-up), same frames (n=12). Logs BENCH + pos_mm_mean lines.
PY=/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python; cd ~/pi05_quant; LOG=out/ab_merge.log; touch $LOG
declare -A C=( [C]="PI05_ADARMS_CACHE=1 PI05_FUSED_NORM=1" [M]="PI05_ADARMS_CACHE=1 PI05_FUSED_NORM=1 PI05_MERGE_EXPERT=1" )
for r in 1 2 3; do for k in C M; do
  grep -q "^round$r $k: BENCH" $LOG && continue
  out=$(env ${C[$k]} $PY eval_rtc_graph.py --n 12 --out out/tmp_abm 2>&1 | grep -E "BENCH|pos_mm_mean|rot_deg_mean" | tr -s ' \n' ' ')
  [ -n "$out" ] && echo "round$r $k: $out" >> $LOG
done; done
echo ALLDONE >> $LOG
