#!/bin/bash
PY=/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python; cd ~/pi05_quant
declare -A C=( [A]="PI05_ADARMS_CACHE=0" [B]="PI05_ADARMS_CACHE=1" [N]="PI05_ADARMS_CACHE=0 PI05_FUSED_NORM=1" [C]="PI05_ADARMS_CACHE=1 PI05_FUSED_NORM=1" )
for r in 1 2 3; do for k in A B N C; do
  echo -n "round$r $k: "; env ${C[$k]} $PY eval_rtc_graph.py --n 6 --out out/tmp_ab 2>&1 | grep BENCH
done; done
echo ALLDONE
