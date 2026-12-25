#!/bin/bash
# Resumable interleaved A/B: appends "roundR K: BENCH..." lines to out/ab_resume.log; skips (round,config) already logged.
PY=/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python; cd ~/pi05_quant; LOG=out/ab_resume.log; touch $LOG
[ -s $LOG ] || grep -E "^round1 [ABNC]: BENCH" out/ab_run2.log >> $LOG    # seed with the round-1 results already obtained
declare -A C=( [A]="PI05_ADARMS_CACHE=0" [B]="PI05_ADARMS_CACHE=1" [N]="PI05_ADARMS_CACHE=0 PI05_FUSED_NORM=1" [C]="PI05_ADARMS_CACHE=1 PI05_FUSED_NORM=1" )
for r in 1 2 3; do for k in A B N C; do
  grep -q "^round$r $k: BENCH" $LOG && continue
  out=$(env ${C[$k]} $PY eval_rtc_graph.py --n 6 --out out/tmp_ab 2>&1 | grep BENCH)
  [ -n "$out" ] && echo "round$r $k: $out" >> $LOG
done; done
echo ALLDONE >> $LOG
