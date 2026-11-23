#!/bin/bash
# v2 四档 × 双 sticky 的最终 1,000 局评测（用未改动的 code/atari_eval.py，只把 --encoder 指向 v2）
# 8 份同时跑（每份单进程），单份约 30 分钟
set -u
cd /data2/atari_work/v2/out
PY=/data2/envs/atari/bin/python
EVAL=/data2/atari_work/code/atari_eval.py
ENC=/data2/atari_work/code/atari_encode_v2.py
for H in 32 64 96 128; do
  for SUF in 010 025; do
    if [ "$SUF" = "010" ]; then S=0.1; else S=0.25; fi
    OUT="atari_v2_w${H}_eval_sticky${SUF}.json"
    nohup $PY $EVAL --weights "atari_v2_w${H}.npz" --encoder $ENC \
      --episodes 1000 --sticky $S --seed-mode group --out "$OUT" \
      > "eval_w${H}_s${SUF}.log" 2>&1 &
    echo "launched w${H} sticky=${S} -> $OUT (pid $!)"
  done
done
wait
echo "ALL EVALS DONE"
for F in atari_v2_w*_eval_sticky*.json; do
  echo "== $F"; python3 -c "import json,sys; d=json.load(open('$F')); print('mean',d['mean'],'ci95',d['ci95'],'eps',d['episodes'],'enc_flat',d['encoder_flat_dim'],'sticky',d['sticky_repeat_action_probability'])"
done
