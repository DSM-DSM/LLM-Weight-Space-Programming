#!/bin/bash
# A 路最终评测：四档权重 × 两 sticky，各 1,000 局（5 组 x 200 局，seed-mode group）。
# 只在四档 50 轮全部跑完后执行。不改 atari_eval.py，只调用。
set -u
CODE=/data2/atari_work/code
OUT=/data2/atari_work/a/out50
PY=/data2/envs/atari/bin/python
cd "$CODE" || exit 1

for W in 32 64 96 128; do
  for PAIR in "0.1:sticky010" "0.25:sticky025"; do
    STICKY="${PAIR%%:*}"
    TAG="${PAIR##*:}"
    if [ -f "$OUT/atari_A_w${W}_eval_${TAG}.json" ]; then
      echo "skip w$W $TAG（已存在）"
      continue
    fi
    echo "launch w$W $TAG sticky=$STICKY"
    $PY atari_eval.py --weights "$OUT/atari_A_w${W}.npz" --encoder atari_encode \
      --episodes 1000 --sticky "$STICKY" --seed-mode group \
      --out "$OUT/atari_A_w${W}_eval_${TAG}.json" \
      > "$OUT/eval_w${W}_${TAG}.log" 2>&1 &
    sleep 1
  done
done
wait
echo "ALL DONE"
for W in 32 64 96 128; do
  for TAG in sticky010 sticky025; do
    F="$OUT/atari_A_w${W}_eval_${TAG}.json"
    if [ -f "$F" ]; then
      $PY - "$F" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(sys.argv[1].split('/')[-1], "mean=%.4f ci=[%.3f,%.3f] sd=%.3f steps=%.0f nonzero=%d/%d" % (
    d["mean"], d["ci95"][0], d["ci95"][1], d["std"], d["mean_steps"],
    d["nonzero_episodes"], d["episodes"]))
PY
    else
      echo "MISSING $F"
    fi
  done
done
