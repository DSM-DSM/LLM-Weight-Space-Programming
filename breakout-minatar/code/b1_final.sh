#!/usr/bin/env bash
# B1 收尾：1,000 局双 sticky（官方 atari_eval 口径）+ 噪声带 + 非跟列行为测量 + 装配交付件。
# 用法: bash b1/b1_final.sh b1_r12
set -u
ROOT=/data2/atari_work
PY=/data2/envs/atari/bin/python
OUT="$ROOT/b1"
TAG="$1"
W="$OUT/weights/$TAG.npz"
[ -f "$W" ] || { echo "MISSING_WEIGHTS $W"; exit 12; }

echo "[1/4] 1,000 局双 sticky（官方脚本）"
$PY "$ROOT/code/atari_eval.py" --weights "$W" --encoder "$ROOT/code/atari_encode_v2.py" \
    --episodes 1000 --sticky 0.1 --out "$OUT/atari_B1_w128_eval_sticky010.json" \
    > "$OUT/final010.log" 2>&1 &
P1=$!
$PY "$ROOT/code/atari_eval.py" --weights "$W" --encoder "$ROOT/code/atari_encode_v2.py" \
    --episodes 1000 --sticky 0.25 --out "$OUT/atari_B1_w128_eval_sticky025.json" \
    > "$OUT/final025.log" 2>&1 &
P2=$!

echo "[2/4] 噪声带：同权重 200 局 block 分片（对照已有 stride 分片）"
for i in $(seq 0 9); do
    $PY "$ROOT/b1/b1_probe.py" --weights "$W" --encoder "$ROOT/code/atari_encode_v2.py" \
        --episodes 200 --sticky 0.1 --shard "$i" --nshards 10 --shard-mode block \
        --out "$OUT/fb/${TAG}_blk_s$i.json" > /dev/null 2>&1 &
done
wait

echo "[3/4] 非跟列行为测量"
$PY "$ROOT/b1/b1_lead_usage.py" --weights "$W" \
    --encoder "$ROOT/code/atari_encode_v2.py" --episodes 20 --sticky 0.1 \
    --out "$OUT/atari_B1_lead_usage.json"

wait "$P1" "$P2"
$PY "$ROOT/b1/b1_merge.py" --tag "${TAG}_block" --glob "$OUT/fb/${TAG}_blk_s*.json" \
    --out "$OUT/fb/${TAG}_block.json" --brief
$PY "$ROOT/b1/b1_noise.py" --a "$OUT/fb/$TAG.json" --b "$OUT/fb/${TAG}_block.json" \
    --out "$OUT/atari_B1_noise_band.json"

echo "[4/4] 装配交付件"
$PY "$ROOT/b1/b1_finalize.py" --best "$TAG" \
    --eval010 "$OUT/atari_B1_w128_eval_sticky010.json" \
    --eval025 "$OUT/atari_B1_w128_eval_sticky025.json" \
    --lead "$OUT/atari_B1_lead_usage.json" \
    --noise "$OUT/atari_B1_noise_band.json"
ls -la "$OUT"/atari_B1_*
