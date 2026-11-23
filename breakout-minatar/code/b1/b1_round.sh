#!/usr/bin/env bash
# B1 单轮执行：落盘权重 -> 10 路并行探针 -> 合并九项反馈 -> 追加轮次台账。
# 用法: bash b1/b1_round.sh /data2/atari_work/b1/specs/r01.json b1_r01
set -u
ROOT=/data2/atari_work
PY=/data2/envs/atari/bin/python
SPEC="$1"
TAG="$2"
OUT="$ROOT/b1"
mkdir -p "$OUT/weights" "$OUT/fb" "$OUT/specs"
[ -f "$SPEC" ] || { echo "MISSING_SPEC $SPEC"; exit 12; }
$PY "$ROOT/b1/b1_materialize.py" --spec "$SPEC" \
    --out "$OUT/weights/$TAG.npz" --log "$OUT/fb/$TAG.build.json" || exit 11

EPS=${EPS:-200}
STICKY=${STICKY:-0.1}
NS=${NS:-10}
for i in $(seq 0 $((NS - 1))); do
    $PY "$ROOT/b1/b1_probe.py" --weights "$OUT/weights/$TAG.npz" \
        --encoder "$ROOT/code/atari_encode_v2.py" --episodes "$EPS" \
        --sticky "$STICKY" --shard "$i" --nshards "$NS" \
        --out "$OUT/fb/${TAG}_s$i.json" > "$OUT/fb/${TAG}_s$i.log" 2>&1 &
done
wait
$PY "$ROOT/b1/b1_merge.py" --tag "$TAG" --glob "$OUT/fb/${TAG}_s*.json" \
    --out "$OUT/fb/$TAG.json" --brief || exit 13
$PY "$ROOT/b1/b1_log.py" --spec "$SPEC" --build "$OUT/fb/$TAG.build.json" \
    --fb "$OUT/fb/$TAG.json" --out "$OUT/rounds_log.json" || exit 14
