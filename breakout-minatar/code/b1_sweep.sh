#!/usr/bin/env bash
# B1 批量跑若干轮（每轮串行，轮内 10 路并行）。
# 用法: bash b1/b1_sweep.sh tag1:spec1 tag2:spec2 ...
set -u
ROOT=/data2/atari_work
for pair in "$@"; do
    TAG="${pair%%:*}"
    SPEC="${pair#*:}"
    echo "=== $TAG <- $SPEC ==="
    bash "$ROOT/b1/b1_round.sh" "$SPEC" "$TAG" || echo "FAILED $TAG"
done
