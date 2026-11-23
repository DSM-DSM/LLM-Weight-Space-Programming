# -*- coding: utf-8 -*-
"""MinAtar Breakout：把 10x10x4 原生状态编码成 10x10x6 语义布局。

原生通道（源码 environments/breakout.py:21-27）：
    {'paddle':0, 'ball':1, 'trail':2, 'brick':3}
    展平 idx = row*40 + col*4 + ch

自建 6 通道（本文件为核心实现，非作者原版）：
    0 player     : 第 9 行挡板位置
    1 danger     : 从球所在行向下延伸的危险带，越接近底部强度越大
    2 reward     : 砖块
    3 projectile : 球
    4 trail      : 上一帧球位置
    5 gauge      : 常数平面 = 挡板列号 / 9

用法：
    from encode6 import encode, encode_zeros
    x6 = encode(state)          # (10,10,6) float32
    x6z = encode_zeros(state)   # 对照：通道 1 与 5 恒为零
"""
from __future__ import annotations

import numpy as np

ROW_LO, ROW_HI = 10, 10
N_ROW = 10
N_COL = 10
FAN_OUT = 6


def _split(state: np.ndarray):
    """把 (10,10,4) 拆成四个 bool 平面。"""
    s = np.asarray(state)
    if s.shape != (N_ROW, N_COL, 4):
        raise ValueError(f"state 形状应为 (10,10,4)，实际 {s.shape}")
    return s[:, :, 0], s[:, :, 1], s[:, :, 2], s[:, :, 3]


def encode(state: np.ndarray) -> np.ndarray:
    """完整 6 通道编码。通道 1 与 5 由原生四通道派生。"""
    paddle, ball, trail, brick = _split(state)
    out = np.zeros((N_ROW, N_COL, FAN_OUT), dtype=np.float32)

    # ch0 player：原生 paddle 固定在末行，直接搬
    out[:, :, 0] = paddle.astype(np.float32)

    # ch2 reward、ch3 projectile、ch4 trail：与原生一一对应
    out[:, :, 2] = brick.astype(np.float32)
    out[:, :, 3] = ball.astype(np.float32)
    out[:, :, 4] = trail.astype(np.float32)

    # ch1 danger：从球所在行向下到末行，强度从 1/(距离+1) 线性升到 1。
    # 球行 y 处强度 = (y - ball_row + 1) / (9 - ball_row + 1)，只填球的列。
    ball_pos = np.argwhere(ball)
    if len(ball_pos) > 0:
        by, bx = int(ball_pos[0][0]), int(ball_pos[0][1])
        span = N_ROW - 1 - by
        for y in range(by, N_ROW):
            if span > 0:
                val = (y - by + 1) / (span + 1)
            else:
                val = 1.0
            out[y, bx, 1] = float(val)

    # ch5 gauge：常数平面，值为挡板列号 / 9（无挡板时为 0）
    pad_pos = np.argwhere(paddle)
    if len(pad_pos) > 0:
        px = int(pad_pos[0][1])
        out[:, :, 5] = float(px) / float(N_COL - 1)

    return out


def encode_zeros(state: np.ndarray) -> np.ndarray:
    """对照编码：四通道原样塞进 6 个槽位，通道 1 与 5 恒为零。

    用途：把"维度从 400 变 600"与"语义通道带来的信息"分开。
    """
    paddle, ball, trail, brick = _split(state)
    out = np.zeros((N_ROW, N_COL, FAN_OUT), dtype=np.float32)
    out[:, :, 0] = paddle.astype(np.float32)
    out[:, :, 2] = brick.astype(np.float32)
    out[:, :, 3] = ball.astype(np.float32)
    out[:, :, 4] = trail.astype(np.float32)
    return out


def flatten(x6: np.ndarray) -> np.ndarray:
    """展平为 600 维，行优先、通道最内层，与原生 idx 规则一致。"""
    return np.asarray(x6, dtype=np.float32).reshape(-1)


if __name__ == "__main__":
    import sys

    sys.path.insert(0, ".")
    from minatar import Environment

    env = Environment("breakout")
    env.seed(0)
    s = env.state()
    a = encode(s)
    b = encode_zeros(s)
    print("native shape :", s.shape, s.dtype)
    print("encode  shape:", a.shape, a.dtype, "range", float(a.min()), float(a.max()))
    print("zeros   shape:", b.shape, b.dtype)
    print("flatten len  :", flatten(a).shape)
    print("nonzero ch1  :", int((a[:, :, 1] > 0).sum()))
    print("nonzero ch5  :", int((a[:, :, 5] > 0).sum()))
    print("ch1 max      :", float(a[:, :, 1].max()))
    print("ch5 value    :", float(a[0, 0, 5]))
    # 一致性：ch0/ch2/ch3/ch4 应与原生四通道逐位相同
    for name, ch in (("player", 0), ("reward", 2), ("projectile", 3), ("trail", 4)):
        native = s[:, :, {0: 0, 2: 3, 3: 1, 4: 2}[ch]]
        same = np.array_equal(a[:, :, ch] > 0, native)
        print(f"ch{ch} {name:11s} matches native: {same}")
