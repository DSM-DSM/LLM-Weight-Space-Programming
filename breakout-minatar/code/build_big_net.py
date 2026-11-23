#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""博客体量网络的权重构造：400 -> 32 -> 32 -> 6，共 14,086 个参数。

为什么现在能做：
此前把网络压到 400-2-6（818 个参数），理由是裸 API 单次输出上限约 1,639 个数。
但 harness 里权重是用 Python 循环展开的，不是模型逐个 token 吐出来的，
所以参数量不再受输出长度约束。博客用 600-32-32-6（20,486 个），
本环境是 4 通道 400 维，对应体量就是 400-32-32-6 = 14,086 个。

结构分工（关键在"落点外推"）：
  第一层 32 个单元
    0-9   球列指示器：球在第 x 列时第 x 个单元为 1
    10-19 挡板列指示器：挡板在第 p 列时第 p 个单元为 1
    20-29 球行指示器：球在第 y 行时第 y 个单元为 1
    30    球速（右为正、左为负），用球列减轨迹列
    31    常数偏置单元（恒为 1，供第二层做阈值）
  第二层 32 个单元
    0-19  行×方向 联合检测：第 y 行且向右（或向左）时激活，用 soft-AND 近似
    20-29 落点编码：把 (9-y)*方向 摊到各列上，近似"球将落到第几列"
    30-31 透传球列与挡板列
  输出层 6 个动作
    左移 = -1 - k*(落点列 - 挡板列)
    右移 = -1 + k*(落点列 - 挡板列)
    不动 = 0
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

OUT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\breakout_weights\big")
D_IN, H1, H2, D_OUT = 400, 32, 32, 6


def idx(row, col, ch):
    return row * 40 + col * 4 + ch


def build(scale_pos=6.0, scale_land=3.0, gain=6.0):
    """构造 400-32-32-6 的权重。

    scale_pos：第一层指示器的锐度（越大越接近硬指示器）
    scale_land：第二层落点单元的增益
    gain：输出层把位置差放大成 logit 的倍数
    """
    w1 = np.zeros((H1, D_IN))
    b1 = np.zeros(H1)

    # ---- 第一层 0-9：球列指示器 ----
    for x in range(10):
        for y in range(10):
            w1[x, idx(y, x, 1)] = scale_pos
        b1[x] = -scale_pos * 0.5          # 单个格子激活时 tanh 仍接近 1

    # ---- 第一层 10-19：挡板列指示器 ----
    for p in range(10):
        w1[10 + p, idx(9, p, 0)] = scale_pos
        b1[10 + p] = -scale_pos * 0.5

    # ---- 第一层 20-29：球行指示器 ----
    for y in range(10):
        for x in range(10):
            w1[20 + y, idx(y, x, 1)] = scale_pos
        b1[20 + y] = -scale_pos * 0.5

    # ---- 第一层 30：球速（球列 − 轨迹列）----
    for y in range(10):
        for x in range(10):
            w1[30, idx(y, x, 1)] += (x - 4.5) / 4.5
            w1[30, idx(y, x, 2)] += -(x - 4.5) / 4.5

    # ---- 第一层 31：常数单元 ----
    b1[31] = 1.0

    # ---- 第二层 ----
    w2 = np.zeros((H2, H1))
    b2 = np.zeros(H2)

    # 0-9：第 y 行 且 向右（soft-AND：行单元 + 速度单元 − 阈值）
    for y in range(10):
        w2[y, 20 + y] = 4.0          # 行单元
        w2[y, 30] = 4.0              # 速度（向右为正）
        w2[y, 31] = -4.0             # 常数项做阈值
        b2[y] = -1.0
    # 10-19：第 y 行 且 向左
    for y in range(10):
        w2[10 + y, 20 + y] = 4.0
        w2[10 + y, 30] = -4.0
        w2[10 + y, 31] = -4.0
        b2[10 + y] = -1.0

    # 20-29：落点列。若球在第 y 行且向右，剩余行数 (9-y) 会把它推到第 x+(9-y) 列；
    # 这里把「球列」与「(9-y) 的方向贡献」叠加到同一组单元上，再由输出层读取。
    for c in range(10):
        # 球列直接贡献
        w2[20 + c, c] = 1.0
        # 各行的方向贡献：行 y 向右时把落点往右推 (9-y) 格，用近似线性权重摊到各列
        for y in range(10):
            shift = (9 - y)
            target = min(9, c)
            w2[20 + target, y] += 0.35 * shift / 9.0
            w2[20 + max(0, target), 10 + y] -= 0.35 * shift / 9.0
        b2[20 + c] = 0.0

    # 30：透传球列（供输出层做差）
    w2[30, 30] = 0.0
    for c in range(10):
        w2[30, c] = 0.0
    # 31：透传挡板列
    for p in range(10):
        w2[31, 10 + p] = 1.0

    # ---- 输出层 ----
    w3 = np.zeros((D_OUT, H2))
    b3 = np.full(D_OUT, -8.0)
    b3[0] = 0.0                      # 不动
    b3[1] = -1.0                     # 左移
    b3[3] = -1.0                     # 右移
    for c in range(10):
        # 落点单元 20+c 表示"球将落到第 c 列"
        # 挡板在更左（p < c）时该右移；更右时该左移
        # 用「落点单元」减「挡板列指示器」的差来驱动
        for p in range(10):
            if p < c:
                w3[3, 20 + c] += scale_land / 10.0
                w3[3, 10 + p] -= scale_land / 10.0
            elif p > c:
                w3[1, 20 + c] += scale_land / 10.0
                w3[1, 10 + p] -= scale_land / 10.0
    # 用 gain 放大整体差
    w3[1] *= gain
    w3[3] *= gain
    return w1, b1, w2, b2, w3, b3


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    variants = {
        "big_g6": dict(scale_pos=6.0, scale_land=3.0, gain=6.0),
        "big_g10": dict(scale_pos=6.0, scale_land=3.0, gain=10.0),
        "big_g16": dict(scale_pos=6.0, scale_land=3.0, gain=16.0),
        "big_soft": dict(scale_pos=3.0, scale_land=2.0, gain=8.0),
    }
    for name, kw in variants.items():
        w1, b1, w2, b2, w3, b3 = build(**kw)
        n_par = w1.size + b1.size + w2.size + b2.size + w3.size + b3.size
        np.savez(OUT / (name + ".npz"), w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3)
        nz = int((np.abs(w1) > 1e-9).sum())
        print("%-10s 参数=%d  w1 非零 %d/%d" % (name, n_par, nz, w1.size))
    print("\n目标体量：400*32+32 + 32*32+32 + 32*6+6 = %d"
          % (400 * 32 + 32 + 32 * 32 + 32 + 32 * 6 + 6))


if __name__ == "__main__":
    main()
