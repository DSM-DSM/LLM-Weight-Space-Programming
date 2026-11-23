#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""400-32-32-6 的修复版：先用大网络复现已验证的 PD 行为。

上一版失败原因：输出层双重循环对同一权重重复累加约 45 次，再乘 gain，
logit 达到几十量级，softmax 饱和，挡板僵死（实测 0.004 分，低于随机 0.512）。

本版设计原则：先把「用 32 个单元实现一个已知有效的简单功能」做对，
确认结构无误后再往上加落点预测。功能与 400-4-6 的 pd_c08_d15 等价：
  右移 logit = gain*(球列位置 − 挡板列位置) + gain_v*球速
  左移 logit = 上式取反
  不动 logit = 0

第一层用 one-hot 指示器把列位置显式编码出来：
  h1[x]      = 1 若球在第 x 列          (x=0..9)
  h1[10+p]   = 1 若挡板在第 p 列        (p=0..9)
  h1[20+y]   = 1 若球在第 y 行          (y=0..9)
  h1[30]     = 球速（球列 − 轨迹列，归一化）
  h1[31]     = 常数 1
第二层原样透传（单位阵），留作后续加组合单元的位置。
输出层直接对指示器做加权差，量级控制在 ±2 内。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

OUT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\breakout_weights\big2")
D_IN, H1, H2, D_OUT = 400, 32, 32, 6


def idx(row, col, ch):
    return row * 40 + col * 4 + ch


def build(sharp=8.0, gain=4.0, gain_v=2.0):
    """sharp：指示器锐度；gain：位置差增益；gain_v：速度项增益。"""
    w1 = np.zeros((H1, D_IN))
    b1 = np.zeros(H1)

    # 0-9  球列指示器：该列任一行的球格都能激活它
    for x in range(10):
        for y in range(10):
            w1[x, idx(y, x, 1)] = sharp
        b1[x] = -sharp * 0.5

    # 10-19 挡板列指示器：挡板恒在第 9 行
    for p in range(10):
        w1[10 + p, idx(9, p, 0)] = sharp
        b1[10 + p] = -sharp * 0.5

    # 20-29 球行指示器
    for y in range(10):
        for x in range(10):
            w1[20 + y, idx(y, x, 1)] = sharp
        b1[20 + y] = -sharp * 0.5

    # 30 球速：球列减轨迹列，归一化到 [-1,1]
    for y in range(10):
        for x in range(10):
            w1[30, idx(y, x, 1)] += (x - 4.5) / 4.5
            w1[30, idx(y, x, 2)] += -(x - 4.5) / 4.5

    # 31 常数单元
    b1[31] = 1.0

    # 第二层：单位阵透传（前 31 个），第 31 号不用
    w2 = np.zeros((H2, H1))
    b2 = np.zeros(H2)
    for i in range(31):
        w2[i, i] = 1.0

    # 输出层：只对指示器做一次加权，无重复累加
    w3 = np.zeros((D_OUT, H2))
    b3 = np.full(D_OUT, -8.0)
    b3[0] = 0.0            # 不动
    b3[1] = -1.0           # 左移
    b3[3] = -1.0           # 右移

    for x in range(10):
        pos = x / 4.5 - 1.0            # 归一化列位置，范围 [-1, 1]
        w3[3, x] = gain * pos          # 球越靠右，右移 logit 越高
        w3[1, x] = -gain * pos
    for p in range(10):
        pos = p / 4.5 - 1.0
        w3[3, 10 + p] = -gain * pos    # 挡板越靠右，右移 logit 越低
        w3[1, 10 + p] = gain * pos

    w3[3, 30] = gain_v                 # 向右飞时提前右移
    w3[1, 30] = -gain_v
    return w1, b1, w2, b2, w3, b3


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    variants = {
        "v2_g96": dict(sharp=8.0, gain=96.0, gain_v=48.0),
        "v2_g128": dict(sharp=8.0, gain=128.0, gain_v=64.0),
        "v2_g192": dict(sharp=8.0, gain=192.0, gain_v=96.0),
        "v2_g256": dict(sharp=8.0, gain=256.0, gain_v=128.0),
        "v2_g384": dict(sharp=8.0, gain=384.0, gain_v=192.0),
    }
    for name, kw in variants.items():
        w1, b1, w2, b2, w3, b3 = build(**kw)
        n_par = w1.size + b1.size + w2.size + b2.size + w3.size + b3.size
        np.savez(OUT / (name + ".npz"), w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3)
        nz = int((np.abs(w1) > 1e-9).sum())
        print("%-8s 参数=%d  w1 非零 %d/%d" % (name, n_par, nz, w1.size))
    print("\n共 %d 个参数（400*32+32 + 32*32+32 + 32*6+6）"
          % (400 * 32 + 32 + 32 * 32 + 32 + 32 * 6 + 6))


if __name__ == "__main__":
    main()
