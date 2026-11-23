#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Breakout 第二版权重族：在 PD 基础上加行号门控与更多隐单元。

第一版结论（已实测）：
  PD 权重 h0=球列−挡板列, h1=球列−轨迹列，输出 -1±(c·h0+d·h1)
  在 c=8,d=15 时平均分 13.10（随机 0.485，PPO 15.8）。
  瓶颈：只用「球当前列」，不会预测落点；而 MinAtar 的 trail 只有 1 格，
  拿不到加速度，落点外推需要的乘法也无法在单隐层里表达。

本版三条变体，都用 400 -> H -> 6：
  A) 细分增益网格：在第一版最优附近加密，找更稳的 (c,d)。
  B) 加行号门控：h2 = 球所在行（越低越接近底部），用它调节移动意愿，
     球在高位时压低左右移 logit，避免过早把挡板带偏。
  C) 四单元分解：h0 位置差、h1 速度、h2 行号、h3 常数偏置，
     让输出层能分别给「远近」「高低」不同权重。
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

OUT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\breakout_weights\v2")
D_IN, D_OUT = 400, 6


def idx(row, col, ch):
    return row * 40 + col * 4 + ch


def base_layers(scale_pos=4.0 / 4.5, scale_vel=2.0 / 4.5):
    """返回位置差与速度两项的权重向量（长度 400）。"""
    wp = np.zeros(D_IN)   # 位置差：球列 − 挡板列
    wv = np.zeros(D_IN)   # 速度：球列 − 轨迹列
    for y in range(10):
        for x in range(10):
            wp[idx(y, x, 1)] += scale_pos * x
            wv[idx(y, x, 1)] += scale_vel * x
            wv[idx(y, x, 2)] += -scale_vel * x
    for pos in range(10):
        wp[idx(9, pos, 0)] += -scale_pos * pos
    return wp, wv


def row_vec(scale=1.0):
    """球所在行（越低数值越大），用于低位门控。"""
    wr = np.zeros(D_IN)
    for y in range(10):
        for x in range(10):
            wr[idx(y, x, 1)] = scale * y
    return wr


def build(c, d, gate=0.0, gate_b=0.0, use_const=False, const_b1=0.0):
    """B 类：3 个隐单元（位置、速度、行号）+ 可选常数单元。"""
    H = 4 if use_const else 3
    w1 = np.zeros((H, D_IN))
    b1 = np.zeros(H)
    wp, wv = base_layers()
    w1[0] = wp
    w1[1] = wv
    w1[2] = row_vec(1.0)
    b1[2] = -4.5          # 让 h2 在中间行附近为 0，低位为正
    if use_const:
        b1[3] = const_b1

    w2 = np.zeros((D_OUT, H))
    b2 = np.full(D_OUT, -8.0)
    b2[0] = 0.0            # 不动
    b2[1] = -1.0 + gate_b  # 左移
    b2[3] = -1.0 + gate_b  # 右移
    w2[3, 0] = c
    w2[3, 1] = d
    w2[1, 0] = -c
    w2[1, 1] = -d
    if gate != 0.0:
        # 行号项加到左右移上：球越靠下，越愿意移动
        w2[3, 2] = gate
        w2[1, 2] = gate
    return w1, b1, w2, b2


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    made = []

    # A) 细分增益网格（不加门控）
    for c, d in itertools.product([6.0, 8.0, 10.0, 12.0, 14.0],
                                  [10.0, 12.0, 14.0, 16.0, 18.0]):
        w1, b1, w2, b2 = build(c, d)
        n = "A_c%02d_d%02d" % (int(c), int(d))
        np.savez(OUT / (n + ".npz"), w1=w1, b1=b1, w2=w2, b2=b2)
        made.append(n)

    # B) 行号门控：在几个较优增益上试不同 gate
    for c, d in [(8.0, 15.0), (12.0, 15.0), (12.0, 8.0), (10.0, 12.0)]:
        for gate in [1.0, 2.0, 4.0, -1.0, -2.0]:
            w1, b1, w2, b2 = build(c, d, gate=gate)
            n = "B_c%02d_d%02d_g%+03d" % (int(c), int(d), int(gate))
            np.savez(OUT / (n + ".npz"), w1=w1, b1=b1, w2=w2, b2=b2)
            made.append(n)

    # C) 四单元分解：常数单元给左右移一个固定抬升，改变「对齐时是否动」
    for c, d in [(8.0, 15.0), (12.0, 15.0)]:
        for cb in [-2.0, -1.0, 1.0, 2.0]:
            w1, b1, w2, b2 = build(c, d, use_const=True, const_b1=cb)
            n = "C_c%02d_d%02d_k%+03d" % (int(c), int(d), int(cb))
            np.savez(OUT / (n + ".npz"), w1=w1, b1=b1, w2=w2, b2=b2)
            made.append(n)

    (OUT / "names.txt").write_text("\n".join(made), encoding="utf-8")
    print("已生成 %d 份权重到 %s" % (len(made), OUT))
    print("A 类 %d 份、B 类 %d 份、C 类 %d 份"
          % (25, 20, 8))


if __name__ == "__main__":
    main()
