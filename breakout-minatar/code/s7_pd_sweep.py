#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PD 权重族的增益扫描：批量生成权重文件，评估在 new-5090 上跑。

只做参数扫描，不训练。每个组合都是「手算一个公式 + 代一批常数」，
属于权重空间编程里合法的推理过程，不是梯度下降。

变量：
  比例增益 c：位置差的放大倍数
  微分增益 d：球速的放大倍数
  基准偏置 base：不动动作的 logit（左右移都从 base - 1 起算）
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

OUT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\breakout_weights\sweep")
D_IN, D_H, D_OUT = 400, 2, 6


def idx(row, col, ch):
    return row * 40 + col * 4 + ch


def build(c, d, a=4.0 / 4.5, b=2.0 / 4.5):
    """生成一份 PD 权重。

    h0 = tanh(a*(球列 − 挡板列))
    h1 = tanh(b*(球列 − 轨迹列))
    右移 = -1 + c*h0 + d*h1
    左移 = -1 - c*h0 - d*h1
    不动 = 0
    """
    w1 = np.zeros((D_H, D_IN))
    b1 = np.zeros(D_H)
    for y in range(10):
        for x in range(10):
            w1[0, idx(y, x, 1)] = a * x
            w1[1, idx(y, x, 1)] = b * x
            w1[1, idx(y, x, 2)] = -b * x
    for pos in range(10):
        w1[0, idx(9, pos, 0)] = -a * pos

    w2 = np.zeros((D_OUT, D_H))
    b2 = np.full(D_OUT, -8.0)
    b2[0] = 0.0
    b2[1] = -1.0
    b2[3] = -1.0
    w2[3, 0] = c
    w2[3, 1] = d
    w2[1, 0] = -c
    w2[1, 1] = -d
    return w1, b1, w2, b2


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    combos = list(itertools.product([8.0, 10.0, 12.0, 15.0, 20.0, 30.0],
                                    [8.0, 10.0, 12.0, 15.0, 20.0, 30.0]))
    names = []
    for c, d in combos:
        w1, b1, w2, b2 = build(c, d)
        name = "pd_c%02d_d%02d" % (int(c), int(d))
        np.savez(OUT / (name + ".npz"), w1=w1, b1=b1, w2=w2, b2=b2)
        names.append(name)
    (OUT / "names.txt").write_text("\n".join(names), encoding="utf-8")
    print("已生成 %d 份权重到 %s" % (len(names), OUT))


if __name__ == "__main__":
    main()
