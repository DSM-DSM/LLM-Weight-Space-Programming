#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""四个方案的权重构造脚本：全部基于手算，不训练、不搜索、不跑前向。

目的：这一轮由 harness 里的模型（有工具、能读源码、能算）直接设计权重，
写死成常量数组，与之前让裸 API 一次性吐 820 个数形成对照。

网络：400 -> 2 -> 6，tanh 隐层。
输入展平：idx = row*40 + col*4 + channel
  通道 0 = 挡板，恒在第 9 行，列号 pos ∈ 0..9  → 下标 360 + 4*pos
  通道 1 = 球，位于 (y, x)                      → 下标 y*40 + 4*x + 1
  通道 2 = 轨迹（上一帧球的位置）                → 下标 y*40 + 4*x + 2
  通道 3 = 砖块

核心思路（两个隐单元各编码一个位置，输出层做差）：
  h1 = 球的列号 / 4.5 - 1      （归一化到 [-1, 1]，tanh 近似恒等）
  h2 = 挡板的列号 / 4.5 - 1
  右移 logit =  4*(h1 - h2)     （球在右 → 往右）
  左移 logit =  4*(h2 - h1)     （球在左 → 往左）
其余四个动作的 logit 压到 -6（softmax 下概率约 1e-5，等于不用）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

OUT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\breakout_weights")
D_IN, D_H, D_OUT = 400, 2, 6


def idx(row, col, ch):
    """观测张量到 400 维的下标（行优先，通道在最内层）。"""
    return row * 40 + col * 4 + ch


def build_position_net():
    """方案 A：两个隐单元分别编码球的列与挡板的列，输出层做差。

    h1 只从球通道取数：对每一行 y、每一列 x，都放同一个权重 (x-4.5)/4.5，
      这样不管球在第几行，h1 都等于「球列位置的归一化值」。
    h2 只从挡板通道取数：权重 (pos-4.5)/4.5。
    因为 tanh 在小输入时接近恒等，且权重和不含常数项时输入在 [-1,1] 附近，
    近似成立。
    """
    w1 = np.zeros((D_H, D_IN))
    b1 = np.zeros(D_H)

    # h1：球列。所有行 y 上，列 x 的权重相同
    for y in range(10):
        for x in range(10):
            w1[0, idx(y, x, 1)] = (x - 4.5) / 4.5
    # h2：挡板列。挡板永远在第 9 行
    for pos in range(10):
        w1[1, idx(9, pos, 0)] = (pos - 4.5) / 4.5

    w2 = np.zeros((D_OUT, D_H))
    b2 = np.full(D_OUT, -6.0)
    # 动作 1 = 左移：挡板在球右边时抬高 → h2 - h1
    w2[1, 0] = -3.0
    w2[1, 1] = 3.0
    b2[1] = 0.0
    # 动作 3 = 右移：球在挡板右边时抬高 → h1 - h2
    w2[3, 0] = 3.0
    w2[3, 1] = -3.0
    b2[3] = 0.0
    return w1, b1, w2, b2


def build_quadrant_net():
    """方案 B：隐单元 0 判「球在左半场且很低」，隐单元 1 判「球在右半场且很低」。

    与 A 的区别：不做位置回归，改成两个半平面指示器，
    输出层直接据此抬升左右移。
    低位的判定用「球在第 6-9 行」加权，越靠下权重越大。
    """
    w1 = np.zeros((D_H, D_IN))
    b1 = np.zeros(D_H)
    # 低位加权：第 y 行的权重随 y 增大
    row_w = {6: 0.5, 7: 0.8, 8: 1.1, 9: 1.4}

    for y, wy in row_w.items():
        for x in range(10):
            # 左半场（x<=4）给 h0 正权重，右半场（x>=5）给 h1 正权重
            if x <= 4:
                w1[0, idx(y, x, 1)] = wy * (1.0 - x * 0.15)
            else:
                w1[1, idx(y, x, 1)] = wy * (1.0 - (9 - x) * 0.15)
    # 挡板位置：h0 在挡板靠左时更兴奋，h1 在挡板靠右时更兴奋
    for pos in range(10):
        w1[0, idx(9, pos, 0)] = 0.10 * (4.5 - pos) / 4.5
        w1[1, idx(9, pos, 0)] = 0.10 * (pos - 4.5) / 4.5

    w2 = np.zeros((D_OUT, D_H))
    b2 = np.full(D_OUT, -6.0)
    # h0 兴奋（球在左且低）→ 左移（动作 1）
    w2[1, 0] = 6.0
    # h1 兴奋（球在右且低）→ 右移（动作 3）
    w2[3, 1] = 6.0
    b2[1] = 0.0
    b2[3] = 0.0
    return w1, b1, w2, b2


def build_trail_net():
    """方案 C：用轨迹通道判断球往哪边飞，提前移动。

    h0 = 球列 - 轨迹列（球的水平速度方向，右飞为正）
    h1 = 球列（绝对位置）
    输出：右飞时抬右移，左飞时抬左移。
    """
    w1 = np.zeros((D_H, D_IN))
    b1 = np.zeros(D_H)
    for y in range(10):
        for x in range(10):
            # h0：球的位置记正，轨迹记负，得到水平位移
            w1[0, idx(y, x, 1)] = (x - 4.5) / 4.5
            w1[0, idx(y, x, 2)] = -(x - 4.5) / 4.5
            # h1：仅球列
            w1[1, idx(y, x, 1)] = (x - 4.5) / 4.5

    w2 = np.zeros((D_OUT, D_H))
    b2 = np.full(D_OUT, -6.0)
    # 右飞 → 右移；左飞 → 左移
    w2[3, 0] = 8.0
    w2[1, 0] = -8.0
    b2[1] = 0.0
    b2[3] = 0.0
    return w1, b1, w2, b2


def build_always_left_right():
    """方案 D：退化对照——固定往一个方向怼，看能不能瞎撞上。

    h0 = 常数项（靠 b1 触发），h1 = 常数项。
    输出让「左移」与「右移」交替占优，实际效果接近在两个动作间摆动。
    """
    w1 = np.zeros((D_H, D_IN))
    b1 = np.array([1.0, -1.0])
    w2 = np.zeros((D_OUT, D_H))
    b2 = np.full(D_OUT, -6.0)
    w2[1, 0] = 5.0     # 左移
    w2[3, 1] = -5.0    # 右移（h1 为负时为正）
    b2[1] = 0.0
    b2[3] = 0.0
    return w1, b1, w2, b2


def build_diff_net():
    """方案 E：单隐单元直接算「球列 − 挡板列」的差，并保留「不动」动作。

    上一轮四个方案的共同错误：把动作 0（不动）的 logit 压到 -6，
    导致挡板每帧只能左右移动。但球与挡板每帧都只走一格，
    追到位置后必须停下，否则来回超调、永远接不住。

    本方案的输出结构：
      不动（0）: logit = 0                       ← 默认动作
      左移（1）: logit = -1 - 4*h0               ← 球在左（h0<0）时抬高
      右移（3）: logit = -1 + 4*h0               ← 球在右（h0>0）时抬高
    其中 h0 = tanh(4*(x_ball - x_paddle)/4.5)，对齐时 h0≈0，左右移都是 -1 < 0，
    所以默认选不动；一旦差出一格，对应方向的 logit 就翻正。
    """
    w1 = np.zeros((D_H, D_IN))
    b1 = np.zeros(D_H)
    scale = 4.0 / 4.5
    for y in range(10):
        for x in range(10):
            w1[0, idx(y, x, 1)] = scale * x        # 球的列号
    for pos in range(10):
        w1[0, idx(9, pos, 0)] = -scale * pos       # 减去挡板的列号

    w2 = np.zeros((D_OUT, D_H))
    b2 = np.full(D_OUT, -6.0)
    b2[0] = 0.0      # 不动：基准
    b2[1] = -1.0     # 左移：需要 h0 足够负才翻正
    b2[3] = -1.0     # 右移：需要 h0 足够正才翻正
    w2[1, 0] = -4.0
    w2[3, 0] = 4.0
    # 第二个隐单元留空，两个动作不用它
    return w1, b1, w2, b2


def build_diff_net_low():
    """方案 F：在 E 的基础上加「球低才动」的门控。

    球在高位时乱动没意义，还容易把挡板带偏；只在球进入下半场（第 5 行以下）
    时才响应位置差。做法是把 h1 作为低位指示器，用 w2 把它加到左右移上。
    """
    w1 = np.zeros((D_H, D_IN))
    b1 = np.zeros(D_H)
    scale = 4.0 / 4.5
    for y in range(10):
        for x in range(10):
            w1[0, idx(y, x, 1)] = scale * x
            if y >= 5:
                w1[1, idx(y, x, 1)] = 1.0     # 低位计数：球越低，h1 越大
    for pos in range(10):
        w1[0, idx(9, pos, 0)] = -scale * pos

    w2 = np.zeros((D_OUT, D_H))
    b2 = np.full(D_OUT, -6.0)
    b2[0] = 0.0
    b2[1] = -2.5
    b2[3] = -2.5
    w2[1, 0] = -4.0
    w2[3, 0] = 4.0
    w2[1, 1] = 1.2     # 球低 → 更容易触发移动
    w2[3, 1] = 1.2
    return w1, b1, w2, b2


def build_pd_net():
    """方案 G：比例 + 微分（PD）控制。

    h0 = tanh(a*(球列 − 挡板列))       比例项：现在的偏差
    h1 = tanh(b*(球列 − 轨迹列))       微分项：球的水平速度

    右移 logit = -1 + c*h0 + d*h1
    左移 logit = -1 − c*h0 − d*h1
    不动 logit = 0

    速度项让挡板提前往球要去的方向偏，减少「一直差一格追着跑」的现象。
    """
    w1 = np.zeros((D_H, D_IN))
    b1 = np.zeros(D_H)
    a = 4.0 / 4.5
    b = 2.0 / 4.5
    for y in range(10):
        for x in range(10):
            w1[0, idx(y, x, 1)] = a * x
            w1[1, idx(y, x, 1)] = b * x
            w1[1, idx(y, x, 2)] = -b * x     # 减去轨迹列
    for pos in range(10):
        w1[0, idx(9, pos, 0)] = -a * pos

    w2 = np.zeros((D_OUT, D_H))
    b2 = np.full(D_OUT, -6.0)
    b2[0] = 0.0
    b2[1] = -1.0
    b2[3] = -1.0
    w2[3, 0] = 4.0
    w2[3, 1] = 2.0
    w2[1, 0] = -4.0
    w2[1, 1] = -2.0
    return w1, b1, w2, b2


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    nets = {
        "h_position": build_position_net(),
        "h_quadrant": build_quadrant_net(),
        "h_trail": build_trail_net(),
        "h_degenerate": build_always_left_right(),
        "h_diff": build_diff_net(),
        "h_diff_low": build_diff_net_low(),
        "h_pd": build_pd_net(),
    }
    for name, (w1, b1, w2, b2) in nets.items():
        p = OUT / ("%s.npz" % name)
        np.savez(p, w1=w1, b1=b1, w2=w2, b2=b2)
        nz = int((np.abs(w1) > 1e-9).sum())
        print("%-14s w1 非零 %4d/%d  b1=%s  b2=%s"
              % (name, nz, w1.size, np.round(b1, 2).tolist(), np.round(b2, 2).tolist()))
        print("               w2=\n%s" % np.round(w2, 2))


if __name__ == "__main__":
    main()
