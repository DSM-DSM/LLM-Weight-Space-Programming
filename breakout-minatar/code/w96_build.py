#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96 权重构造：600 → 96 → 96 → 6（67,590 参数），手算，不训练、不搜索、不跑局。

本单要在 w6d（64 单元）的基础上补的是**上升相**：w6d 的悬崖是接球那一帧
（球在第 8 行、轨迹也在第 8 行，行差 = 0）被相位单位判成「下降相」，
剩余帧数取 8−8 = 0，落点估计正好等于挡板当前位置，读数掉进死区判「不动」，
于是每轮固定丢 2~3 帧、最后差 1~2 列。补这 2~3 帧必须让网络在球还在上升时
就估出「回弹后再落到第 8 行的那一列」。

落点列（本文件的核心恒等式）
--------------------------------
球沿对角线走、每步 1 行 1 列，撞墙按 wall 折返，因此
    下降相：从 (r, c) 出发，t↓ = 8 − r 步后到第 8 行 → 列 = fold(c + s·t↓)
    上升相：从 (r, c) 出发，先在砖块行 b 回弹、再落回第 8 行
            t↑ = (r − b) + (8 − b) = r + 8 − 2b，取 b = 3（砖块最低行）→ t↑ = r + 2
            → 列 = fold(c + s·(r + 2))
fold 是撞墙回弹：fold(x) = x (x ≤ 9)，= 19 − x (x ≥ 10)；左墙 ξ ≤ −1 → fold = −x − 1。

四个线性形的阈值族（乘积项怎么落进 w1/w2）
------------------------------------------
s·t 是两个独立数据变量之积，单层线性读出做不出。本文件把它写成**阈值族**：
同一个物理落点，方向 +1 走一个线性形、方向 −1 走另一个；直飞与回弹各一个线性形。

    下降相  AD: ξ  = 球列 − 球行 + 8      AR: ρ  = 11 − 球列 + 球行 (= 19 − ξ)
            BD: ξ⁻ = 球列 + 球行 − 8      BR: ρ⁻ = 7 − 球列 − 球行  (= −ξ⁻ − 1)
    上升相  AU+: ξ↑   = 球列 + 球行 + 2    ARU+: ρ↑  = 17 − 球列 − 球行 (= 19 − ξ↑)
            AU−: ξ↑⁻  = 球列 − 球行 − 2    ARU−: ρ↑⁻ = 1 − 球列 + 球行  (= −ξ↑⁻ − 1)

每族一组饱和 tanh 阈值单元；第二层对同族阈值做累加式合取，得到「落点 ≥ τ_j」的
指示，同族指示相加 = 2·落点 − 常数；直飞族与回弹族**互补**（ξ + ρ = 19），
一个在 [0,9] 时另一个必在 [10,19] 并饱和，于是两族相加恰好 = 2·落点
（下降相 10 个阈值/族，饱和值 10；上升相 6 个阈值、阈值间隔 2，饱和值 6，
斜率是下降相的一半，因此 w3 里上升族的权重取 2 倍对齐斜率）。

相位单位（本单修的第一处结构性错误）
------------------------------------
w6d 的相位 = tanh(K·(球行 − 轨迹行) + K/2)：行差 = 0 时被判成 +1（下降相）。
但行差 = 0 只出现在三种帧上：每局第一帧（行 3，球其实在下落）、砖块回弹帧
（行 4，球已改为下落）、**接球帧（行 8，球已改为上升）**。前两种该判下降、
第三种该判上升。本文件用一个线性形把三者分开：
    PH = tanh(15·球行 − 18·轨迹行 + 15)
    = tanh(3·(6·(球行 − 轨迹行) − 球行 + 5))
    (球行=8, 轨迹=8) → −9 → 上升   |  (球行=4, 轨迹=4) → +3 → 下降
    (球行=3, 轨迹=3) → +6 → 下降   |  (球行=4, 轨迹=5) → −15 → 上升
    (球行=0, 轨迹=1) → −3 → 上升（w6d 的偏置写法在这一帧给出 0，两相都不激活，
     这是本版必须补的边界：整局第一帧之外，球行 0 只能出现在上升相）
（这些数不是搜出来的：解的是「行差 = 0 且行 ≥ 7 判上升、行差 = 0 且行 ≤ 5 判下降，
行差 = ±1 判 ±1」这组不等式，取了一个满足全部约束的整数解。）

方向单位（第二处结构性错误）
----------------------------
w6d 的方向 = tanh(K·(球列 − 轨迹列) + K/2)：球列 = 轨迹列（撞墙停留帧、每局第一帧）
时一律判「+1」。左墙停留帧的真实方向确实是 +1，但**右墙停留帧是 −1**；
判反的后果不是差 1 列，而是把落点估到镜像位置（差 2t 列）。
本文件把方向改成带球列的线性形：
    S+ = tanh(34·球列 − 40·轨迹列 + 27)
（解同一组不等式：球列−轨迹列 = +1 时全为 +1、= −1 时全为 −1、
球列 = 轨迹列 = 0 → +1、球列 = 轨迹列 = 9 → −1。）

可切换开关（每轮只翻一处，便于归因）
------------------------------------
    phase_fix      : 相位单位用带「行 8 例外」的线性形（否则退回 w6d 写法）
    dir_wall_fix   : 方向单位带球列修正（否则退回 w6d 写法）
    use_asc        : 上升相四族（AU+/ARU+/AU−/ARU−）
    asc_w          : w3 里上升族权重倍数（解析值 2.0：上升族是 6 阈值、间隔 2 列，
                     直飞+回弹互补后和式 Σ=2·#{τ<L} 每 2 列才涨 2（斜率 1 列/度量），
                     而下降族 10 阈值间隔 1 列、Σ=2L−10（斜率 2），故上升族权重取 2 倍对齐）
    lead           : 瞄准加领先（补偿 sticky 0.1，按方向）
    dz             : 死区半宽（1.0 = 半列）
    k_s, K_e, K_g, K_c, K_off, C_out : 结构常数
纪律：不含任何梯度/训练/随机搜索；校准只允许解方程（3 个未知量、3 个探针状态
线性求解，见 calibrate()）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CODE = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\code")
OUT_NPZ = ROOT / "w96_dsh.npz"
OUT_JSON = ROOT / "w96_build_report.json"

N_ROW, N_COL, N_CH = 10, 10, 6
D_IN, H1, H2, D_OUT = 600, 96, 96, 6

# ---------------------------------------------------------------- 单元编号表
U_AD = list(range(0, 10))          # 下降相 方向 +1 直飞   10
U_AR = list(range(10, 20))         # 下降相 方向 +1 回弹   10
U_BD = list(range(20, 30))         # 下降相 方向 −1 直飞   10
U_BR = list(range(30, 40))         # 下降相 方向 −1 回弹   10
U_PD = list(range(40, 49))         # 挡板累积              9
U_SP, U_SM = 49, 50                # 方向 +1 / −1          2
U_PH = 51                          # 相位                  1
U_AUP = list(range(52, 58))        # 上升相 +1 直飞        6
U_AUM = list(range(58, 64))        # 上升相 −1 直飞        6
U_ARUP = list(range(64, 70))       # 上升相 +1 回弹        6
U_ARUM = list(range(70, 76))       # 上升相 −1 回弹        6
U_DYP, U_DY2 = 76, 77              # 相位原形 / 严格下降相（诊断与合取用）
U_ROWHI, U_ROWLO = 78, 79          # 球行 ≥ 8 / 球行 ≤ 4
U_BRKC = 80                        # 砖块总数（回弹点可用性）
U_BCOL0, U_BCOL9 = 81, 82          # 球在第 0 列 / 第 9 列
U_SZ_S, U_SZ_M = 83, 84            # 撞墙停留帧（球列 = 轨迹列）的 +1 / −1 原形
U_CONST = 95                       # 常数 +1（合取用）

C_AD = list(range(0, 10))
C_AR = list(range(10, 20))
C_BD = list(range(20, 30))
C_BR = list(range(30, 40))
C_PD = list(range(40, 49))
C_AUP = list(range(50, 56))
C_AUM = list(range(56, 62))
C_ARUP = list(range(62, 68))
C_ARUM = list(range(68, 74))
C_ASC = 74                         # 相位常数（+1 上升 / −1 下降）
C_XSTILL = 75                      # 撞墙停留帧
C_LWALL = 76                       # 撞墙停留 @ 左墙
C_RWALL = 77                       # 撞墙停留 @ 右墙
C_CATCH = 78                       # 接球帧（行差 0 且行 8 且判上升）
C_CONST = 79                       # 常数 +1
C_SPD = 80                         # 方向常数 @ 下降相（+1 = 方向 +1 且下降）
C_SPA = 81                         # 方向常数 @ 上升相（+1 = 方向 +1 且上升）
CALIB_UNITS = (C_CONST, C_SPD, C_SPA, C_ASC)

P0 = dict(
    k_s=0.60,          # 阈值族软化尺度（tanh(k_s·(f − τ))）
    K_e=4.0,           # 挡板累积单元斜率
    K_g=6.0,           # 方向/判别单元斜率
    K_dy=12.0,         # 相位原形斜率（退回 w6d 写法时用）
    K_c=6.0,           # 第二层合取斜率（把软阶梯的差值放大成硬指示）
    K_off=150.0,       # 选通惩罚（软选通；必须大于 Kc·max|Σh1| ≈ 6·10）
    K_p=1.0,           # 挡板副本权重
    C_out=8.0,         # 读数斜率（每列 2·C_out 度量单位）
    dz=1.5,            # 死区半宽（度量单位，1.5 = 0.75 列；由合成状态一致率定，见 w96_build_report.json）
    calib=(0.0, 0.0, 0.0, 0.0),   # 四个校准系数（常数/方向@下降/方向@上升/相位），解方程定
    n_dn=10, tau_dn0=0.5, tau_dn_step=1.0,
    n_up=6, tau_up0=0.5, tau_up_step=2.0,
    asc_w=2.0,         # 上升族 w3 权重倍数（6 阈值/间隔 2 ⇒ 和式斜率是下降族的一半，取 2 倍对齐）
    lead=0.0,          # 瞄准领先（列，按方向）
    dwell=0.0,         # 撞墙停留帧修正（列，按墙侧）
    phase_fix=True, dir_wall_fix=True, use_asc=True,
)


def idx(row: int, col: int, ch: int) -> int:
    return (row * N_COL + col) * N_CH + ch


def taus_dn(p):
    return [p["tau_dn0"] + p["tau_dn_step"] * j for j in range(p["n_dn"])]


def taus_up(p):
    return [p["tau_up0"] + p["tau_up_step"] * j for j in range(p["n_up"])]


def build(p=None):
    p = dict(P0 if p is None else p)
    use_asc = p["use_asc"]
    w1 = np.zeros((H1, D_IN))
    b1 = np.zeros(H1)
    w2 = np.zeros((H2, H1))
    b2 = np.zeros(H2)
    w3 = np.zeros((D_OUT, H2))
    b3 = np.zeros(D_OUT)
    T, TU = taus_dn(p), taus_up(p)
    ks, Ke, Kg = p["k_s"], p["K_e"], p["K_g"]
    Kc, Koff, Cc = p["K_c"], p["K_off"], p["C_out"]

    # ---- h1：下降四族 ----
    for units, f in ((U_AD, lambda r, c: (c - r) + 8.0),
                     (U_AR, lambda r, c: 11.0 - c + r),
                     (U_BD, lambda r, c: (c + r) - 8.0),
                     (U_BR, lambda r, c: 7.0 - c - r)):
        for j, u in enumerate(units):
            for r in range(N_ROW):
                for c in range(N_COL):
                    w1[u, idx(r, c, 3)] = ks * f(r, c)
            b1[u] = -ks * T[j]

    # ---- h1：上升四族 ----
    if use_asc:
        for units, f in ((U_AUP, lambda r, c: (c + r) + 2.0),
                         (U_AUM, lambda r, c: (c - r) - 2.0),
                         (U_ARUP, lambda r, c: 17.0 - c - r),
                         (U_ARUM, lambda r, c: 1.0 - c + r)):
            for j, u in enumerate(units):
                for r in range(N_ROW):
                    for c in range(N_COL):
                        w1[u, idx(r, c, 3)] = ks * f(r, c)
                b1[u] = -ks * TU[j]

    # ---- h1：挡板累积（Σ_j = 2·挡板列 − 9）----
    for j, u in enumerate(U_PD, start=1):
        for c in range(N_COL):
            w1[u, idx(9, c, 0)] = Ke * (c - j + 0.5)

    # ---- h1：方向 / 相位 / 判别 ----
    for r in range(N_ROW):
        for c in range(N_COL):
            if p["dir_wall_fix"]:
                # S± = tanh(34·球列 − 40·轨迹列 + 27)：撞墙停留帧按墙侧定方向
                w1[U_SP, idx(r, c, 3)] = 34.0 * c
                w1[U_SP, idx(r, c, 4)] = -40.0 * c
                w1[U_SM, idx(r, c, 3)] = -34.0 * c
                w1[U_SM, idx(r, c, 4)] = 40.0 * c
            else:
                w1[U_SP, idx(r, c, 3)] = Kg * c
                w1[U_SP, idx(r, c, 4)] = -Kg * c
                w1[U_SM, idx(r, c, 3)] = -Kg * c
                w1[U_SM, idx(r, c, 4)] = Kg * c
            if p["phase_fix"]:
                # PH = tanh(15·球行 − 18·轨迹行 + 18)
                w1[U_PH, idx(r, c, 3)] = 15.0 * r
                w1[U_PH, idx(r, c, 4)] = -18.0 * r
            else:
                w1[U_PH, idx(r, c, 3)] = p["K_dy"] * r
                w1[U_PH, idx(r, c, 4)] = -p["K_dy"] * r
            # 诊断/合取用的原形：DYP = +1 当行差 ≥ 0，DY2 = +1 当行差 ≥ 1
            w1[U_DYP, idx(r, c, 3)] = Kg * r
            w1[U_DYP, idx(r, c, 4)] = -Kg * r
            w1[U_DY2, idx(r, c, 3)] = Kg * r
            w1[U_DY2, idx(r, c, 4)] = -Kg * r
            # 球行判别：ROWHI = +1 当球行 ≥ 8；ROWLO = +1 当球行 ≤ 4
            w1[U_ROWHI, idx(r, c, 3)] = Kg * r
            w1[U_ROWLO, idx(r, c, 3)] = -Kg * r
            # 砖块总数（行 1~3 共 30 块）
            w1[U_BRKC, idx(r, c, 2)] = 1.0
            # 球列判别
            w1[U_BCOL0, idx(r, c, 3)] = -Kg * c
            w1[U_BCOL9, idx(r, c, 3)] = Kg * c
            # 撞墙停留帧：球列 = 轨迹列（SZ_S = +1 且 SZ_M = +1 同时成立）
            w1[U_SZ_S, idx(r, c, 3)] = Kg * c
            w1[U_SZ_S, idx(r, c, 4)] = -Kg * c
            w1[U_SZ_M, idx(r, c, 3)] = -Kg * c
            w1[U_SZ_M, idx(r, c, 4)] = Kg * c
    if p["dir_wall_fix"]:
        b1[U_SP] = 27.0
        b1[U_SM] = -27.0
    else:
        b1[U_SP] = Kg * 0.5
        b1[U_SM] = -Kg * 0.5
    if p["phase_fix"]:
        b1[U_PH] = 15.0
    else:
        b1[U_PH] = p["K_dy"] * 0.5
    b1[U_DYP] = Kg * 0.5      # 行差 ≥ 0 → +1
    b1[U_DY2] = -Kg * 0.5     # 行差 ≥ 1 → +1
    b1[U_ROWHI] = -Kg * 7.5   # 行 ≥ 8 → +1
    b1[U_ROWLO] = Kg * 4.5    # 行 ≤ 4 → +1
    b1[U_BRKC] = -1.0 * 29.5  # 30 块 → +1；缺块越多越负
    b1[U_BCOL0] = Kg * 0.5
    b1[U_BCOL9] = -Kg * 8.5
    b1[U_SZ_S] = Kg * 0.5
    b1[U_SZ_M] = Kg * 0.5
    b1[U_CONST] = 6.0

    # ---- h2：同族阈值合取 + 软选通（AND = 每个门扣 0.5·K_off，门为 +1 才放行）----
    def add_family(cs, hs, taus, gates):
        theta = [sum(math.tanh(ks * (taus[j] - taus[i])) for i in range(len(taus)))
                 for j in range(len(taus))]
        for j, u in enumerate(cs):
            for h in hs:
                w2[u, h] = Kc
            bias = -Kc * theta[j]
            for sign, unit in gates:
                w2[u, unit] = sign * Koff * 0.5
                bias -= Koff * 0.5
            b2[u] = bias

    add_family(C_AD, U_AD, T, [(1.0, U_SP), (1.0, U_PH)])
    add_family(C_AR, U_AR, T, [(1.0, U_SP), (1.0, U_PH)])
    add_family(C_BD, U_BD, T, [(1.0, U_SM), (1.0, U_PH)])
    add_family(C_BR, U_BR, T, [(1.0, U_SM), (1.0, U_PH)])
    if use_asc:
        add_family(C_AUP, U_AUP, TU, [(1.0, U_SP), (-1.0, U_PH)])
        add_family(C_AUM, U_AUM, TU, [(1.0, U_SM), (-1.0, U_PH)])
        add_family(C_ARUP, U_ARUP, TU, [(1.0, U_SP), (-1.0, U_PH)])
        add_family(C_ARUM, U_ARUM, TU, [(1.0, U_SM), (-1.0, U_PH)])

    # ---- h2：挡板副本、校准常数单元、三个判别合取 ----
    for a2, b2u in zip(C_PD, U_PD):
        w2[a2, b2u] = 10.0 * p["K_p"]
    # 常数 +1（合取用）
    w2[C_CONST, U_CONST] = 20.0
    b2[C_CONST] = -10.0
    # 相位常数：PH = −1（上升）→ +1；PH = +1（下降）→ −1
    w2[C_ASC, U_PH] = -20.0
    # 方向常数 @ 下降相：S+ = +1 且 PH = +1 → +1，其余 −1
    w2[C_SPD, U_SP] = 20.0
    w2[C_SPD, U_PH] = 20.0
    b2[C_SPD] = -20.0
    # 方向常数 @ 上升相：S+ = +1 且 PH = −1 → +1，其余 −1
    w2[C_SPA, U_SP] = 20.0
    w2[C_SPA, U_PH] = -20.0
    b2[C_SPA] = -20.0
    # 撞墙停留：SZ_S = +1 且 SZ_M = +1
    w2[C_XSTILL, U_SZ_S] = 20.0
    w2[C_XSTILL, U_SZ_M] = 20.0
    b2[C_XSTILL] = -20.0
    # 左墙：再加球列 = 0
    w2[C_LWALL, U_SZ_S] = 20.0
    w2[C_LWALL, U_SZ_M] = 20.0
    w2[C_LWALL, U_BCOL0] = 20.0
    b2[C_LWALL] = -40.0
    # 右墙：再加球列 = 9
    w2[C_RWALL, U_SZ_S] = 20.0
    w2[C_RWALL, U_SZ_M] = 20.0
    w2[C_RWALL, U_BCOL9] = 20.0
    b2[C_RWALL] = -40.0
    # 接球帧：行差 ≥ 0（DYP = +1）且行差 < 1（DY2 = −1）且判上升（PH = −1）
    w2[C_CATCH, U_DYP] = 20.0
    w2[C_CATCH, U_DY2] = -20.0
    w2[C_CATCH, U_PH] = -20.0
    b2[C_CATCH] = -40.0

    # ---- w3：读数（a3 = 右，a1 = 左）----
    lead = p["lead"]
    for u in C_AD + C_AR + C_BD + C_BR:
        w3[3, u] = Cc
        w3[1, u] = -Cc
    if use_asc:
        for u in C_AUP + C_AUM + C_ARUP + C_ARUM:
            w3[3, u] = p["asc_w"] * Cc
            w3[1, u] = -p["asc_w"] * Cc
    # 四个校准常数单元（常数 / 方向@下降 / 方向@上升 / 相位），系数由 calibrate() 解方程定
    for u, c in zip(CALIB_UNITS, p["calib"]):
        w3[3, u] = Cc * c
        w3[1, u] = -Cc * c
    for u in C_PD:
        w3[3, u] = -Cc
        w3[1, u] = +Cc
    if abs(p["dwell"]) > 0:
        for u, sgn in ((C_LWALL, +1.0), (C_RWALL, -1.0)):
            w3[3, u] = sgn * p["dwell"] * Cc
            w3[1, u] = -sgn * p["dwell"] * Cc
    dz = p["dz"]
    b3[3] = -Cc * dz + 2.0 * Cc * lead
    b3[1] = -Cc * dz - 2.0 * Cc * lead
    b3[0] = 0.0
    for a in (2, 4, 5):
        b3[a] = -12.0
    return dict(w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3)


def n_params(net):
    return sum(int(net[k].size) for k in ("w1", "b1", "w2", "b2", "w3", "b3"))


def forward(net, x):
    h1 = np.tanh(net["w1"] @ x + net["b1"])
    h2 = np.tanh(net["w2"] @ h1 + net["b2"])
    return net["w3"] @ h2 + net["b3"], h1, h2


# ---------------------------------------------------------------- 合成状态网格
def land_col(b, s, t):
    """从列 b 以方向 s 走 t 步后在第 8 行的列（撞墙折返）。"""
    x, d = b, s
    for _ in range(int(t)):
        nx = x + d
        if nx < 0:
            nx, d = 0, -d
        elif nx > N_COL - 1:
            nx, d = N_COL - 1, -d
        x = nx
    return x


def make_state(r, c, tr, tc, pad):
    st = np.zeros((N_ROW, N_COL, 4), dtype=bool)
    st[r, c, 1] = True
    st[tr, tc, 2] = True
    st[9, pad, 0] = True
    st[1:4, :, 3] = True
    return st


def state_grid(include_xstill=True):
    """返回 (r, c, tr, tc, s, phase)；phase = +1 下降 / −1 上升。

    球行 9 的帧在游戏里不存在（球一踏进第 9 行就立刻被挡板弹回或判死），故跳过。
    """
    out = []
    for r in range(0, 9):
        for c in range(N_COL):
            for s in (1, -1):
                tr, tc = r - 1, c - s
                if 0 <= tr < N_ROW and 0 <= tc < N_COL:
                    out.append((r, c, tr, tc, s, 1))
                tr, tc = r + 1, c - s
                if 0 <= tr < N_ROW and 0 <= tc < N_COL:
                    out.append((r, c, tr, tc, s, -1))
            if include_xstill and c in (0, N_COL - 1):
                for ph, tr in ((1, r - 1), (-1, r + 1)):
                    if 0 <= tr < N_ROW:
                        # 撞墙停留帧：球列 = 轨迹列；方向由墙侧定（左 +1 / 右 −1）
                        out.append((r, c, tr, c, 1 if c == 0 else -1, ph))
    return out


def true_landing(r, c, tr, tc, s, phase):
    if phase > 0:
        t = 8 - r
    else:
        t = r + 2
    return land_col(c, s, t)


def evaluate(net, enc, verbose=False, limit_fails=8):
    ok = {1: [0, 0], -1: [0, 0]}
    ok_up4 = [0, 0]        # 上升相 b=3 假设的适用区（球行 ≥ 4）
    fails = {1: [], -1: []}
    for (r, c, tr, tc, s, phase) in state_grid():
        for pad in range(N_COL):
            x = enc.flatten(enc.encode(make_state(r, c, tr, tc, pad))).astype(np.float64)
            logits, _, _ = forward(net, x)
            a = int(np.argmax(logits))
            L = true_landing(r, c, tr, tc, s, phase)
            d = L - pad
            want = 3 if d >= 1 else (1 if d <= -1 else 0)
            ok[phase][0] += int(a == want)
            ok[phase][1] += 1
            if phase < 0 and r >= 4:
                ok_up4[0] += int(a == want)
                ok_up4[1] += 1
            if a != want and len(fails[phase]) < limit_fails:
                fails[phase].append(dict(r=r, c=c, tr=tr, tc=tc, s=s,
                                        phase=phase, land=L, pad=pad, got=a,
                                        diff=round(float(logits[3] - logits[1]), 2)))
    res = dict(agree_dn=ok[1][0] / max(ok[1][1], 1),
               agree_up=ok[-1][0] / max(ok[-1][1], 1),
               agree_up_r4=ok_up4[0] / max(ok_up4[1], 1),
               agree_all=(ok[1][0] + ok[-1][0]) / max(ok[1][1] + ok[-1][1], 1),
               n=ok[1][1] + ok[-1][1], n_up_r4=ok_up4[1], fails=fails)
    if verbose:
        for ph, lab in ((1, "下降"), (-1, "上升")):
            print("  %s相 top 失误：" % lab)
            for z in res["fails"][ph]:
                print("   ", z)
    return res


def _probe_state(enc, p, r, c, tr, tc, pad):
    net = build(p)
    x = enc.flatten(enc.encode(make_state(r, c, tr, tc, pad))).astype(np.float64)
    lg, _, h2 = forward(net, x)
    return float(lg[3] - lg[1]), h2


# 校准探针：全部取「落点 = 挡板」的帧，覆盖四个族各自会走进的分支
PROBES = [
    (6, 3, 5, 2, 1, 1),     # 下降相 方向 +1 直飞
    (6, 6, 5, 7, 1, -1),    # 下降相 方向 −1 直飞
    (4, 1, 3, 2, 1, -1),    # 下降相 方向 −1 左墙折返（B 族直飞族全不满足的那一支）
    (4, 2, 5, 1, -1, 1),    # 上升相 方向 +1，落点 8（偶）
    (5, 0, 6, 1, -1, 1),    # 上升相 方向 +1，落点 7（奇）
    (4, 7, 5, 8, -1, -1),   # 上升相 方向 −1
    (6, 3, 7, 4, -1, -1),   # 上升相 方向 −1 左墙折返
]


def calibrate(enc, p):
    """解 4 个校准系数（常数 / 方向@下降 / 方向@上升 / 相位），使探针处读数为 0。

    读数对这 4 个系数是严格线性的（每个系数乘一个 ±1 的 h2 单元），
    所以这是 4 元线性最小二乘（7 个探针过定），不是搜索。
    为什么需要 4 个而不是 1 个：四个族里「回弹族饱和到 +10」的只有 A 族，
    B 族的回弹族在直飞分支饱和到 −10（左墙折返式 fold = −x−1 与右墙 19−x 不对称），
    于是方向 × 相位会留下 4 个互不相同的常数（下降 A/B 与上升 A/B 各一）。
    """
    p2 = dict(p)
    p2["calib"] = (0.0, 0.0, 0.0, 0.0)
    rows, rhs, probes = [], [], []
    Cc = p["C_out"]
    for (r, c, tr, tc, phase, s) in PROBES:
        pad = true_landing(r, c, tr, tc, s, phase)
        base, h2 = _probe_state(enc, p2, r, c, tr, tc, pad)
        vals = [float(h2[u]) for u in CALIB_UNITS]
        rows.append([2.0 * Cc * v for v in vals])
        rhs.append(-base)
        probes.append((r, c, tr, tc, pad, phase))
    coeff, *_ = np.linalg.lstsq(np.asarray(rows, dtype=np.float64),
                               np.asarray(rhs, dtype=np.float64), rcond=None)
    p2["calib"] = tuple(float(v) for v in coeff)
    resid = []
    for (r, c, tr, tc, pad, phase) in probes:
        d, _ = _probe_state(enc, p2, r, c, tr, tc, pad)
        resid.append(round(d, 4))
    return p2, dict(calib=[round(float(v), 6) for v in coeff], probe_resid=resid,
                    probes=[{"r": r, "c": c, "tr": tr, "tc": tc, "pad": pad, "phase": ph}
                            for (r, c, tr, tc, pad, ph) in probes])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--no-asc", action="store_true")
    ap.add_argument("--no-phase-fix", action="store_true")
    ap.add_argument("--no-dir-wall-fix", action="store_true")
    a = ap.parse_args()

    spec = importlib.util.spec_from_file_location("w96_encode6", CODE / "encode6.py")
    enc = importlib.util.module_from_spec(spec)
    sys.modules["w96_encode6"] = enc
    spec.loader.exec_module(enc)

    p = dict(P0)
    p["use_asc"] = not a.no_asc
    p["phase_fix"] = not a.no_phase_fix
    p["dir_wall_fix"] = not a.no_dir_wall_fix
    net = build(p)
    print("参数量实测 = %d（应为 67,590）" % n_params(net))
    assert n_params(net) == 67590, n_params(net)

    p, cal = calibrate(enc, p)
    p["calib"] = tuple(cal["calib"])
    net = build(p)
    print("校准：calib=%s 探针残差=%s" % (cal["calib"], cal["probe_resid"]))
    ev = evaluate(net, enc, verbose=True)
    print("动作一致率：下降相 %.4f / 上升相 %.4f（其中球行 ≥ 4 的 b=3 适用区 %.4f，n=%d）/ 全体 %.4f"
          "（n=%d，合成状态，不跑局）"
          % (ev["agree_dn"], ev["agree_up"], ev["agree_up_r4"], ev["n_up_r4"],
             ev["agree_all"], ev["n"]))

    if a.save:
        np.savez(OUT_NPZ, **net)
        print("已写", OUT_NPZ.name)
    if a.report:
        rep = dict(params=p, n_params=n_params(net), calib=cal,
                   agree_dn=ev["agree_dn"], agree_up=ev["agree_up"],
                   agree_up_r4=ev["agree_up_r4"], n_up_r4=ev["n_up_r4"],
                   agree_all=ev["agree_all"], n_states=ev["n"])
        OUT_JSON.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print("已写", OUT_JSON.name)


if __name__ == "__main__":
    main()
