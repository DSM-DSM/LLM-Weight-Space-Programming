#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w128 权重构造：600 → 128 → 128 → 6（94,214 参数），手算，不训练、不搜索、不跑局。

本单在 w6d（600→64→64→6，43,014 参数）已验证的**四族线性形 + 阈值累加 + 方向软选通**
乘积项之上，把隐层从 64 扩到 128，专门补上升相四族（24 单元）与回弹族（12 单元）。

一、先把上一版对物理的一处误读写清楚
--------------------------------
Breakout 源码（code/env/minatar_breakout.py:62-96）里，**撞墙、撞砖、撞顶、接球四种反弹都只
翻转竖直方向**（映射 [3,2,1,0]：up-left→down-left、up-right→down-right…），水平方向只有
撞墙时被夹到边界并翻向。所以球被挡板接起之后，**整个上升与下落过程水平方向不变**，
"到第 8 行时的球列"就是

    L = path(c, dx, t)        # path 每帧 x += dx，出界夹到 0/9 并翻向（与游戏逐帧等价）
    t↓ = 8 − r                # 下降相：到第 8 行（挡板接球位）还剩的帧数
    t↑ = r + 2                # 上升相：在第 3 行（砖层前沿）折返，再落到第 8 行
    t↑0 = r + 8               # 上升相第二假设：球已越过砖层前沿，在第 0 行折返

w6d 的 ξ↑ = c + r + 2 在"折返发生在第 3 行"这一点上是对的；它真正的缺口是**没有折返族**：
ξ↑ 超过 9 时必须走 19 − ξ↑，否则落点被估到墙外。本版上升相按"直线族 + 折返族"成对建
（与下降相 AD/AR、BD/BR 完全同构），并给"已越过砖层前沿的球"单独一对假设族。

二、单元分配（128 + 128）
------------------------
h1（特征层，128）
  0–9    AD  下降 方向+1 直线  ξ = c − r + 8      τ=0.5+1.0j  (10)
  10–19  AR  下降 方向+1 折返  19 − ξ            τ=0.5+1.0j  (10)
  20–29  BD  下降 方向−1 直线  ξ⁻ = c + r − 8     τ=0.5+1.0j  (10)
  30–39  BR  下降 方向−1 折返  −ξ⁻ − 1           τ=0.5+1.0j  (10)
  40–48  PD  挡板累积族        Σ K_e(c − j + 0.5)              (9)
  49–50  SP/SM 水平方向符号 ±1                                 (2)
  51     DY  相位（行差）±1                                    (1)
  52–57  AUP_S 上升 方向+1 直线（第 3 行折返）ξ↑ = c + r + 2   τ=0.5+1.8j (6)
  58–63  AUP_F 上升 方向+1 折返  17 − c − r                    τ=0.5+1.8j (6)
  64–69  AUM_S 上升 方向−1 直线  ξ↑⁻ = c − r − 2               τ=0.5+1.8j (6)
  70–75  AUM_F 上升 方向−1 折返  1 − c + r                     τ=0.5+1.8j (6)
  76–81  BCP   回弹点 方向+1  cb = c + r − 3                  τ=0.5+1.8j (6)
  82–87  BCM   回弹点 方向−1  cb = c − r + 3                  τ=0.5+1.8j (6)
  88–93  AUP0_S 上升 方向+1 直线（第 0 行折返）ξ↑0 = c + r + 8  τ=0.5+1.8j (6)
  94–99  AUP0_F 上升 方向+1 折返  11 − c − r                   τ=0.5+1.8j (6)
  100–105 AUM0_S 上升 方向−1 直线  ξ↑0⁻ = c − r − 8            τ=0.5+1.8j (6)
  106–111 AUM0_F 上升 方向−1 折返  r + 7 − c                   τ=0.5+1.8j (6)
  112     U_RLO 球行带指示 [r ≤ 2]                              (1)
  113     U_RHI 球行带指示 [r ≥ 3]                              (1)
  114–127 备用                                                (14)

h2（读出层，128）
  0–39    下降四族同族合取（40）      40–48 挡板副本（9）      49 C_SP（1）
  50–73   上升四族（第 3 行折返）合取（24）
  74–85   回弹两族合取（12，第 0 轮读出口权重 0）
  86–90   五个 0/1 常数补偿掩膜（下降 / 上升+1 高带 / 上升+1 低带 / 上升−1 高带 / 上升−1 低带）
  91–114  上升第二对假设四族合取（24）
  115–127 备用（13）

三、读数层（w3）与常数记账
----------------------------
    logit3 = Cc(M + β − dz),   logit1 = Cc(−M − β − dz)
M 为度量（2 个单位 = 1 列），dz = 1 个单位 = 0.5 列。四族线性形的同族累加恒等于 2·L − n，
所以下降族读出口系数 1.0、上升族 1.8（上升族阈值步长 1.8）。

被关闭的族与 pinned 的族各给常数，不同（相位 × 方向 × 球行带）角落的常数不一样。
本版不手算这些常数，而是：先按全零掩膜造网，逐角落实测"读数常数" M − 2(L − p)，
再给每个角落一个 0/1 掩膜把该角的常数补到同一个 K（掩膜是 tanh 饱和的合取单元，
权重 = K − 该角实测常数）。这是解方程 + 实测对账，不是搜索；`solve_comps` 会断言
五个角的常数跨度 < 0.05。

纪律：不含任何梯度/训练/随机搜索；所有数字都是结构常数的解析函数，校准只允许"解方程"。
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
OUT_NPZ = ROOT / "w128_dsh.npz"
OUT_JSON = ROOT / "w128_build_report.json"

N_ROW, N_COL, N_CH = 10, 10, 6
D_IN, H1, H2, D_OUT = 600, 128, 128, 6
N_PARAM_EXPECT = 94214

# ---------------------------------------------------------------- 参数
P0 = dict(
    # 结构常数（与 w6d 相同的那批）
    k_s=0.55, K_e=4.0, K_g=6.0, K_dy=12.0, K_c=1.0, K_off=40.0, K_p=1.0,
    C_out=8.0, dz=1.0, beta0=0.0,
    # 下降四族：阈值 0.5 + 1.0j，10 个
    n_dn=10, tau_dn0=0.5, tau_dn_step=1.0,
    # 上升四族：阈值 0.5 + 1.8j，6 个（步长 1.8 让"折返族在整段内 pinned"与
    # "直线族窗口覆盖 0–9"同时成立；步长 2.0 会在 ξ↑=10 处漏 pin）
    n_up=6, tau_up0=0.5, tau_up_step=1.8, asc_coef=1.8,
    # 回弹族
    n_bc=6, tau_bc0=0.5, tau_bc_step=1.8, bc_coef=1.8, bounce_w=0.0,
    # 相位/方向处理
    dy0=0.0,            # DY 的偏置（行差 0 归哪一相）；−K_dy·0.5 = 行差 0 归上升相
    # 两对上升假设族各自的"折返行"：t↑ = r + 8 − 2·T（T=3 → t=r+2；T=0 → t=r+8；T=2 → t=r+4）
    turn_hi=3, turn_lo=0,
    mask_w=[0.0, 0.0, 0.0, 0.0, 0.0],   # 五个角落的常数补偿（solve_comps 重算）
    # 开关（每轮只翻一个，便于归因）
    use_asc=True, use_desc=True, use_bounce=True,
    use_asc0=False,     # 上升相第二对假设：球已越过砖层前沿（r≤2）时在第 0 行折返
)

U_AD = list(range(0, 10))
U_AR = list(range(10, 20))
U_BD = list(range(20, 30))
U_BR = list(range(30, 40))
U_PD = list(range(40, 49))
U_SP, U_SM = 49, 50
U_DY = 51
U_AUP_S = list(range(52, 58))
U_AUP_F = list(range(58, 64))
U_AUM_S = list(range(64, 70))
U_AUM_F = list(range(70, 76))
U_BCP = list(range(76, 82))
U_BCM = list(range(82, 88))
U_AUP0_S = list(range(88, 94))
U_AUP0_F = list(range(94, 100))
U_AUM0_S = list(range(100, 106))
U_AUM0_F = list(range(106, 112))
U_RLO, U_RHI = 112, 113
U_SPARE = list(range(114, 128))

C_AD = list(range(0, 10))
C_AR = list(range(10, 20))
C_BD = list(range(20, 30))
C_BR = list(range(30, 40))
C_PD = list(range(40, 49))
C_SP = 49
C_AUP_S = list(range(50, 56))
C_AUP_F = list(range(56, 62))
C_AUM_S = list(range(62, 68))
C_AUM_F = list(range(68, 74))
C_BCP = list(range(74, 80))
C_BCM = list(range(80, 86))
C_MASKS = list(range(86, 91))
C_AUP0_S = list(range(91, 97))
C_AUP0_F = list(range(97, 103))
C_AUM0_S = list(range(103, 109))
C_AUM0_F = list(range(109, 115))
C_SPARE = list(range(115, 128))


def idx(row: int, col: int, ch: int) -> int:
    return (row * N_COL + col) * N_CH + ch


def taus_dn(p):
    return [p["tau_dn0"] + p["tau_dn_step"] * j for j in range(p["n_dn"])]


def taus_up(p):
    return [p["tau_up0"] + p["tau_up_step"] * j for j in range(p["n_up"])]


def taus_bc(p):
    return [p["tau_bc0"] + p["tau_bc_step"] * j for j in range(p["n_bc"])]


def case_specs(p):
    """五个（角落 → 条件）定义。条件都是 h1 的 ±1 指示：DY 相位、SP 方向、RLO 球行带。"""
    hi = (-1.0, U_RLO)      # r ≥ 3（未越过砖层前沿）
    lo = (+1.0, U_RLO)      # r ≤ 2（已越过）
    cases = [("desc", [(+1.0, U_DY)])]
    if p["use_asc"]:
        if p["use_asc0"]:
            cases += [("asc_p_hi", [(-1.0, U_DY), (+1.0, U_SP), hi]),
                      ("asc_p_lo", [(-1.0, U_DY), (+1.0, U_SP), lo]),
                      ("asc_m_hi", [(-1.0, U_DY), (-1.0, U_SP), hi]),
                      ("asc_m_lo", [(-1.0, U_DY), (-1.0, U_SP), lo])]
        else:
            cases += [("asc_p", [(-1.0, U_DY), (+1.0, U_SP)]),
                      ("asc_m", [(-1.0, U_DY), (-1.0, U_SP)])]
    return cases


CASE_PROBES = {
    "desc": (6, 4, 5, 3, +1, +1),
    "asc_p": (5, 4, 6, 3, +1, -1),
    "asc_m": (5, 5, 6, 6, -1, -1),
    "asc_p_hi": (5, 4, 6, 3, +1, -1),
    "asc_p_lo": (1, 4, 2, 3, +1, -1),
    "asc_m_hi": (5, 5, 6, 6, -1, -1),
    "asc_m_lo": (1, 5, 2, 6, -1, -1),
}


# ---------------------------------------------------------------- 构造
def build(p=None):
    p = dict(P0 if p is None else p)
    w1 = np.zeros((H1, D_IN))
    b1 = np.zeros(H1)
    w2 = np.zeros((H2, H1))
    b2 = np.zeros(H2)
    w3 = np.zeros((D_OUT, H2))
    b3 = np.zeros(D_OUT)
    T, TU, TB = taus_dn(p), taus_up(p), taus_bc(p)
    Cc, Kc, Koff = p["C_out"], p["K_c"], p["K_off"]
    use_asc, use_desc, use_bounce = p["use_asc"], p["use_desc"], p["use_bounce"]
    use_asc0 = p["use_asc0"] and use_asc

    def ladder(units, f, taus):
        """一族阈值单元：w1 放线性形的系数，b1 放阈值。"""
        for j, u in enumerate(units):
            for r in range(N_ROW):
                for c in range(N_COL):
                    w1[u, idx(r, c, 3)] = p["k_s"] * f(r, c)
            b1[u] = -p["k_s"] * taus[j]

    # ---- h1：下降四族（与 w6d 逐位同构）----
    if use_desc:
        ladder(U_AD, lambda r, c: (c - r) + 8.0, T)
        ladder(U_AR, lambda r, c: 19.0 - ((c - r) + 8.0), T)
        ladder(U_BD, lambda r, c: (c + r) - 8.0, T)
        ladder(U_BR, lambda r, c: -((c + r) - 8.0) - 1.0, T)

    # ---- h1：上升四族（第一对假设：在第 turn_hi 行折返）----
    if use_asc:
        off_hi = 8.0 - 2.0 * p["turn_hi"]      # t↑ = r + off_hi
        off_lo = 8.0 - 2.0 * p["turn_lo"]
        ladder(U_AUP_S, lambda r, c: (c + r) + off_hi, TU)
        ladder(U_AUP_F, lambda r, c: 19.0 - off_hi - (c + r), TU)
        ladder(U_AUM_S, lambda r, c: (c - r) - off_hi, TU)
        ladder(U_AUM_F, lambda r, c: (r - c) + off_hi - 1.0, TU)

    # ---- h1：上升四族（第二对假设：在第 turn_lo 行折返）----
    if use_asc0:
        off_lo = 8.0 - 2.0 * p["turn_lo"]
        ladder(U_AUP0_S, lambda r, c: (c + r) + off_lo, TU)
        ladder(U_AUP0_F, lambda r, c: 19.0 - off_lo - (c + r), TU)
        ladder(U_AUM0_S, lambda r, c: (c - r) - off_lo, TU)
        ladder(U_AUM0_F, lambda r, c: (r - c) + off_lo - 1.0, TU)

    # ---- h1：回弹点族（球折返后会从哪一列落下）----
    if use_bounce:
        ladder(U_BCP, lambda r, c: (c + r) - 3.0, TB)
        ladder(U_BCM, lambda r, c: (c - r) + 3.0, TB)

    # ---- h1：挡板累积族 ----
    for j, u in enumerate(U_PD, start=1):
        for c in range(N_COL):
            w1[u, idx(9, c, 0)] = p["K_e"] * (c - j + 0.5)

    # ---- h1：方向 / 相位 / 球行带 ----
    for r in range(N_ROW):
        for c in range(N_COL):
            w1[U_SP, idx(r, c, 3)] = p["K_g"] * c
            w1[U_SP, idx(r, c, 4)] = -p["K_g"] * c
            w1[U_SM, idx(r, c, 3)] = -p["K_g"] * c
            w1[U_SM, idx(r, c, 4)] = p["K_g"] * c
            w1[U_DY, idx(r, c, 3)] = p["K_dy"] * r
            w1[U_DY, idx(r, c, 4)] = -p["K_dy"] * r
            w1[U_RLO, idx(r, c, 3)] = -p["K_g"] * r
            w1[U_RHI, idx(r, c, 3)] = p["K_g"] * r
    b1[U_SP] = p["K_g"] * 0.5
    b1[U_SM] = -p["K_g"] * 0.5
    b1[U_DY] = p["dy0"]
    b1[U_RLO] = p["K_g"] * 2.5
    b1[U_RHI] = -p["K_g"] * 2.5

    # ---- h2：同族阈值合取 + 软选通 ----
    def add_family(cs, hs, taus, gates):
        theta = [sum(math.tanh(p["k_s"] * (taus[j] - taus[i])) for i in range(len(taus)))
                 for j in range(len(taus))]
        for j, u in enumerate(cs):
            for h in hs:
                w2[u, h] = Kc
            bias = -Kc * theta[j]
            for sign, unit in gates:
                w2[u, unit] = sign * Koff * 0.5
                bias -= Koff * 0.5
            b2[u] = bias

    if use_desc:
        add_family(C_AD, U_AD, T, [(1.0, U_SP), (1.0, U_DY)])
        add_family(C_AR, U_AR, T, [(1.0, U_SP), (1.0, U_DY)])
        add_family(C_BD, U_BD, T, [(1.0, U_SM), (1.0, U_DY)])
        add_family(C_BR, U_BR, T, [(1.0, U_SM), (1.0, U_DY)])
    if use_asc:
        g_hi = [(1.0, U_RHI)] if use_asc0 else []
        g_lo = [(1.0, U_RLO)] if use_asc0 else []
        add_family(C_AUP_S, U_AUP_S, TU, [(1.0, U_SP), (-1.0, U_DY)] + g_hi)
        add_family(C_AUP_F, U_AUP_F, TU, [(1.0, U_SP), (-1.0, U_DY)] + g_hi)
        add_family(C_AUM_S, U_AUM_S, TU, [(1.0, U_SM), (-1.0, U_DY)] + g_hi)
        add_family(C_AUM_F, U_AUM_F, TU, [(1.0, U_SM), (-1.0, U_DY)] + g_hi)
        if use_asc0:
            add_family(C_AUP0_S, U_AUP0_S, TU, [(1.0, U_SP), (-1.0, U_DY)] + g_lo)
            add_family(C_AUP0_F, U_AUP0_F, TU, [(1.0, U_SP), (-1.0, U_DY)] + g_lo)
            add_family(C_AUM0_S, U_AUM0_S, TU, [(1.0, U_SM), (-1.0, U_DY)] + g_lo)
            add_family(C_AUM0_F, U_AUM0_F, TU, [(1.0, U_SM), (-1.0, U_DY)] + g_lo)
    if use_bounce:
        add_family(C_BCP, U_BCP, TB, [(1.0, U_SP), (-1.0, U_DY)])
        add_family(C_BCM, U_BCM, TB, [(1.0, U_SM), (-1.0, U_DY)])

    # ---- h2：挡板副本 / 方向副本 ----
    for a, b in zip(C_PD, U_PD):
        w2[a, b] = 10.0 * p["K_p"]
    w2[C_SP, U_SP] = 10.0

    # ---- h2：五个角落的 0/1 常数补偿掩膜 ----
    # 单元值 v = tanh(scale·(Σ coef·ind − (n − 0.5))) ∈ {+1, −1}；
    # (v+1)/2 恰是"该角条件全满足"的 0/1 指示，权重 c/2 使该角加上常数 c。
    specs = case_specs(p)
    for slot, (name, conds) in enumerate(specs):
        u = C_MASKS[slot]
        n = len(conds)
        for coef, unit in conds:
            w2[u, unit] = 20.0 * coef
        b2[u] = 20.0 * (0.5 - n)

    # ---- w3：读数 ----
    def add_read(units, coef):
        for u in units:
            w3[3, u] += Cc * coef
            w3[1, u] -= Cc * coef

    if use_desc:
        add_read(C_AD + C_AR + C_BD + C_BR, 1.0)
    if use_asc:
        add_read(C_AUP_S + C_AUP_F + C_AUM_S + C_AUM_F, p["asc_coef"])
        if use_asc0:
            add_read(C_AUP0_S + C_AUP0_F + C_AUM0_S + C_AUM0_F, p["asc_coef"])
    if use_bounce and p["bounce_w"]:
        add_read(C_BCP + C_BCM, p["bc_coef"] * p["bounce_w"])
    # 方向副本：补下降相两族 pinned 常数的不对称（w6d 的 −10Cc·SP）
    w3[3, C_SP] += -Cc * 10.0
    w3[1, C_SP] += +Cc * 10.0
    # 挡板
    for u in C_PD:
        w3[3, u] += -Cc * 1.0
        w3[1, u] += +Cc * 1.0
    # 五个角落补偿（掩膜 0/1 = (v+1)/2 ⇒ 权重 c/2）
    mw = list(p["mask_w"])
    for slot in range(len(specs)):
        c = mw[slot] if slot < len(mw) else 0.0
        u = C_MASKS[slot]
        w3[3, u] += Cc * 0.5 * c
        w3[1, u] -= Cc * 0.5 * c

    dz, beta = p["dz"], p["beta0"]
    b3[3] = Cc * (beta - dz)
    b3[1] = Cc * (-beta - dz)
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


# ---------------------------------------------------------------- 几何真值
def path(c0, dx, t):
    """与游戏逐帧等价的水平轨迹：每帧 x += dx，出界夹到 0/9 并翻向。"""
    x, d = int(c0), int(dx)
    for _ in range(int(t)):
        nx = x + d
        if nx < 0:
            nx, d = 0, -d
        elif nx > N_COL - 1:
            nx, d = N_COL - 1, -d
        x = nx
    return x


def frames_to_row8(r, dyv, turn_row=3):
    """到第 8 行还剩几帧。

    dyv=+1 下降相：8 − r（r=9 是接球帧，按 0 处理 → 落点就是球当前列）。
    dyv=−1 上升相：球未越过砖层前沿（r ≥ turn_row）时在第 turn_row 行折返，已越过
    （r < turn_row）时按物理只能升到第 0 行再下来。这个"折返行随高度切换"是上升相
    **固有**的不确定源（由砖块缺口决定），第一对假设族管折返在第 3 行，第二对管第 0 行。
    """
    if dyv > 0:
        return max(8 - r, 0)
    t = turn_row if r >= turn_row else 0
    return (r - t) + (8 - t)


def true_landing(r, c, s, dyv, turn_row=3):
    return path(c, s, frames_to_row8(r, dyv, turn_row))


def bounce_col(r, c, s, turn_row=3):
    return path(c, s, max(r - turn_row, 0))


def first_after_top_col(r, c, s, turn_row=3):
    return path(c, s, max(r - turn_row, 0) + 1)


def state_grid(include_asc=True, include_stale=False, include_dwell=False):
    out = []
    for r in range(N_ROW):
        for c in range(N_COL):
            for s in (1, -1):
                for dyv in ((1,) if not include_asc else (1, -1)):
                    tr, tc = r - dyv, c - s
                    if 0 <= tr < N_ROW and 0 <= tc < N_COL:
                        out.append((r, c, tr, tc, s, dyv))
                if include_stale:
                    tr, tc = r, c - s
                    if 0 <= tc < N_COL:
                        out.append((r, c, tr, tc, s, 1))
            if include_dwell and c in (0, N_COL - 1):
                for dyv in (1, -1):
                    tr, tc = r - dyv, c
                    if 0 <= tr < N_ROW:
                        out.append((r, c, tr, tc, 0, dyv))
    return out


def make_state(r, c, tr, tc, pad):
    st = np.zeros((N_ROW, N_COL, 4), dtype=bool)
    st[r, c, 1] = True
    st[tr, tc, 2] = True
    st[9, pad, 0] = True
    st[1:4, :, 3] = True
    return st


# ---------------------------------------------------------------- 校准
def measure(net, enc, p, r, c, tr, tc, pad):
    """返回 (读数 M, 隐含落点 L̂)。M 用 w3[3] 点乘 h2 除以 Cc。"""
    x = enc.flatten(enc.encode(make_state(r, c, tr, tc, pad))).astype(np.float64)
    _, _, h2 = forward(net, x)
    return float(np.dot(net["w3"][3], h2) / p["C_out"])


def solve_comps(enc, p=None):
    """给每个（相位 × 方向 × 球行带）角落解一个常数补偿。

    做法：先把掩膜权重清零造网 → 逐角落实测"读数常数" const = M − 2(L − p) →
    该角落的掩膜权重取 K − const（K 取下降相角的常数）。0/1 掩膜只在它自己的角落
    等于 +1，因此每个角落的常数都被补到同一个 K。这是实测对账 + 解方程，不是搜索。
    """
    p = dict(P0 if p is None else p)
    p["mask_w"] = [0.0] * len(C_MASKS)
    net0 = build(p)
    specs = case_specs(p)
    consts = {}
    for name, _ in specs:
        r, c, tr, tc, s, dyv = CASE_PROBES[name]
        consts[name] = measure(net0, enc, p, r, c, tr, tc, 4) \
            - 2.0 * (true_landing(r, c, s, dyv) - 4)
    K = consts["desc"]
    mw = [0.0] * len(C_MASKS)
    for slot, (name, _) in enumerate(specs):
        mw[slot] = K - consts[name]

    # 验算：补完之后五个角落的常数必须一致
    p2 = dict(p)
    p2["mask_w"] = mw
    net1 = build(p2)
    keeps = {}
    for name, _ in specs:
        r, c, tr, tc, s, dyv = CASE_PROBES[name]
        keeps[name] = measure(net1, enc, p2, r, c, tr, tc, 4) \
            - 2.0 * (true_landing(r, c, s, dyv) - 4)
    spread = max(keeps.values()) - min(keeps.values())
    if spread > 0.05:
        raise RuntimeError("常数补偿没配平：角落常数跨度 %.4f（应 < 0.05）：%s"
                           % (spread, {k: round(v, 3) for k, v in keeps.items()}))
    return dict(mask_w=mw, consts={k: round(v, 3) for k, v in consts.items()},
                const_after={k: round(v, 3) for k, v in keeps.items()},
                const_spread=float(spread))


def calibrate(net, enc, p):
    """解 β：让下降相 d=0 处读数归零（死区中心落在"落点 = 挡板"）。"""
    p2 = dict(p)
    p2["beta0"] = 0.0
    net0 = build(p2)
    m4 = measure(net0, enc, p2, 8, 4, 7, 3, 4)
    m7 = measure(net0, enc, p2, 8, 7, 7, 6, 7)
    K = 0.5 * ((m4 - 2.0 * (4 - 4)) + (m7 - 2.0 * (7 - 7)))
    return float(-K), float(m4), float(m7), float(K)


def evaluate(net, enc, turn_row=3, verbose=False):
    """合成状态上的动作一致率：落点 − 挡板 ≥1 走右(a3)、≤−1 走左(a1)、否则不动(a0)。"""
    ok = {1: [0, 0], -1: [0, 0]}
    sub = {"up_ge3": [0, 0], "up_lt3": [0, 0], "dn_lt9": [0, 0]}
    fails = {1: [], -1: []}
    by_r = {}
    for (r, c, tr, tc, s, dyv) in state_grid(include_asc=True):
        L = true_landing(r, c, s, dyv, turn_row)
        for pad in range(N_COL):
            x = enc.flatten(enc.encode(make_state(r, c, tr, tc, pad))).astype(np.float64)
            logits, _, h2 = forward(net, x)
            a = int(np.argmax(logits))
            d = L - pad
            want = 3 if d >= 1 else (1 if d <= -1 else 0)
            hit = int(a == want)
            ok[dyv][0] += hit
            ok[dyv][1] += 1
            key = "%s_r%d" % ("up" if dyv < 0 else "dn", r)
            by_r.setdefault(key, [0, 0])
            by_r[key][0] += hit
            by_r[key][1] += 1
            if dyv < 0:
                k2 = "up_ge3" if r >= turn_row else "up_lt3"
            else:
                k2 = "dn_lt9" if r < 9 else None
            if k2:
                sub[k2][0] += hit
                sub[k2][1] += 1
            if a != want and len(fails[dyv]) < 8:
                fails[dyv].append((r, c, tr, tc, s, L, pad,
                                   round(float(logits[3] - logits[1]), 2)))
    res = dict(agree_dn=ok[1][0] / max(ok[1][1], 1),
               agree_up=ok[-1][0] / max(ok[-1][1], 1),
               agree_all=(ok[1][0] + ok[-1][0]) / max(ok[1][1] + ok[-1][1], 1),
               agree_up_ge3=sub["up_ge3"][0] / max(sub["up_ge3"][1], 1),
               agree_up_lt3=sub["up_lt3"][0] / max(sub["up_lt3"][1], 1),
               agree_dn_lt9=sub["dn_lt9"][0] / max(sub["dn_lt9"][1], 1),
               n=ok[1][1] + ok[-1][1],
               by_r={k: round(v[0] / max(v[1], 1), 4) for k, v in sorted(by_r.items())},
               fails=fails)
    if verbose:
        for ph, lab in ((1, "下降"), (-1, "上升")):
            print("  %s相 top 失误（r c tr tc s 落点 挡板 logitR-L）：" % lab)
            for z in res["fails"][ph]:
                print("   ", z)
    return res


def make_net(enc, p=None, verbose=True):
    """完整流程：解五角常数补偿 → 解 β → 返回 net 与报告。"""
    p = dict(P0 if p is None else p)
    comps = solve_comps(enc, p)
    p["mask_w"] = comps["mask_w"]
    net = build(p)
    beta, m4, m7, K = calibrate(net, enc, p)
    p["beta0"] = round(beta, 6)
    net = build(p)
    if verbose:
        print("参数量实测 = %d（应为 94,214）" % n_params(net))
        print("角落常数（补偿前）%s" % comps["consts"])
        print("掩膜权重 %s（补后跨度 %.4f）"
              % ([round(v, 3) for v in comps["mask_w"]], comps["const_spread"]))
        print("校准 β=%.4f（读数常数 K=%.4f，探针 M(pad=4)=%.4f M(pad=7)=%.4f）"
              % (beta, K, m4, m7))
    return net, p, comps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--asc0", action="store_true")
    ap.add_argument("--no-asc", action="store_true")
    ap.add_argument("--dy0-asc", action="store_true")
    a = ap.parse_args()

    spec = importlib.util.spec_from_file_location("w128_encode6", CODE / "encode6.py")
    enc = importlib.util.module_from_spec(spec)
    sys.modules["w128_encode6"] = enc
    spec.loader.exec_module(enc)

    p = dict(P0)
    p["use_asc"] = not a.no_asc
    p["use_asc0"] = a.asc0
    if a.dy0_asc:
        p["dy0"] = -p["K_dy"] * 0.5
    net, p, comps = make_net(enc, p)
    assert n_params(net) == N_PARAM_EXPECT, n_params(net)
    ev = evaluate(net, enc, verbose=True)
    print("动作一致率：下降相 %.4f（不含 r=9 %.4f） / 上升相 %.4f（r≥3 %.4f / r<3 %.4f） / 全体 %.4f（n=%d）"
          % (ev["agree_dn"], ev["agree_dn_lt9"], ev["agree_up"], ev["agree_up_ge3"],
             ev["agree_up_lt3"], ev["agree_all"], ev["n"]))

    if a.save:
        np.savez(OUT_NPZ, **net)
        print("已写", OUT_NPZ.name)
    if a.report:
        rep = dict(params=p, n_params=n_params(net), comps=comps,
                   agree_dn=ev["agree_dn"], agree_up=ev["agree_up"],
                   agree_up_ge3=ev["agree_up_ge3"], agree_up_lt3=ev["agree_up_lt3"],
                   agree_all=ev["agree_all"], n_states=ev["n"])
        OUT_JSON.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print("已写", OUT_JSON.name)


if __name__ == "__main__":
    main()
