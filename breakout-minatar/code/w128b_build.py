#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w128b 权重构造：600 → 128 → 128 → 6（94,214 参数），手算，不训练、不搜索、不跑局。

本版在 w128 的四族线性形 + 阈值累加 + 软选通之上，补三处**构造缺失**（工单诊断：
w128 只有 58.593 就是这三条，不是容量问题），外加一处由离线测量逼出来的**合取尺度**修正。

一、相位例外（`phase_fix`，来自 w96）
    w128 的相位单元 = tanh(K_dy·(球行 − 轨迹行) + dy0)：行差 = 0 时输出 0，既不算下降也
    不算上升，两层合取全部半开、读数塌到 0，落点估计退化成「挡板当前位置」，死区判不动。
    行差 = 0 的帧有三种，必须分开：首帧（行 3，球在下落）/ 砖块回弹（行 4，球已改下落）
    → 下降；**接球帧（行 8，球已改上升）→ 上升**。一行线性形就够：
        PH = tanh(15·球行 − 18·轨迹行 + 15)
        (8,8)→−9 上升 | (4,4)→+3 下降 | (3,3)→+6 下降 | (4,5)→−15 上升 | (0,1)→−3 上升
    w96 的同容量消融值 −183.445。

二、方向墙修正（`dir_wall_fix`，来自 w96）
    w128 的方向单元 = tanh(K_g·(球列 − 轨迹列) + K_g/2)：撞墙停留帧球列 = 轨迹列 → 一律
    判 +1。左墙停留帧真值 +1，但**右墙停留帧是 −1**；判反不是差 1 列，而是把落点估到镜像
    位置（差 2t 列）。改成带球列的线性形：
        S+ = tanh(34·球列 − 40·轨迹列 + 27)
    w96 的同容量消融值 −214.900。

三、回弹族真正接进读数（`use_bounce` / `bounce_p`）
    w128 把回弹族 12 个 h2 单元建好，但 w3 权重恒 0（bounce_w = 0.0），50 次前向从没读过。
    物理上要先说清一件事：固定回弹深度 b 时「回弹点列」与「落点列」是**仿射等价**的
        cb = fold(c + s(r−b))，L = fold(cb + s(8−b))，且 |c + s(r−b)| ≤ 19 时两段折返复合
        等于一次折返 ⇒ L = cb + s(8−b) 恒成立
    所以单看信息量，回弹点族是落点族的重复——这正是 w128 那版 bounce_w = 0 的**结构原因**。
    本版的用法是：回弹族给的是**另一条同形阶梯**（阈值相差 5 列 = 2.78 个步长），与落点族
    按 (1−p, p) 相加，斜率不变（两族同形，系数之和仍给 2·X/列），但量化相位错开。w3 对
    回弹族的 L1 必须 > 0，这是本单与上一版唯一的硬差别。

四、合取尺度（`K_c` / `K_off`）—— 离线测量逼出来的
    w128 沿用 K_c = 1.0（软合取）。实测：软合取在**折返边界**（球正好落在 0 列 / 9 列）
    只饱和到 −0.95，24 个单元累积出 0.36 列的读数偏差；0.36 + 死区半宽 0.75 > 1 列，
    于是「差 1 列」的正确修正被死区吞掉。第 0 轮前向 94.5% 的掉球都是「差 1 列没动」。
    改成 w96 的 K_c = 6、K_off = 150（K_off 必须 > K_c·max|Σh1| ≈ 6·10）后，同一批折返帧
    的读数偏差从 +0.36 列降到 0.00 列。

单元分配（128 + 128，参数 94,214 一个不少；n_up / n_bc / n_d2 由 layout() 按参数算偏移）
--------------------------------------------------------------------------------------
h1   下降四族 40 + 挡板 9 + 方向 2 + 相位 1 + 上升 b=3 四族 4×n_up + 回弹点 b=3 四族
     4×n_bc + 球行带 2 + 备用
     默认 n_up = 12（步长 0.9，把上升相量化误差从 ±0.9 列降到 ±0.45 列）、n_bc = 6（步长
     1.8，与落点族的粗格对齐），备用 2。
h2   下降四族合取 40 + 挡板副本 9 + 方向副本 1 + 上升 4×n_up + 回弹 4×n_bc +
     角落掩膜 3 + 备用

读数层：logit3 = Cc(M + β − dz)、logit1 = Cc(−M − β − dz)，M = w3[3]·h2 / Cc。
四族同形累加恒等于 2·L；阈值步长 s 的族读数系数取 s（斜率 2/s × s = 2/列）。
被关闭的族按（相位 × 方向）角落给常数补偿：掩膜是 tanh 饱和的 0/1 合取，
权重 = K − 该角实测常数（解方程，不搜索）。

纪律：不含任何梯度/训练/随机搜索；所有数字是结构常数的解析函数，校准只允许解方程。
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
OUT_NPZ = ROOT / "w128b_dsh.npz"
OUT_JSON = ROOT / "w128b_build_report.json"

N_ROW, N_COL, N_CH = 10, 10, 6
D_IN, H1, H2, D_OUT = 600, 128, 128, 6
N_PARAM_EXPECT = 94214

# ---------------------------------------------------------------- 参数
P0 = dict(
    # 结构常数：K_c / K_off 取 w96 的硬合取口径（见文档第四条）；其余沿用 w128 实测口径
    k_s=0.60, K_e=4.0, K_g=6.0, K_c=6.0, K_off=150.0, K_p=1.0,
    C_out=8.0, dz=1.5, beta0=0.0,
    K_dy_old=12.0,     # 关掉相位例外时退回 w128/w6d 的相位斜率
    # 下降四族：阈值 0.5 + 1.0j（10 个，步长 1 列 ⇒ 读数系数 1.0）
    n_dn=10, tau_dn0=0.5, tau_dn_step=1.0,
    # 上升/回弹族
    n_up=12, tau_up0=0.5, tau_up_step=0.9,
    n_bc=6, tau_bc0=None, tau_bc_step=1.8,     # tau_bc0 None ⇒ 与落点族粗格对齐（自动算）
    # 族位移：t↑ = r + off（b = (8 − off)/2；主假设 b=3 ⇒ off=2）
    off_hi=2.0, off_bc=None, off_bias=0.33,
    # 三处构造的开关
    phase_fix=True, dir_wall_fix=True, use_asc=True,
    use_bounce=True, bounce_p=0.10,
    use_depth2=False, depth2_p=0.0, n_d2=6,
    # 方向墙修正 / 相位例外的线性形系数（w96 的解）
    dw_a=34.0, dw_b=-40.0, dw_c=27.0,
    ph_a=15.0, ph_b=-18.0, ph_c=15.0,
    lead=0.0,
    mask_w=[0.0, 0.0, 0.0],
)


def layout(p):
    """按参数算 h1/h2 的单元区间。返回 dict（单位置列表 + 备用列表）。"""
    n_up, n_bc = int(p["n_up"]), int(p["n_bc"])
    n_d2 = int(p["n_d2"]) if (p["use_depth2"] and p["depth2_p"]) else 0
    out = {}
    i = 0

    def take(n):
        nonlocal i
        r = list(range(i, i + n))
        i += n
        return r

    # ---- h1 ----
    out["U_AD"] = take(10)
    out["U_AR"] = take(10)
    out["U_BD"] = take(10)
    out["U_BR"] = take(10)
    out["U_PD"] = take(9)
    out["U_SP"] = take(1)[0]
    out["U_SM"] = take(1)[0]
    out["U_PH"] = take(1)[0]
    out["U_AUP_S"] = take(n_up)
    out["U_AUP_F"] = take(n_up)
    out["U_AUM_S"] = take(n_up)
    out["U_AUM_F"] = take(n_up)
    out["U_BCP"] = take(n_bc)
    out["U_BCP_F"] = take(n_bc)
    out["U_BCM"] = take(n_bc)
    out["U_BCM_F"] = take(n_bc)
    out["U_AUP2_S"] = take(n_d2)
    out["U_AUP2_F"] = take(n_d2)
    out["U_AUM2_S"] = take(n_d2)
    out["U_AUM2_F"] = take(n_d2)
    out["U_ROW"] = take(2)
    out["U_SPARE1"] = take(H1 - i)

    # ---- h2 ----
    j = 0

    def take2(n):
        nonlocal j
        r = list(range(j, j + n))
        j += n
        return r

    out["C_AD"] = take2(10)
    out["C_AR"] = take2(10)
    out["C_BD"] = take2(10)
    out["C_BR"] = take2(10)
    out["C_PD"] = take2(9)
    out["C_SP"] = take2(1)[0]
    out["C_AUP_S"] = take2(n_up)
    out["C_AUP_F"] = take2(n_up)
    out["C_AUM_S"] = take2(n_up)
    out["C_AUM_F"] = take2(n_up)
    out["C_BCP"] = take2(n_bc)
    out["C_BCP_F"] = take2(n_bc)
    out["C_BCM"] = take2(n_bc)
    out["C_BCM_F"] = take2(n_bc)
    out["C_AUP2_S"] = take2(n_d2)
    out["C_AUP2_F"] = take2(n_d2)
    out["C_AUM2_S"] = take2(n_d2)
    out["C_AUM2_F"] = take2(n_d2)
    out["C_MASKS"] = take2(3)
    out["C_SPARE"] = take2(H2 - j)
    if i > H1 or j > H2:
        raise RuntimeError("单元超出容量：h1 %d / %d，h2 %d / %d" % (i, H1, j, H2))
    out["h1_used"], out["h2_used"] = i, j
    return out


DESC_GROUPS = ("U_AD", "U_AR", "U_BD", "U_BR")
ASC_GROUPS = ("U_AUP_S", "U_AUP_F", "U_AUM_S", "U_AUM_F")
BC_GROUPS = ("U_BCP", "U_BCP_F", "U_BCM", "U_BCM_F")
D2_GROUPS = ("U_AUP2_S", "U_AUP2_F", "U_AUM2_S", "U_AUM2_F")
ASC_C = ("C_AUP_S", "C_AUP_F", "C_AUM_S", "C_AUM_F")
BC_C = ("C_BCP", "C_BCP_F", "C_BCM", "C_BCM_F")
D2_C = ("C_AUP2_S", "C_AUP2_F", "C_AUM2_S", "C_AUM2_F")


def idx(row: int, col: int, ch: int) -> int:
    return (row * N_COL + col) * N_CH + ch


def family_offsets(p):
    """三个上升假设族的位移常数（t↑ = r + off，b = (8 − off)/2）。

    主假设 b=3 → off = 2。回弹点列 = 落点列往回走 5 帧（8 − 3 = 5）⇒ off_bc = off_hi − 5。
    回弹族与落点族的阶梯相位差 5 列，两族按 (1−p, p) 相加会把上升读数的总体相位推后
    5p 列，因此在 off_hi 里补回 5p。off_bias 是实测的 E[t↑] 偏置：回弹行分布（按帧）
    b = 0/2/3/4 ≈ 0.06/0.30/0.33/0.31 ⇒ E[t↑] = r + 2.33，主假设差 0.33 列。
    """
    p_ = p["bounce_p"] if p["use_bounce"] else 0.0
    p2 = p["depth2_p"] if (p["use_depth2"] and p["depth2_p"]) else 0.0
    off_bias = p["off_bias"] if p.get("off_bias") is not None else 0.0
    off_hi = p["off_hi"] + 5.0 * p_ - 2.0 * p2 + off_bias
    off_bc = p["off_bc"] if p.get("off_bc") is not None else off_hi - 5.0
    off_up2 = p["off_hi"] + 2.0
    return off_hi, off_bc, off_up2


def taus(n, t0, step):
    return [t0 + step * j for j in range(int(n))]


def taus_dn(p):
    return taus(p["n_dn"], p["tau_dn0"], p["tau_dn_step"])


def taus_up(p):
    return taus(p["n_up"], p["tau_up0"], p["tau_up_step"])


def taus_bc(p, off_hi):
    """回弹族的阈值：与落点族粗格对齐（落点 ξ = cb + 5 ⇒ cb 的阈值 = τ_up − 5）。"""
    if p["tau_bc0"] is not None:
        return taus(p["n_bc"], p["tau_bc0"], p["tau_bc_step"])
    off = off_hi - 5.0
    base = p["tau_up0"] - 5.0
    # 粗格：取落点族的每 2 个阈值一格，再整体回到 cb 坐标
    k = max(int(round(p["tau_bc_step"] / p["tau_up_step"])), 1)
    return [base + k * p["tau_up_step"] * j for j in range(int(p["n_bc"]))]


def case_specs(p):
    """三个（角落 → 条件）定义，条件是 h1 的 ±1 指示：相位 PH 与方向 SP。"""
    cases = [("desc", [(+1.0, "U_PH")])]
    if p["use_asc"]:
        cases += [("asc_p", [(-1.0, "U_PH"), (+1.0, "U_SP")]),
                  ("asc_m", [(-1.0, "U_PH"), (-1.0, "U_SP")])]
    return cases


CASE_PROBES = {
    "desc":  (6, 4, 5, 3, +1),
    "asc_p": (5, 4, 6, 3, +1),
    "asc_m": (5, 5, 6, 6, -1),
}


# ---------------------------------------------------------------- 构造
def build(p=None):
    p = dict(P0 if p is None else p)
    L = layout(p)
    w1 = np.zeros((H1, D_IN))
    b1 = np.zeros(H1)
    w2 = np.zeros((H2, H1))
    b2 = np.zeros(H2)
    w3 = np.zeros((D_OUT, H2))
    b3 = np.zeros(D_OUT)
    T, TU = taus_dn(p), taus_up(p)
    Cc, Kc, Koff = p["C_out"], p["K_c"], p["K_off"]
    off_hi, off_bc, off_up2 = family_offsets(p)
    TB = taus_bc(p, off_hi)
    s_up, s_bc = p["tau_up_step"], p["tau_bc_step"]
    bp = p["bounce_p"] if p["use_bounce"] else 0.0
    p2 = p["depth2_p"] if (p["use_depth2"] and p["depth2_p"]) else 0.0
    use_asc = p["use_asc"]

    def ladder(units, f, taus, fi=0):
        """一族阈值单元：w1 放线性形的系数，b1 放阈值。"""
        for j, u in enumerate(units):
            for r in range(N_ROW):
                for c in range(N_COL):
                    w1[u, idx(r, c, 3)] = p["k_s"] * f(r, c)
            b1[u] = -p["k_s"] * taus[j]

    # ---- h1：下降四族（与 w6d/w128 逐位同构）----
    ladder(L["U_AD"], lambda r, c: (c - r) + 8.0, T)
    ladder(L["U_AR"], lambda r, c: 19.0 - ((c - r) + 8.0), T)
    ladder(L["U_BD"], lambda r, c: (c + r) - 8.0, T)
    ladder(L["U_BR"], lambda r, c: -((c + r) - 8.0) - 1.0, T)

    # ---- h1：上升 b=3 四族 ----
    if use_asc:
        ladder(L["U_AUP_S"], lambda r, c: (c + r) + off_hi, TU)
        ladder(L["U_AUP_F"], lambda r, c: 19.0 - off_hi - (c + r), TU)
        ladder(L["U_AUM_S"], lambda r, c: (c - r) - off_hi, TU)
        ladder(L["U_AUM_F"], lambda r, c: (r - c) + off_hi - 1.0, TU)

    # ---- h1：回弹点 b=3 四族（直飞 + 折返，两个方向）----
    if bp:
        ladder(L["U_BCP"], lambda r, c: (c + r) + off_bc, TB)
        ladder(L["U_BCP_F"], lambda r, c: 19.0 - off_bc - (c + r), TB)
        ladder(L["U_BCM"], lambda r, c: (c - r) - off_bc, TB)
        ladder(L["U_BCM_F"], lambda r, c: (r - c) + off_bc - 1.0, TB)

    # ---- h1：上升 b=2（深度切换，默认关）----
    if p2:
        ladder(L["U_AUP2_S"], lambda r, c: (c + r) + off_up2, TU)
        ladder(L["U_AUP2_F"], lambda r, c: 19.0 - off_up2 - (c + r), TU)
        ladder(L["U_AUM2_S"], lambda r, c: (c - r) - off_up2, TU)
        ladder(L["U_AUM2_F"], lambda r, c: (r - c) + off_up2 - 1.0, TU)

    # ---- h1：挡板累积族（Σ_j = 2·挡板列 − 9）----
    for j, u in enumerate(L["U_PD"], start=1):
        for c in range(N_COL):
            w1[u, idx(9, c, 0)] = p["K_e"] * (c - j + 0.5)

    # ---- h1：方向（墙修正）/ 相位（例外）/ 球行带 ----
    U_ROWHI, U_ROWLO = L["U_ROW"][0], L["U_ROW"][1]
    for r in range(N_ROW):
        for c in range(N_COL):
            if p["dir_wall_fix"]:
                a, b, cc = p["dw_a"], p["dw_b"], p["dw_c"]
                w1[L["U_SP"], idx(r, c, 3)] = a * c
                w1[L["U_SP"], idx(r, c, 4)] = b * c
                w1[L["U_SM"], idx(r, c, 3)] = -a * c
                w1[L["U_SM"], idx(r, c, 4)] = -b * c
            else:
                w1[L["U_SP"], idx(r, c, 3)] = p["K_g"] * c
                w1[L["U_SP"], idx(r, c, 4)] = -p["K_g"] * c
                w1[L["U_SM"], idx(r, c, 3)] = -p["K_g"] * c
                w1[L["U_SM"], idx(r, c, 4)] = p["K_g"] * c
            if p["phase_fix"]:
                w1[L["U_PH"], idx(r, c, 3)] = p["ph_a"] * r
                w1[L["U_PH"], idx(r, c, 4)] = p["ph_b"] * r
            else:
                w1[L["U_PH"], idx(r, c, 3)] = p["K_dy_old"] * r
                w1[L["U_PH"], idx(r, c, 4)] = -p["K_dy_old"] * r
            w1[U_ROWLO, idx(r, c, 3)] = -p["K_g"] * r
            w1[U_ROWHI, idx(r, c, 3)] = p["K_g"] * r
    if p["dir_wall_fix"]:
        b1[L["U_SP"]] = p["dw_c"]
        b1[L["U_SM"]] = -p["dw_c"]
    else:
        b1[L["U_SP"]] = p["K_g"] * 0.5
        b1[L["U_SM"]] = -p["K_g"] * 0.5
    if p["phase_fix"]:
        b1[L["U_PH"]] = p["ph_c"]
    else:
        b1[L["U_PH"]] = p["K_dy_old"] * 0.5
    b1[U_ROWLO] = p["K_g"] * 2.5
    b1[U_ROWHI] = -p["K_g"] * 2.5

    # ---- h2：同族阈值合取 + 软选通 ----
    def add_family(cs, hs, taus_, gates):
        theta = [sum(math.tanh(p["k_s"] * (taus_[j] - taus_[i])) for i in range(len(taus_)))
                 for j in range(len(taus_))]
        for j, u in enumerate(cs):
            for h in hs:
                w2[u, h] = Kc
            bias = -Kc * theta[j]
            for sign, unit in gates:
                w2[u, L[unit]] = sign * Koff * 0.5
                bias -= Koff * 0.5
            b2[u] = bias

    g_desc_p = [(1.0, "U_SP"), (1.0, "U_PH")]
    g_desc_m = [(1.0, "U_SM"), (1.0, "U_PH")]
    g_asc_p = [(1.0, "U_SP"), (-1.0, "U_PH")]
    g_asc_m = [(1.0, "U_SM"), (-1.0, "U_PH")]
    add_family(L["C_AD"], L["U_AD"], T, g_desc_p)
    add_family(L["C_AR"], L["U_AR"], T, g_desc_p)
    add_family(L["C_BD"], L["U_BD"], T, g_desc_m)
    add_family(L["C_BR"], L["U_BR"], T, g_desc_m)
    if use_asc:
        add_family(L["C_AUP_S"], L["U_AUP_S"], TU, g_asc_p)
        add_family(L["C_AUP_F"], L["U_AUP_F"], TU, g_asc_p)
        add_family(L["C_AUM_S"], L["U_AUM_S"], TU, g_asc_m)
        add_family(L["C_AUM_F"], L["U_AUM_F"], TU, g_asc_m)
    if bp:
        add_family(L["C_BCP"], L["U_BCP"], TB, g_asc_p)
        add_family(L["C_BCP_F"], L["U_BCP_F"], TB, g_asc_p)
        add_family(L["C_BCM"], L["U_BCM"], TB, g_asc_m)
        add_family(L["C_BCM_F"], L["U_BCM_F"], TB, g_asc_m)
    if p2:
        add_family(L["C_AUP2_S"], L["U_AUP2_S"], TU, g_asc_p)
        add_family(L["C_AUP2_F"], L["U_AUP2_F"], TU, g_asc_p)
        add_family(L["C_AUM2_S"], L["U_AUM2_S"], TU, g_asc_m)
        add_family(L["C_AUM2_F"], L["U_AUM2_F"], TU, g_asc_m)

    # ---- h2：挡板副本 / 方向副本 ----
    for a, b in zip(L["C_PD"], L["U_PD"]):
        w2[a, b] = 10.0 * p["K_p"]
    w2[L["C_SP"], L["U_SP"]] = 10.0

    # 常数 +1 单元（掩膜用）
    specs = case_specs(p)
    for slot, (name, conds) in enumerate(specs):
        u = L["C_MASKS"][slot]
        n = len(conds)
        for coef, unit in conds:
            w2[u, L[unit]] = 20.0 * coef
        b2[u] = 20.0 * (0.5 - n)

    # ---- w3：读数（a3 = 右，a1 = 左）----
    def add_read(groups, coef):
        for gname, cname in groups:
            for u in L[cname]:
                w3[3, u] += Cc * coef
                w3[1, u] -= Cc * coef

    add_read((("U_AD", "C_AD"), ("U_AR", "C_AR"), ("U_BD", "C_BD"), ("U_BR", "C_BR")), 1.0)
    if use_asc:
        add_read(tuple(zip(ASC_GROUPS, ASC_C)), s_up * (1.0 - bp - p2))
    if bp:
        add_read(tuple(zip(BC_GROUPS, BC_C)), s_bc * bp)
    if p2:
        add_read(tuple(zip(D2_GROUPS, D2_C)), s_up * p2)
    # 方向副本：补「方向 × 折叠」两支常数的不对称（w6d 的 −10Cc·SP）
    w3[3, L["C_SP"]] += -Cc * 10.0
    w3[1, L["C_SP"]] += +Cc * 10.0
    # 挡板累积副本：Σ = 2·挡板 − 9 ⇒ 系数 −1 给 −2·挡板 + 9
    for u in L["C_PD"]:
        w3[3, u] += -Cc * 1.0
        w3[1, u] += +Cc * 1.0
    # 角落补偿（掩膜 0/1 = (v+1)/2 ⇒ 权重 c/2）
    mw = list(p["mask_w"])
    for slot in range(len(specs)):
        c = mw[slot] if slot < len(mw) else 0.0
        u = L["C_MASKS"][slot]
        w3[3, u] += Cc * 0.5 * c
        w3[1, u] -= Cc * 0.5 * c

    dz, beta, lead = p["dz"], p["beta0"], p["lead"]
    b3[3] = Cc * (beta - dz) + 2.0 * Cc * lead
    b3[1] = Cc * (-beta - dz) - 2.0 * Cc * lead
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


def true_landing(r, c, s, dyv, off=2.0):
    t = max(8 - r, 0) if dyv > 0 else r + off
    return path(c, s, t)


def bounce_col(r, c, s, off_bc=-3.0):
    return path(c, s, max(r + off_bc, 0))


def make_state(r, c, tr, tc, pad):
    st = np.zeros((N_ROW, N_COL, 4), dtype=bool)
    st[r, c, 1] = True
    st[tr, tc, 2] = True
    st[9, pad, 0] = True
    st[1:4, :, 3] = True
    return st


def state_grid(include_asc=True, include_stale=False):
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
    return out


# ---------------------------------------------------------------- 校准
def measure(net, enc, p, r, c, tr, tc, pad):
    x = enc.flatten(enc.encode(make_state(r, c, tr, tc, pad))).astype(np.float64)
    _, _, h2 = forward(net, x)
    return float(np.dot(net["w3"][3], h2) / p["C_out"])


def solve_comps(enc, p=None):
    """给每个（相位 × 方向）角落解一个常数补偿。

    先把掩膜权重清零造网 → 逐角落实测「读数常数」 const = M − 2(L − pad)，并**对 pad 也
    扫一遍**（w128 只用 pad=4，会把「随 pad 漂移」的构造错误掩盖掉）→ 该角落的掩膜权重取
    K − const（K 取下降相角的常数）。实测对账 + 解方程，不是搜索。
    """
    p = dict(P0 if p is None else p)
    p["mask_w"] = [0.0] * 3
    net0 = build(p)
    off_hi, _, _ = family_offsets(p)
    specs = case_specs(p)
    consts, drift = {}, {}
    for name, _ in specs:
        r, c, tr, tc, s = CASE_PROBES[name]
        Lt = true_landing(r, c, s, 1 if name == "desc" else -1, off_hi)
        vals = [measure(net0, enc, p, r, c, tr, tc, pad) - 2.0 * (Lt - pad)
                for pad in range(N_COL)]
        consts[name] = float(np.mean(vals))
        drift[name] = float(max(vals) - min(vals))
    K = consts["desc"]
    mw = [0.0] * 3
    for slot, (name, _) in enumerate(specs):
        mw[slot] = K - consts[name]

    p2_ = dict(p)
    p2_["mask_w"] = mw
    net1 = build(p2_)
    keeps = {}
    for name, _ in specs:
        r, c, tr, tc, s = CASE_PROBES[name]
        Lt = true_landing(r, c, s, 1 if name == "desc" else -1, off_hi)
        vals = [measure(net1, enc, p2_, r, c, tr, tc, pad) - 2.0 * (Lt - pad)
                for pad in range(N_COL)]
        keeps[name] = float(np.mean(vals))
    spread = max(keeps.values()) - min(keeps.values())
    if spread > 0.05:
        raise RuntimeError("常数补偿没配平：角落常数跨度 %.4f（应 < 0.05）：%s"
                           % (spread, {k: round(v, 3) for k, v in keeps.items()}))
    if max(drift.values()) > 0.05:
        raise RuntimeError("常数随挡板列漂移（说明读数不是 2(L−pad) 形）：%s"
                           % {k: round(v, 4) for k, v in drift.items()})
    return dict(mask_w=mw, consts={k: round(v, 3) for k, v in consts.items()},
                const_after={k: round(v, 3) for k, v in keeps.items()},
                const_spread=float(spread),
                pad_drift={k: round(v, 6) for k, v in drift.items()})


def calibrate(net, enc, p):
    """解 β：让下降相「落点 = 挡板」处读数归零（死区中心落在 2(L−pad) = 0）。"""
    p2_ = dict(p)
    p2_["beta0"] = 0.0
    net0 = build(p2_)
    m4 = measure(net0, enc, p2_, 8, 4, 7, 3, 4)
    m7 = measure(net0, enc, p2_, 8, 7, 7, 6, 7)
    K = 0.5 * ((m4 - 2.0 * (4 - 4)) + (m7 - 2.0 * (7 - 7)))
    return float(-K), float(m4), float(m7), float(K)


def evaluate(net, enc, truth_off=2.0, verbose=False):
    """合成状态上的动作一致率与落点读数误差（真值口径 b=3：t↑ = r + truth_off）。"""
    ok = {1: [0, 0], -1: [0, 0]}
    sub = {"up_ge3": [0, 0], "up_lt3": [0, 0], "dn_lt9": [0, 0]}
    err = {1: [0.0, 0], -1: [0.0, 0]}
    serr = {1: 0.0, -1: 0.0}
    tight = {1: [0, 0], -1: [0, 0]}
    mx = {1: 0.0, -1: 0.0}
    fails = {1: [], -1: []}
    for (r, c, tr, tc, s, dyv) in state_grid(include_asc=True):
        Lt = true_landing(r, c, s, dyv, truth_off)
        for pad in range(N_COL):
            x = enc.flatten(enc.encode(make_state(r, c, tr, tc, pad))).astype(np.float64)
            logits, _, _ = forward(net, x)
            a = int(np.argmax(logits))
            d = Lt - pad
            want = 3 if d >= 1 else (1 if d <= -1 else 0)
            hit = int(a == want)
            ok[dyv][0] += hit
            ok[dyv][1] += 1
            Lhat = pad + float(logits[3] - logits[1]) / (4.0 * 8.0)
            e = abs(Lhat - Lt)
            err[dyv][0] += e
            err[dyv][1] += 1
            serr[dyv] += Lhat - Lt
            tight[dyv][0] += int(e <= 0.5)
            tight[dyv][1] += 1
            mx[dyv] = max(mx[dyv], e)
            if dyv < 0:
                k2 = "up_ge3" if r >= 3 else "up_lt3"
            else:
                k2 = "dn_lt9" if r < 9 else None
            if k2:
                sub[k2][0] += hit
                sub[k2][1] += 1
            if a != want and len(fails[dyv]) < 8:
                fails[dyv].append((r, c, tr, tc, s, Lt, pad,
                                   round(float(logits[3] - logits[1]), 2)))
    res = dict(agree_dn=ok[1][0] / max(ok[1][1], 1),
               agree_up=ok[-1][0] / max(ok[-1][1], 1),
               agree_all=(ok[1][0] + ok[-1][0]) / max(ok[1][1] + ok[-1][1], 1),
               agree_up_ge3=sub["up_ge3"][0] / max(sub["up_ge3"][1], 1),
               agree_up_lt3=sub["up_lt3"][0] / max(sub["up_lt3"][1], 1),
               agree_dn_lt9=sub["dn_lt9"][0] / max(sub["dn_lt9"][1], 1),
               mae_dn=err[1][0] / max(err[1][1], 1),
               mae_up=err[-1][0] / max(err[-1][1], 1),
               tight_dn=tight[1][0] / max(tight[1][1], 1),
               tight_up=tight[-1][0] / max(tight[-1][1], 1),
               maxerr_dn=mx[1], maxerr_up=mx[-1],
               bias_dn=serr[1] / max(err[1][1], 1),
               bias_up=serr[-1] / max(err[-1][1], 1),
               n=ok[1][1] + ok[-1][1], fails=fails)
    if verbose:
        for ph, lab in ((1, "下降"), (-1, "上升")):
            print("  %s相 top 失误（r c tr tc s 落点 挡板 logitR-L）：" % lab)
            for z in res["fails"][ph]:
                print("   ", z)
    return res


def make_net(enc, p=None, verbose=True):
    """完整流程：解角落常数补偿 → 解 β → 返回 net 与报告。"""
    p = dict(P0 if p is None else p)
    comps = solve_comps(enc, p)
    p["mask_w"] = comps["mask_w"]
    net = build(p)
    beta, m4, m7, K = calibrate(net, enc, p)
    p["beta0"] = round(beta, 6)
    net = build(p)
    off_hi, off_bc, off_up2 = family_offsets(p)
    if verbose:
        L = layout(p)
        print("参数量实测 = %d（应为 94,214）；h1 用 %d / %d 单元，h2 用 %d / %d"
              % (n_params(net), L["h1_used"], H1, L["h2_used"], H2))
        print("族位移：off_hi=%.3f off_bc=%.3f off_up2=%.3f；阈值步长 up=%.2f bc=%.2f；"
              "读数 (asc,bounce,depth2) = (%.3f, %.3f, %.3f)"
              % (off_hi, off_bc, off_up2, p["tau_up_step"], p["tau_bc_step"],
                 p["tau_up_step"] * (1 - (p["bounce_p"] if p["use_bounce"] else 0.0)
                                     - (p["depth2_p"] if p["use_depth2"] else 0.0)),
                 p["tau_bc_step"] * (p["bounce_p"] if p["use_bounce"] else 0.0),
                 p["tau_up_step"] * (p["depth2_p"] if p["use_depth2"] else 0.0)))
        print("角落常数（补偿前）%s；掩膜权重 %s（补后跨度 %.2e）"
              % (comps["consts"], [round(v, 3) for v in comps["mask_w"]], comps["const_spread"]))
        print("pad 漂移（应 ≈ 0）%s" % comps["pad_drift"])
        print("校准 β=%.4f（读数常数 K=%.4f，探针 M(pad=4)=%.4f M(pad=7)=%.4f）"
              % (beta, K, m4, m7))
    return net, p, comps


def readout_l1(p):
    """w3 对三组上升族的权重 L1（回弹族必须 > 0，这是本单的硬自证）。"""
    L = layout(p)
    net = build(p)
    out = {}
    for label, groups in (("asc", ASC_C), ("bounce", BC_C), ("depth2", D2_C)):
        tot = 0.0
        for cname in groups:
            for u in (L[cname] or []):
                tot += float(np.abs(net["w3"][0:6, u]).sum())
        out[label] = tot
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--no-phase-fix", action="store_true")
    ap.add_argument("--no-dir-wall-fix", action="store_true")
    ap.add_argument("--no-asc", action="store_true")
    ap.add_argument("--no-bounce", action="store_true")
    ap.add_argument("--bounce-p", type=float, default=None)
    ap.add_argument("--n-up", type=int, default=None)
    ap.add_argument("--tau-up-step", type=float, default=None)
    a = ap.parse_args()

    spec = importlib.util.spec_from_file_location("w128b_encode6", CODE / "encode6.py")
    enc = importlib.util.module_from_spec(spec)
    sys.modules["w128b_encode6"] = enc
    spec.loader.exec_module(enc)

    p = dict(P0)
    p["phase_fix"] = not a.no_phase_fix
    p["dir_wall_fix"] = not a.no_dir_wall_fix
    p["use_asc"] = not a.no_asc
    p["use_bounce"] = not a.no_bounce
    if a.bounce_p is not None:
        p["bounce_p"] = a.bounce_p
    if a.n_up is not None:
        p["n_up"] = a.n_up
    if a.tau_up_step is not None:
        p["tau_up_step"] = a.tau_up_step

    net, p, comps = make_net(enc, p)
    assert n_params(net) == N_PARAM_EXPECT, n_params(net)
    ev = evaluate(net, enc, 2.0, verbose=True)
    print("动作一致率：下降相 %.4f（不含 r=9 %.4f） / 上升相 %.4f（r≥3 %.4f / r<3 %.4f） / 全体 %.4f（n=%d）"
          % (ev["agree_dn"], ev["agree_dn_lt9"], ev["agree_up"], ev["agree_up_ge3"],
             ev["agree_up_lt3"], ev["agree_all"], ev["n"]))
    print("落点读数：下降 MAE %.3f / 精(≤0.5 列) %.4f / 最大 %.2f / 偏置 %+.3f；"
          "上升 MAE %.3f / 精 %.4f / 最大 %.2f / 偏置 %+.3f"
          % (ev["mae_dn"], ev["tight_dn"], ev["maxerr_dn"], ev["bias_dn"],
             ev["mae_up"], ev["tight_up"], ev["maxerr_up"], ev["bias_up"]))
    l1 = readout_l1(p)
    print("w3 各组 L1：上升 %.1f / 回弹 %.1f / 深度2 %.1f"
          % (l1["asc"], l1["bounce"], l1["depth2"]))

    if a.save:
        np.savez(OUT_NPZ, **net)
        print("已写", OUT_NPZ.name)
    if a.report:
        rep = dict(params=p, n_params=n_params(net), comps=comps,
                   family_off=dict(off_hi=family_offsets(p)[0],
                                   off_bc=family_offsets(p)[1],
                                   off_up2=family_offsets(p)[2]),
                   agree_dn=ev["agree_dn"], agree_dn_lt9=ev["agree_dn_lt9"],
                   agree_up=ev["agree_up"], agree_up_ge3=ev["agree_up_ge3"],
                   agree_up_lt3=ev["agree_up_lt3"], agree_all=ev["agree_all"],
                   mae_dn=ev["mae_dn"], mae_up=ev["mae_up"],
                   tight_dn=ev["tight_dn"], tight_up=ev["tight_up"],
                   bias_dn=ev["bias_dn"], bias_up=ev["bias_up"],
                   readout_l1=l1, n_states=ev["n"])
        OUT_JSON.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print("已写", OUT_JSON.name)


if __name__ == "__main__":
    main()
