#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w6d 权重构造：600 → 64 → 64 → 6（43,014 参数），手算，不训练、不搜索、不跑局。

核心（本单要解决的乘积项）
--------------------------------
球在第 8 行、下一步要踏进第 9 行时的"落点列"是
    c8 = fold(球列 + 方向 × 剩余帧数)
fold 是撞墙回弹：c8 = ξ (ξ ≤ 9)，c8 = 19 − ξ (ξ ≥ 10)；左墙对应 ξ ≤ −1 → c8 = −ξ − 1。
剩余帧数分两相：下降相 t = 8 − 球行；上升相 t↑ = 球行 + 2（升到砖块行再落回第 8 行）。

乘积项 (方向 × 帧数) 怎么落进 w1/w2
--------------------------------
单隐层线性读出做不出 s·t：s 与 t 是两个互相独立的数据变量，而权重是固定常数。
本脚本把它写成**若干线性形的阈值族**，让乘积落在阈值的几何形状里：

  下降相  族 AD（方向 +1，直飞）  ξ    = 球列 − 球行 + 8
          族 AR（方向 +1，回弹）  ρ    = 11 − 球列 + 球行  = 19 − ξ
          族 BD（方向 −1，直飞）  ξ⁻   = 球列 + 球行 − 8
          族 BR（方向 −1，回弹）  ρ⁻   = 7 − 球列 − 球行   = −ξ⁻ − 1
  上升相  族 AU+（方向 +1）       ξ↑   = 球列 + 球行 + 2
          族 AU−（方向 −1）       ξ↑⁻  = 球列 − 球行 − 2

每族一组饱和 tanh 阈值单元（下降族 10 个、τ_j = j+0.5；上升族 6 个、τ_j = 0.5+2j）。
乘积项体现在三处：
1. **w1 里方向 × 帧数变成"不同线性形"**：同一物理落点，方向 +1 走 ξ（球列−球行+8），
   方向 −1 走 ξ⁻（球列+球行−8）；上升相同理。"帧数"折进线性形的系数，方向决定走哪一族。
2. **w2 里方向与相位做软选通**：不活跃族的偏置 = −K_off·(1 ∓ S)/2、−K_off·(1 ± DY)/2，
   对 S、DY 单元都是**线性**的（S = 方向符号，DY = 行差符号）。
3. **下降相的直飞/回弹互补**：ξ + ρ = 19 恒成立，一个在 [0,9] 另一个必在 [10,19]，
   后者阈值全被满足 → 贡献常数 10，在 w3 里用 S⁺ 副本一次校正。

第二层对同族阈值做**累加式合取**，得到"落点 ≥ τ_j"的指示；把指示相加 = 2·落点 − 常数，
再与挡板累积 ΣPd_j = 2p − 9 相减，读数正比于 (落点 − 挡板)。w3 斜率 C=8、死区 ±0.5 列：
对齐时"不动"（a0）胜出，差 1 列就动。

可切换开关（每轮只翻一个，便于归因）
    use_dwell : 贴墙停留帧方向修正（h1 51-54 + h2 50-51）
    use_lead  : 瞄准 c8 + 方向（补偿 sticky，实测有害，默认关）
    use_asc   : 上升相落点族 + DY 相位选通（h1 51/52-63 + h2 50-62）

纪律：本脚本不含任何梯度/训练/随机搜索；所有数字都是结构常数的解析函数，
      校准只允许"解方程"（把阈值放到某个物理量上、让读数在 d=0 处归零）。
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
OUT_NPZ = ROOT / "w6d_dsh.npz"
OUT_JSON = ROOT / "w6d_build_report.json"

N_ROW, N_COL, N_CH = 10, 10, 6
D_IN, H1, H2, D_OUT = 600, 64, 64, 6

P0 = dict(
    k_s=0.55, K_e=4.0, K_g=6.0, K_dy=12.0, K_c=1.0, K_off=40.0, K_p=1.0,
    C_out=8.0, dz=1.0, beta0=0.0, asc_corr=0.0,
    n_dn=10, tau_dn0=0.5, tau_dn_step=1.0,
    n_up=6, tau_up0=0.5, tau_up_step=2.0,
    use_dwell=False, use_lead=False, use_asc=False,
    use_push=False, push=8.0, fold_aware=True,
    lead=1.0,
)

U_AD = list(range(0, 10))
U_AR = list(range(10, 20))
U_BD = list(range(20, 30))
U_BR = list(range(30, 40))
U_PD = list(range(40, 49))
U_SP = 49
U_SM = 50
U_TGE, U_TLE, U_W0, U_W9 = 51, 52, 53, 54          # 贴墙停留修正
U_DY = 51                                           # 相位（与上互斥）
U_AUP = list(range(52, 58))                         # 上升 +1 族
U_AUM = list(range(58, 64))                         # 上升 −1 族
U_NR, U_NL = 55, 56                                 # 前推用：球还没贴近右/左墙（留出折返空间）

C_AD = list(range(0, 10))
C_AR = list(range(10, 20))
C_BD = list(range(20, 30))
C_BR = list(range(30, 40))
C_PD = list(range(40, 49))
C_SP = 49
C_DW0, C_DW9 = 50, 51                               # 贴墙停留
C_UPP = list(range(50, 56))                         # 上升 +1 族指示
C_UPM = list(range(56, 62))                         # 上升 −1 族指示
C_ASC = 62                                          # 上升相指示（(1−DY)/2 线性）
C_ASCU, C_ASCL = 50, 51                             # 上升相 × 方向 的两个合取单元（use_push）


def idx(row: int, col: int, ch: int) -> int:
    return (row * N_COL + col) * N_CH + ch


def taus_dn(p):
    return [p["tau_dn0"] + p["tau_dn_step"] * j for j in range(p["n_dn"])]


def taus_up(p):
    return [p["tau_up0"] + p["tau_up_step"] * j for j in range(p["n_up"])]


def build(p=None):
    p = dict(P0 if p is None else p)
    use_dw, use_asc, use_lead = p["use_dwell"], p["use_asc"], p["use_lead"]
    use_push = p["use_push"]
    w1 = np.zeros((H1, D_IN))
    b1 = np.zeros(H1)
    w2 = np.zeros((H2, H1))
    b2 = np.zeros(H2)
    w3 = np.zeros((D_OUT, H2))
    b3 = np.zeros(D_OUT)
    T, TU = taus_dn(p), taus_up(p)
    Kc, Koff, Cc = p["K_c"], p["K_off"], p["C_out"]

    # ---- h1：下降四族 ----
    for units, f in ((U_AD, lambda r, c: (c - r) + 8.0),
                     (U_AR, lambda r, c: 11.0 - c + r),
                     (U_BD, lambda r, c: (c + r) - 8.0),
                     (U_BR, lambda r, c: 7.0 - c - r)):
        for j, u in enumerate(units):
            for r in range(N_ROW):
                for c in range(N_COL):
                    w1[u, idx(r, c, 3)] = p["k_s"] * f(r, c)
            b1[u] = -p["k_s"] * T[j]

    # ---- h1：上升两族 ----
    if use_asc:
        for units, f in ((U_AUP, lambda r, c: (c + r) + 2.0),
                         (U_AUM, lambda r, c: (c - r) - 2.0)):
            for j, u in enumerate(units):
                for r in range(N_ROW):
                    for c in range(N_COL):
                        w1[u, idx(r, c, 3)] = p["k_s"] * f(r, c)
                b1[u] = -p["k_s"] * TU[j]

    # ---- h1：挡板累积 ----
    for j, u in enumerate(U_PD, start=1):
        for c in range(N_COL):
            w1[u, idx(9, c, 0)] = p["K_e"] * (c - j + 0.5)

    # ---- h1：方向 / 相位 / 贴墙判别 ----
    for r in range(N_ROW):
        for c in range(N_COL):
            w1[U_SP, idx(r, c, 3)] = p["K_g"] * c
            w1[U_SP, idx(r, c, 4)] = -p["K_g"] * c
            w1[U_SM, idx(r, c, 3)] = -p["K_g"] * c
            w1[U_SM, idx(r, c, 4)] = p["K_g"] * c
            if use_dw:
                w1[U_TGE, idx(r, c, 3)] = p["K_g"] * c
                w1[U_TGE, idx(r, c, 4)] = -p["K_g"] * c
                w1[U_TLE, idx(r, c, 3)] = -p["K_g"] * c
                w1[U_TLE, idx(r, c, 4)] = p["K_g"] * c
                w1[U_W0, idx(r, c, 3)] = -p["K_g"] * c
                w1[U_W9, idx(r, c, 3)] = p["K_g"] * c
            if use_asc or use_push:
                w1[U_DY, idx(r, c, 3)] = p["K_dy"] * r
                w1[U_DY, idx(r, c, 4)] = -p["K_dy"] * r
            if use_push and p["fold_aware"]:
                w1[U_NR, idx(r, c, 3)] = -p["K_g"] * c
                w1[U_NL, idx(r, c, 3)] = p["K_g"] * c
    b1[U_SP] = p["K_g"] * 0.5
    b1[U_SM] = -p["K_g"] * 0.5
    if use_dw:
        b1[U_W0] = p["K_g"] * 0.5
        b1[U_W9] = -p["K_g"] * 8.5
        b1[U_TGE] = p["K_g"] * 0.5
        b1[U_TLE] = p["K_g"] * 0.5
    if use_asc:
        # 行差 = 0 的帧（整局第一帧 trail==ball、以及反弹帧）归到**下降相**：
        # 第一帧球在 row 3 正在下落，若判成上升相会用 ξ↑=球列+球行+2 把落点估高、挡板跑右。
        b1[U_DY] = p["K_dy"] * 0.5
    if use_push:
        # 推一把用的相位：行差 0（接球帧、整局第一帧）归到**上升相**，
        # 这样接球那一帧读数就带上前方的推力，不再落进死区空转 2~3 帧。
        b1[U_DY] = -p["K_dy"] * 0.5
        if p["fold_aware"]:
            b1[U_NR] = p["K_g"] * 7.5    # 球列 ≤ 7 → +1（右侧还有回弹空间）
            b1[U_NL] = -p["K_g"] * 1.5   # 球列 ≥ 2 → +1（左侧还有回弹空间）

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

    g_dn = [(1.0, U_SP), (1.0, U_SM)]
    add_family(C_AD, U_AD, T, [(1.0, U_SP), (1.0, U_DY)] if use_asc else [(1.0, U_SP)])
    add_family(C_AR, U_AR, T, [(1.0, U_SP), (1.0, U_DY)] if use_asc else [(1.0, U_SP)])
    add_family(C_BD, U_BD, T, [(1.0, U_SM), (1.0, U_DY)] if use_asc else [(1.0, U_SM)])
    add_family(C_BR, U_BR, T, [(1.0, U_SM), (1.0, U_DY)] if use_asc else [(1.0, U_SM)])
    if use_asc:
        add_family(C_UPP, U_AUP, TU, [(1.0, U_SP), (-1.0, U_DY)])
        add_family(C_UPM, U_AUM, TU, [(1.0, U_SM), (-1.0, U_DY)])

    # ---- h2：挡板副本、S⁺ 副本、贴墙停留、上升相指示 ----
    for a, b in zip(C_PD, U_PD):
        w2[a, b] = 10.0 * p["K_p"]
    w2[C_SP, U_SP] = 10.0
    if use_dw:
        for cu, wu in ((C_DW0, U_W0), (C_DW9, U_W9)):
            w2[cu, U_TGE] = Koff * 0.5
            w2[cu, U_TLE] = Koff * 0.5
            w2[cu, wu] = Koff * 0.5
            b2[cu] = -Koff * 0.5 * 3 + Koff * 0.5
    if use_asc:
        w2[C_ASC, U_DY] = -20.0
        b2[C_ASC] = 20.0
    if use_push:
        # 上升相 × 方向的合取：+1 只在「球在上升且方向 = 该侧」时成立
        w2[C_ASCU, U_SP] = 20.0
        w2[C_ASCU, U_DY] = -20.0
        b2[C_ASCU] = -30.0
        w2[C_ASCL, U_SP] = -20.0
        w2[C_ASCL, U_DY] = -20.0
        b2[C_ASCL] = -30.0
        if p["fold_aware"]:
            # 再加一个「球还没贴近该侧墙」的合取项：落点在前方、不会折返时才推
            w2[C_ASCU, U_NR] = 20.0
            b2[C_ASCU] -= 20.0
            w2[C_ASCL, U_NL] = 20.0
            b2[C_ASCL] -= 20.0

    # ---- w3：读数 ----
    lead = p["lead"] if use_lead else 0.0
    for u in C_AD + C_AR + C_BD + C_BR:
        w3[3, u] = Cc
        w3[1, u] = -Cc
    if use_asc:
        for u in C_UPP + C_UPM:
            w3[3, u] = 2.0 * Cc      # 上升族阈值间隔 2 列 → 权重加倍对齐斜率
            w3[1, u] = -2.0 * Cc
        w3[3, C_ASC] = Cc * p["asc_corr"]
        w3[1, C_ASC] = -Cc * p["asc_corr"]
    w3[3, C_SP] = -Cc * (p["n_dn"] - 2.0 * lead)
    w3[1, C_SP] = +Cc * (p["n_dn"] - 2.0 * lead)
    for u in C_PD:
        w3[3, u] = -Cc
        w3[1, u] = +Cc
    if use_dw:
        w3[3, C_DW0] = -1.0 * Cc     # 左墙停留：相对非停留帧降 1 列（2 个度量单位）
        w3[1, C_DW0] = +1.0 * Cc
    if use_push:
        # 上升相把瞄准点往方向侧推 push 个度量单位（1 列 = 2 个度量单位）。
        # 两个合取单元在非上升相都是 −1，权重一正一负 ⇒ 常数抵消，β 不用重解。
        w3[3, C_ASCU] = Cc * p["push"]
        w3[1, C_ASCU] = -Cc * p["push"]
        w3[3, C_ASCL] = -Cc * p["push"]
        w3[1, C_ASCL] = +Cc * p["push"]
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


def descend_col(b, s, t):
    x, d = b, s
    for _ in range(t):
        nx = x + d
        if nx < 0:
            nx, d = 0, -d
        elif nx > N_COL - 1:
            nx, d = N_COL - 1, -d
        x = nx
    return x


def land_col(b, s, t):
    if s > 0:
        xi = b + t
        return xi if xi <= 9 else 19 - xi
    xi = b - t
    return xi if xi >= 0 else -xi - 1


def state_grid(include_asc=True, include_dwell=True, include_stale=False):
    """include_stale: 行差 = 0 的帧（整局第一帧 trail==ball、以及反弹帧），按下降相处理。

    注意：这些帧在 evaluate() 里会被并入下降相统计（dyv 传 1），以便和游戏的相位判定一致。
    """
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


def true_landing(r, c, tr, tc, s, dyv):
    t = 8 - r if dyv > 0 else (r + 2)
    if s != 0:
        return land_col(c, s, t)
    if c == 0:
        return land_col(0, +1, max(t - 1, 0))
    if c == N_COL - 1:
        return land_col(N_COL - 1, -1, max(t - 1, 0))
    return c


def evaluate(net, enc, lead=0.0, verbose=False):
    ok = {1: [0, 0], -1: [0, 0]}
    fails = {1: [], -1: []}
    for (r, c, tr, tc, s, dyv) in state_grid():
        for pad in range(N_COL):
            x = enc.flatten(enc.encode(make_state(r, c, tr, tc, pad))).astype(np.float64)
            logits, _, _ = forward(net, x)
            a = int(np.argmax(logits))
            L = true_landing(r, c, tr, tc, s, dyv)
            if lead:
                L = int(np.clip(L + (1 if s > 0 else (-1 if s < 0 else 0)), 0, N_COL - 1))
            d = L - pad
            want = 3 if d >= 1 else (1 if d <= -1 else 0)
            ok[dyv][0] += int(a == want)
            ok[dyv][1] += 1
            if a != want and len(fails[dyv]) < 10:
                fails[dyv].append((r, c, tr, tc, s, L, pad,
                                   round(float(logits[3] - logits[1]), 2)))
    res = dict(agree_dn=ok[1][0] / max(ok[1][1], 1),
               agree_up=ok[-1][0] / max(ok[-1][1], 1),
               agree_all=(ok[1][0] + ok[-1][0]) / max(ok[1][1] + ok[-1][1], 1),
               n=ok[1][1] + ok[-1][1], fails=fails)
    if verbose:
        for ph, lab in ((1, "下降"), (-1, "上升")):
            print("  %s相 top 失误（r c tr tc s 落点 挡板 logitR-L）：" % lab)
            for z in res["fails"][ph]:
                print("   ", z)
    return res


def calibrate(net, enc, p):
    """解 β（下降相 d=0 归零）与 asc_corr（上升相 d=0 归零）。"""
    def diff(pp, pad, r, c, tr, tc):
        n2 = build(pp)
        x = enc.flatten(enc.encode(make_state(r, c, tr, tc, pad))).astype(np.float64)
        lg, _, _ = forward(n2, x)
        return float(lg[3] - lg[1])

    p2 = dict(p)
    p2["beta0"], p2["asc_corr"] = p["beta0"], 0.0
    z0 = diff(p2, 4, 8, 4, 7, 3)
    z1 = diff(p2, 4, 8, 7, 7, 6)
    slope = (z1 - z0) / 6.0
    beta = p2["beta0"] - z0 / slope if abs(slope) > 1e-9 else p2["beta0"]
    p2["beta0"] = beta
    # 上升相：球(4,2) 轨迹(5,1) → s=+1、上升、t↑=6 → 落点 land_col(2,+1,6)=8
    zu = diff(p2, 8, 4, 2, 5, 1) if p["use_asc"] else 0.0
    asc = -zu / slope if abs(slope) > 1e-9 else 0.0
    p2["asc_corr"] = asc
    resid = diff(p2, 4, 8, 4, 7, 3)
    return float(beta), float(asc), float(z0), float(slope), float(zu), float(resid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--dwell", action="store_true")
    ap.add_argument("--lead", action="store_true")
    ap.add_argument("--asc", action="store_true")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()

    spec = importlib.util.spec_from_file_location("w6d_encode6", CODE / "encode6.py")
    enc = importlib.util.module_from_spec(spec)
    sys.modules["w6d_encode6"] = enc
    spec.loader.exec_module(enc)

    p = dict(P0)
    p["use_dwell"], p["use_lead"], p["use_asc"] = a.dwell, a.lead, a.asc
    p["use_push"] = a.push
    net = build(p)
    print("参数量实测 = %d（应为 43,014）" % n_params(net))
    assert n_params(net) == 43014

    beta, asc, z0, slope, zu, resid = calibrate(net, enc, p)
    p["beta0"], p["asc_corr"] = round(beta, 6), round(asc, 6)
    net = build(p)
    print("校准：β=%.4f（z0=%.3f slope=%.3f，残差 %.4f） asc_corr=%.4f（zu=%.3f）"
          % (beta, z0, slope, resid, asc, zu))
    ev = evaluate(net, enc, lead=(p["lead"] if p["use_lead"] else 0.0), verbose=True)
    print("动作一致率：下降相 %.4f / 上升相 %.4f / 全体 %.4f（n=%d，合成状态，不跑局）"
          % (ev["agree_dn"], ev["agree_up"], ev["agree_all"], ev["n"]))

    if a.save:
        np.savez(OUT_NPZ, **net)
        print("已写", OUT_NPZ.name)
    if a.report:
        rep = dict(params=p, n_params=n_params(net),
                   calib=dict(z0=z0, slope=slope, beta=beta, zu=zu, asc_corr=asc,
                              resid=resid),
                   agree_dn=ev["agree_dn"], agree_up=ev["agree_up"],
                   agree_all=ev["agree_all"], n_states=ev["n"])
        OUT_JSON.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print("已写", OUT_JSON.name)


if __name__ == "__main__":
    main()
