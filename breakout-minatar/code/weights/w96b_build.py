#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96b 权重构造：600 → 96 → 96 → 6（67,590 参数），手算，不训练、不搜索、不跑局。

本文件在 w96_build.py 之上的差别只有三处（构造本身一处未改，这是刻意的）：
  1. 输出换名（w96b_dsh.npz / w96b_build_report.json），w96_dsh.npz 保持只读不变；
  2. P0 与 w96_build.P0 **逐项相同**，`--verify-baseline` 会拿本文件构造的基线与
     w96_dsh.npz 逐数组比对，必须 bit 级相同——这是「起点真的是 w96」的证据；
  3. 新增 `--aim` 探针：对合成状态网格逐个扫挡板 0..9，读出网络「瞄准列」，
     与解析目标列（下降相 t = 8 − r；上升相 t = r + 2，b = 3 假设）比较，
     用来量化读数层的**瞄准误差**（不做局运行，不消耗前向预算）。

构造（继承 w96，未改）
----------------------
    下降相四族   AD/AR/BD/BR  10 阈值 × 4 = 40 单元（h1 0-39）
    挡板累积     PD 9 单元（h1 40-48），Σ_j = 2·挡板列 − 9
    方向         S+ / S−（h1 49-50）  S+ = tanh(34·球列 − 40·轨迹列 + 27)
    相位         PH（h1 51）          PH = tanh(15·球行 − 18·轨迹行 + 15)
    上升相四族   AU+/AU−/ARU+/ARU− 6 阈值 × 4 = 24 单元（h1 52-75）
    判别/合取    DYP/DY2/ROWHI/ROWLO/BRKC/BCOL0/BCOL9/SZ_S/SZ_M（h1 76-84）
    常数         h1 95
    h2：同族阈值合取 C_AD..C_ARUM（0-73）+ 相位/方向/贴墙/接球合取（74-81）+ 常数（79）
    h2 82-95 为余量（工单允许的 10 个空单元，本单因诊断未见停滞而继续留空）

读数恒等式（w3）
    读数 = Cc·[Σ_下降族 + asc_w·Σ_上升族 − Σ_挡板 + Σ_校准] − Cc·dz
    每列落点差 = 2·Cc 度量单位，故 dz = 1.5 时死区 = 0.75 列。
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
OUT_NPZ = ROOT / "w96b_dsh.npz"
OUT_JSON = ROOT / "w96b_build_report.json"
W96_NPZ = ROOT / "w96_dsh.npz"

N_ROW, N_COL, N_CH = 10, 10, 6
D_IN, H1, H2, D_OUT = 600, 96, 96, 6

# ---------------------------------------------------------------- 单元编号表（与 w96 逐项相同）
U_AD = list(range(0, 10))
U_AR = list(range(10, 20))
U_BD = list(range(20, 30))
U_BR = list(range(30, 40))
U_PD = list(range(40, 49))
U_SP, U_SM = 49, 50
U_PH = 51
U_AUP = list(range(52, 58))
U_AUM = list(range(58, 64))
U_ARUP = list(range(64, 70))
U_ARUM = list(range(70, 76))
U_DYP, U_DY2 = 76, 77
U_ROWHI, U_ROWLO = 78, 79
U_BRKC = 80
U_BCOL0, U_BCOL9 = 81, 82
U_SZ_S, U_SZ_M = 83, 84
U_CONST = 95

C_AD = list(range(0, 10))
C_AR = list(range(10, 20))
C_BD = list(range(20, 30))
C_BR = list(range(30, 40))
C_PD = list(range(40, 49))
C_AUP = list(range(50, 56))
C_AUM = list(range(56, 62))
C_ARUP = list(range(62, 68))
C_ARUM = list(range(68, 74))
C_ASC = 74
C_XSTILL = 75
C_LWALL = 76
C_RWALL = 77
C_CATCH = 78
C_CONST = 79
C_SPD = 80
C_SPA = 81
CALIB_UNITS = (C_CONST, C_SPD, C_SPA, C_ASC)

# w96 解出的 4 个校准系数（常数 / 方向@下降 / 方向@上升 / 相位）；freeze_calib 用它。
W96_CALIB = (57.017808, -10.000005, -11.983084, 0.000887)

P0 = dict(
    k_s=0.60,
    K_e=4.0,
    K_g=6.0,
    K_dy=12.0,
    K_c=6.0,
    K_off=150.0,
    K_p=1.0,
    C_out=8.0,
    dz=1.5,
    calib=(0.0, 0.0, 0.0, 0.0),
    n_dn=10, tau_dn0=0.5, tau_dn_step=1.0,
    n_up=6, tau_up0=0.5, tau_up_step=2.0,
    asc_w=2.0,
    lead=0.0,
    dwell=0.0,
    # ---- 本单新增的三个开关（默认全关 ⇒ 与 w96 逐位相同）----
    hold_r8=0,        # 0 关 / 1 第 8 行 dy=0 全帧 / 2 仅侧面弹回帧(c≠轨迹列) / 3 仅接球帧(c=轨迹列)
    hold_M=400.0,     # 强制不动的读数压低量（必须大于读数最大幅值 2·Cc·9 = 144）
    lead_dir=0.0,     # 方向感知的瞄准领先（列）：aim = 落点 + lead_dir·球水平方向
    freeze_calib=None,  # 给定 4 元组则跳过 calibrate()，直接用它（否则校准会把方向感知偏置整块吸收掉）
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
                w1[U_PH, idx(r, c, 3)] = 15.0 * r
                w1[U_PH, idx(r, c, 4)] = -18.0 * r
            else:
                w1[U_PH, idx(r, c, 3)] = p["K_dy"] * r
                w1[U_PH, idx(r, c, 4)] = -p["K_dy"] * r
            w1[U_DYP, idx(r, c, 3)] = Kg * r
            w1[U_DYP, idx(r, c, 4)] = -Kg * r
            w1[U_DY2, idx(r, c, 3)] = Kg * r
            w1[U_DY2, idx(r, c, 4)] = -Kg * r
            w1[U_ROWHI, idx(r, c, 3)] = Kg * r
            w1[U_ROWLO, idx(r, c, 3)] = -Kg * r
            w1[U_BRKC, idx(r, c, 2)] = 1.0
            w1[U_BCOL0, idx(r, c, 3)] = -Kg * c
            w1[U_BCOL9, idx(r, c, 3)] = Kg * c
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
    b1[U_DYP] = Kg * 0.5
    b1[U_DY2] = -Kg * 0.5
    b1[U_ROWHI] = -Kg * 7.5
    b1[U_ROWLO] = Kg * 4.5
    b1[U_BRKC] = -1.0 * 29.5
    b1[U_BCOL0] = Kg * 0.5
    b1[U_BCOL9] = -Kg * 8.5
    b1[U_SZ_S] = Kg * 0.5
    b1[U_SZ_M] = Kg * 0.5
    b1[U_CONST] = 6.0

    # ---- h2：同族阈值合取 + 软选通 ----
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

    for a2, b2u in zip(C_PD, U_PD):
        w2[a2, b2u] = 10.0 * p["K_p"]
    w2[C_CONST, U_CONST] = 20.0
    b2[C_CONST] = -10.0
    w2[C_ASC, U_PH] = -20.0
    w2[C_SPD, U_SP] = 20.0
    w2[C_SPD, U_PH] = 20.0
    b2[C_SPD] = -20.0
    w2[C_SPA, U_SP] = 20.0
    w2[C_SPA, U_PH] = -20.0
    b2[C_SPA] = -20.0
    w2[C_XSTILL, U_SZ_S] = 20.0
    w2[C_XSTILL, U_SZ_M] = 20.0
    b2[C_XSTILL] = -20.0
    w2[C_LWALL, U_SZ_S] = 20.0
    w2[C_LWALL, U_SZ_M] = 20.0
    w2[C_LWALL, U_BCOL0] = 20.0
    b2[C_LWALL] = -40.0
    w2[C_RWALL, U_SZ_S] = 20.0
    w2[C_RWALL, U_SZ_M] = 20.0
    w2[C_RWALL, U_BCOL9] = 20.0
    b2[C_RWALL] = -40.0
    w2[C_CATCH, U_DYP] = 20.0
    w2[C_CATCH, U_DY2] = -20.0
    w2[C_CATCH, U_PH] = -20.0
    b2[C_CATCH] = -40.0

    # ---- h2 余量单元（本单新增；三个开关全关时不接线 ⇒ 基线与 w96_dsh.npz 逐位相同）----
    # 注意：w2 是 h1→h2 一层映射，h2 单元不能喂 h2，因此下面每个指示单元都直接用 h1 单元
    # 的**线性组合**构造（U_DYP/U_DY2/U_SZ_S/U_SZ_M/U_ROWHI 全是饱和到 ±1 的门），
    # 再配一个「私有常数单元」把 ±1 的指示整流成「目标帧 −M、其余 0」，避免动到全局死区。
    use_spare = int(p.get("hold_r8", 0)) != 0 or abs(float(p.get("lead_dir", 0.0))) > 0
    if use_spare:
        # 82 C_HOLD1 : 球行 = 8 且行差 = 0（接球帧 ∪ 第 8 行侧面弹回帧）
        #    S1 = ROWHI + (DYP − DY2)/2 ∈ {2 目标, 1 行8且行差≠0, ≤0 其余}
        w2[82, U_ROWHI] = 20.0
        w2[82, U_DYP] = 10.0
        w2[82, U_DY2] = -10.0
        b2[82] = -30.0
        # 83 C_HOLD2 : 球行 = 8、行差 = 0、球列 ≠ 轨迹列（第 8 行侧面弹回帧 —— 现行相位单位误判成上升相）
        #    S2 = ROWHI + (DYP − DY2)/2 − (SZ_S + SZ_M)/2 ∈ {2 目标, 1 接球帧, 其余 ≤0}
        w2[83, U_ROWHI] = 20.0
        w2[83, U_DYP] = 10.0
        w2[83, U_DY2] = -10.0
        w2[83, U_SZ_S] = -10.0
        w2[83, U_SZ_M] = -10.0
        b2[83] = -30.0
        # 84 C_HOLD3 : 球行 = 8、行差 = 0、球列 = 轨迹列（第 8 行接球帧）
        #    S3 = ROWHI + (DYP − DY2)/2 + (SZ_S + SZ_M)/2 − 1 ∈ {2 目标, 1 侧面弹回, 其余 ≤0}
        w2[84, U_ROWHI] = 20.0
        w2[84, U_DYP] = 10.0
        w2[84, U_DY2] = -10.0
        w2[84, U_SZ_S] = 10.0
        w2[84, U_SZ_M] = 10.0
        b2[84] = -50.0
        # 85 C_DIR   : 球水平方向符号（= U_SP 的抬升版，进 w3 做方向感知的瞄准领先）
        w2[85, U_SP] = 20.0
        b2[85] = 0.0
        # 86 C_ONE   : 私有常数 +1（只给 hold 的整流用，不碰校准用的 C_CONST）
        w2[86, U_CONST] = 20.0
        b2[86] = -10.0

    # ---- w3：读数（a3 = 右，a1 = 左）----
    lead = p["lead"]
    for u in C_AD + C_AR + C_BD + C_BR:
        w3[3, u] = Cc
        w3[1, u] = -Cc
    if use_asc:
        for u in C_AUP + C_AUM + C_ARUP + C_ARUM:
            w3[3, u] = p["asc_w"] * Cc
            w3[1, u] = -p["asc_w"] * Cc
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
    # 余量单元进读数层：hold_r8 用「压低 a1/a3 读数」强制不动一帧；
    # lead_dir 用「球水平方向」给瞄准加一个方向感知的领先（aim = 落点 + lead_dir·方向）。
    # hold 的整流：目标帧 u=+1、其余 u=−1，配私有常数 C_ONE=+1，
    #   w3 += −M/2·u − M/2·C_ONE ⇒ 目标帧 −M、其余 0（不改变瞄准零点与死区宽度）。
    hold_u = {0: None, 1: 82, 2: 83, 3: 84}.get(int(p.get("hold_r8", 0)), None)
    if hold_u is not None:
        M = float(p.get("hold_M", 400.0))
        for a_out in (3, 1):
            w3[a_out, hold_u] -= 0.5 * M
            w3[a_out, 86] -= 0.5 * M
    if abs(float(p.get("lead_dir", 0.0))) > 0:
        smilead = Cc * float(p["lead_dir"])
        w3[3, 85] = smilead
        w3[1, 85] = -smilead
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
    ok_up4 = [0, 0]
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
    return dict(agree_dn=ok[1][0] / max(ok[1][1], 1),
                agree_up=ok[-1][0] / max(ok[-1][1], 1),
                agree_up_r4=ok_up4[0] / max(ok_up4[1], 1),
                agree_all=(ok[1][0] + ok[-1][0]) / max(ok[1][1] + ok[-1][1], 1),
                n=ok[1][1] + ok[-1][1], n_up_r4=ok_up4[1], fails=fails)


def aim_map(net, enc):
    """逐状态扫挡板 0..9，读出「瞄准列」= 动作读数为 0（死区）的那一列或那一段的中心。

    瞄定方式：对挡板列 p，动作 a(p)。若存在 a(p)==0 的列，取这些列的中位数为瞄准列；
    否则取 a 发生左右翻转的边界（p* 使得 p<p* 走右、p>p* 走左）作瞄准列。
    返回按相位/真实落点奇偶分组的误差统计（瞄准列 − 模型目标列）。
    """
    res = {1: [], -1: []}
    for (r, c, tr, tc, s, phase) in state_grid():
        act = []
        for pad in range(N_COL):
            x = enc.flatten(enc.encode(make_state(r, c, tr, tc, pad))).astype(np.float64)
            logits, _, _ = forward(net, x)
            act.append(int(np.argmax(logits)))
        zeros = [p for p, a in enumerate(act) if a == 0]
        if zeros:
            aim = float(np.median(zeros))
        else:
            aim = None
            for p in range(N_COL - 1):
                if act[p] == 3 and act[p + 1] == 1:
                    aim = p + 0.5
                    break
            if aim is None:
                aim = 0.0 if act[0] == 3 else 9.0
        L = true_landing(r, c, tr, tc, s, phase)
        res[phase].append(dict(r=r, c=c, tr=tr, tc=tc, s=s, land=L, aim=aim,
                               err=aim - L, live=True))
    out = {}
    for ph, lab in ((1, "desc"), (-1, "asc")):
        rows = res[ph]
        errs = np.array([z["err"] for z in rows], dtype=np.float64)
        absr = np.abs(errs)
        even = np.array([z["land"] % 2 == 0 for z in rows])
        out[lab] = dict(
            n=len(rows), err_mean=round(float(errs.mean()), 4),
            err_abs_mean=round(float(absr.mean()), 4),
            err_abs_max=round(float(absr.max()), 4),
            err_abs_le_0p5=round(float((absr <= 0.5).mean()), 4),
            err_abs_le_1p5=round(float((absr <= 1.5).mean()), 4),
            err_abs_mean_even_landing=round(float(absr[even].mean()), 4) if even.any() else None,
            err_abs_mean_odd_landing=round(float(absr[~even].mean()), 4) if (~even).any() else None,
            worst=sorted(rows, key=lambda z: -abs(z["err"]))[:6],
        )
    return out


def _probe_state(enc, p, r, c, tr, tc, pad):
    net = build(p)
    x = enc.flatten(enc.encode(make_state(r, c, tr, tc, pad))).astype(np.float64)
    lg, _, h2 = forward(net, x)
    return float(lg[3] - lg[1]), h2


PROBES = [
    (6, 3, 5, 2, 1, 1),
    (6, 6, 5, 7, 1, -1),
    (4, 1, 3, 2, 1, -1),
    (4, 2, 5, 1, -1, 1),
    (5, 0, 6, 1, -1, 1),
    (4, 7, 5, 8, -1, -1),
    (6, 3, 7, 4, -1, -1),
]


def calibrate(enc, p):
    """解 4 个校准系数（常数 / 方向@下降 / 方向@上升 / 相位），使探针处读数为 0。"""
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
    ap.add_argument("--aim", action="store_true")
    ap.add_argument("--verify-baseline", action="store_true")
    a = ap.parse_args()

    spec = importlib.util.spec_from_file_location("w96b_encode6", CODE / "encode6.py")
    enc = importlib.util.module_from_spec(spec)
    sys.modules["w96b_encode6"] = enc
    spec.loader.exec_module(enc)

    p = dict(P0)
    net = build(p)
    print("参数量实测 = %d（应为 67,590）" % n_params(net))
    assert n_params(net) == 67590, n_params(net)

    p, cal = calibrate(enc, p)
    p["calib"] = tuple(cal["calib"])
    net = build(p)
    print("校准：calib=%s 探针残差=%s" % (cal["calib"], cal["probe_resid"]))
    ev = evaluate(net, enc)
    print("动作一致率：下降相 %.4f / 上升相 %.4f（球行 ≥ 4 的 b=3 适用区 %.4f，n=%d）/ 全体 %.4f（n=%d）"
          % (ev["agree_dn"], ev["agree_up"], ev["agree_up_r4"], ev["n_up_r4"],
             ev["agree_all"], ev["n"]))

    if a.verify_baseline:
        z = np.load(W96_NPZ)
        same = {k: bool(np.array_equal(z[k], net[k])) for k in z.files}
        print("与 w96_dsh.npz 逐数组相同：%s" % same)
        assert all(same.values()), "基线与 w96_dsh.npz 不一致，起点不是 w96"

    if a.aim:
        am = aim_map(net, enc)
        print("瞄准误差（网络瞄准列 − 模型目标列）：")
        print("  下降相：|err| 均值 %.4f，≤0.5 列占比 %.4f"
              % (am["desc"]["err_abs_mean"], am["desc"]["err_abs_le_0p5"]))
        print("  上升相：|err| 均值 %.4f，≤0.5 列占比 %.4f；偶落点 %.4f / 奇落点 %s"
              % (am["asc"]["err_abs_mean"], am["asc"]["err_abs_le_0p5"],
                 am["asc"]["err_abs_mean_even_landing"] or 0,
                 am["asc"]["err_abs_mean_odd_landing"]))
    else:
        am = None

    rep = dict(params=p, n_params=n_params(net), calib=cal,
               agree_dn=ev["agree_dn"], agree_up=ev["agree_up"],
               agree_up_r4=ev["agree_up_r4"], n_up_r4=ev["n_up_r4"],
               agree_all=ev["agree_all"], n_states=ev["n"],
               aim_map=am)

    if a.save:
        np.savez(OUT_NPZ, **net)
        print("已写", OUT_NPZ.name)
    if a.report:
        OUT_JSON.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print("已写", OUT_JSON.name)


if __name__ == "__main__":
    main()
