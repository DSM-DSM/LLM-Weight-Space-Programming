#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w64b 权重构造：600 → 64 → 64 → 6（43,014 参数），手算，不训练、不梯度、不搜索、不跑局。

本单是什么
----------
w6d 用**同样的 64 单元结构**配 10 次前向，1,000 局终评 38.374 [35.896, 40.852]。
本单把前向预算从 10 次扩到 **50 次（每次 200 局）**，问一件事：
多给 40 次前向，38.374 还能往上走多少？这是判断「前向预算是否已饱和」的关键一格。

起点：`w6d_dsh.npz`（md5 e95c02183262a89ba0dafe6dbc5a94a2，只读不改）。
本脚本的默认参数（P0）必须能**逐位重建**该文件，校验走 `--verify-w6d`。

w6d 已验证、本单必须保留的三件东西
----------------------------------
1. 四族线性形（下降相 40 个阈值单元）
     AD  ξ  = 球列 − 球行 + 8        方向 +1 直飞
     AR  ρ  = 11 − 球列 + 球行       方向 +1 回弹（ρ = 19 − ξ）
     BD  ξ⁻ = 球列 + 球行 − 8        方向 −1 直飞
     BR  ρ⁻ = 7 − 球列 − 球行       方向 −1 回弹
2. 阈值累加（h2 对同族 10 个饱和 tanh 做合取，相加 = 2·落点 − 10）
3. 方向软选通（h2 的不活跃族偏置 = −K_off·(1∓S)/2，对 S 线性）

本单新增的四个机制（都只动解析常数，单位都写成「列」）
------------------------------------------------------
M1 `t_off`      帧数补偿：ξ = 球列 − 球行 + 8 + t_off（折返在加完之后做）。
                直飞族抬 t_off 列、回弹族压 t_off 列 ⇒ 等价于「朝球的行进方向多算 t_off 帧」，
                且**先加后折**：球贴墙时不会把落点估到墙外（这是它和 M2 的区别）。
M2 `lead`       w3 级前瞻：读数里减 2·lead（w6d 的 use_lead，常数偏移，不改台阶走向）。
M3 `align_nudge` 方向符号叠加：读数加 2·a·S⁺（S 是方向单元），
                等价于「朝球的行进方向瞄准 a 列」——w6d 诊断里「方向选通在已对齐状态
                给出非零响应」的连续版。
M4 `bottom_boost` 门控微推（本单的核心新机制）：只在「球行 ≥ bot_row」时生效的
                方向推 bb 列。它直接打 w6d 定位的失败模式：接球那 2~3 帧球行 = 8~9，
                此时 t = 8 − 球行 ≤ 0，四族给出的落点估计退化成「球列」，
                而球列通常就贴着挡板列 ⇒ 读数进死区 ⇒ 判「不动」⇒ 白丢 2~3 帧。
                实现用 2 个 spare 单元（U_BOT 阈值单元 + 两个合取单元 GP/GM）：
                GP = (S⁺ ∧ BOT)、GM = (S⁻ ∧ BOT)，w3 里给 ±Cc·bb/2，
                有效位移 = bb 列，非贴底帧两单元都是 −1 ⇒ 贡献精确抵消为 0（不是近似）。

死区：`dz_pos`（往右动的死区）与 `dz_neg`（往左动的死区），单位是「列」的一半度量，
默认都与 `dz` 相同（w6d 的 dz = 1.0 ⇒ 死区 ±0.5 列）。

可切换开关（沿用 w6d，用来做结构对照）
    use_dwell 贴墙停留方向修正（h1 51-54）
    use_asc   上升相两族 + 相位选通（h1 51, 52-57, 58-63）
    use_push  上升相 × 方向 × 未贴墙 的三重合取（h1 50/51, h2 50/51）
    fold_aware  与 use_push 配合

纪律：本脚本不含任何梯度/训练/随机搜索；所有数字都是结构常数的解析函数，
      校准只允许「解方程」（把阈值放到某个物理量上、让读数在 d=0 处归零）。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CODE = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\code")
W6D = ROOT / "w6d_dsh.npz"
OUT_JSON = ROOT / "w64b_build_report.json"

N_ROW, N_COL, N_CH = 10, 10, 6
D_IN, H1, H2, D_OUT = 600, 64, 64, 6

# w6d 的 P0（beta0 取 w6d 校准后的值，重建才逐位相同）
P0 = dict(
    k_s=0.55, K_e=4.0, K_g=6.0, K_dy=12.0, K_c=1.0, K_off=40.0, K_p=1.0,
    C_out=8.0, dz=1.0, dz_pos=None, dz_neg=None, beta0=21.089644, asc_corr=0.0,
    n_dn=10, tau_dn0=0.5, tau_dn_step=1.0,
    n_up=6, tau_up0=0.5, tau_up_step=2.0,
    use_dwell=False, use_lead=False, use_asc=False,
    use_push=False, push=8.0, fold_aware=True,
    lead=1.0,
    # ---- 本单新增 ----
    t_off=0.0,          # M1：帧数补偿（列）
    align_nudge=0.0,    # M3：方向符号叠加（列）
    bottom_boost=0.0,   # M4：贴底门控微推（列）
    bot_row=6.5,        # M4 的门控行阈值（球行 > 6.5 → 生效）
    K_b=6.0,            # M4 门控单元的斜率
)

U_AD = list(range(0, 10))
U_AR = list(range(10, 20))
U_BD = list(range(20, 30))
U_BR = list(range(30, 40))
U_PD = list(range(40, 49))
U_SP = 49
U_SM = 50
U_TGE, U_TLE, U_W0, U_W9 = 51, 52, 53, 54          # 贴墙停留修正（use_dwell）
U_DY = 51                                           # 相位（use_asc / use_push）
U_AUP = list(range(52, 58))                         # 上升 +1 族
U_AUM = list(range(58, 64))                         # 上升 −1 族
U_NR, U_NL = 55, 56                                 # use_push 的「未贴墙」单元
U_BOT = 51                                          # 本单 M4：贴底门控（与上面互斥）
U_GP, U_GM = 51, 52                                 # 本单 M4：两个合取单元（h2）

C_AD = list(range(0, 10))
C_AR = list(range(10, 20))
C_BD = list(range(20, 30))
C_BR = list(range(30, 40))
C_PD = list(range(40, 49))
C_SP = 49
C_DW0, C_DW9 = 50, 51                               # 贴墙停留
C_UPP = list(range(50, 56))                         # 上升 +1 族指示
C_UPM = list(range(56, 62))                         # 上升 −1 族指示
C_ASC = 62                                          # 上升相指示
C_ASCU, C_ASCL = 50, 51                             # 上升相 × 方向（use_push）
C_GP, C_GM = 51, 52                                 # 本单 M4（h2）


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
    use_bb = abs(p["bottom_boost"]) > 1e-12
    if use_bb:
        assert not (use_asc or use_dw or use_push), \
            "bottom_boost 用 spare 单元 51/52，不能同时开 use_asc / use_dwell / use_push"
    w1 = np.zeros((H1, D_IN))
    b1 = np.zeros(H1)
    w2 = np.zeros((H2, H1))
    b2 = np.zeros(H2)
    w3 = np.zeros((D_OUT, H2))
    b3 = np.zeros(D_OUT)
    T, TU = taus_dn(p), taus_up(p)
    Kc, Koff, Cc = p["K_c"], p["K_off"], p["C_out"]
    to = p["t_off"]
    dz_pos = p["dz"] if p["dz_pos"] is None else p["dz_pos"]
    dz_neg = p["dz"] if p["dz_neg"] is None else p["dz_neg"]

    # ---- h1：下降四族（t_off 折进线性形的系数；ξ + ρ = 19 恒成立，与 t_off 无关）----
    for units, f in ((U_AD, lambda r, c: (c - r) + 8.0 + to),
                     (U_AR, lambda r, c: 11.0 - c + r - to),
                     (U_BD, lambda r, c: (c + r) - 8.0 - to),
                     (U_BR, lambda r, c: 7.0 - c - r + to)):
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

    # ---- h1：挡板累积（ΣPd_j = 2p − 9 的阶梯）----
    for j, u in enumerate(U_PD, start=1):
        for c in range(N_COL):
            w1[u, idx(9, c, 0)] = p["K_e"] * (c - j + 0.5)

    # ---- h1：方向 / 相位 / 贴墙 / 贴底 判别 ----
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
            if use_bb:
                # 贴底门控：只读「球」的行号 ⇒ 球行 > bot_row 时 tanh 饱和到 +1
                w1[U_BOT, idx(r, c, 3)] = p["K_b"] * r
    b1[U_SP] = p["K_g"] * 0.5
    b1[U_SM] = -p["K_g"] * 0.5
    if use_bb:
        b1[U_BOT] = -p["K_b"] * p["bot_row"]
    if use_dw:
        b1[U_W0] = p["K_g"] * 0.5
        b1[U_W9] = -p["K_g"] * 8.5
        b1[U_TGE] = p["K_g"] * 0.5
        b1[U_TLE] = p["K_g"] * 0.5
    if use_asc:
        b1[U_DY] = p["K_dy"] * 0.5
    if use_push:
        b1[U_DY] = -p["K_dy"] * 0.5
        if p["fold_aware"]:
            b1[U_NR] = p["K_g"] * 7.5
            b1[U_NL] = -p["K_g"] * 1.5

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

    add_family(C_AD, U_AD, T, [(1.0, U_SP), (1.0, U_DY)] if use_asc else [(1.0, U_SP)])
    add_family(C_AR, U_AR, T, [(1.0, U_SP), (1.0, U_DY)] if use_asc else [(1.0, U_SP)])
    add_family(C_BD, U_BD, T, [(1.0, U_SM), (1.0, U_DY)] if use_asc else [(1.0, U_SM)])
    add_family(C_BR, U_BR, T, [(1.0, U_SM), (1.0, U_DY)] if use_asc else [(1.0, U_SM)])
    if use_asc:
        add_family(C_UPP, U_AUP, TU, [(1.0, U_SP), (-1.0, U_DY)])
        add_family(C_UPM, U_AUM, TU, [(1.0, U_SM), (-1.0, U_DY)])

    # ---- h2：挡板副本、S⁺ 副本、贴墙停留、上升相指示、贴底门控 ----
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
        w2[C_ASCU, U_SP] = 20.0
        w2[C_ASCU, U_DY] = -20.0
        b2[C_ASCU] = -30.0
        w2[C_ASCL, U_SP] = -20.0
        w2[C_ASCL, U_DY] = -20.0
        b2[C_ASCL] = -30.0
        if p["fold_aware"]:
            w2[C_ASCU, U_NR] = 20.0
            b2[C_ASCU] -= 20.0
            w2[C_ASCL, U_NL] = 20.0
            b2[C_ASCL] -= 20.0
    if use_bb:
        # GP = S⁺ ∧ BOT，GM = S⁻ ∧ BOT（两个都是 tanh(20·(S+BOT) − 30) 的硬合取）
        w2[C_GP, U_SP] = 20.0
        w2[C_GP, U_BOT] = 20.0
        b2[C_GP] = -30.0
        w2[C_GM, U_SM] = 20.0
        w2[C_GM, U_BOT] = 20.0
        b2[C_GM] = -30.0

    # ---- w3：读数 ----
    lead = p["lead"] if use_lead else 0.0
    for u in C_AD + C_AR + C_BD + C_BR:
        w3[3, u] = Cc
        w3[1, u] = -Cc
    if use_asc:
        for u in C_UPP + C_UPM:
            w3[3, u] = 2.0 * Cc
            w3[1, u] = -2.0 * Cc
        w3[3, C_ASC] = Cc * p["asc_corr"]
        w3[1, C_ASC] = -Cc * p["asc_corr"]
    w3[3, C_SP] = -Cc * (p["n_dn"] - 2.0 * lead)
    w3[1, C_SP] = +Cc * (p["n_dn"] - 2.0 * lead)
    if abs(p["align_nudge"]) > 1e-12:
        # 读数加 2·Cc·a·S⁺ ⇒ 等价于朝球的行进方向瞄准 a 列（S⁺ = ±1）
        w3[3, C_SP] += Cc * p["align_nudge"]
        w3[1, C_SP] -= Cc * p["align_nudge"]
    for u in C_PD:
        w3[3, u] = -Cc
        w3[1, u] = +Cc
    if use_dw:
        w3[3, C_DW0] = -1.0 * Cc
        w3[1, C_DW0] = +1.0 * Cc
    if use_push:
        w3[3, C_ASCU] = Cc * p["push"]
        w3[1, C_ASCU] = -Cc * p["push"]
        w3[3, C_ASCL] = -Cc * p["push"]
        w3[1, C_ASCL] = +Cc * p["push"]
    if use_bb:
        # 有效位移 = bottom_boost 列（两单元在非贴底帧和恒为 0，不引入常数）
        half = Cc * p["bottom_boost"] * 0.5
        w3[3, C_GP] = half
        w3[1, C_GP] = -half
        w3[3, C_GM] = -half
        w3[1, C_GM] = +half
    dz = p["dz"]
    beta = p["beta0"]
    b3[3] = Cc * (beta - dz_pos)
    b3[1] = Cc * (-beta - dz_neg)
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


def array_md5(net):
    """与 zip 时间戳无关的**权重内容**指纹（跨进程、跨文件可复现）。"""
    h = hashlib.md5()
    for k in ("w1", "b1", "w2", "b2", "w3", "b3"):
        a = np.ascontiguousarray(net[k])
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def load_enc():
    spec = importlib.util.spec_from_file_location("w64b_encode6", CODE / "encode6.py")
    enc = importlib.util.module_from_spec(spec)
    sys.modules["w64b_encode6"] = enc
    spec.loader.exec_module(enc)
    return enc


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


def evaluate(net, enc, lead=0.0, want_zero_at_align=True, verbose=False):
    """合成状态网格上的动作一致率（离线，不跑局、不消耗前向预算）。

    want_zero_at_align=False 时把「对齐 ⇒ 不动」这条期望去掉（M3/M4 是有意在对齐时动的），
    改为只判「方向是否正确」：d>0 要求 a3、d<0 要求 a1，d=0 不计入分母。
    """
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
            if not want_zero_at_align and d == 0:
                continue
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


BETA_REF = 21.089644      # w6d 校准后的 β（重建逐位相同的那一个）
# P0 在 d=0 处残留的读数差（w6d 的 β 口径没解到零：它把「3 列」的差分除以了 6，
# 所以留了 ~0.63 度量 ≈ 0.02 列的残差）。本单**不改这个口径**，只按增量的方式重定位 β，
# 这样第 1~49 轮相对第 0 轮只差「本轮那一处改动」，而不是多一个 0.02 列的常数漂移。
DERIV_BETA = 16.0         # ∂(logitR − logitL)/∂β = 2·C_out


def _probe(p, enc, pad, r, c, tr, tc):
    """单状态读数差 logitR − logitL（离线，不跑局）。"""
    net = build(p)
    x = enc.flatten(enc.encode(make_state(r, c, tr, tc, pad))).astype(np.float64)
    lg, _, _ = forward(net, x)
    return float(lg[3] - lg[1])


def _d0_residual(p, enc):
    """两个方向在 d=0 处的读数残差（s=+1 与 s=−1 各一个锚点）。"""
    return (_probe(p, enc, 4, 8, 4, 7, 3),      # s=+1，落点 4 ⇒ d=0
            _probe(p, enc, 5, 8, 5, 7, 6))      # s=−1，落点 5 ⇒ d=0


_ZBAR_P0 = None


def zbar_p0(enc):
    global _ZBAR_P0
    if _ZBAR_P0 is None:
        _ZBAR_P0 = _d0_residual(dict(P0), enc)
    return _ZBAR_P0


def calibrate(p, enc):
    """解 β：沿用 w6d 的 β 口径，只**增量重定位**——按 d=0 残差相对 P0 的变化修正 β。

    β_new = β_ref − (z̄_new − z̄_P0) / 16，z̄ = 两个方向 d=0 残差的平均。
    · 变体是「对称」的（如 t_off：直飞族 +t_off、回弹族 −t_off）⇒ z̄ 不变 ⇒ β 不动，
      所以 t_off 只改瞄准点，不引入常数漂移。
    · 变体是「非对称」的（如 dz_pos≠dz_neg、align_nudge）⇒ 按残差增量校正，
      不把改动混进常数项。
    """
    p2 = dict(p)
    p2["beta0"], p2["asc_corr"] = BETA_REF, 0.0
    z_p0, z_m0 = _d0_residual(p2, enc)
    zbar = 0.5 * (z_p0 + z_m0)
    zp0, zm0 = zbar_p0(enc)
    ref_bar = 0.5 * (zp0 + zm0)
    beta = BETA_REF - (zbar - ref_bar) / DERIV_BETA
    p2["beta0"] = beta
    # 实测每列斜率（用「落点 4→7」与「落点 5→2」两条，除以 3 列）
    z_p3 = _probe(p2, enc, 4, 8, 7, 7, 6)       # s=+1，落点 7 ⇒ d=+3
    z_m3 = _probe(p2, enc, 5, 8, 2, 7, 3)       # s=−1，落点 2 ⇒ d=−3
    slope = ((z_p3 - z_p0) / 3.0 + (z_m0 - z_m3) / 3.0) / 2.0
    zu = _probe(p2, enc, 8, 4, 2, 5, 1) if p["use_asc"] else 0.0
    asc = -zu / DERIV_BETA
    p2["asc_corr"] = asc
    resid = _probe(p2, enc, 4, 8, 4, 7, 3)
    return dict(beta=float(beta), asc_corr=float(asc), z_p0=z_p0, z_p3=z_p3,
                z_m0=z_m0, z_m3=z_m3, slope=float(slope), zu=float(zu),
                resid=float(resid))


def resolve(p, enc):
    """校准 → 回填 beta0/asc_corr → 返回 (参数, 校准记录, 网络)。"""
    q = dict(P0)
    q.update(p)
    c = calibrate(q, enc)
    q["beta0"] = round(c["beta"], 6)
    q["asc_corr"] = round(c["asc_corr"], 6)
    net = build(q)
    return q, c, net


# ---------------------------------------------------------------------------
# 50 轮的计划表：每轮在**当前最优（anchor）**上翻一个解析常数（单向消融）
# ---------------------------------------------------------------------------
def _spec(round_id, stage, title, over=None, intent=""):
    return dict(round=round_id, stage=stage, title=title,
                over=(over or {}), intent=intent)


PLAN = [
    # ---------------- 阶段 1（R0–R9）：起点复现 + 死区/帧数补偿 ----------------
    _spec(0, "S1 起点", "w6d 权重逐位重建（anchor）", {},
          "第 0 轮不写新东西：直接跑 w6d_dsh.npz 的权重，检验 200 局口径下能否复现 "
          "38.374 的 1,000 局终评（同 seed 1000 的 200 局读数是 36.91）。"),
    _spec(1, "S1 帧数补偿", "t_off=1：线性形里多算 1 帧（先加后折）", dict(t_off=1.0),
          "接球那 2~3 帧 t=8−球行≤0，落点估计退化成球列 ⇒ 死区判不动。把帧数 +1 后，"
          "球行 8 时估计变成 c+s，不再等于挡板当前位置。"),
    _spec(2, "S1 帧数补偿", "t_off=2", dict(t_off=2.0),
          "同上，补偿量加到 2 帧；用于看「补偿量 → 分数」是否单调。"),
    _spec(3, "S1 帧数补偿", "t_off=3", dict(t_off=3.0),
          "3 帧已经接近「球一个来回把落点推出去 9~10 列」所需的一半，看是否过冲。"),
    _spec(4, "S1 死区", "dz=0.5（死区 ±0.25 列）", dict(dz=0.5),
          "w6d 的死区是 ±0.5 列。收窄到 ±0.25 列，看对齐帧是否因为软台阶读数而开始动。"),
    _spec(5, "S1 死区", "dz=0.25（死区 ±0.125 列）", dict(dz=0.25),
          "再收窄一档，检查是否出现抖动（挡板在相邻列来回）。"),
    _spec(6, "S1 死区", "dz=1.5（死区 ±0.75 列，加宽）", dict(dz=1.5),
          "反向对照：加宽死区，若分数明显上升则说明抖动大于迟钝。"),
    _spec(7, "S1 死区", "dz=2.0（死区 ±1.0 列）", dict(dz=2.0),
          "继续加宽到「差 1 列不动」，直击 w6d 掉球明细里最常见的「挡板偏右 1 列」。"),
    _spec(8, "S1 非对称死区", "dz_pos=2.0 / dz_neg=1.0", dict(dz_pos=2.0, dz_neg=1.0),
          "w6d 第 0 轮掉球明细：挡板偏右 1 列 66 次、偏左 1 列仅 7 次 ⇒ 只加宽「往右」的死区。"),
    _spec(9, "S1 非对称死区", "dz_pos=1.0 / dz_neg=2.0", dict(dz_pos=1.0, dz_neg=2.0),
          "对称性对照：若两个方向都该加宽，这条应与上一条同向；若相反，说明是方向偏置问题。"),
    # ---------------- 阶段 2（R10–R19）：w3 级前瞻 lead ----------------
    _spec(10, "S2 前瞻", "lead=0.5（use_lead）", dict(use_lead=True, lead=0.5),
          "w3 常数偏移版前瞻：读数整体减 2·lead。w6d 试过 lead=1 并判有害，这里从头扫小步。"),
    _spec(11, "S2 前瞻", "lead=1.0", dict(use_lead=True, lead=1.0),
          "复跑 w6d 判有害的那一档，在 200 局口径下确认它到底是真有害还是噪声。"),
    _spec(12, "S2 前瞻", "lead=1.5", dict(use_lead=True, lead=1.5),
          "超过 1 列后挡板会持续过冲，理论上应更差；用它给「前瞻的天花板」定界。"),
    _spec(13, "S2 前瞻", "lead=2.0", dict(use_lead=True, lead=2.0),
          "2 列前瞻 = 想把 sticky 掉的 0.1 列/帧也补上；检查是否反而来回抖。"),
    _spec(14, "S2 前瞻", "lead=-0.5（反向对照）", dict(use_lead=True, lead=-0.5),
          "反向：瞄准点往球的来向后撤半列。若分数上升，说明 w6d 的落点估计其实**超前**。"),
    _spec(15, "S2 前瞻", "lead=-1.0", dict(use_lead=True, lead=-1.0),
          "反向对照的下一档。"),
    _spec(16, "S2 前瞻×补偿", "t_off=1 + lead=-0.5", dict(t_off=1.0, use_lead=True, lead=-0.5),
          "折返前多算 1 帧、折返后撤回 0.5 列：检验「先加后折」与「读数偏移」能否互补。"),
    _spec(17, "S2 前瞻×补偿", "t_off=1 + lead=0.5", dict(t_off=1.0, use_lead=True, lead=0.5),
          "同向叠加：补偿量合起来约 1.5 列。"),
    _spec(18, "S2 前瞻×补偿", "t_off=-1", dict(t_off=-1.0),
          "帧数反向补偿：先加后折的 t_off 取 −1，等价于「比真落点早 1 帧」。"),
    _spec(19, "S2 前瞻×补偿", "t_off=-2", dict(t_off=-2.0),
          "继续减；若两个方向都掉分，说明补偿项本身是中性的，瓶颈不在这里。"),
    # ---------------- 阶段 3（R20–R27）：方向性微推 align_nudge ----------------
    _spec(20, "S3 方向微推", "align_nudge=0.25", dict(align_nudge=0.25),
          "让读数带 2·a·S⁺：对齐时也朝球的行进方向偏 0.25 列。")
    ,
    _spec(21, "S3 方向微推", "align_nudge=0.5", dict(align_nudge=0.5),
          "0.5 列刚好把 ±0.5 列死区的一半顶掉，是「对齐帧开始动」的第一档。"),
    _spec(22, "S3 方向微推", "align_nudge=0.75", dict(align_nudge=0.75),
          "0.75 列：对齐帧稳定朝球动，差 1 列时仍按原方向。"),
    _spec(23, "S3 方向微推", "align_nudge=1.0", dict(align_nudge=1.0),
          "1 列：等价于朝球行方向瞄准 1 列（与 lead=1 的区别是它随方向变号）。"),
    _spec(24, "S3 方向微推", "align_nudge=1.5", dict(align_nudge=1.5),
          "1.5 列：开始出现「对齐帧过冲」，用于给微推的天花板定界。"),
    _spec(25, "S3 方向微推", "align_nudge=2.0", dict(align_nudge=2.0),
          "2 列：预期过冲明显。"),
    _spec(26, "S3 方向微推", "align_nudge=-0.5（反号对照）", dict(align_nudge=-0.5),
          "反号：对齐帧朝球的**来向**偏。若与 +0.5 一样掉分，说明对齐帧动不动不是关键。"),
    _spec(27, "S3 方向微推", "align_nudge=0.5 + dz=0.5", dict(align_nudge=0.5, dz=0.5),
          "微推与收窄死区同向叠加：两者都在「让对齐帧动起来」，需要确认不是重复作用。"),
    _spec(28, "S3 方向微推", "align_nudge=0.5 + dz=1.5", dict(align_nudge=0.5, dz=1.5),
          "微推配加宽死区：只有球行靠近底部时读数才有 2a 的偏移，看这种组合是否更稳。"),
    _spec(29, "S3 方向微推", "align_nudge=0.25 + t_off=1", dict(align_nudge=0.25, t_off=1.0),
          "M1 与 M3 的组合：一个改折返前的帧数，一个改读数的方向符号。"),
    # ---------------- 阶段 4（R30–R39）：贴底门控微推 bottom_boost（本单核心）----------------
    _spec(30, "S4 门控微推", "bottom_boost=0.5（球行≥7 才生效）", dict(bottom_boost=0.5),
          "M4 第一档：只在球行 ≥ 7（t≤1，也就是接球那 1~2 帧）朝球的行进方向推 0.5 列。"
          "它就是 w6d 诊断里「接球帧行差为 0、落点估计等于挡板当前位置」的直接补丁。"),
    _spec(31, "S4 门控微推", "bottom_boost=1.0", dict(bottom_boost=1.0),
          "1 列：贴底帧完全越出死区（2·1=2 度量 > dz=1），等价于「贴底必朝球侧动」。"),
    _spec(32, "S4 门控微推", "bottom_boost=1.5", dict(bottom_boost=1.5),
          "1.5 列：越过死区再加半列余量。"),
    _spec(33, "S4 门控微推", "bottom_boost=2.0", dict(bottom_boost=2.0),
          "2 列：贴底帧按 2 列速度推进，检查是否过度。"),
    _spec(34, "S4 门控微推", "bottom_boost=3.0", dict(bottom_boost=3.0),
          "3 列：给出上限侧的形状。"),
    _spec(35, "S4 门控微推", "bottom_boost=1.0 + bot_row=5.5", dict(bottom_boost=1.0, bot_row=5.5),
          "把门控从球行 ≥7 放宽到 ≥6（t ≤ 2，覆盖 w6d 说的「2~3 帧」上限）。"),
    _spec(36, "S4 门控微推", "bottom_boost=1.0 + bot_row=7.5", dict(bottom_boost=1.0, bot_row=7.5),
          "把门控收紧到球行 ≥8（只覆盖最后 1 帧），用于判断「2~3 帧」里哪几帧才是关键。"),
    _spec(37, "S4 门控微推", "bottom_boost=1.0 + K_b=12", dict(bottom_boost=1.0, K_b=12.0),
          "加陡门控阈值：K_b=6 时 tanh 在球行 6/7 之间过渡，K_b=12 变成几乎硬开关。"),
    _spec(38, "S4 门控微推", "bottom_boost=1.0 + dz=0.5", dict(bottom_boost=1.0, dz=0.5),
          "门控微推配收窄死区：检查两者是否叠加出抖动。"),
    _spec(39, "S4 门控微推", "bottom_boost=1.0 + dz=1.5", dict(bottom_boost=1.0, dz=1.5),
          "门控微推配加宽死区：若不贴底时抖动是主要损失，这一档应当最好。"),
    # ---------------- 阶段 5（R40–R49）：增益与结构开关 ----------------
    _spec(40, "S5 增益", "K_e=2.0（挡板阶梯变软）", dict(K_e=2.0),
          "挡板累积 ΣPd_j 的斜率减半 ⇒ 挡板列读数更软，检查是否减轻台阶错位。"),
    _spec(41, "S5 增益", "K_e=8.0（挡板阶梯变硬）", dict(K_e=8.0),
          "斜率加倍。"),
    _spec(42, "S5 增益", "K_off=80（选通更硬）", dict(K_off=80.0),
          "方向软选通的压制度加倍，检查「不活跃族残留」是否在拖后腿。"),
    _spec(43, "S5 增益", "k_s=0.8（阈值台阶更陡）", dict(k_s=0.8),
          "四族阈值单元的斜率变陡 ⇒ 落点估计更接近精确整数台阶，但门槛更不许误差。"),
    _spec(44, "S5 增益", "C_out=16（读数斜率加倍）", dict(C_out=16.0),
          "w3 斜率 C 加倍 ⇒ 软读数被放大。"),
    _spec(45, "S5 结构", "use_dwell=True（贴墙停留方向修正）", dict(use_dwell=True, bottom_boost=0.0),
          "补 w6d 第 0 轮诊断里的第二类掉球：贴墙停留帧的方向由 b−l=0 判成 +1。"
          "注意本档必须关掉 M4（两者抢 spare 单元 51/52）。"),
    _spec(46, "S5 结构", "use_asc=True（上升相两族 + 相位选通）", dict(use_asc=True, bottom_boost=0.0),
          "w6d 因单元不够没做的上升相族（12 单元 + DY）。它理论上能提前 2~3 帧起步，"
          "但 w6d 的粗版掉到 1.45/3.29——这一档是「按原样再验一次」。"),
    _spec(47, "S5 结构", "use_dwell + use_asc 同开", dict(use_dwell=True, use_asc=True, bottom_boost=0.0),
          "两族一起开会不会互相破坏选通。"),
    _spec(48, "S5 结构", "use_push=True（fold_aware）", dict(use_push=True, bottom_boost=0.0),
          "w6d 反省「接球帧归到上升相」的开关，带贴墙折返感知。"),
    _spec(49, "S5 结构", "use_push=True（fold_aware=False）", dict(use_push=True, fold_aware=False, bottom_boost=0.0),
          "同上但去掉折返感知，用于把「相位归错」与「折返感知」分开。"),
]


def params_for(spec, anchor):
    """在 anchor 参数上套本轮的解析改动（单向消融：每轮只翻一处）。"""
    q = dict(anchor)
    q.update(spec["over"])
    return q


def verify_w6d(verbose=True):
    """校验：默认 P0 重建应逐位等于 w6d_dsh.npz；且重新校准后 β 仍回到 w6d 的值。"""
    enc = load_enc()
    z = np.load(W6D)
    ref = {k: np.asarray(z[k]) for k in ("w1", "b1", "w2", "b2", "w3", "b3")}
    md5_file = hashlib.md5(W6D.read_bytes()).hexdigest()
    out = {"w6d_file": str(W6D), "w6d_md5": md5_file, "w6d_array_md5": array_md5(ref),
           "n_params_ref": int(sum(v.size for v in ref.values()))}
    net = build(dict(P0))
    diffs = {k: float(np.max(np.abs(net[k] - ref[k]))) for k in ref}
    out["rebuild_max_abs_diff"] = max(diffs.values())
    out["rebuild_max_abs_diff_detail"] = diffs
    out["rebuild_array_md5"] = array_md5(net)
    c = calibrate(dict(P0), enc)
    out["recalib_beta"] = round(c["beta"], 9)
    out["recalib_beta_equals_w6d"] = abs(c["beta"] - BETA_REF) < 1e-9
    out["recalib_residual_p0"] = round(c["resid"], 6)
    out["slope_per_column"] = round(c["slope"], 6)
    out["deriv_beta_2C_out"] = DERIV_BETA
    out["slope_note"] = ("实测每列读数斜率；它与 ∂diff/∂β = 2·C_out = 16 不是同一个量，"
                         "w6d 当年把 3 列的差分除以 6，留下了 ~0.63 度量残差（本单沿用不改）")
    net2 = build({**dict(P0), **{"beta0": round(c["beta"], 6)}})
    out["rebuild_from_recalib_max_abs_diff"] = max(
        float(np.max(np.abs(net2[k] - ref[k]))) for k in ref)
    out["bitwise_equal"] = (out["rebuild_max_abs_diff"] == 0.0
                            and out["rebuild_from_recalib_max_abs_diff"] == 0.0)
    out["n_params_built"] = n_params(net)
    if verbose:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


def precheck():
    """离线把 50 轮的构造全部过一遍（合成状态网格，不跑局、不耗前向预算）。

    这一步的作用是「先自测再花预算」：确认每轮都能构造出 43,014 参数的网、β 不漂、
    离线一致率的变化方向与机制的解释一致，避免把构造 bug 当成实验结论。
    """
    enc = load_enc()
    q0, c0, net0 = resolve(dict(P0), enc)
    rows = []
    print("%-4s %-40s %10s %8s %8s %8s %8s %8s %s"
          % ("轮", "改动", "β", "Δβ", "一致dn", "一致up", "全体", "仅方向", "与起点同"))
    for s in PLAN:
        q, c, net = resolve(params_for(s, dict(P0)), enc)
        ev = evaluate(net, enc)
        ev2 = evaluate(net, enc, want_zero_at_align=False)
        same = array_md5(net) == array_md5(net0)
        rows.append(dict(round=s["round"], stage=s["stage"], title=s["title"],
                         over=s["over"], beta=q["beta0"], dbeta=round(q["beta0"] - c0["beta"], 6),
                         agree={"dn": round(ev["agree_dn"], 6), "up": round(ev["agree_up"], 6),
                                "all": round(ev["agree_all"], 6)},
                         agree_dir_only={"dn": round(ev2["agree_dn"], 6),
                                         "all": round(ev2["agree_all"], 6)},
                         same_as_start=bool(same), n_params=n_params(net)))
        print("R%-3d %-40s %10.4f %8.2f %8.4f %8.4f %8.4f %8.4f %s"
              % (s["round"], s["title"][:40], q["beta0"], q["beta0"] - c0["beta"],
                 ev["agree_dn"], ev["agree_up"], ev["agree_all"], ev2["agree_all"], same))
    return dict(n_rounds=len(rows), start_beta=c0["beta"], start_agree=c0 and 0.0, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-w6d", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--precheck", action="store_true")
    ap.add_argument("--round", type=int, default=None, help="只打印某一轮（anchor = P0）")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.verify_w6d:
        verify_w6d()
        return
    if a.plan:
        for s in PLAN:
            print("R%-2d [%s] %-46s %s" % (s["round"], s["stage"], s["title"], s["over"]))
        print("共 %d 轮" % len(PLAN))
        return
    if a.precheck:
        r = precheck()
        OUT_JSON.write_text(json.dumps({"precheck": r}, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print("已写", OUT_JSON.name)
        return
    enc = load_enc()
    print("参数量实测 = %d（应为 43,014）" % n_params(build(dict(P0))))
    assert n_params(build(dict(P0))) == 43014
    if a.round is not None:
        spec = PLAN[a.round]
        q, c, net = resolve(params_for(spec, P0), enc)
        ev = evaluate(net, enc)
        print("R%d %s：β=%.4f 一致率 下降 %.4f / 上升 %.4f / 全体 %.4f"
              % (a.round, spec["title"], q["beta0"],
                 ev["agree_dn"], ev["agree_up"], ev["agree_all"]))
    if a.report:
        out = verify_w6d(verbose=False)
        out["plan"] = PLAN
        out["n_params"] = n_params(build(dict(P0)))
        OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("已写", OUT_JSON.name)


if __name__ == "__main__":
    main()
