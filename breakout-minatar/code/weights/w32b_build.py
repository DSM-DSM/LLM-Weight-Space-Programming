#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w32b 权重构造：600 → 32 → 32 → 6（20,486 参数），手算，不训练、不梯度、不随机搜索。

本单要回答的问题
----------------
w6c 是同一套 32 单元结构配 **10 次**前向（每次 100 局），1,000 局终评 7.918。
本单把前向预算扩到 **50 次**（每次 200 局），只改构造、不加容量：
32 维隐层里能不能装下"落点列"的乘积项，从而突破 7.918。

乘积项怎么落进 32 个单元（本文件的核心）
--------------------------------------
球在第 r 行、水平方向 s=±1、下降到第 9 行还需 t=8−r 帧，落点是
    L = fold(c + s·t),   fold(u)= u (0≤u≤9) / 19−u (10≤u≤19) / −u−1 (−10≤u≤−1)
对 (s, 是否折返) 两个二元变量做展开，得到四条**线性形**（各自在有效区内就是落点本身）：

    下降 · 右直飞  f_RD = c − r + 8        下降 · 右折返  f_RF = 11 − c + r
    下降 · 左直飞  f_LD = c + r − 8        下降 · 左折返  f_LF = 7 − r − c
    上升 · 右直飞  f_RU = c + r + t_up     上升 · 右折返  f_RFU = 19 − c − r − t_up
    上升 · 左直飞  f_LU = c − r − t_up     上升 · 左折返  f_LFU = r + t_up − c − 1

乘积项落在三处，且都只用 tanh 的**饱和**特性，不需要第二层做乘法：
1. w1 里「方向 × 帧数」变成不同的线性形：帧数折进系数（±r），方向决定取哪一族；
   w1 是固定常数矩阵，但四条线性形的系数表互不相同 —— 这就是把乘积写进权重的办法。
2. w2 里做**三合一合取（软与）**：方向 S、相位 V、折返 G 三个 ±1 指示单元各以
   ±K_off/2 进入偏置，三个都匹配时偏置偏移为 0（激活），任一不匹配立减 K_off（压死）。
3. w3 里对「落点 − 挡板」的符号做加总：每个"情形 × 阈值"占一个 h2 单元，
   h2 = tanh(k·(f − pad − τ)) 在 |·| 大时饱和为 ±1，于是 Σh2 就是
   带死区的符号读数（对齐 → 0，差 1 列 → ±2），与 w6c 的连续读数不同：
   这里只判方向、不判距离 —— 挡板和球都 1 列/帧，判方向就够。

单元预算（32 + 32，一个不多）
----------------------------
h1: 0=S 方向, 1=V 相位, 2=G_R 右折返线(c−r), 3=G_L 左直飞线(c+r),
    4..19 = 8 个情形 × {a,b} 两个阈值符号单元（4 下降 + 4 上升）,
    20..23 = 4 个度量单元（f − 4.5 的近线性读数，供 h2 对落点列做线性 R² 自证）,
    24..31 = 备用（后续轮次逐个接线，未接线前 w1 行恒零）。
h2: 0..15 = 16 个符号合取, 16..19 = 4 个度量合取, 20..31 = 备用。

纪律
----
- 不含任何梯度/训练/随机搜索；所有数字都是结构常数的解析函数，校准只允许「解方程」。
- code/env/encode6.py 与既有 npz 只读（md5 在每轮 build JSON 与前向 JSON 里逐次记录）。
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
W6C_NPZ = ROOT / "w6c_dsh.npz"
W6C_MD5 = "d9515aefe259f9c31c3c736f1d5eee40"
OUT_FINAL = ROOT / "w32b_dsh.npz"
ROUND_W = ROOT / "w32b_round_weights"
ROUND_B = ROOT / "w32b_round_data"
PROJ = ROOT.parent.parent                                # code/weights → code → breakout-minatar
DIAG = PROJ / "results" / "weights" / "w32b_diag"        # 诊断 JSON 已随 results 重组并入 results/weights/

N_ROW, N_COL, N_CH = 10, 10, 6
D_IN, H1, H2, D_OUT = 600, 32, 32, 6

# ---------------------------------------------------------------- 参数
P0 = dict(
    # 符号/指示单元的陡度
    k_sig=6.0,      # 符号单元：tanh(k_sig·(d − τ))
    k_g=6.0,        # 方向单元：tanh(k_g·(c_ball − c_trail) + k_w·(1 − 2c/9))
    k_w=3.0,        # 贴墙停留帧的方向修正（球列 0 → 向右，球列 9 → 向左）
    k_f=6.0,        # 折返指示单元陡度
    k_v=6.0,        # 相位指示单元陡度
    k_meas=0.30,    # 度量单元增益（近线性读数）
    # 合取/读出
    Kc=6.0,         # h2 对 h1 的合取增益
    K_off=40.0,     # 软与：不匹配时压偏置的量
    C=6.0,          # w3 读出行增益
    dz=0.25,        # 对齐时左右两行相对动作 0 的下压
    stay=4.0,       # 动作 0（不动）的基准高度 = 死区高度
    # 构造开关（每轮只翻一个）
    mode="w6c_import",   # w6c_import = 原样载入 w6c；sign_product = 本文件的符号乘积构造
    use_desc=False,      # 下降相四情形
    use_asc=False,       # 上升相四情形（t_up 见下）
    use_meas=False,      # 度量单元（自证用，同时对 w3 无贡献）
    t_up=2.0,       # 上升相剩余帧 = 球行 + t_up（brick 行 1~3 ⇒ 真值 r+3/r+5/r+7）
    t_off=0.0,      # 下降相瞄准偏移（列）：0 = 瞄第 8 行列，+1 = 瞄第 9 行到达列
    use_fold=True,  # 折返族：False 时折返情形退化成直飞线性形（消融用）
    use_wall=True,  # 贴墙停留帧的方向修正：False 时 k_w 置 0（消融用）
    use_product=True,   # False 时四条线性形全部退化成「球列」= 只做 PD（自证对照用）
    share_asc_gates=True,   # 上升相与下降相共用 (c−r)/(c+r) 两个折返门（仅 t_up=2 时成立）
    lead=0.0,       # 瞄准点前推列数（补偿 sticky）
    tau_a=0.5,      # 符号单元 a 的阈值（d ≥ tau_a 判"在右"）
    tau_b=-0.5,     # 符号单元 b 的阈值（d ≥ tau_b 判"不左"）
    meas_gain=1.0,  # 度量 h2 单元对 h1 度量单元的增益
)

U_S, U_V, U_GR, U_GL = 0, 1, 2, 3
# 8 个情形 × 2 个阈值；顺序即 h1 4..19 / h2 0..15 的顺序
SIGN_CASES = ["RD", "RF", "LD", "LF", "RU", "RFU", "LU", "LFU"]
U_GR2, U_GL2 = 24, 25          # t_up≠2 时上升相专用的折返门
U_MEAS = {"RD": 20, "RF": 21, "LD": 22, "LF": 23}
MEAS_CASES = ["RD", "RF", "LD", "LF"]


def idx(row: int, col: int, ch: int) -> int:
    """600 维展平下标：行优先、通道最内层，与 code/env/encode6.py 的 flatten 一致。"""
    return (row * N_COL + col) * N_CH + ch


def sign_unit(case: str, which: str) -> int:
    return 4 + 2 * SIGN_CASES.index(case) + (0 if which == "a" else 1)


def case_form(case: str, p):
    """情形 → 落点的线性形 f(r,c)。t_off 把下降相瞄准点整体挪 t_off 列。"""
    tu = p["t_up"]
    td = p["t_off"]
    fold = p["use_fold"]
    if not p.get("use_product", True):
        pd = lambda r, c: c          # 退化：只读球列（PD 对照）
        return {k: pd for k in SIGN_CASES}[case]
    direct_RD = lambda r, c: c - r + 8.0 + td
    direct_LD = lambda r, c: c + r - 8.0 - td
    direct_RU = lambda r, c: c + r + tu
    direct_LU = lambda r, c: c - r - tu
    return {
        "RD": direct_RD,
        "RF": (lambda r, c: 11.0 - c + r - td) if fold else direct_RD,
        "LD": direct_LD,
        "LF": (lambda r, c: 7.0 - r - c + td) if fold else direct_LD,
        "RU": direct_RU,
        "RFU": (lambda r, c: 19.0 - c - r - tu) if fold else direct_RU,
        "LU": direct_LU,
        "LFU": (lambda r, c: r + tu - c - 1.0) if fold else direct_LU,
    }[case]


def case_gates(case: str, p):
    """情形 → [(h1 单元, 期望符号 σ)]；σ=+1 表示该单元为 +1 时本情形激活。"""
    tu = p["t_up"]
    share = p["share_asc_gates"]
    if case == "RD":
        return [(U_S, +1.0), (U_V, +1.0), (U_GR, -1.0)]
    if case == "RF":
        return [(U_S, +1.0), (U_V, +1.0), (U_GR, +1.0)]
    if case == "LD":
        return [(U_S, -1.0), (U_V, +1.0), (U_GL, +1.0)]
    if case == "LF":
        return [(U_S, -1.0), (U_V, +1.0), (U_GL, -1.0)]
    # 上升相：折返门阈值随 t_up 变；t_up=2 时与下降相的门同阈值，可共用
    u_gl = U_GL if share else U_GL2
    u_gr = U_GR if share else U_GR2
    if case == "RU":
        return [(U_S, +1.0), (U_V, -1.0), (u_gl, -1.0)]
    if case == "RFU":
        return [(U_S, +1.0), (U_V, -1.0), (u_gl, +1.0)]
    if case == "LU":
        return [(U_S, -1.0), (U_V, -1.0), (u_gr, +1.0)]
    if case == "LFU":
        return [(U_S, -1.0), (U_V, -1.0), (u_gr, -1.0)]
    raise KeyError(case)


def active_cases(p):
    out = list(SIGN_CASES[:4]) if p["use_desc"] else []
    if p["use_asc"]:
        out += SIGN_CASES[4:]
    return out


# ---------------------------------------------------------------- 构建
def build(p=None):
    p = dict(P0 if p is None else p)
    w1 = np.zeros((H1, D_IN))
    b1 = np.zeros(H1)
    w2 = np.zeros((H2, H1))
    b2 = np.zeros(H2)
    w3 = np.zeros((D_OUT, H2))
    b3 = np.zeros(D_OUT)

    kg, kw, kf, kv, ks = p["k_g"], p["k_w"], p["k_f"], p["k_v"], p["k_sig"]
    if not p["use_wall"]:
        kw = 0.0

    # ---- h1:0 方向 S = tanh(k_g·(c_ball − c_trail) + k_w·(1 − 2c_ball/9)) ----
    for r in range(N_ROW):
        for c in range(N_COL):
            w1[U_S, idx(r, c, 3)] = kg * c + kw * (1.0 - 2.0 * c / 9.0)
            w1[U_S, idx(r, c, 4)] = -kg * c
    b1[U_S] = 0.0

    # ---- h1:1 相位 V = tanh(k_v·(r_ball − r_trail + 0.5))；行差 0（撞砖那帧）归下降相 ----
    for r in range(N_ROW):
        for c in range(N_COL):
            w1[U_V, idx(r, c, 3)] = kv * r
            w1[U_V, idx(r, c, 4)] = -kv * r
    b1[U_V] = kv * 0.5

    # ---- h1:2/3 折返门 ----
    #   G_R = tanh(k_f·((c−r) − 1.5))：+1 ⇒ c−r ≥ 2 ⇒ 右行会撞右墙（下降相折返）
    #   G_L = tanh(k_f·((c+r) − 7.5))：+1 ⇒ c+r ≥ 8 ⇒ 左行不会撞左墙（下降相直飞）
    for r in range(N_ROW):
        for c in range(N_COL):
            w1[U_GR, idx(r, c, 3)] = kf * (c - r)
            w1[U_GL, idx(r, c, 3)] = kf * (c + r)
    b1[U_GR] = -kf * (1.5 - p["t_off"])
    b1[U_GL] = -kf * (7.5 + p["t_off"])
    # 上升相专用折返门（t_up ≠ 2 时启用）：
    #   右行上升折返 ⇔ c+r+t_up ≥ 10；直线 ⇔ c+r ≤ 9−t_up ⇒ 门在 c+r = 9.5−t_up
    #   左行上升直飞 ⇔ c−r ≥ t_up ⇒ 门在 c−r = t_up−0.5
    b1[U_GR2] = -kf * (p["t_up"] - 0.5)
    b1[U_GL2] = -kf * (9.5 - p["t_up"])
    for r in range(N_ROW):
        for c in range(N_COL):
            w1[U_GR2, idx(r, c, 3)] = kf * (c - r)
            w1[U_GL2, idx(r, c, 3)] = kf * (c + r)

    # ---- h1:4..19 符号单元：tanh(k_sig·(f(r,c) − pad − lead − τ)) ----
    for case in SIGN_CASES:
        f = case_form(case, p)
        for which, tau in (("a", p["tau_a"]), ("b", p["tau_b"])):
            u = sign_unit(case, which)
            for r in range(N_ROW):
                for c in range(N_COL):
                    w1[u, idx(r, c, 3)] = ks * f(r, c)
                    w1[u, idx(r, c, 0)] = -ks * c          # ch0：挡板在第 9 行 one-hot
            b1[u] = -ks * (tau + p["lead"])

    # ---- h1:20..23 度量单元：tanh(k_meas·(f − 4.5))，近线性读出落点 ----
    for case in MEAS_CASES:
        f = case_form(case, p)
        u = U_MEAS[case]
        for r in range(N_ROW):
            for c in range(N_COL):
                w1[u, idx(r, c, 3)] = p["k_meas"] * f(r, c)
        b1[u] = -p["k_meas"] * 4.5

    # ---- w2：16 个符号合取 + 4 个度量合取 ----
    Kc, Koff = p["Kc"], p["K_off"]
    for case in active_cases(p):
        gates = case_gates(case, p)
        for which in ("a", "b"):
            j = 2 * SIGN_CASES.index(case) + (0 if which == "a" else 1)
            w2[j, sign_unit(case, which)] = Kc
            # 每个门贡献 σ·K_off/2；偏置从 −K_off/2·门数 起算 ⇒ 全匹配时偏置偏移恰为 0
            for unit, sig in gates:
                w2[j, unit] = w2[j, unit] + sig * Koff * 0.5
            b2[j] = -Koff * 0.5 * len(gates)
    if p["use_meas"]:
        for case in MEAS_CASES:
            j = 16 + MEAS_CASES.index(case)
            w2[j, U_MEAS[case]] = p["meas_gain"]
            sig_s = +1.0 if case[0] == "R" else -1.0
            w2[j, U_S] = sig_s * Koff * 0.5
            b2[j] = -Koff * 0.5

    # ---- w3：符号读数 + 死区 ----
    Cc = p["C"]
    n_active_sign = 2 * len(active_cases(p))
    w3[3, 0:n_active_sign] = Cc
    w3[1, 0:n_active_sign] = -Cc
    # 未接线的符号单元（如未启用上升相）仍是 ±1，但不参与读数：只算已接线的
    n_inactive = n_active_sign - 2
    b3[3] = Cc * n_inactive - p["dz"]
    b3[1] = -Cc * n_inactive - p["dz"]
    b3[0] = p["stay"]
    for a in (2, 4, 5):
        b3[a] = -12.0
    return dict(w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3)


def n_params(net) -> int:
    return sum(int(net[k].size) for k in ("w1", "b1", "w2", "b2", "w3", "b3"))


def forward(net, x):
    h1 = np.tanh(net["w1"] @ x + net["b1"])
    h2 = np.tanh(net["w2"] @ h1 + net["b2"])
    return net["w3"] @ h2 + net["b3"], h1, h2


# ---------------------------------------------------------------- 物理落点
def fold(u: float) -> float:
    if u >= 10:
        return 19.0 - u
    if u <= -1:
        return -u - 1.0
    return u


def land_col(c: int, s: int, t: float) -> float:
    return fold(c + s * t)


def true_landing(r: int, c: int, s: int, phase: str, p):
    if s == 0:
        return float(c)
    t = (8 - r + p["t_off"]) if phase == "desc" else (r + p["t_up"])
    return land_col(c, s, t)


def make_state(r, c, tr, tc, pad, bricks=True):
    st = np.zeros((N_ROW, N_COL, 4), dtype=bool)
    st[r, c, 1] = True
    st[tr, tc, 2] = True
    st[9, pad, 0] = True
    if bricks:
        st[1:4, :, 3] = True
    return st


def _load_encode():
    spec = importlib.util.spec_from_file_location("w32b_encode6", CODE / "encode6.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["w32b_encode6"] = mod
    spec.loader.exec_module(mod)
    return mod


def state_grid(p, include_stale=True):
    """合成状态网格：下降相（行差 +1）、上升相（行差 −1）、以及三类特殊帧：
    - 撞砖帧（行差 0，球在 1~3 行，实际已转为下降）
    - 接球帧（行差 0，球在第 8 行，实际开始上升；t=8−r=0 使两种口径都给出球列）
    - 贴墙停留帧（行差 +1、列差 0，球在 0 列朝右 / 9 列朝左）
    - 首帧（尾迹 == 球，球在 3 行、0 或 9 列）
    """
    out = []
    for r in range(N_ROW - 1):          # 球在状态里只出现在 0~8 行（第 9 行是掉球的那一步）
        for c in range(N_COL):
            for s in (1, -1):
                for phase, dtr in (("desc", -1), ("asc", +1)):
                    if not (p["use_desc"] if phase == "desc" else p["use_asc"]):
                        continue
                    tr, tc = r + dtr, c - s
                    if 0 <= tr < N_ROW and 0 <= tc < N_COL:
                        out.append((r, c, tr, tc, s, phase))
                if include_stale:
                    tc = c - s
                    if 0 <= tc < N_COL and 0 < r <= N_ROW - 2:
                        out.append((r, c, r, tc, s, "desc"))
            # 贴墙停留帧：球在 0 列朝右、9 列朝左，尾迹同列上一行
            for c, s in ((0, 1), (N_COL - 1, -1)):
                if 0 < r <= N_ROW - 2:
                    out.append((r, c, r - 1, c, s, "desc"))
    # 首帧：尾迹 == 球
    for c, s in ((0, 1), (N_COL - 1, -1)):
        out.append((3, c, 3, c, s, "desc"))
    return out


def evaluate(net, enc, p, verbose=False):
    """合成状态上的动作一致率（不跑对局、不消耗前向预算）。

    同时统计「退化状态」：16 个符号合取单元里没有一个激活 —— 那就是没有任何情形接管，
    w3 会把 logit 差拉向一侧（错误动作），是必须为零的接线病态。
    """
    ok = {"desc": [0, 0], "asc": [0, 0]}
    fails = {"desc": [], "asc": []}
    n_sign = 2 * len(active_cases(p))
    offgrid = []
    for (r, c, tr, tc, s, phase) in state_grid(p):
        for pad in range(N_COL):
            x = enc.flatten(enc.encode(make_state(r, c, tr, tc, pad))).astype(np.float64)
            lg, h1, h2 = forward(net, x)
            a = int(np.argmax(lg))
            if n_sign:
                G = float(h2[0:n_sign].sum()) + (n_sign - 2)
                if abs(G) > 0.5 and abs(abs(G) - 2.0) > 0.5 and len(offgrid) < 8:
                    offgrid.append((r, c, tr, tc, s, phase, pad, round(G, 3)))
            L = true_landing(r, c, s, phase, p)
            d = L - pad
            want = 3 if d >= 1 else (1 if d <= -1 else 0)
            ok[phase][0] += int(a == want)
            ok[phase][1] += 1
            if a != want and len(fails[phase]) < 8:
                fails[phase].append((r, c, s, pad, L, a, round(float(lg[3] - lg[1]), 2)))
    res = {
        "agree_desc": ok["desc"][0] / max(ok["desc"][1], 1) if p["use_desc"] else None,
        "agree_asc": ok["asc"][0] / max(ok["asc"][1], 1) if p["use_asc"] else None,
        "n_desc": ok["desc"][1],
        "n_asc": ok["asc"][1],
        "n_offgrid": len(offgrid),
        "offgrid_sample": offgrid,
        "fails": fails,
    }
    res["agree_all"] = (ok["desc"][0] + ok["asc"][0]) / max(ok["desc"][1] + ok["asc"][1], 1)
    if verbose:
        for ph in ("desc", "asc"):
            print("  %s 相 top 失误（r c s 挡板 落点 实际动作 logit差）：" % ph)
            for z in fails[ph]:
                print("   ", z)
        if offgrid:
            print("  ** 读数偏离 {0,±2} 的病态状态**：", offgrid[:5])
    return res


# ---------------------------------------------------------------- 轮次配置
# 每轮只改一处：ROUND_EDITS[k] = dict(title=..., changes=[(键, 旧值, 新值), ...], note=...)
# R0 直接载入 w6c_dsh.npz（只读），从 R1 起切换为本文件构造。
ROUND_EDITS = {
    0: dict(title="w6c 原样基线（32 单元 + 10 次前向的最优配置，K=1.0 无对冲）",
            changes=[], note="只读载入 w6c_dsh.npz（md5 %s），不重造。" % W6C_MD5[:12]),
    1: dict(title="四情形符号族整体上线：下降相四情形 + 上升相四情形（t_up=0，即跟球列）",
            changes=[("mode", "w6c_import", "sign_product"),
                     ("use_desc", False, True), ("use_asc", False, True),
                     ("use_meas", False, True), ("t_up", 2.0, 0.0)],
            note="一次结构性切换：连续 PD 读数 → 四情形线形态 + 三合一软与 + 符号读数；"
                 "上升相先用 t_up=0（瞄准球当前列）占位，保证每个状态都落在某个情形里。"),
    2: dict(title="同权重重复读数（R1 配置，噪声尺子 1/2）",
            changes=[], note="权重逐位不变，只换 seed（1002）——量同一份权重的种子间极差。"),
    3: dict(title="同权重重复读数（R1 配置，噪声尺子 2/2）",
            changes=[], note="权重逐位不变，只换 seed（1003）。"),
    4: dict(title="上升相剩余帧 t_up 0 → 2（瞄准两帧后的列）",
            changes=[("t_up", 0.0, 2.0)],
            note="上升相不再跟球列，改为按 r+2 帧估算到顶折返后的落点。"),
    5: dict(title="上升相剩余帧 t_up 2 → 4",
            changes=[("t_up", 2.0, 4.0)],
            note="砖块行 1~3 使真正剩余帧在 r+3 ~ r+7，取更长的 4。"),
    6: dict(title="上升相剩余帧 t_up 4 → 6",
            changes=[("t_up", 4.0, 6.0)],
            note="继续朝「更长提前量」方向扫，用来定 t_up 的可用区间。"),
    7: dict(title="死区抬高压住 softmax 采样尾巴：stay 4 → 8",
            changes=[("stay", 4.0, 8.0)],
            note="掉球逐帧复盘：对齐帧上仍有 2.8% 的概率被采样成左/右（logit 差为 0 时 "
                 "e^4 与 e^−0.25 的比），一步就把挡板挪出两列窗口。抬高动作 0 的高度压掉这条尾巴。"),
    8: dict(title="读出行增益 C 6 → 10（判方向更硬）",
            changes=[("C", 6.0, 10.0)],
            note="同样是为了压采样尾巴：需要动的时候让左右两行以更大差距胜出。"),
    9: dict(title="同权重重复读数（R8 配置，噪声尺子）",
            changes=[], note="权重逐位不变，只换 seed（1009）。"),
    10: dict(title="同权重重复读数（R8 配置，第 3 次）",
             changes=[], note="权重逐位不变，只换 seed（1010）；三读用来给 64~79 这个水平定经验极差。"),
    11: dict(title="下降相瞄准点挪到第 9 行到达列：t_off 0 → +1",
             changes=[("t_off", 0.0, 1.0)],
             note="掉球逐帧分类显示：一半掉球是「最后一帧还差一列」（该动但来不及），"
                  "而两列窗口是 {第 8 行列, 第 9 行到达列}。把瞄准点从第 8 行列挪到到达列，"
                  "使「差一列」的落点仍落在窗口内。"),
    12: dict(title="t_off=+1 重复读数（同一权重，第 2 次）",
             changes=[], note="权重逐位不变，只换 seed（1012）。"),
    13: dict(title="回到瞄第 8 行列：t_off +1 → 0（同时是第 4 次同权重读数）",
             changes=[("t_off", 1.0, 0.0)],
             note="t_off=+1 把游戏拖进「原地往返」的停滞相（见诊断），退回瞄第 8 行列。"),
    14: dict(title="符号单元陡度 k_sig 6 → 12",
             changes=[("k_sig", 6.0, 12.0)],
             note="把 tanh 从 tanh(±3) 推到 tanh(±6)，让符号单元在边界上更接近硬阈值。"),
    15: dict(title="恢复 k_sig=6（第 5 次同权重读数）",
             changes=[("k_sig", 12.0, 6.0)], note="权重回到 R8 配置；本读数同时用作同权重重复。"),
    16: dict(title="把上升相提前量归零：t_up 6 → 0（在当前死区/增益下重测）",
             changes=[("t_up", 6.0, 0.0)],
             note="R4~R6 那组 t_up 扫描是在 stay=4、C=6 下做的，之后 R7/R8 只改死区与增益、"
                  "t_up 一直停在 6。现在死区与增益都换了，必须在新水平上重测这个旋钮。"),
    17: dict(title="上升相提前量 t_up 0 → 2",
             changes=[("t_up", 0.0, 2.0)],
             note="在 stay=8、C=10、t_off=0 下继续扫 t_up。"),
    18: dict(title="消融：去掉折返族（use_fold=False，四条线性形退化成直飞）",
             changes=[("use_fold", True, False)],
             note="折返情形仍由门控激活，但线性形退回「不折返」的 c−r+8 / c+r−8 —— "
                  "等于把乘积项里的「撞墙回弹」拿掉，用来量这块构造值多少分。"),
    19: dict(title="折返族消融的第 2 次读数（同权重）",
             changes=[], note="权重逐位不变，只换 seed（1019）。"),
    20: dict(title="恢复折返族（use_fold=True）——同权重基线读数",
             changes=[("use_fold", False, True)], note="回到 R8 基线配置。"),
    21: dict(title="消融：去掉贴墙停留帧的方向修正（use_wall=False）",
             changes=[("use_wall", True, False)],
             note="球在 0/9 列被夹住那一帧「球列不动、只能靠墙判方向」，去掉修正后方向单元读到 0，"
                  "这时四个下降情形都不激活 —— 用来看这一格有多重要。"),
    22: dict(title="贴墙修正消融的第 2 次读数（同权重）",
             changes=[], note="权重逐位不变，只换 seed（1022）。"),
    23: dict(title="恢复贴墙方向修正（use_wall=True）——同权重基线读数",
             changes=[("use_wall", False, True)], note="回到 R8 基线配置。"),
    24: dict(title="零对照：关掉度量单元（use_meas=False，w3 本来就不读它们）",
             changes=[("use_meas", True, False)],
             note="度量单元只用于 h2→落点列的线性 R² 自证，对动作没有任何贡献；"
                  "关掉后行为应完全不变，用来校准「读数差多少算噪声」。"),
    25: dict(title="度量单元关闭的第 2 次读数（同权重）",
             changes=[], note="权重逐位不变，只换 seed（1025）。"),
    26: dict(title="恢复度量单元（use_meas=True）——同权重基线读数",
             changes=[("use_meas", False, True)], note="回到 R8 基线配置。"),
    27: dict(title="消融：去掉上升相四情形（use_asc=False）",
             changes=[("use_asc", True, False)],
             note="上升相帧没有任何情形接管（全部 h2 压在 −1），读数会被推成单向 —— "
                  "用来证明上升相这 8 个符号单元不是可有可无的。"),
    28: dict(title="上升相消融的第 2 次读数（同权重）",
             changes=[], note="权重逐位不变，只换 seed（1028）。"),
    29: dict(title="恢复上升相四情形（use_asc=True）——同权重基线读数",
             changes=[("use_asc", False, True)], note="回到 R8 基线配置。"),
    30: dict(title="合取增益 Kc 6 → 12（h2 的软与更硬）",
             changes=[("Kc", 6.0, 12.0)],
             note="把 h2 = tanh(Kc·h1 + 门控) 的耦合推到 tanh(±12)，减少边界上的软值。"),
    31: dict(title="恢复 Kc=6（同权重基线读数）",
             changes=[("Kc", 12.0, 6.0)], note="回到 R8 基线配置。"),
    32: dict(title="方向单元陡度 k_g 6 → 12（贴墙/停留帧的方向判别更硬）",
             changes=[("k_g", 6.0, 12.0)],
             note="方向单元的论证 = k_g·(球列−尾迹列) + k_w·(1−2c/9)，提高 k_g 让中间值更少。"),
    33: dict(title="恢复 k_g=6（同权重基线读数）",
             changes=[("k_g", 12.0, 6.0)], note="回到 R8 基线配置。"),
    # ---- R34 起：定案配置（t_up=2 + stay=8 + C=10 + t_off=0）的重复读数，用于池化 ----
    **{k: dict(title="定案配置第 %d 次重复读数（池化用）" % (k - 33),
               changes=[], note="权重逐位不变，只换 seed（%d）；把定案配置的局数堆到几千局，"
                                "给最终均值定一个 ±5 以内的区间。" % (1000 + k))
       for k in range(34, 50)},
}


def apply_edits(k: int):
    """把 ROUND_EDITS[0..k] 依次施到 P0 上，返回 (params, 变更清单)。"""
    p = dict(P0)
    log = []
    for r in range(0, k + 1):
        spec = ROUND_EDITS.get(r)
        if spec is None:
            raise SystemExit("第 %d 轮没有登记编辑（ROUND_EDITS 缺项）" % r)
        for key, old, new in spec["changes"]:
            cur = p.get(key)
            if cur != old:
                raise SystemExit("第 %d 轮 %s：登记旧值 %r 与实际 %r 不符，停下核对" % (r, key, old, cur))
            p[key] = new
            log.append({"round": r, "key": key, "old": old, "new": new})
    p["share_asc_gates"] = abs(p["t_up"] - 2.0) < 1e-9 and abs(p["t_off"]) < 1e-9
    return p, log


def build_round(k: int):
    """返回 (net, params, meta)。R0 是 w6c 原样，R≥1 是本文件构造。"""
    if k == 0:
        md5 = hashlib.md5(W6C_NPZ.read_bytes()).hexdigest()
        if md5 != W6C_MD5:
            raise SystemExit("w6c_dsh.npz 的 md5 变了（%s），拒绝继续" % md5)
        z = np.load(W6C_NPZ)
        net = {key: z[key].astype(np.float64) for key in ("w1", "b1", "w2", "b2", "w3", "b3")}
        meta = dict(round=k, mode="w6c_import", title=ROUND_EDITS[0]["title"],
                    params={}, changes=[], note=ROUND_EDITS[0]["note"],
                    src_md5=md5, n_params=n_params(net))
        return net, {}, meta
    p, log = apply_edits(k)
    net = build(p)
    meta = dict(round=k, mode="sign_product", title=ROUND_EDITS[k]["title"],
                params=p, changes=log, note=ROUND_EDITS[k]["note"],
                n_params=n_params(net))
    return net, p, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--check", action="store_true", help="只做合成状态自检，不写文件")
    a = ap.parse_args()

    enc = _load_encode()
    if a.round is None and not a.final:
        # 默认：自检 R1 配置
        net, p, meta = build_round(1)
    elif a.final:
        k = max(ROUND_EDITS)
        net, p, meta = build_round(k)
    else:
        net, p, meta = build_round(a.round)

    print("轮次 R%d（%s）参数量实测 = %d（应为 20,486）"
          % (meta["round"], meta["mode"], n_params(net)))
    assert n_params(net) == 20486, n_params(net)
    if p:
        ev = evaluate(net, enc, p, verbose=a.check)
        meta["agree_desc"] = ev["agree_desc"]
        meta["agree_asc"] = ev["agree_asc"]
        meta["agree_all"] = ev["agree_all"]
        print("合成状态动作一致率：下降 %s / 上升 %s / 全体 %.4f"
              % ("—" if ev["agree_desc"] is None else "%.4f" % ev["agree_desc"],
                 "—" if ev["agree_asc"] is None else "%.4f" % ev["agree_asc"],
                 ev["agree_all"]))

    if a.round is not None and not a.check:
        ROUND_W.mkdir(parents=True, exist_ok=True)
        ROUND_B.mkdir(parents=True, exist_ok=True)
        np.savez(ROUND_W / ("w32b_round%d.npz" % a.round), **net)
        meta["weights_md5"] = hashlib.md5((ROUND_W / ("w32b_round%d.npz" % a.round)).read_bytes()).hexdigest()
        meta["encode6_md5"] = hashlib.md5((CODE / "encode6.py").read_bytes()).hexdigest()
        (ROUND_B / ("w32b_round%d_build.json" % a.round)).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print("已写 w32b_round_weights/w32b_round%d.npz（md5 %s）与 build JSON"
              % (a.round, meta["weights_md5"][:12]))
    if a.final:
        np.savez(OUT_FINAL, **net)
        print("已写", OUT_FINAL.name)


if __name__ == "__main__":
    main()
