#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w4c_dsh：400 → 32 → 32 → 6 的手写权重（14,086 个参数，float64；不训练、不搜索、不用分数迭代）。

==================== 0. 本份要检验的结论 ====================
第一份 w6_dsh_k4.npz（600 维 6 通道）：w3 只读 h2 前 10 行，自造语义通道没接到输出，1,000 局 1.439。
第二份 w6b_dsh_k4.npz：w3 扩到读 32 行，语义通道真接上了。拆开看是两件事——
    · 通道 1/5 恒零（C′）得 2.030，比第一份高 +0.591 —— 增益来自「w3 覆盖 32 行」；
    · 完整 6 通道（D）只有 1.434，比 C′ 低 −0.596（配对 CI [−0.740,−0.452]，显著）——
      损失来自通道 1/5 本身：它占掉 32 个隐层单元里的 16 个，把「挡板列 − 球列」挤到只剩 8 行。
结论：**宽 w3 覆盖有用，自造的 danger/gauge 语义通道有害。**

本份只保留被证实有用的那一条改动（宽 w3 覆盖），并把输入退回 MinAtar 原生四通道 400 维：
    w1 (32,400) + b1 (32) + w2 (32,32) + b2 (32) + w3 (6,32) + b3 (6)
    = 12,800 + 32 + 1,024 + 32 + 192 + 6 = 14,086
14,086 与正在训练的 PPO 基线完全一致，可直接对比，不需要任何折算。

==================== 1. 输入布局（原生四通道，不调 encode6） ====================
10×10×4 bool，通道顺序 paddle(0) / ball(1) / trail(2) / brick(3)，
展平 idx = row*40 + col*4 + ch，共 400 维；直接把 state.reshape(-1) 当输入。
（paddle 恒在第 9 行；brick 只出现在第 1~3 行；trail 是上一帧球位置 = 球的方向指纹。）

==================== 2. w1 的 32 行分工（四段，每段 8 行） ====================
A 段 第 0–7 行   读 ch0 paddle 在第 9 行的**列位置**：
                 权重只落在 idx(9,c,0) 这 10 个单元上，8 种列 profile
                 （LIN/SQR/SQT/STEP/TAIL/HEAD/SIGN/TSTEP），
                 激活 = tanh(1.6·P_k(px) − 0.8)，在 px=0..9 上从 −0.66 走到 +0.66。
B 段 第 8–15 行  读 ch1 ball 的**列位置**：同一套 8 种列 profile，复制到 10 个网格行
                 （球可能在任意行），激活 = tanh(1.6·P_k(bx) − 0.8)。只给列、不给行。
C 段 第 16–23 行 读 ch1 ball 的**行位置**（= 球离底多近）：权重与列无关、只随行变，
                 8 种行 profile（RLIN/RSQR/RSQT/RSTEP7/RTAIL4/RVLOW8/RVEE/RMID），
                 激活 = tanh(1.6·Q_k(by) + b1)。这一段的输入单元与 B 段完全重叠，
                 区别只在权重形状：B 段按列形状读、C 段按行形状读 —— 同一个 one-hot 球格，
                 两种投影给出「球在哪一列」和「球在哪一行」两个正交的量。
D 段 第 24–31 行 24–27 读 ch3 **brick 分布**（砖块总数 / 顶行数 / 底行数 / 砖块的左右偏置，慢变进度量）；
                 28–29 读 ch2 **trail 的列与行**（上一帧球位置）；
                 30–31 读 ch2−ch1 **方向复合量**（trail 列 − ball 列：+1.6·(P(lx)−P(bx))），
                 直接给出「球在往左还是往右走」的符号量，供 w2 做门控。

==================== 3. w2 的 32 行分工 ====================
w2 列号沿用 w1 的段号：0–7 = A 段（挡板列）、8–15 = B 段（球列）、
16–23 = C 段（球行）、24–31 = D 段（砖块+轨迹）。
P 段 第 0–7 行   「球列 − 挡板列」的符号量：同一 profile 上球列取正、挡板列取负，
                 成对抵消（HEAD 是递减 profile，整对反号），b2 = 0 ⇒ 球列 = 挡板列时恰为 0，
                 动作 0（不动）才能在该点占优。这是非语义主驱动，也是 C′ 已经验证有效的那条路。
Q 段 第 8–15 行  「球离底多近」的紧迫度：吃 C 段球行读数，混一点 trail 方向门控。
                 ⇒ h2[8..15] 是 b3 之外唯一随球行变化的分量，用来把动作 0 在贴底时抬起来。
R 段 第 16–23 行 「挡板现在在哪」：吃 A 段挡板列读数（左半/右半/贴左/贴右/左偏×2/靠右/中线偏左），
                 第 22、23 行各混一点 D 段砖块量做慢变上下文。
S 段 第 24–31 行 符号量的放大副本：与 P 段同样的成对结构、更大的权重（1.5~1.9 倍），
                 仍然 b2 = 0、对齐时恰为 0 —— 把已经饱和的那部分分辨率用在近距判定上。

==================== 4. w3（6×32）必须覆盖 ≥24 个 h2 行 ====================
上一轮唯一被证实有效的改动就是「w3 读满 32 行」，本份不许退回只读 10 行。接法：
    动作 1（左）对 P 段取 −SYM、对 S 段取 −AMP；动作 3（右）取正号 —— 左右对符号段完全反号；
    **动作 1 与动作 3 各自单独就读 P 段 8 行 + R 段 8 行 + S 段 8 行 = 24 个 h2 行**
      （R 段 8 行各给 ≥0.05 的权重：贴左 −0.60 只在左行、贴右 −0.60 只在右行，
       其余 6 行给 −0.05~−0.10 的左右对称护栏，因而不改变左右差）；
    Q 段（紧迫度）**只由动作 0 强读**（0.08~0.16），左右两行只给 0.01 的对称微读：
      这是上一轮踩过的坑 —— 若把 LOW 正号对称加到左右两行，球贴底时两行会一起被抬过动作 0，
      对齐态反而丢掉「站住」这个正确动作；
    动作 2/4/5（上/下/开火，Breakout 里无作用）只给 0.02~0.03 巡检权重，b3 压到 −8.00，永不入选。

==================== 5. 分 8 块长大（本脚本 --block N） ====================
块 1–4 各写 w1 的 8 行，块 5 写 b1，块 6 写 w2，块 7 写 b2，块 8 写 w3+b3。
每块执行完立刻 np.savez 落盘 + 结构自检，自检结果追加进 w4c_stage_log.md
（机器可读副本 w4c_stage_checks.json）。全部数字都是本文件里直接写出的 profile 与字面量展开。
================================================================================
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT_NPZ = ROOT / "w4c_dsh.npz"
OUT_LOG = ROOT / "w4c_stage_log.md"
SNAP = ROOT / "stage_snap"
CHECK_JSON = ROOT / "w4c_stage_checks.json"

N_ROW, N_COL, CH = 10, 10, 4
D_IN, H1, H2, D_OUT = 400, 32, 32, 6
N_PARAM = D_IN * H1 + H1 + H1 * H2 + H2 + H2 * D_OUT + D_OUT   # 14086

W1 = np.zeros((H1, D_IN), dtype=np.float64)
B1 = np.zeros(H1, dtype=np.float64)
W2 = np.zeros((H2, H1), dtype=np.float64)
B2 = np.zeros(H2, dtype=np.float64)
W3 = np.zeros((D_OUT, H2), dtype=np.float64)
B3 = np.zeros(D_OUT, dtype=np.float64)

FILLED = set()
BLOCK_NOTES = {}
REVISIONS = [
    (8, "回改 1（仅 b3[0]，不改结构）：块 8 首版 b3 = [−1.20, −2.45, −8, −2.45, −8, −8]，"
        "结构判据全过（w3 覆盖 32 / 动作 1·3 单独 24），但前向实测对齐态余量薄："
        "22 个对齐 state 上 min(logit[0] − max(logit[1],logit[3])) = +0.178，"
        "球在高位 + 贴边时动作 0 只剩 0.18 的优势，实战里可能白丢一帧。"
        "按 b3[0] ∈ {−1.20, −1.05, −0.95, −0.85} 扫一遍两侧余量后取 −1.05："
        "对齐态余量 +0.328、非对齐态（含 |Δcol|=1 的 49 个 state）余量 +1.617，两侧都留足；"
        "再往上抬会开始吃掉「球只差 1 列时该动」的判断余量。只动 b3[0] 一个数，w1/w2/w3 权重一位不改。"),
]        # (块号, 原因)：probe 之前发现的前向问题在这里登记
BLOCK_TITLES = {
    1: "接线计划 + w1 第 0~7 行（A 段：ch0 挡板列）",
    2: "w1 第 8~15 行（B 段：ch1 球列）",
    3: "w1 第 16~23 行（C 段：ch1 球行 = 离底多近）",
    4: "w1 第 24~31 行（D 段：ch3 砖块分布 + ch2 trail 与方向复合）",
    5: "b1（32 个偏置）",
    6: "w2（32×32：P 符号段 / Q 紧迫段 / R 挡板段 / S 放大部分）",
    7: "b2（32 个偏置）",
    8: "w3（6×32）+ b3（6 个），最终自检",
}


def idx(r, c, ch):
    """400 维展平下标：行优先、通道最内层。idx = row*40 + col*4 + ch。"""
    return r * 40 + c * 4 + ch


# ---------- 列 profile 库（A 段挡板列 / B 段球列共用）----------
PROFILE_ORDER = ["LIN", "SQR", "SQT", "STEP", "TAIL", "HEAD", "SIGN", "TSTEP"]
PROFILES = {
    "LIN":   [c / 9.0 for c in range(N_COL)],
    "SQR":   [(c / 9.0) ** 2 for c in range(N_COL)],
    "SQT":   [(c / 9.0) ** 0.5 for c in range(N_COL)],
    "STEP":  [0.0 if c < 5 else 1.0 for c in range(N_COL)],
    "TAIL":  [max(0.0, c - 4) / 5.0 for c in range(N_COL)],
    "HEAD":  [max(0.0, 4 - c) / 4.0 for c in range(N_COL)],   # 唯一递减 profile
    "SIGN":  [-1.0 if c < 5 else 1.0 for c in range(N_COL)],
    "TSTEP": [max(0.0, c - 5) / 4.0 for c in range(N_COL)],   # 只认最右 4 列
}

# ---------- 行 profile 库（C 段球行 = 离底多近）----------
ROWPROFILE_ORDER = ["RLIN", "RSQR", "RSQT", "RSTEP7", "RTAIL4", "RVLOW8", "RVEE", "RMID"]
ROWPROFILES = {
    "RLIN":   [r / 9.0 for r in range(N_ROW)],
    "RSQR":   [(r / 9.0) ** 2 for r in range(N_ROW)],
    "RSQT":   [(r / 9.0) ** 0.5 for r in range(N_ROW)],
    "RSTEP7": [1.0 if r >= 7 else 0.0 for r in range(N_ROW)],
    "RTAIL4": [max(0.0, r - 4) / 5.0 for r in range(N_ROW)],
    "RVLOW8": [1.0 if r >= 8 else 0.0 for r in range(N_ROW)],
    "RVEE":   [abs(r - 4.5) / 4.5 for r in range(N_ROW)],
    "RMID":   [1.0 if 4 <= r <= 6 else 0.0 for r in range(N_ROW)],
}

READ_GAIN = 1.60
READ_BIAS = -0.80


# ==================== 块函数区（块 1..8 各写一段权重）====================

def block1():
    """w1 第 0~7 行（A 段）：读 ch0，只有 idx(9,c,0) 这 10 个单元有权重。"""
    for k, name in enumerate(PROFILE_ORDER):
        prof = PROFILES[name]
        for c in range(N_COL):
            W1[k, idx(9, c, 0)] = prof[c]
        B1[k] = READ_BIAS
        FILLED.add(k)
    BLOCK_NOTES[1] = (
        "w1 第 0~7 行 = A 段「挡板列」：8 种列 profile 各占一行，权重只落在 ch0 第 9 行的 10 个单元上，"
        "增益 1.6、b1 = −0.8 ⇒ 激活 = tanh(1.6·P_k(px) − 0.8)。挡板只有 10 个可能位置，"
        "这一段的 8 行就是 8 个不同形状的位置编码器（LIN/SQR/SQT/TSTEP 递增、STEP/SIGN 半场跳变、"
        "TAIL 右半、HEAD 唯一递减）。"
    )


def block2():
    """w1 第 8~15 行（B 段）：读 ch1 球列，同一套列 profile 复制到 10 个网格行。"""
    for k, name in enumerate(PROFILE_ORDER):
        i = 8 + k
        prof = PROFILES[name]
        for r in range(N_ROW):
            for c in range(N_COL):
                W1[i, idx(r, c, 1)] = prof[c]
        B1[i] = READ_BIAS
        FILLED.add(i)
    BLOCK_NOTES[2] = (
        "w1 第 8~15 行 = B 段「球列」：与 A 段同一套 8 种列 profile，但权重复制到 ch1 的 10 个网格行"
        "（球可出现在任意行），每行 90~100 个非零单元。激活 = tanh(1.6·P_k(bx) − 0.8)。"
        "B 段与 A 段用同一套 profile，是为了让 w2 的 P 段能逐 profile 成对相减（对齐时恰为 0）；"
        "本段刻意只给列、不给行 —— 球的行留给 C 段，这样「列」与「行」两个量在 w1 层就是两组独立单元。"
    )


def block3():
    """w1 第 16~23 行（C 段）：读 ch1 球行，权重与列无关、只随行变。"""
    B1_C = [-0.80, -0.60, -0.90, -0.50, -0.40, -0.20, -0.90, -0.50]
    for k, name in enumerate(ROWPROFILE_ORDER):
        i, prof = 16 + k, ROWPROFILES[name]
        for r in range(N_ROW):
            for c in range(N_COL):
                W1[i, idx(r, c, 1)] = prof[r]
        B1[i] = B1_C[k]
        FILLED.add(i)
    BLOCK_NOTES[3] = (
        "w1 第 16~23 行 = C 段「球行」= 球离底多近：8 种行 profile（RLIN/RSQR/RSQT/RSTEP7/RTAIL4/"
        "RVLOW8/RVEE/RMID），权重与列无关、只随行变，激活 = tanh(1.6·Q_k(by) + b1_k)。"
        "其中 RSTEP7（by≥7）、RVLOW8（by≥8）是真正的 LOW 检测，RTAIL4 只认下半屏，"
        "RVEE 给「离中线多远」、RMID 认 4~6 行的中段。C 段输入单元与 B 段完全重叠，"
        "区别只在权重形状（一个按列、一个按行）—— 同一个 one-hot 球格给出两个正交投影。"
    )


def block4():
    """w1 第 24~31 行（D 段）：24~27 读 ch3 砖块分布，28~31 读 ch2 trail 与 trail−ball 方向复合。"""
    # 24：砖块总数（每块 0.028，30 块满堂时 0.84，几乎清空时接近 0）
    for r in range(1, 4):
        for c in range(N_COL):
            W1[24, idx(r, c, 3)] = 0.028
    B1[24] = -0.42
    # 25：砖块顶行（第 1 行）剩余数 —— 「上层还在不在」
    for c in range(N_COL):
        W1[25, idx(1, c, 3)] = 0.12
    B1[25] = -0.70
    # 26：砖块底行（第 3 行）剩余数 —— 「下层还在不在」，这行最先被球打到
    for c in range(N_COL):
        W1[26, idx(3, c, 3)] = 0.12
    B1[26] = -0.70
    # 27：砖块的左右偏置（列号加权）—— 砖块场是否偏一侧
    for r in range(1, 4):
        for c in range(N_COL):
            W1[27, idx(r, c, 3)] = 0.030 * (c - 4.5) / 4.5
    B1[27] = 0.00
    # 28：trail 的列位置（上一帧球列），线性 profile
    for r in range(N_ROW):
        for c in range(N_COL):
            W1[28, idx(r, c, 2)] = PROFILES["LIN"][c]
    B1[28] = READ_BIAS
    # 29：trail 的行位置（上一帧球行），线性 profile
    for r in range(N_ROW):
        for c in range(N_COL):
            W1[29, idx(r, c, 2)] = ROWPROFILES["RLIN"][r]
    B1[29] = READ_BIAS
    # 30：方向复合（列）：+1.6·P_LIN(lx) − 1.6·P_LIN(bx) ⇒ 正号 = 球在往左走
    for r in range(N_ROW):
        for c in range(N_COL):
            W1[30, idx(r, c, 2)] = READ_GAIN * PROFILES["LIN"][c]
            W1[30, idx(r, c, 1)] = -READ_GAIN * PROFILES["LIN"][c]
    B1[30] = 0.00
    # 31：方向复合（半场）：+1.6·SIGN(lx) − 1.6·SIGN(bx) ⇒ 饱和的「过没过中线」
    for r in range(N_ROW):
        for c in range(N_COL):
            W1[31, idx(r, c, 2)] = READ_GAIN * PROFILES["SIGN"][c]
            W1[31, idx(r, c, 1)] = -READ_GAIN * PROFILES["SIGN"][c]
    B1[31] = 0.00
    for i in range(24, 32):
        FILLED.add(i)
    BLOCK_NOTES[4] = (
        "w1 第 24~31 行 = D 段「砖块分布 + 轨迹」：24 = 砖块总数（0.028/块，满堂 0.84）、"
        "25 = 顶行剩余数、26 = 底行剩余数（最先被打到的一行）、27 = 砖块左右偏置；"
        "28 = trail 列（上一帧球列）、29 = trail 行（上一帧球行）；"
        "30/31 = 方向复合量 +1.6·(P(lx) − P(bx))（列线性）与 +1.6·(SIGN(lx) − SIGN(bx))（半场），"
        "正号表示球在往左走。30/31 的权重同时落在 ch2 与 ch1 上（这是 w1 里唯一跨通道的两行，"
        "正因为它们算的是「上一帧 − 当前帧」的差），也是 w1_rows_by_channel 里唯二非纯通道行。"
    )


def block5():
    """b1：32 个字面量，与块 1~4 隐式写下的偏置逐位比对。"""
    B1_LITERAL = [
        -0.80, -0.80, -0.80, -0.80, -0.80, -0.80, -0.80, -0.80,   # 0~7   A 段挡板列
        -0.80, -0.80, -0.80, -0.80, -0.80, -0.80, -0.80, -0.80,   # 8~15  B 段球列
        -0.80, -0.60, -0.90, -0.50, -0.40, -0.20, -0.90, -0.50,   # 16~23 C 段球行
        -0.42, -0.70, -0.70, +0.00, -0.80, -0.80, +0.00, +0.00,   # 24~31 D 段砖块/轨迹
    ]
    before = B1.copy()
    B1[:] = np.asarray(B1_LITERAL, dtype=np.float64)
    same = bool(np.allclose(before, B1, atol=0.0, rtol=0.0))
    BLOCK_NOTES[5] = (
        "b1 共 32 个数，与块 1~4 隐式写下的偏置逐位比对：%s。"
        "A/B 两段读出行统一 −0.80（tanh 落在 ±0.66 的有效段）；C 段按所读行 profile 给阈值"
        "（RVEE 与 RSQT −0.90、RSTEP7 −0.50、RTAIL4 −0.40、RVLOW8 −0.20 让「球贴底」这一格"
        "只在 by≥8 时才翻正）；D 段 24~26 给砖块计数阈值，28/29 沿用 −0.80，"
        "30/31 两行是差值读数所以偏置 0（对齐时恰为 0）。"
        % ("完全一致" if same else "**不一致，已用字面量覆盖**")
    )
    if not same:
        raise SystemExit("块 5 的 b1 字面量与块 1~4 写入的值不一致，停下核对")


def block6():
    """w2（32×32）：P 段符号量、Q 段紧迫度、R 段挡板位置、S 段放大副本。"""
    # HEAD 是递减 profile，整对反号才能让「球列 − 挡板列」在所有 profile 上同号
    PROFILE_SIGN = [+1.0, +1.0, +1.0, +1.0, +1.0, -1.0, +1.0, +1.0]
    PAIR_P = [2.6, 2.2, 2.0, 2.4, 1.6, 1.8, 2.6, 2.8]
    PAIR_S = [3.0, 3.2, 3.0, 3.4, 2.0, 2.4, 3.4, 3.6]

    for k in range(8):                     # P 段：球列正、挡板列负，成对抵消
        s = PROFILE_SIGN[k]
        W2[k, 8 + k] += +s * PAIR_P[k]
        W2[k, 0 + k] += -s * PAIR_P[k]
    for k in range(8):                     # S 段：同样的成对结构，权重放大 1.5~1.9 倍
        s = PROFILE_SIGN[k]
        W2[24 + k, 8 + k] += +s * PAIR_S[k]
        W2[24 + k, 0 + k] += -s * PAIR_S[k]

    W2_TERMS = {
        # Q 段 8~15：吃 C 段「球行」，混一点 trail 方向门控
        8:  [(16, +3.0)],
        9:  [(19, +2.6), (21, +1.0)],
        10: [(18, +2.4)],
        11: [(17, +2.2)],
        12: [(20, +2.0), (29, +0.8)],
        13: [(23, +2.2), (28, +0.5)],
        14: [(16, +2.0), (22, -0.8)],
        15: [(19, +2.0), (30, +0.6), (31, +0.5)],
        # R 段 16~23：吃 A 段「挡板列」，做成左右/贴边的位置读数
        16: [(6, +2.6)],                       # SIGN 挡板：右半为正
        17: [(6, -2.6)],                       # SIGN 挡板：左半为正
        18: [(5, +2.5)],                       # HEAD 挡板：贴左为正
        19: [(7, +2.5)],                       # TSTEP 挡板：贴右为正
        20: [(1, -2.2)],                       # SQR 挡板：左偏为正
        21: [(2, -2.0)],                       # SQT 挡板：左偏为正（凹形状，与 20 不同分辨率）
        22: [(7, +1.6), (24, +0.3), (26, +0.2)],           # 靠右 + 砖块总数 / 底行剩余
        23: [(0, -1.8), (25, +0.2), (27, +0.15)],          # 中线偏左 + 顶行砖块 / 砖块左右偏置
    }
    for j, terms in W2_TERMS.items():
        for k, v in terms:
            W2[j, k] += v

    # ---- 结构断言 ----
    for k in range(8):
        pos = W2[k, 8 + k]
        neg = W2[k, k]
        assert abs(pos + neg) < 1e-12, (k, pos, neg)          # 成对 ⇒ 对齐时恰为 0
        assert not np.any(np.abs(W2[k, 16:]) > 1e-12), k      # P 段不碰 C/D 段
        assert abs(W2[24 + k, 8 + k] + W2[24 + k, k]) < 1e-12, k
        assert not np.any(np.abs(W2[24 + k, 16:32]) > 1e-12), k
    for j in range(8, 16):
        assert np.any(np.abs(W2[j, 16:24]) > 1e-12), j         # Q 段必须吃 C 段（球行）
    for j in range(16, 24):
        assert np.any(np.abs(W2[j, 0:8]) > 1e-12), j           # R 段必须吃 A 段（挡板列）
    # 每个 h2 单元都必须有 w2 的非零权重进入 —— 不留空单元
    row_l1 = np.abs(W2).sum(axis=1)
    assert float(row_l1.min()) > 0.0, row_l1
    # 每个 h1 单元都必须被至少一条 h2 行用到
    col_l1 = np.abs(W2).sum(axis=0)
    assert float(col_l1.min()) > 0.0, col_l1

    BLOCK_NOTES[6] = (
        "w2 共 1,024 个数，32 行全非零（每行 L1 最小 %.3f），32 个 h1 单元也全部被用到（最小列 L1 %.3f）。"
        "P 段 0~7 = 「球列 − 挡板列」符号量（同一 profile 上球列 +2.0~2.8、挡板列等量取负，"
        "b2 = 0 ⇒ 球列 = 挡板列时驱动恰为 0）；Q 段 8~15 = 紧迫度（吃 C 段球行 RLIN/RSTEP7/RVEE 等，"
        "混 trail 行与方向门控）；R 段 16~23 = 挡板位置（吃 A 段，含贴左 18 / 贴右 19 / 左偏 20·21 / 靠右 22）；"
        "S 段 24~31 = 符号量的放大副本（3.0~3.6，同样成对、对齐时仍为 0）。"
        "HEAD 是唯一递减的 profile，所以第 5 对整对反号，保证 8 个 profile 的差值同号。"
        % (float(row_l1.min()), float(col_l1.min()))
    )


def block7():
    """b2：32 个字面量。P/S 两段必须零偏置（保持对齐点恰为 0）。"""
    B2_LITERAL = [
        0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,        # 0~7   P 段：零偏置
        -0.40, 0.00, -0.20, 0.10, -0.30, -0.20, -0.40, -0.10,  # 8~15  Q 段：紧迫度阈值
        0.00, 0.00, 0.60, 0.30, 0.00, 0.00, -0.50, 0.00,       # 16~23 R 段：挡板位置阈值
        0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,        # 24~31 S 段：零偏置
    ]
    before = B2.copy()
    B2[:] = np.asarray(B2_LITERAL, dtype=np.float64)
    same = bool(np.allclose(before, B2, atol=0.0, rtol=0.0))
    assert np.allclose(B2[0:8], 0.0), "P 段必须零偏置"
    assert np.allclose(B2[24:32], 0.0), "S 段必须零偏置"
    BLOCK_NOTES[7] = (
        "b2 共 32 个数：P 段 0~7 与 S 段 24~31 严格为 0 —— 符号量在球列 = 挡板列时必须恰好为 0，"
        "否则会吃掉动作 0 的死区（这是 w4c 里唯一必须为零的 16 个数）。Q 段 8~15 给紧迫度阈值"
        "（−0.40/0/−0.20/0.10/−0.30/−0.20/−0.40/−0.10），R 段 16~23 给挡板位置阈值"
        "（贴左 18 用 +0.60、贴右 19 用 +0.30、靠右 22 用 −0.50）。块 6 写完时 b2 仍为零占位：%s。"
        % ("是（本块才写入）" if np.allclose(before, 0.0) else "否")
    )


def block8():
    """w3（6×32）+ b3（6）：输出层。动作 1/3 各自单独读 24 个 h2 行。"""
    SYM = [2.6, 2.2, 2.0, 2.4, 1.5, 1.5, 2.6, 2.8]          # P 段（0~7）
    AMP = [1.0, 1.0, 0.9, 0.7, 0.6, 0.6, 0.9, 1.1]          # S 段（24~31）
    URG = [0.16, 0.14, 0.12, 0.12, 0.10, 0.10, 0.08, 0.08]  # Q 段：只给动作 0
    GUARD_L = [-0.10, -0.10, -0.60, -0.05, -0.08, -0.05, -0.10, -0.05]   # 动作 1（左）
    GUARD_R = [-0.10, -0.10, -0.05, -0.60, -0.08, -0.05, -0.10, -0.05]   # 动作 3（右）
    MICRO = [0.02] * 8                                     # 动作 2/4/5 的巡检权重

    # 动作 0（不动）：强读紧迫度；其余三段只给微读，用来在非对齐态参与（被驱动量碾压）
    W3[0, 0:8] = [0.03] * 8
    W3[0, 8:16] = list(URG)
    W3[0, 16:24] = [0.05, 0.05, 0.04, 0.04, 0.03, 0.03, 0.02, 0.02]
    W3[0, 24:32] = [0.02] * 8

    # 动作 1（左）：P 段 −SYM、S 段 −AMP、Q 段 +0.01 对称微读、R 段护栏
    W3[1, 0:8] = [-v for v in SYM]
    W3[1, 8:16] = [0.01] * 8
    W3[1, 16:24] = list(GUARD_L)
    W3[1, 24:32] = [-v for v in AMP]

    # 动作 3（右）：与动作 1 完全反号
    W3[3, 0:8] = list(SYM)
    W3[3, 8:16] = [0.01] * 8
    W3[3, 16:24] = list(GUARD_R)
    W3[3, 24:32] = list(AMP)

    # 动作 2（上）/ 4（下）/ 5（开火）：Breakout 里无作用，只给巡检权重，b3 压死
    for out, third in ((2, [0.03] * 8), (4, [0.03] * 8), (5, [0.03] * 8)):
        W3[out, 0:8] = list(third)
        W3[out, 8:16] = list(MICRO)
        W3[out, 16:24] = list(MICRO)
        W3[out, 24:32] = list(MICRO)

    B3[:] = [-1.05, -2.45, -8.00, -2.45, -8.00, -8.00]

    # ---- 结构断言 ----
    assert np.allclose(W3[3, 0:8], -W3[1, 0:8]), "左右两行对 P 段必须反号"
    assert np.allclose(W3[3, 24:32], -W3[1, 24:32]), "左右两行对 S 段必须反号"
    cov = sorted({int(k) for k in range(H2) if np.any(np.abs(W3[:, k]) > 1e-12)})
    assert len(cov) >= 24, len(cov)
    drive = W3[[1, 3], :]
    cov_drive = sorted({int(k) for k in range(H2) if np.any(np.abs(drive[:, k]) >= 0.05)})
    assert len(cov_drive) >= 24, len(cov_drive)

    BLOCK_NOTES[8] = (
        "w3 共 192 个数：动作 1（左）对 P 段取 −SYM、对 S 段取 −AMP，动作 3（右）取正号 —— 左右完全反号；"
        "**动作 1 与动作 3 各自单独就读了 P 段 8 行 + R 段 8 行（≥0.05）+ S 段 8 行 = 24 个 h2 行**，"
        "所以 ≥24 的覆盖不是靠动作 2/4/5 的巡检权重凑出来的（巡检权重只有 0.02~0.03）。"
        "Q 段（紧迫度）只由动作 0 强读（0.08~0.16），左右两行只有 0.01 的对称微读 —— "
        "上一轮的坑是把 LOW 正号对称加到左右两行，球贴底时两行一起被抬过动作 0，对齐态反而丢掉「站住」；"
        "本份改成「贴底抬动作 0」，b3[0] = −1.05 是按下面前向实测的余量挑的（见「回改记录」）。"
        "R 段护栏：贴左 −0.60 只压左行（18），贴右 −0.60 只压右行（19），"
        "两者都与可达性一致（贴左时球不可能在挡板左边，所以这个偏置只会加强正确方向）；"
        "其余 6 行给 −0.05~−0.10 的左右对称小值。"
        "b3 = [−1.05, −2.45, −8, −2.45, −8, −8] 把上/下/开火压到永不入选。"
    )


# ==================== 块函数区结束 ====================


def _mask(channels):
    m = np.zeros(D_IN, dtype=bool)
    for r in range(N_ROW):
        for c in range(N_COL):
            for ch in channels:
                m[idx(r, c, ch)] = True
    return m


_MASK_CH = {ch: _mask((ch,)) for ch in range(CH)}


def _row_channel_shares(i):
    tot = float(np.abs(W1[i]).sum())
    if tot < 1e-12:
        return [0.0] * CH
    return [round(float(np.abs(W1[i][_MASK_CH[ch]]).sum()) / tot, 4) for ch in range(CH)]


def _row_dominant_channel(i):
    sh = _row_channel_shares(i)
    return int(np.argmax(sh)), sh


def _cos_max(rows):
    sub = W1[sorted(rows)]
    n = sub.shape[0]
    norms = np.linalg.norm(sub, axis=1)
    best, pair = 0.0, []
    for a in range(n):
        for b in range(a + 1, n):
            if norms[a] > 1e-12 and norms[b] > 1e-12:
                v = float(sub[a] @ sub[b] / (norms[a] * norms[b]))
                if abs(v) > best:
                    best, pair = abs(v), [a, b]
    return round(best, 6), pair


def _self_check(bid, new_rows):
    rows = sorted(FILLED)
    per_row = {int(r): int((np.abs(W1[r]) > 1e-12).sum()) for r in rows}
    zero_rows = [int(r) for r in rows if per_row[int(r)] == 0]
    cos_max, cos_pair = _cos_max(rows) if len(rows) > 1 else (0.0, [])
    by_ch = {}
    for r in rows:
        dom, sh = _row_dominant_channel(int(r))
        by_ch[int(r)] = {"dominant": dom, "shares": sh}
    info = {
        "block": bid,
        "title": BLOCK_TITLES[bid],
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "new_w1_rows": list(new_rows),
        "filled_w1_rows": rows,
        "w1_row_nonzero": per_row,
        "w1_zero_rows": zero_rows,
        "w1_nonzero_total": int((np.abs(W1) > 1e-12).sum()),
        "w1_row_cos_max": cos_max,
        "w1_row_cos_max_pair": cos_pair,
        "w1_rows_by_channel": by_ch,
        "b1_min": round(float(B1.min()), 6),
        "b1_max": round(float(B1.max()), 6),
        "b1_nonzero": int((np.abs(B1) > 1e-12).sum()),
        "b1_effective_units": int((np.abs(B1) < 3.0).sum()),
        "w2_nonzero": int((np.abs(W2) > 1e-12).sum()),
        "w2_row_l1": [round(float(v), 4) for v in np.abs(W2).sum(axis=1)],
        "w2_col_l1": [round(float(v), 4) for v in np.abs(W2).sum(axis=0)],
        "w2_dead_rows": [int(j) for j in range(H2) if np.abs(W2[j]).sum() <= 1e-12],
        "h1_unused_units": [int(k) for k in range(H1) if np.abs(W2[:, k]).sum() <= 1e-12],
        "b2_nonzero": int((np.abs(B2) > 1e-12).sum()),
        "w3_nonzero": int((np.abs(W3) > 1e-12).sum()),
        "w3_unique_h2_rows": len({int(k) for k in range(H2) if np.any(np.abs(W3[:, k]) > 1e-12)}),
        "w3_unique_h2_rows_drive_only": len({int(k) for k in range(H2)
                                             if np.any(np.abs(W3[[1, 3], k]) >= 0.05)}),
        "b3_values": [round(float(v), 4) for v in B3],
        "n_param": int(W1.size + B1.size + W2.size + B2.size + W3.size + B3.size),
        "note": BLOCK_NOTES.get(bid, ""),
    }
    return info


def _block_asserts(bid, info):
    """每块必须满足的结构断言：写错就当场停下，不带着错模型往下走。"""
    rows = info["filled_w1_rows"]
    if info["w1_zero_rows"]:
        raise SystemExit("块 %d 自检失败：w1 出现整行全零 %s" % (bid, info["w1_zero_rows"]))
    if bid == 1:
        assert rows == list(range(8)), rows
        want = {idx(9, c, 0) for c in range(N_COL)}
        for i in range(8):
            assert 4 <= info["w1_row_nonzero"][i] <= 10, (i, info["w1_row_nonzero"][i])
            nz = set(np.flatnonzero(np.abs(W1[i]) > 1e-12).tolist())
            assert nz <= want, i
            assert info["w1_rows_by_channel"][i]["shares"][0] > 0.999, i
    if bid == 2:
        assert rows == list(range(16)), rows
        for i in range(8, 16):
            assert 40 <= info["w1_row_nonzero"][i] <= 100, (i, info["w1_row_nonzero"][i])
            nz = np.flatnonzero(np.abs(W1[i]) > 1e-12)
            assert bool(np.all(_MASK_CH[1][nz])), i
            # 球列读数必须覆盖全部 10 个网格行（球可在任意行），列覆盖 = 该 profile 的非零列数
            assert len({int(n // 40) for n in nz.tolist()}) == N_ROW, i
            ncol = len({int((n // 4) % 10) for n in nz.tolist()})
            assert ncol == sum(1 for v in PROFILES[PROFILE_ORDER[i - 8]] if v != 0.0), (i, ncol)
            assert info["w1_rows_by_channel"][i]["shares"][1] > 0.999, i
    if bid == 3:
        assert rows == list(range(24)), rows
        for i in range(16, 24):
            assert 10 <= info["w1_row_nonzero"][i] <= 100, (i, info["w1_row_nonzero"][i])
            nz = np.flatnonzero(np.abs(W1[i]) > 1e-12)
            assert bool(np.all(_MASK_CH[1][nz])), i
            # 与列无关 ⇒ 每个网格列上都能读到同一个行 profile
            cols = {int((n // 4) % 10) for n in nz.tolist()}
            assert len(cols) == N_COL, (i, len(cols))
    if bid == 4:
        assert rows == list(range(32)), rows
        for i in range(24, 28):
            nz = np.flatnonzero(np.abs(W1[i]) > 1e-12)
            assert bool(np.all(_MASK_CH[3][nz])), i
            assert info["w1_rows_by_channel"][i]["shares"][3] > 0.999, i
        for i in (28, 29):
            nz = np.flatnonzero(np.abs(W1[i]) > 1e-12)
            assert bool(np.all(_MASK_CH[2][nz])), i
            assert info["w1_rows_by_channel"][i]["shares"][2] > 0.999, i
        for i in (30, 31):
            sh = info["w1_rows_by_channel"][i]["shares"]
            assert sh[1] > 0.4 and sh[2] > 0.4, (i, sh)   # 跨 ch1/ch2 的方向复合行
    if bid == 5:
        assert info["b1_effective_units"] == 32, info["b1_effective_units"]
    if bid == 6:
        assert not info["w2_dead_rows"], info["w2_dead_rows"]
        assert not info["h1_unused_units"], info["h1_unused_units"]
    if bid == 7:
        assert np.allclose(B2[0:8], 0.0) and np.allclose(B2[24:32], 0.0)
    if bid == 8:
        assert info["n_param"] == N_PARAM, (info["n_param"], N_PARAM)
        assert info["w3_unique_h2_rows"] >= 24, info["w3_unique_h2_rows"]
        assert info["w3_unique_h2_rows_drive_only"] >= 24, info["w3_unique_h2_rows_drive_only"]
        for a in (0, 1, 3):
            for seg in (range(0, 8), range(8, 16), range(16, 24), range(24, 32)):
                assert np.any(np.abs(W3[a, list(seg)]) > 1e-12), (a, list(seg))


def _write_log(info, title_block):
    lines = []
    if title_block:
        lines += [
            "# w4c_dsh 权重分段生成日志（400 维原生四通道 → 32 → 32 → 6，14,086 参数）",
            "",
            "**目标**：只保留上一轮被证实有用的那一条改动（w3 宽覆盖 32 行），去掉自造的 danger/gauge 语义通道，",
            "把输入退回 MinAtar 原生四通道 400 维。参数量 32*400+32+32*32+32+6*32+6 = "
            "12,800+32+1,024+32+192+6 = **14,086**，与 PPO 基线完全一致，可直接对比、无需折算。",
            "",
            "**输入布局**：400 = 10×10×4，`idx = row*40 + col*4 + ch`；"
            "ch0 paddle / ch1 ball / ch2 trail / ch3 brick，直接 `state.reshape(-1)`，"
            "**不调用 code/env/encode6.py**。",
            "",
            "**w1 32 行分工**：A 段 0–7 读挡板列（ch0 第 9 行）、B 段 8–15 读球列（ch1，列 profile）、"
            "C 段 16–23 读球行（ch1，行 profile = 离底多近）、D 段 24–31 读砖块分布（ch3）与 trail/方向（ch2）。",
            "",
            "**w2 32 行分工**：P 段 0–7 符号量「球列 − 挡板列」（成对、b2=0）、Q 段 8–15 紧迫度（吃球行）、"
            "R 段 16–23 挡板位置（吃挡板列）、S 段 24–31 符号量放大副本。",
            "",
            "**w3 覆盖**：动作 1/3 各自单独读 P(8) + R(8) + S(8) = 24 个 h2 行；Q 段只由动作 0 强读。",
            "",
            "**生成方式**：`w4c_build.py --block N` 按 8 块增量长大；每块执行完立刻 `np.savez` 落盘并自检，"
            "自检结果写在本文件对应段落。全部数字是脚本里直接写出的 profile 与字面量展开，"
            "无训练、无梯度、无随机搜索、无分数迭代、不跑对局评估。",
            "",
        ]
    lines.append("---")
    lines.append("")
    lines.append("## 块 %d：%s" % (info["block"], info["title"]))
    lines.append("")
    lines.append("- 执行时间：%s" % info["time"])
    lines.append("- 本块新写 w1 行：%s" % (info["new_w1_rows"] or "（无，本块写其它数组）"))
    lines.append("- 写的内容：%s" % (info["note"] or "—"))
    lines.append("- w1 已填行：%d/32；累计非零元素：%d" % (len(info["filled_w1_rows"]), info["w1_nonzero_total"]))
    lines.append("- 已填行非零分布：%s" % ", ".join("%d:%d" % (k, v) for k, v in info["w1_row_nonzero"].items()))
    if info["new_w1_rows"]:
        dom = ", ".join("%d→ch%d%s" % (r, info["w1_rows_by_channel"][r]["dominant"],
                                       "" if max(info["w1_rows_by_channel"][r]["shares"]) > 0.999
                                       else "（混合 %s）" % info["w1_rows_by_channel"][r]["shares"])
                        for r in info["new_w1_rows"])
        lines.append("- 本块各行主读通道：%s" % dom)
    lines.append("- w1 行间最大 |cos|：%.4f（行 %s）" % (info["w1_row_cos_max"], info["w1_row_cos_max_pair"]))
    lines.append("- b1：min %.4f / max %.4f，非零 %d，|b1|<3 的单元 %d"
                 % (info["b1_min"], info["b1_max"], info["b1_nonzero"], info["b1_effective_units"]))
    lines.append("- 数组非零：w2 %d / b2 %d / w3 %d；b3 = %s"
                 % (info["w2_nonzero"], info["b2_nonzero"], info["w3_nonzero"], info["b3_values"]))
    if info["block"] >= 6:
        lines.append("- w2 每行 L1 最小 %.4f；空 h2 行 %s；未被 w2 用到的 h1 单元 %s"
                     % (min(info["w2_row_l1"]), info["w2_dead_rows"] or "无", info["h1_unused_units"] or "无"))
    if info["block"] >= 8:
        lines.append("- w3 覆盖 h2 行（去重）：%d（六行合计）；其中动作 1/3 单独覆盖（|w|≥0.05）：%d"
                     % (info["w3_unique_h2_rows"], info["w3_unique_h2_rows_drive_only"]))
    lines.append("- 参数总数：%d（应为 %d）" % (info["n_param"], N_PARAM))
    lines.append("- 整行全零检查：%s" % ("**发现 %s，已停下**" % info["w1_zero_rows"]
                                    if info["w1_zero_rows"] else "无"))
    lines.append("- 落盘：`%s`（同时写 `w4c_dsh.npz`，md5=%s）"
                 % (info["snapshot"], info["npz_md5"]))
    lines.append("")
    # 幂等：同一块重跑时先截掉本文件里该块的旧段落，避免日志里出现两份同名记录
    if OUT_LOG.exists():
        old = OUT_LOG.read_text(encoding="utf-8")
        for marker in ("\n## 块 %d：" % info["block"], "\n## 回改记录"):
            p = old.find(marker)
            if p >= 0:
                old = old[:p].rstrip("\n") + "\n\n"
                break
        OUT_LOG.write_text(old, encoding="utf-8")
    with open(OUT_LOG, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    if REVISIONS:
        with open(OUT_LOG, "a", encoding="utf-8") as f:
            f.write("---\n\n## 回改记录\n\n")
            for bid, why in REVISIONS:
                f.write("- 第 %d 块 · %s\n" % (bid, why))
            f.write("\n")


def run_block(bid):
    if bid > 1:
        prev = SNAP / ("w4c_dsh_block%d.npz" % (bid - 1))
        if not prev.exists():
            raise SystemExit("缺少上一块快照 %s，不能跳块执行" % prev)
        d = np.load(prev)
        W1[:] = d["w1"]
        B1[:] = d["b1"]
        W2[:] = d["w2"]
        B2[:] = d["b2"]
        W3[:] = d["w3"]
        B3[:] = d["b3"]
        for i in range(H1):
            if np.any(np.abs(W1[i]) > 1e-12):
                FILLED.add(i)

    fn = globals().get("block%d" % bid)
    if fn is None:
        raise SystemExit("块 %d 的代码尚未写入本脚本" % bid)
    before = set(FILLED)
    fn()
    new_rows = sorted(FILLED - before)

    info = _self_check(bid, new_rows)
    _block_asserts(bid, info)

    SNAP.mkdir(parents=True, exist_ok=True)
    snap = SNAP / ("w4c_dsh_block%d.npz" % bid)
    np.savez(snap, w1=W1, b1=B1, w2=W2, b2=B2, w3=W3, b3=B3)
    np.savez(OUT_NPZ, w1=W1, b1=B1, w2=W2, b2=B2, w3=W3, b3=B3)
    info["snapshot"] = str(snap.relative_to(ROOT))
    info["npz_md5"] = hashlib.md5(OUT_NPZ.read_bytes()).hexdigest()

    _write_log(info, title_block=(bid == 1))

    old = json.loads(CHECK_JSON.read_text(encoding="utf-8")) if CHECK_JSON.exists() else {}
    data = [b for b in old.get("blocks", []) if b.get("block") != bid]
    data.append(info)
    data.sort(key=lambda b: b["block"])
    CHECK_JSON.write_text(json.dumps({"blocks": data, "revisions": REVISIONS},
                                     ensure_ascii=False, indent=2), encoding="utf-8")

    print("[块 %d] 已落盘：w1 填充 %d 行，非零 %d，n_param=%d，md5=%s"
          % (bid, len(info["filled_w1_rows"]), info["w1_nonzero_total"], info["n_param"], info["npz_md5"]))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, required=True, choices=list(range(1, 9)))
    args = ap.parse_args()
    run_block(args.block)


if __name__ == "__main__":
    main()
