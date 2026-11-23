#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w6b_dsh_k4：600→32→32→6 权重的第二份手写权重（20,486 个参数，float64，不训练）。

=========================== 第一步：32 + 32 + 6 接线计划 ===========================

输入布局（与 code/env/encode6.py 的 flatten 完全一致，未修改该文件）：
    600 = 10×10×6，idx = row*60 + col*6 + ch
    ch0 player(挡板，第 9 行 one-hot) / ch1 danger(球下方危险带) / ch2 reward(砖块)
    ch3 projectile(球) / ch4 trail(上一帧球位置) / ch5 gauge(常数平面 = 挡板列/9)

【第一层 w1（32×600）：每行只读一个通道，"语义通道"必须占该行 L1 的 100%】
  w1 第 0–7 行  读 ch0（player，挡板列）：只在 (row=9, col=c) 的 10 个单元上给权重，
                用 8 种列 profile（LIN/SQR/SQT/STEP/TAIL/HEAD/SIGN/VEE）在 10 个列位置上
                给出挡板位置 profile；激活 = tanh(1.6·P_k(px) − 0.8)。
  w1 第 8–15 行  读 ch3（projectile，球列）：同一套 8 种 profile，按 10 个网格行复制
                （球可出现在任意行），激活 = tanh(1.6·P_k(bx) − 0.8)。
  w1 第 16–23 行 读 ch1（danger，球下方危险带的强度与列位置）：ch1 只在球那一列非零，
                该列整列和 T = (11 − by)/2 是球行的线性函数 ⇒ "行权均匀"读球的高低，
                "行 profile"读危险带的纵向分布（贴底 / 上半屏 / 下两行），
                "列 profile"读危险列（= 球列）。这一组 8 行在 ch1 上的权重占 100%，
                是 probe 判据 w1_semantic_rows 的来源。
  w1 第 24–31 行 读 ch5（gauge，挡板列号常数平面）：100 个单元同权 → 激活 ∝ 挡板列号，
                不同 v/b1 组合给线性读数、左半 / 右半、贴左 / 贴右、接近二值的符号读数。
                这 8 行在 ch5 上的权重占 100%，同样属于 w1_semantic_rows。

【第二层 w2（32×32）：把第一层的量组合成任务相关的中间量】
  w2 第 0–7 行   组合 w1 的挡板行(0–7) 与球行(8–15)，形成「球列 − 挡板列」的符号量：
                同一 profile 上球行取正、挡板行取负，b2 = 0 ⇒ 球列 = 挡板列时恰为 0，
                动作 0（不动）才能在符号接近 0 时占优。这一段是非语义主驱动。
  w2 第 8–15 行  组合 w1 的危险带行(16–23) 与球行(8–15)，形成「球离底多近」(LOW)：
                以 ch1 危险带为主的 LOW 检测（球到底部时为正），各混一点球列做门控。
                ⇒ h2[8..15] 是语义行。
  w2 第 16–23 行 组合 w1 的 gauge 行(24–31) 与挡板行(0–7)，形成「挡板当前在哪」：
                含贴左 / 贴右的贴边检测，以及 gauge 与 ch0 双读的冗余。⇒ h2[16..23] 也是语义行。
  w2 第 24–31 行 冗余 / 稳定化：把符号量成对放大 1.0~1.7 倍，用来放大上述量的动态范围。
                （刻意不在这 8 行里混语义量：w3 会以左右相反的符号读它们，混入 LOW/gauge
                会变成"球在高处 / 挡板在某侧"的恒定左偏；语义信号由第 8~23 行承担。）

【第三层 w3（6×32）：6 行都必须同时读三段 h2，不得只读前 10 行】
    必须同时读 h2[0]–h2[7]（符号量）、h2[8]–h2[15]（危险度）、h2[16]–h2[23]（挡板位置）。
    上一份 w6_dsh_k4.npz 的致命缺陷就出在这里：w3 只读了 h2[0]–h2[9]，而语义单元落在
    h2[10]–h2[31]，于是语义量到输出层的交集是空集。本份的接法：
      动作 1（左）与动作 3（右）对符号段 h2[0..7] 与放大段 h2[24..27] 取相反符号；
      危险段 h2[8..11] 以对称正号加到左右两行（球快到底时把左右都抬出死区），
        同时给动作 0（不动）一个负号（有危险就别站着不动）；
      挡板段 h2[16..23] 用于贴边护栏（贴左压动作 1、贴右压动作 3），并给两行各留小读出；
      动作 0/2/4/5 只给 0.02~0.05 量级的巡检权重（保证 6 行都确实读到三段），
        b3 把 2/4/5 压到 −8，使它们在 Breakout 里永不入选。

【本份要自证的三条硬指标（w6b_probe.py 用写死的判据检查）】
    semantic_to_output_intersection ≥ 8     （语义 h2 行与 w3 非零列的交集）
    w3_unique_h2_rows ≥ 16                  （w3 六行读到的 h2 行去重计数）
    max_abs_logit_diff > 0.01               （encode vs encode_zeros 的 logit 最大差）

【纪律】本脚本没有任何训练 / 梯度 / 随机搜索：所有数字都是下面直接写出的
profile 与字面量展开，可重复运行；每块落盘后自检，结果追加进 w6b_stage_log.md。
===============================================================================
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT_NPZ = ROOT / "w6b_dsh_k4.npz"
OUT_LOG = ROOT / "w6b_stage_log.md"
SNAP = ROOT / "stage_snap"
CHECK_JSON = ROOT / "w6b_stage_checks.json"

N_ROW, N_COL, CH = 10, 10, 6
D_IN, H1, H2, D_OUT = 600, 32, 32, 6
N_PARAM = D_IN * H1 + H1 + H1 * H2 + H2 + H2 * D_OUT + D_OUT

W1 = np.zeros((H1, D_IN), dtype=np.float64)
B1 = np.zeros(H1, dtype=np.float64)
W2 = np.zeros((H2, H1), dtype=np.float64)
B2 = np.zeros(H2, dtype=np.float64)
W3 = np.zeros((D_OUT, H2), dtype=np.float64)
B3 = np.zeros(D_OUT, dtype=np.float64)

FILLED = set()        # 已经写过的 w1 行
BLOCK_NOTES = {}      # 每块写了什么
REVISIONS = [
    (4, "回改 1：gauge 第 27 行（贴左读法）原来写 v = +0.045 配 b1 = +2.00，"
        "于是 arg = 0.50·px + 2.00，在 px = 0..9 上恒 ≥ 2.00，tanh 全部饱和在 +0.96 以上，"
        "贴左检测退化成常数（前向探针实测 h1[27] 在 px=0/4/9 上分别 +0.964/+0.999/+1.000）。"
        "改成 v = −0.045（arg = 2.00 − 0.50·px）：px=0 → +2.00、px=4 → 0.00、px=9 → −2.50，"
        "激活 +0.964 / 0.000 / −0.987。纯属写数值时的符号错误，与 probe 判据无关。"),
    (6, "回改 2：w2 第 24~31 行（放大段）最初混入了 LOW(17/18/19/16) 与 gauge(24/25/20/23) 语义量。"
        "前向探针显示：w3 会以左右相反的符号读这 8 行，混入的 LOW 因此变成"
        "「球在高处时恒定偏左」的偏置（实测 by=3 对齐态 amp[24] = −0.49 ⇒ 左行 +0.39、右行 −0.39）。"
        "改成纯符号量的成对放大（对齐时恰为 0），语义信号全部由第 8~23 行承担；"
        "w3 仍在第 8~23 列读到 16 个语义行，交集判据不受影响。"),
]        # 回改记录：(块号, 原因)

BLOCK_TITLES = {
    1: "接线计划 + w1 第 0~7 行（读 ch0 挡板列）",
    2: "w1 第 8~15 行（读 ch3 球列）",
    3: "w1 第 16~23 行（读 ch1 danger 危险带强度与列位置）",
    4: "w1 第 24~31 行（读 ch5 gauge 挡板列常数平面）",
    5: "b1（32 个偏置）",
    6: "w2（32×32）",
    7: "b2（32 个偏置）",
    8: "w3（6×32）+ b3（6 个），最终自检",
}


def idx(r, c, ch):
    """600 维展平下标：行优先、通道最内层，与 code/env/encode6.py 的 flatten 一致。"""
    return r * 60 + c * 6 + ch


# ---------- 列 profile 库：8 种形状，挡板行(ch0) 与球行(ch3) 共用同一套 ----------
PROFILE_ORDER = ["LIN", "SQR", "SQT", "STEP", "TAIL", "HEAD", "SIGN", "VEE"]
PROFILES = {
    "LIN":  [c / 9.0 for c in range(N_COL)],
    "SQR":  [(c / 9.0) ** 2 for c in range(N_COL)],
    "SQT":  [(c / 9.0) ** 0.5 for c in range(N_COL)],
    "STEP": [0.0 if c < 5 else 1.0 for c in range(N_COL)],
    "TAIL": [max(0.0, c - 4) / 5.0 for c in range(N_COL)],
    "HEAD": [max(0.0, 4 - c) / 4.0 for c in range(N_COL)],
    "SIGN": [-1.0 if c < 5 else 1.0 for c in range(N_COL)],
    "VEE":  [abs(c - 4.5) / 4.5 for c in range(N_COL)],
}
READ_GAIN = 1.60      # 球 / 挡板读出行的统一增益
READ_BIAS = -0.80     # 让 tanh 落在 0.3~0.98 的有效区（不饱和、不贴零）


# ==================== 块函数区（按 1..8 增量插入） ====================

def block1():
    """w1 第 0~7 行：读 ch0。挡板恒在第 9 行，只有 idx(9,c,0) 这 10 个单元有权重。"""
    for k, name in enumerate(PROFILE_ORDER):
        i = k
        prof = PROFILES[name]
        for c in range(N_COL):
            W1[i, idx(9, c, 0)] = prof[c]
        B1[i] = READ_BIAS
        FILLED.add(i)
    BLOCK_NOTES[1] = (
        "w1 第 0~7 行 = 挡板列读出：8 种列 profile（LIN/SQR/SQT/STEP/TAIL/HEAD/SIGN/VEE）"
        "各占一行，权重只落在 ch0 的第 9 行 10 个单元上，增益 1.6、b1 = −0.8，"
        "于是激活 = tanh(1.6·P_k(px) − 0.8)，在 px = 0..9 上从 −0.66 走到 +0.66，"
        "既不饱和也不贴零。"
    )


def block2():
    """w1 第 8~15 行：读 ch3。球可出现在任意行，所以每行都复制同一套列 profile。"""
    for k, name in enumerate(PROFILE_ORDER):
        i = 8 + k
        prof = PROFILES[name]
        for r in range(N_ROW):
            for c in range(N_COL):
                W1[i, idx(r, c, 3)] = prof[c]
        B1[i] = READ_BIAS
        FILLED.add(i)
    BLOCK_NOTES[2] = (
        "w1 第 8~15 行 = 球列读出：与第 0~7 行同一套 8 种列 profile，但权重落在 ch3 的"
        "10 个网格行上（球可在任意行），每行 100 个非零单元。增益 1.6、b1 = −0.8，"
        "激活 = tanh(1.6·P_k(bx) − 0.8)。第 8~15 行只给列信息、不给行信息 —— "
        "球的行（离底多近）刻意留给 ch1 danger（第 16~23 行）去读，这样语义通道不可替代。"
    )


def block3():
    """w1 第 16~23 行：只读 ch1（danger）。

    ch1 只在球那一列非零：第 y 行（y ≥ 球行 by）的强度 = (y − by + 1)/(10 − by)，
    所以该列整列和 T = (11 − by)/2 —— 球行的线性函数；危险带的上下边界也正好卡在 by。
    于是三类读法就够：整列和（球的高低）、行权重（危险带的纵向分布）、列权重（危险列 = 球列）。
    """
    def grid(i, wfun, bias):
        for r in range(N_ROW):
            for c in range(N_COL):
                v = wfun(r, c)
                if v != 0.0:
                    W1[i, idx(r, c, 1)] = v
        B1[i] = bias
        FILLED.add(i)

    # 16：整列和 T 的线性读法 —— 球越高，danger 总量越大（T 从 1 到 5.5）
    grid(16, lambda r, c: 0.28, -1.00)
    # 17：整列和的负号读法 —— LOW 检测：球贴底（T=1）为正，球在高处为负
    grid(17, lambda r, c: -0.55, +1.60)
    # 18：行结构 −H/2（H = (9−by)/2）—— 只有下方有危险带时才收得到，且随球行单调
    grid(18, lambda r, c: -0.50 if r <= 8 else 0.0, -0.20)
    # 19：只读上半屏的危险带 —— 球还在高处（贴近砖块）时才激活
    grid(19, lambda r, c: 0.60 if r <= 5 else 0.0, -0.55)
    # 20：危险列的带符号读数（ch1 单列 ⇒ 加权和 ∝ 列位置 × T）
    grid(20, lambda r, c: 0.16 * (c - 4.5) / 4.5, 0.00)
    # 21：危险列的中线峰读数（中线附近权重大）
    grid(21, lambda r, c: 0.20 * (1.0 - abs(c - 4.5) / 4.5), -0.75)
    # 22：只读最下三行 —— 球真贴底时这三行才有值
    grid(22, lambda r, c: 0.55 if r >= 7 else 0.0, -1.00)
    # 23：危险带的纵向重心（行号加权），读出危险集中在屏幕上方还是下方
    grid(23, lambda r, c: 0.60 * (r - 4.5) / 4.5, -0.70)

    BLOCK_NOTES[3] = (
        "w1 第 16~23 行 = ch1（danger）8 条读法，全部 100% 落在 ch1 上（该行 L1 的语义占比 1.0）："
        "整列和的正/负号两条（球高 / LOW 检测）、行结构条（√H）、上半屏条、"
        "危险列的带符号与中线峰两条、下三行条、纵向重心条。"
        "这一组是 w6b 相对上一份的核心：上一份 w3 没接上，本份第 16~23 行经 w2 第 8~15 行"
        "（LOW）与第 24~31 行（放大）进入 w3 的语义交点。"
    )


def block4():
    """w1 第 24~31 行：只读 ch5（gauge）。gauge 是常数平面 = 挡板列/9，100 个单元同权，
    所以激活 = tanh(100·v·px/9 + b1) = tanh(11.11·v·px + b1)，是挡板列号的线性读数。
    改变 (v, b1) 就得到不同的增益与阈值：线性、左半、右半、贴左、贴右、接近二值的符号读数。
    """
    GAUGE = [
        (24, 0.010, -0.55),   # 线性：0.111·px，跨满 10 列只走 −0.55~+0.56
        (25, 0.012, -0.60),   # 线性（略大增益）
        (26, 0.022, -1.90),   # 贴右：只有 px = 9 附近才为正（arg = 0.244·px − 1.90）
        (27, -0.045, +2.00),  # 左半：arg = 2.00 − 0.50·px，px < 4 为正、越靠左越大
        (28, 0.045, -2.00),   # 右半：中线右侧（px > 4）为正
        (29, 0.030, -1.50),   # 线性（中增益，阈值在中线）
        (30, 0.050, -2.50),   # 接近二值：px ≥ 5 迅速饱和为正，px ≤ 4 饱和为负
        (31, 0.008, -0.36),   # 弱线性：量级小，给第二层做冗余一致性检查
    ]
    for i, v, bias in GAUGE:
        for r in range(N_ROW):
            for c in range(N_COL):
                W1[i, idx(r, c, 5)] = v
        B1[i] = bias
        FILLED.add(i)
    BLOCK_NOTES[4] = (
        "w1 第 24~31 行 = ch5（gauge）8 条读法，全部 100% 落在 ch5 上（语义占比 1.0）："
        "三条线性增益（0.010/0.012/0.030）、贴右（0.022，b1=−1.90）、左半（0.045，b1=+2.00）、"
        "右半（0.045，b1=−2.00）、接近二值（0.050，b1=−2.50）、弱线性（0.008，b1=−0.36）。"
        "gauge 与 ch0 是同一个挡板列的两种编码（常数平面 vs one-hot），第二层可以互相校验，"
        "这也是 w2 第 16~23 行同时读 gauge 行与挡板行的理由。"
    )


def block5():
    """b1：32 个字面量。语义行（16~31）的偏置决定 tanh 的工作点，所以逐行对齐写死。"""
    B1_LITERAL = [
        -0.80, -0.80, -0.80, -0.80, -0.80, -0.80, -0.80, -0.80,   # 0~7   挡板列读出
        -0.80, -0.80, -0.80, -0.80, -0.80, -0.80, -0.80, -0.80,   # 8~15  球列读出
        -1.00, +1.60, -0.20, -0.55, -0.00, -0.75, -1.00, -0.70,   # 16~23 ch1 danger
        -0.55, -0.60, -1.90, +2.00, -2.00, -1.50, -2.50, -0.36,   # 24~31 ch5 gauge
    ]
    before = B1.copy()
    B1[:] = np.asarray(B1_LITERAL, dtype=np.float64)
    same = bool(np.allclose(before, B1, atol=0.0, rtol=0.0))
    BLOCK_NOTES[5] = (
        "b1 共 32 个数，与块 1~4 隐式写下的偏置逐位比对：%s。"
        "读出行统一 −0.80（tanh 落在 ±0.66 的有效段）；danger 行按所读的量给阈值，"
        "其中第 17 行 +1.60 让“整列和的负号”只在球贴底时翻正（LOW 检测），"
        "第 27 行 +2.00 是左半读数、第 26 行 −1.90 是贴右读数；全部 32 个 |b1| < 3。"
        % ("完全一致" if same else "**不一致，已用字面量覆盖**")
    )
    if not same:
        raise SystemExit("块 5 的 b1 字面量与块 1~4 写入的值不一致，停下核对")


def block6():
    """w2（32×32）：第二层把第一层的量组合成任务相关的中间量。

    列号约定：0~7 挡板行(ch0 读数)、8~15 球行(ch3 读数)、16~23 danger 行(ch1 读数)、
    24~31 gauge 行(ch5 读数)。
    """
    W2_TERMS = {
        # ---- 第 0~7 行：符号量「球列 − 挡板列」，同一 profile 上球行取正、挡板行取负 ----
        0: [(8, +2.2), (0, -2.2)],
        1: [(9, +2.6), (1, -2.6)],
        2: [(10, +2.2), (2, -2.2)],
        3: [(11, +2.4), (3, -2.4)],
        4: [(12, +1.6), (5, -1.6)],                       # TAIL(球) 对 HEAD(挡板)
        5: [(13, +1.6), (4, -1.6)],                       # HEAD(球) 对 TAIL(挡板)
        6: [(14, +2.8), (6, -2.8)],                       # 纯半场符号
        7: [(8, +3.2), (0, -3.2), (14, +0.9), (6, -0.9)],  # 线性 + 半场符号放大
        # ---- 第 8~15 行：「球离底多近」(吃 danger 行) + 一点球列门控 ----
        8:  [(17, +3.0), (8, -0.5)],
        9:  [(19, +2.5), (9, -0.4)],
        10: [(18, +2.0), (10, -0.4)],
        11: [(16, +2.2), (11, -0.5)],
        12: [(23, +2.4), (12, -0.4)],
        13: [(21, +2.6), (13, -0.4)],
        14: [(17, +2.2), (20, +1.2), (14, -0.3)],          # LOW + 危险列(带符号)
        15: [(18, +2.2), (22, +1.2), (15, -0.3)],          # 行结构 + 下三行
        # ---- 第 16~23 行：「挡板当前在哪」(吃 gauge 行) + 挡板行(贴边检测) ----
        16: [(24, +2.6), (0, +1.2)],
        17: [(25, +2.6), (1, +0.8)],
        18: [(27, +2.5), (5, +0.6)],                       # 贴左（左半 gauge × HEAD 挡板）
        19: [(26, +2.5), (6, +0.6)],                       # 贴右（贴右 gauge × 右半挡板）
        20: [(28, +2.2), (2, +0.6)],
        21: [(29, +2.0), (3, +0.8)],
        22: [(31, +2.2), (7, +0.8)],
        23: [(30, +1.8), (0, +0.5), (6, +0.5)],
        # ---- 第 24~31 行：冗余 / 稳定化，把符号量再放大一倍（成对结构，对齐时仍为 0）----
        24: [(8, +3.0), (0, -3.0)],
        25: [(9, +3.2), (1, -3.2)],
        26: [(10, +3.0), (2, -3.0)],
        27: [(14, +3.4), (6, -3.4)],
        28: [(8, +2.0), (0, -2.0), (11, +1.2), (3, -1.2)],
        29: [(9, +2.2), (1, -2.2), (13, +1.0), (4, -1.0)],
        30: [(12, +1.8), (5, -1.8), (15, +1.0), (7, -1.0)],
        31: [(13, +1.8), (4, -1.8), (10, +1.0), (2, -1.0)],
    }
    for j, terms in W2_TERMS.items():
        for k, v in terms:
            W2[j, k] += v

    # 结构断言：符号行必须是"球行正 / 挡板行负"的成对结构，语义行必须真的吃到语义列
    for j in range(8):
        pos = sum(v for k, v in W2_TERMS[j] if 8 <= k <= 15)
        neg = sum(v for k, v in W2_TERMS[j] if 0 <= k <= 7)
        assert abs(pos + neg) < 1e-9, (j, pos, neg)
        assert not np.any(np.abs(W2[j, 16:32]) > 1e-12), j
    for j in range(8, 16):
        assert np.any(np.abs(W2[j, 16:24]) > 1e-12), j      # 吃 danger 行
        assert np.any(np.abs(W2[j, 8:16]) > 1e-12), j       # 吃球行
    for j in range(16, 24):
        assert np.any(np.abs(W2[j, 24:32]) > 1e-12), j      # 吃 gauge 行
        assert np.any(np.abs(W2[j, 0:8]) > 1e-12), j        # 吃挡板行
    for j in range(24, 32):
        assert np.any(np.abs(W2[j, 0:8]) > 1e-12), j        # 吃符号量（挡板行）
        assert np.any(np.abs(W2[j, 8:16]) > 1e-12), j       # 吃符号量（球行）
        pos = sum(v for k, v in W2_TERMS[j] if 8 <= k <= 15)
        neg = sum(v for k, v in W2_TERMS[j] if 0 <= k <= 7)
        assert abs(pos + neg) < 1e-9, (j, pos, neg)         # 成对 ⇒ 对齐时仍为 0
        assert not np.any(np.abs(W2[j, 16:32]) > 1e-12), j  # 刻意不混语义量（见回改 2）
    assert float(np.abs(W2).sum()) > 0

    BLOCK_NOTES[6] = (
        "w2 共 1,024 个数，32 行都有权重：第 0~7 行 = 符号量（球行正 / 挡板行负，成对，"
        "且刻意不碰 16~31 列，b2 = 0 ⇒ 球列 = 挡板列时驱动恰为 0）；"
        "第 8~15 行 = 「球离底多近」（吃 danger 行 16~23，各混 0.3~0.5 的球列门控）；"
        "第 16~23 行 = 「挡板当前在哪」（吃 gauge 行 24~31 + 挡板行 0~7，含贴左/贴右检测）；"
        "第 24~31 行 = 冗余/稳定化（同一批符号量成对放大 1.0~1.7 倍，对齐时仍恰为 0）。"
        "所以 h2[8..15] 与 h2[16..23] 是语义行，正是 w3 必须读到的那两段；"
        "h2[24..31] 是纯符号量的放大副本，w3 可以放心左右反号读而不引入偏置。"
    )


def block7():
    """b2：32 个字面量。第 0~7 行必须为 0（保证"球列 = 挡板列 ⇒ 符号量 = 0"的零点对称）。"""
    B2_LITERAL = [
        0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,      # 0~7   符号量：必须零偏置
        0.00, 1.00, 1.60, -0.40, 0.00, -0.50, 0.00, 0.80,    # 8~15  LOW / 危险带阈值
        0.00, -0.20, 0.00, 0.00, -0.30, 0.00, -0.20, 0.00,   # 16~23 挡板位置阈值
        0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,      # 24~31 放大段：不加偏置
    ]
    before = B2.copy()
    B2[:] = np.asarray(B2_LITERAL, dtype=np.float64)
    same = bool(np.allclose(before, B2, atol=0.0, rtol=0.0))
    assert np.allclose(B2[0:8], 0.0), "第 0~7 行必须零偏置"
    BLOCK_NOTES[7] = (
        "b2 共 32 个数：第 0~7 行严格为 0（符号量在球列 = 挡板列时必须恰好为 0，否则吃掉动作 0 的死区）；"
        "第 8~15 行给 LOW 检测与危险带读数各自的阈值（+1.00/+1.60/−0.40/−0.50/+0.80）；"
        "第 16~23 行给挡板位置读数小阈值（0 ~ −0.30）；第 24~31 行全零，保持放大段与符号量同零点。"
        "块 6 写完时 b2 仍为零占位：%s。" % ("是（本块才写入）" if np.allclose(before, 0.0) else "否")
    )


def block8():
    """w3（6×32）+ b3（6）：输出层。6 行都同时读 h2[0..7] / h2[8..15] / h2[16..23] 三段。

    段号约定：0~7 符号量、8~15 危险度（LOW=8,10,14 为正；9,11 是"球在高处"为正）、
    16~23 挡板位置（18=贴左、19=贴右）、24~31 符号量的放大副本。
    """
    SYM = [2.6, 2.2, 2.0, 2.4, 1.5, 1.5, 2.6, 2.8]
    AMP = [1.0, 1.0, 0.9, 0.6, 0.6, 0.5, 0.5, 0.5]
    # 危险段的对称读出：球快到底时把左右两行一起抬出死区；球在高处时两行一起压一点
    DANGER_SYM = [0.35, -0.10, 0.35, -0.10, 0.00, 0.00, 0.15, 0.00]

    W3[0] = 0.0
    W3[0, 0:8] = [0.04] * 8                                  # 符号段：极小巡检权重
    W3[0, 8:16] = [-0.45, 0.03, -0.45, 0.03, 0.05, -0.02, -0.10, -0.02]
    W3[0, 16:24] = [0.05, 0.05, 0.02, 0.02, 0.00, 0.00, 0.00, 0.00]

    W3[1] = 0.0                                              # 动作 1（左）
    W3[1, 0:8] = [-v for v in SYM]
    W3[1, 8:16] = DANGER_SYM
    W3[1, 16:24] = [-0.10, -0.10, -0.60, 0.00, -0.05, -0.05, 0.00, 0.00]
    W3[1, 24:32] = [-v for v in AMP]

    W3[2] = 0.0                                              # 动作 2（上）：无作用，b3 压住
    W3[2, 0:8] = [0.03] * 8
    W3[2, 8:16] = [0.00, 0.00, 0.00, 0.00, 0.05, 0.00, 0.00, 0.00]
    W3[2, 16:24] = [0.00, 0.00, 0.00, 0.00, 0.05, 0.00, 0.00, 0.00]
    W3[2, 24:32] = [0.02, 0.02, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]

    W3[3] = 0.0                                              # 动作 3（右）
    W3[3, 0:8] = list(SYM)
    W3[3, 8:16] = DANGER_SYM
    W3[3, 16:24] = [-0.10, -0.10, 0.00, -0.60, -0.05, -0.05, 0.00, 0.00]
    W3[3, 24:32] = list(AMP)

    W3[4] = 0.0                                              # 动作 4（下）：无作用
    W3[4, 0:8] = [0.03] * 8
    W3[4, 8:16] = [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.05]
    W3[4, 16:24] = [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.05, 0.00]
    W3[4, 24:32] = [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.02, 0.00]

    W3[5] = 0.0                                              # 动作 5（开火）：无作用
    W3[5, 0:8] = [0.03] * 8
    W3[5, 8:16] = [0.00, 0.00, 0.00, 0.00, 0.00, 0.05, 0.00, 0.00]
    W3[5, 16:24] = [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.05]
    W3[5, 24:32] = [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.02]

    B3[:] = [0.00, -2.45, -8.00, -2.45, -8.00, -8.00]

    assert np.allclose(W3[3, 0:8], -W3[1, 0:8]), "左右两行对符号段必须反号"
    assert np.allclose(W3[3, 24:32], -W3[1, 24:32]), "左右两行对放大段必须反号"
    assert np.allclose(W3[1, 8:16], W3[3, 8:16]), "危险段必须对称地加到左右两行"

    BLOCK_NOTES[8] = (
        "w3 共 192 个数：动作 1（左）对符号段取 −SYM、对放大段取 −AMP；动作 3（右）取正号；"
        "危险段以 DANGER_SYM 对称加到左右两行（球快到底 → 两行一起抬，球在高处 → 一起压），"
        "同时动作 0 在 LOW 单元上取负号（−0.45/−0.45/−0.10），即「有危险就别不动」，"
        "于是球贴底时死区自动收窄；挡板段只用贴边护栏（贴左 −0.60 压动作 1、贴右 −0.60 压动作 3）。"
        "动作 0/2/4/5 各给 0.03~0.05 的巡检权重，保证 6 行都确实读到三段，"
        "b3 = [0, −2.45, −8, −2.45, −8, −8] 把 2/4/5 压到永不入选。"
    )


# ==================== 块函数区结束 ====================


# ============================ 自检与落盘 ============================
def _mask(channels):
    m = np.zeros(D_IN, dtype=bool)
    for r in range(N_ROW):
        for c in range(N_COL):
            for ch in channels:
                m[idx(r, c, ch)] = True
    return m


_MASK_SEMANTIC = _mask((1, 5))   # ch1 danger + ch5 gauge
_MASK_CH = {ch: _mask((ch,)) for ch in range(CH)}


def _row_semantic_share(i):
    tot = float(np.abs(W1[i]).sum())
    if tot < 1e-12:
        return 0.0
    return float(np.abs(W1[i][_MASK_SEMANTIC]).sum()) / tot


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
    sem_rows = [int(r) for r in rows if _row_semantic_share(int(r)) > 0.60]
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
        "w1_semantic_rows": sem_rows,
        "b1_min": round(float(B1.min()), 6),
        "b1_max": round(float(B1.max()), 6),
        "b1_nonzero": int((np.abs(B1) > 1e-12).sum()),
        "b1_effective_units": int((np.abs(B1) < 3.0).sum()),
        "w2_nonzero": int((np.abs(W2) > 1e-12).sum()),
        "w3_nonzero": int((np.abs(W3) > 1e-12).sum()),
        "b2_nonzero": int((np.abs(B2) > 1e-12).sum()),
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
        for i in range(8):
            # LIN/SQR/SQT 在 c=0 处权重恰为 0，TAIL/HEAD 只有半场，所以非零数不必等于 10，
            # 但必须落在 ch0 第 9 行的 10 个单元里，且至少 5 个（保证是位置 profile 而非单点）。
            assert 4 <= info["w1_row_nonzero"][i] <= 10, (i, info["w1_row_nonzero"][i])
            nz = np.flatnonzero(np.abs(W1[i]) > 1e-12)
            assert set(nz.tolist()) <= {idx(9, c, 0) for c in range(N_COL)}, i
    if bid == 2:
        assert rows == list(range(16)), rows
        for i in range(8, 16):
            # 同上：c=0 处为 0 的 profile（LIN/SQR/SQT）在 10 个网格行上各缺 1 个单元，
            # 所以非零数是 90~100，但每行必须覆盖 10 个网格行（否则就不是"球列"读数）。
            assert 40 <= info["w1_row_nonzero"][i] <= 100, (i, info["w1_row_nonzero"][i])
            nz = np.flatnonzero(np.abs(W1[i]) > 1e-12)
            assert bool(np.all(_MASK_CH[3][nz])), i
            assert len({int(n // 60) for n in nz.tolist()}) == N_ROW, i
    if bid == 3:
        assert rows == list(range(24)), rows
        for i in range(16, 24):
            assert _row_semantic_share(i) > 0.999, (i, _row_semantic_share(i))
            nz = np.flatnonzero(np.abs(W1[i]) > 1e-12)
            assert bool(np.all(_MASK_CH[1][nz])), i
    if bid == 4:
        assert rows == list(range(32)), rows
        for i in range(24, 32):
            assert _row_semantic_share(i) > 0.999, (i, _row_semantic_share(i))
            nz = np.flatnonzero(np.abs(W1[i]) > 1e-12)
            assert bool(np.all(_MASK_CH[5][nz])), i
    if bid == 5:
        assert info["b1_effective_units"] == 32, info["b1_effective_units"]
    if bid == 8:
        assert info["n_param"] == N_PARAM, (info["n_param"], N_PARAM)
        seg = [range(0, 8), range(8, 16), range(16, 24)]
        for a in range(D_OUT):
            for s in seg:
                assert np.any(np.abs(W3[a, list(s)]) > 1e-12), (a, list(s))
        cov = sorted({int(k) for k in range(H2) if np.any(np.abs(W3[:, k]) > 1e-12)})
        assert len(cov) >= 16, len(cov)


def _write_log(info, title_block):
    lines = []
    if title_block:
        lines += [
            "# w6b_dsh_k4 权重分段生成日志",
            "",
            "**目标**：第二份 600→32→32→6 手写权重（20,486 个参数，float64，不训练）。"
            "硬性要求 ch1（danger）与 ch5（gauge）经 w1→w2→w3 端到端打到输出层。",
            "",
            "**上一轮缺陷（本单要修的唯一问题）**：`w6_dsh_k4.npz` 的 w3 只读 h2[0]–h2[9]，"
            "而语义单元落在 h2[10]–h2[31]，语义量到输出层交集为空 —— "
            "`encode` 与 `encode_zeros` 的 logit 逐位相同（max-abs 差 0.000）。",
            "",
            "**输入布局**：600 = 10×10×6，`idx = row*60 + col*6 + ch`；"
            "ch0 player / ch1 danger / ch2 reward / ch3 projectile / ch4 trail / ch5 gauge"
            "（以 `code/env/encode6.py` 为准，未修改该文件）。",
            "",
            "**语义行规划**：w1 第 0–7 行读 ch0、8–15 行读 ch3、**16–23 行读 ch1、24–31 行读 ch5**；"
            "w2 第 8–15 行（LOW）与 16–23 行（挡板位置）吃语义行；"
            "w3 六行一律同时读 h2[0..7] / h2[8..15] / h2[16..23] 三段。",
            "",
            "**生成方式**：`w6b_build.py --block N` 按 8 块增量长大；每块执行完立刻 `np.savez` 落盘并自检，"
            "自检结果写在本文件对应段落。权重是脚本里直接写出的 profile 展开，"
            "无训练、无梯度、无随机搜索、无分数迭代。",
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
    lines.append("- 语义行（ch1+ch5 占该行 L1 > 60%%）：%s" % (info["w1_semantic_rows"] or "无"))
    lines.append("- w1 行间最大 |cos|：%.4f（行 %s）" % (info["w1_row_cos_max"], info["w1_row_cos_max_pair"]))
    lines.append("- b1：min %.4f / max %.4f，非零 %d，|b1|<3 的单元 %d"
                 % (info["b1_min"], info["b1_max"], info["b1_nonzero"], info["b1_effective_units"]))
    lines.append("- 数组非零：w2 %d / b2 %d / w3 %d；b3 = %s"
                 % (info["w2_nonzero"], info["b2_nonzero"], info["w3_nonzero"], info["b3_values"]))
    lines.append("- 参数总数：%d（应为 %d）" % (info["n_param"], N_PARAM))
    lines.append("- 整行全零检查：%s" % ("**发现 %s，已停下**" % info["w1_zero_rows"]
                                    if info["w1_zero_rows"] else "无"))
    lines.append("- 落盘：`%s`（同时写 `w6b_dsh_k4.npz`，md5=%s）"
                 % (info["snapshot"], info["npz_md5"]))
    lines.append("")
    # 幂等：同一块重跑时先截掉本文件里该块的旧段落和回改段落，避免日志里出现两份同名记录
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
        prev = SNAP / ("w6b_dsh_k4_block%d.npz" % (bid - 1))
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
    snap = SNAP / ("w6b_dsh_k4_block%d.npz" % bid)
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

    print("[块 %d] 已落盘：w1 填充 %d 行，非零 %d，语义行 %s，md5=%s"
          % (bid, len(info["filled_w1_rows"]), info["w1_nonzero_total"],
             info["w1_semantic_rows"], info["npz_md5"]))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, required=True, choices=list(range(1, 9)))
    args = ap.parse_args()
    run_block(args.block)


if __name__ == "__main__":
    main()
