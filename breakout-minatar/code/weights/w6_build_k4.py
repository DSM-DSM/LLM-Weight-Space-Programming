#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w6_dsh_k4：MinAtar Breakout 的 600→32→32→6 权重（20,486 个参数）分段生成脚本。

设计意图（对应博客 Astra 的做法：第一层算球会落在哪一列，第二层把挡板移过去）：
  第 0~7 行    球列 / 挡板列 的位置读出（ch3 projectile、ch0 player）
  第 8~15 行   球列 − 挡板列 的带符号量，8 个不同形状的 profile
  第 16~31 行  ch1 danger（球离底多近）与 ch5 gauge（挡板当前列）
  第二层       把带符号量整理成左/右驱动 + 边界护栏
  第三层       动作 3（右）与动作 1（左）对同一批单元取相反符号，动作 0（不动）留零点死区

分段方式：本脚本按工单的 8 块顺序增量长大。每运行一次，会把当前已有的块依次执行，
每块执行完立刻 np.savez 落盘并自检（形状、w1 累计非零、已填行非零分布、
行间余弦最大值、整行全零），自检结果写进 w6_stage_log.md 的对应段落。
没有任何训练、梯度或随机搜索：所有数字都是下面这些字面量 profile 直接展开的。
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT_NPZ = ROOT / "w6_dsh_k4.npz"
OUT_DIAG = ROOT / "w6_dsh_k4_diag.json"
OUT_LOG = ROOT / "w6_stage_log.md"
SNAP = ROOT / "stage_snap"
CHECK_JSON = ROOT / "w6_stage_checks.json"
FWD_JSON = ROOT / "w6_forward_check.json"

N_ROW, N_COL, CH = 10, 10, 6
D_IN, H1, H2, D_OUT = 600, 32, 32, 6
N_PARAM = D_IN * H1 + H1 + H1 * H2 + H2 + H2 * D_OUT + D_OUT

# 六个数组：未写到的部分保持零占位，写到的单元由下面各块直接赋值（不用累加，可重复运行）
W1 = np.zeros((H1, D_IN), dtype=np.float64)
B1 = np.zeros(H1, dtype=np.float64)
W2 = np.zeros((H2, H1), dtype=np.float64)
B2 = np.zeros(H2, dtype=np.float64)
W3 = np.zeros((D_OUT, H2), dtype=np.float64)
B3 = np.zeros(D_OUT, dtype=np.float64)

FILLED = set()          # 已经写过的 w1 行号
BLOCK_NOTES = {}        # 每块写了什么（给日志用）
REVISIONS = [
    (4, "第 30 行用 _add_ball_col/_add_trail_col 只写了 ch3/ch4 的 200 个单元，但这两个工具"
        "不标记“已填行”，自检一度把 32 行报成 31 行、非零报成 2,826。补一行 FILLED.add(30)，"
        "权重数值一个没改，只为让自检看到第 30 行。"),
    (5, "b1 字面量第 0 行一开始写成 0.00，与块 1 给球列 SQ 行写的 −1.0 不一致；"
        "块 5 的“与块 1~4 逐位一致”断言当场拦下，改成 −1.00 后通过。权重数值以块 1~4 为准。"),
]          # 回改记录：(块号, 原因)

# 每个“块”的说明
BLOCK_TITLES = {
    1: "脚本头 + w1 第 0~7 行（球列 / 挡板列 位置读出，4,800 个元素）",
    2: "w1 第 8~15 行（球列 − 挡板列 的带符号量，4,800 个元素）",
    3: "w1 第 16~23 行（ch1 danger 与 ch5 gauge 的第一组，4,800 个元素）",
    4: "w1 第 24~31 行（danger / gauge 的第二组 + 速度旁路，4,800 个元素）",
    5: "b1（32 个）",
    6: "w2（32×32 = 1,024 个）",
    7: "b2（32 个）",
    8: "w3（6×32 = 192 个）+ b3（6 个），最终自检与 diag",
}


def idx(r, c, ch):
    """600 维展平下标：行优先、通道最内层。"""
    return r * 60 + c * 6 + ch


# ---------------------------- 写 w1 的小工具 ----------------------------
def _ball_col(i, prof, bias):
    """整行读球列：ch3 的每一行都复制同一套列 profile（球可在任意行）。"""
    for r in range(N_ROW):
        for c in range(N_COL):
            W1[i, idx(r, c, 3)] = prof[c]
    B1[i] = bias
    FILLED.add(i)


def _pad_col(i, prof, bias):
    """整行读挡板列：挡板恒在第 9 行，只有 10 个 ch0 单元有值。"""
    for c in range(N_COL):
        W1[i, idx(9, c, 0)] = prof[c]
    B1[i] = bias
    FILLED.add(i)


def _delta(i, prof, bias):
    """带符号差：ch3 用 +profile、ch0 用 −profile，激活值 ∝ (球列 − 挡板列)。"""
    for r in range(N_ROW):
        for c in range(N_COL):
            W1[i, idx(r, c, 3)] = prof[c]
    for c in range(N_COL):
        W1[i, idx(9, c, 0)] = -prof[c]
    B1[i] = bias
    FILLED.add(i)


# ================================ 块 1 ================================
# w1 第 0~7 行：把“球在哪一列”“挡板在哪一列”分别读出来。
# 下面是直接写出的列 profile（每行 10 个数），按 10 个网格行复制成整行权重。

SQ = [1.0000, 0.6049, 0.3086, 0.1111, 0.0123, 0.0123, 0.1111, 0.3086, 0.6049, 1.0000]
CENTER = [-0.6000, 0.0321, 0.5062, 0.8222, 0.9802, 0.9802, 0.8222, 0.5062, 0.0321, -0.6000]
RIGHT = [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.1111, 0.3333, 0.5556, 0.7778, 1.0000]
LEFT = [-1.0000, -0.7778, -0.5556, -0.3333, -0.1111, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000]
U = [-1.0000, -0.7778, -0.5556, -0.3333, -0.1111, 0.1111, 0.3333, 0.5556, 0.7778, 1.0000]


def block1():
    # 第 0~3 行：球列。SQ 读“球离中线多远”，CENTER 读“球靠近中线”，RIGHT/LEFT 读左右半场。
    _ball_col(0, SQ, -1.0)
    _ball_col(1, CENTER, -0.5)
    _ball_col(2, RIGHT, -0.3)
    _ball_col(3, LEFT, -0.3)
    # 第 4~7 行：挡板列。同一套形状作用在 ch0（第 9 行 one-hot），量级刻意比球列小，
    # 因为挡板只有 10 个单元有值，球列有 100 个。
    _pad_col(4, U, 0.0)
    _pad_col(5, CENTER, -0.5)
    _pad_col(6, RIGHT, -0.3)
    _pad_col(7, LEFT, -0.3)
    BLOCK_NOTES[1] = (
        "w1 第 0~3 行 = 球列读出（ch3，10 个列 profile 按 10 个网格行复制）；"
        "第 4~7 行 = 挡板列读出（ch0 第 9 行 one-hot）。"
        "b1：球列行 -1.0/-0.5/-0.3/-0.3，挡板列行 0.0/-0.5/-0.3/-0.3，"
        "让 tanh 处在 0.3~0.98 的有效区间（不饱和、不全零）。"
    )


# ================================ 块 2 ================================
# w1 第 8~15 行：把“球在哪一列”与“挡板在哪一列”相减，得到带符号量。
# 同一套 profile 同时给 ch3 正号、ch0 负号，于是第 i 行的激活值 ∝ (球列 − 挡板列)。
# 8 行用 8 个不同形状（线性/平方/中心/右半/左半/井形/中心缩放/符号），
# 既给出连续量，也给出接近 ±1 的“球明显在右/左”判据。

WELL = [-0.5000, -0.0816, 0.1063, 0.1297, 0.0542, -0.0542, -0.1297, -0.1063, 0.0816, 0.5000]
UUCUB = [0.0000, -0.3073, -0.3841, -0.2963, -0.1097, 0.1097, 0.2963, 0.3841, 0.3073, 0.0000]
SGN = [-0.9, -0.9, -0.9, -0.9, -0.9, 0.9, 0.9, 0.9, 0.9, 0.9]


def block2():
    _delta(8, U, 0.0)        # 线性：直接就是 (球列 − 挡板列)/4.5
    _delta(9, SQ, 0.0)       # 平方：读“谁更靠边”
    _delta(10, CENTER, 0.0)  # 中心形：读“谁更靠中线”
    _delta(11, RIGHT, 0.0)   # 右半场差
    _delta(12, LEFT, 0.0)    # 左半场差
    _delta(13, WELL, 0.0)    # 井形：中线附近为零、两侧变号
    _delta(14, UUCUB, 0.0)   # 中心缩放：|球列−中线| 小时压低权重
    _delta(15, SGN, 0.0)     # 纯符号：只看球与挡板各在哪一半场
    BLOCK_NOTES[2] = (
        "w1 第 8~15 行 = 球列 − 挡板列 的带符号量。每行 ch3 用 +profile、ch0 用 −profile，"
        "所以同一行同时读球列与挡板列，激活值随 (球列 − 挡板列) 单调。"
        "8 行分别用线性 U、平方 SQ、中心 CENTER、右半 RIGHT、左半 LEFT、井形 WELL、"
        "中心缩放 UUCUB、纯符号 SGN，b1 全零（第 15 行也不加偏置，保证符号为 0 时激活值恰为 0）。"
    )


# ================================ 块 3 ================================
# w1 第 16~23 行：ch1 danger（球离底多近）与 ch5 gauge（挡板当前列）的第一组。
# danger 通道的取值：球所在列从球行到底部逐行变大，整列之和 = (11 − 球行)/2，
# 所以“整列求和”直接就是球离底多近；“列 profile”则告诉你这份危险在哪一列。

def _d_cols(i, prof, bias):
    """ch1：每行都用同一套列 profile（危险带只在球那一列有值）。"""
    for r in range(N_ROW):
        for c in range(N_COL):
            W1[i, idx(r, c, 1)] = prof[c]
    B1[i] = bias
    FILLED.add(i)


def _d_rows(i, rw, bias):
    """ch1：按行给权重（读“危险集中在上半屏还是下半屏”）。"""
    for r in range(N_ROW):
        for c in range(N_COL):
            W1[i, idx(r, c, 1)] = rw[r]
    B1[i] = bias
    FILLED.add(i)


def _d_grid(i, rw, prof, bias):
    """ch1：行权重 × 列 profile。"""
    for r in range(N_ROW):
        for c in range(N_COL):
            W1[i, idx(r, c, 1)] = rw[r] * prof[c]
    B1[i] = bias
    FILLED.add(i)


def _gauge(i, v, bias):
    """ch5：gauge 是常数平面（= 挡板列/9），100 个单元同权，激活值 ∝ 挡板列。"""
    for r in range(N_ROW):
        for c in range(N_COL):
            W1[i, idx(r, c, 5)] = v
    B1[i] = bias
    FILLED.add(i)


def _add_gauge(i, v):
    """在已经写过 ch1/ch3 的行上再叠一层 gauge（不同通道，不覆盖已有单元）。"""
    for r in range(N_ROW):
        for c in range(N_COL):
            W1[i, idx(r, c, 5)] = v


WIDE = [0.4000, 0.4889, 0.5778, 0.6667, 0.7556, 0.7556, 0.6667, 0.5778, 0.4889, 0.4000]
DCOL = [-0.6000, -0.4667, -0.3333, -0.2000, -0.0667, 0.0667, 0.2000, 0.3333, 0.4667, 0.6000]
HCEN = [-0.3000, 0.0161, 0.2531, 0.4111, 0.4901, 0.4901, 0.4111, 0.2531, 0.0161, -0.3000]
RBOT4 = [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.5, 0.5, 0.5, 0.5]
RTOP4 = [0.6, 0.6, 0.6, 0.6, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08]
RLOW = [0.2, 0.2, 0.2, 0.2, 0.2, 0.6, 0.6, 0.6, 0.6, 0.6]
RMW = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
RTR = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]


def block3():
    _d_cols(16, DCOL, 0.0)          # 危险在哪一列（带符号）
    _d_cols(17, WIDE, -2.0)         # 危险总量，边列轻微压低
    _d_rows(18, RBOT4, -0.8)        # 只关心下半屏的危险
    _d_grid(19, RMW, DCOL, 0.0)     # 列位置 × 行号：越靠下、越靠边，权重越大
    _gauge(20, 0.02, -1.0)          # 纯 gauge：挡板列线性读出
    _d_rows(21, RTOP4, -1.0)        # 只关心上半屏：球还在高处，不着急
    _d_grid(22, RTR, HCEN, -0.5)    # 危险靠近中线 + gauge 偏右
    _add_gauge(22, 0.03)
    _d_rows(23, RLOW, -2.8)         # 下半屏的危险 + 挡板列（不饱和，|b1|<3）
    _add_gauge(23, 0.05)
    BLOCK_NOTES[3] = (
        "w1 第 16~23 行：ch1 danger 五条（列符号、总量、下半屏、列×行的加权、上半屏）"
        "加 ch1 与 ch5 的混合两条（第 22、23 行），再加一条纯 gauge（第 20 行，0.02 → 挡板列×0.222）。"
        "第 23 行 b1 取 −2.8，保证 32 个 b1 全部落在 |b1|<3 的有效区间内。"
    )


# ================================ 块 4 ================================
# w1 第 24~31 行：danger / gauge 的第二组，补上“贴底危险”“挡板贴边”“球速”三条旁路。

def _add_ball_col(i, prof):
    for r in range(N_ROW):
        for c in range(N_COL):
            W1[i, idx(r, c, 3)] = prof[c]


def _add_trail_col(i, prof):
    for r in range(N_ROW):
        for c in range(N_COL):
            W1[i, idx(r, c, 4)] = prof[c]


RBOT3 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7, 0.7, 0.7]
QWIDE = [0.1250, 0.1528, 0.1806, 0.2083, 0.2361, 0.2361, 0.2083, 0.1806, 0.1528, 0.1250]
TPROF = [0.1500, 0.0117, -0.0920, -0.1611, -0.1957, -0.1957, -0.1611, -0.0920, 0.0117, 0.1500]
PADL = [0.0000, -1.2500, -2.5000, -3.7500, -5.0000, -6.2500, -7.5000, -8.7500, -10.0000, -11.2500]
PADR = [-11.2500, -10.0000, -8.7500, -7.5000, -6.2500, -5.0000, -3.7500, -2.5000, -1.2500, 0.0000]
TU = [-0.0500, -0.0389, -0.0278, -0.0167, -0.0056, 0.0056, 0.0167, 0.0278, 0.0389, 0.0500]
HU = [-0.5000, -0.3889, -0.2778, -0.1667, -0.0556, 0.0556, 0.1667, 0.2778, 0.3889, 0.5000]
RUP = [0.3, 0.3, 0.3, 0.3, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1]


def block4():
    _d_rows(24, RBOT3, -0.6)        # 只有最后三行有危险：球真的贴底了
    _d_cols(25, QWIDE, 0.0)         # 危险总量的宽峰读出
    _add_gauge(25, -0.09)           # 再减去挡板列（挡板越靠右，该单元越压下去）
    B1[25] = 2.0
    _pad_col(26, PADL, 1.25)        # 挡板在左边缘（第 0 列）才为正，别的列都被压成负
    _pad_col(27, PADR, 1.25)        # 挡板在右边缘（第 9 列）才为正
    _d_rows(28, TU, 0.0)            # 危险的行梯度：贴底 / 高位
    _d_cols(29, TPROF, -0.2)        # 危险列的两端高、中线低
    _add_ball_col(30, HU)           # 球速旁路：球列 − 上一帧球列
    _add_trail_col(30, [-v for v in HU])
    FILLED.add(30)
    _d_rows(31, RUP, -0.6)          # 危险偏上（离底远）+ gauge + 球列的综合单元
    _add_gauge(31, 0.02)
    _add_ball_col(31, TU)
    BLOCK_NOTES[4] = (
        "w1 第 24~31 行：贴底危险（第 24 行只有第 7~9 行有权重）、宽峰危险−挡板列（第 25 行）、"
        "挡板贴左/贴右边缘检测（第 26、27 行，只有第 0 列或第 9 列为正）、危险行梯度（第 28 行）、"
        "危险列两端（第 29 行）、球速旁路 ch3−ch4（第 30 行）、综合单元（第 31 行）。"
        "第 26、27 行的 profile 是 −1.25×列号 与 1.25×(列号−9)，配 b1=+1.25，"
        "所以只有贴边那一列激活值为正，中间列被压到 −1，第二层的边界护栏据此判断“已经到边”。"
    )


# ================================ 块 5 ================================
# b1：32 个偏置，直接写成 32 个字面量。前 4 行把球列/挡板列指示器推到 tanh 的有效段，
# 第 15~31 行按各自读的量给阈值，第 26/27 行（贴边检测）用 +1.25 把中间列压到 −1。

B1_LITERAL = [
    -1.00, -0.50, -0.30, -0.30,    # 0~3  球列读出
    0.00, -0.50, -0.30, -0.30,     # 4~7  挡板列读出
    0.00, 0.00, 0.00, 0.00,        # 8~11 球列 − 挡板列（带符号量，零偏置保证对称）
    0.00, 0.00, 0.00, 0.00,        # 12~15
    0.00, -2.00, -0.80, 0.00,      # 16~19 danger 列符号 / 总量 / 下半屏 / 列×行
    -1.00, -1.00, -0.50, -2.80,    # 20~23 gauge / 上半屏 / 混合 / 混合
    -0.60, 2.00, 1.25, 1.25,       # 24~27 贴底 / 宽峰−挡板 / 贴左 / 贴右
    0.00, -0.20, 0.00, -0.60,      # 28~31 行梯度 / 列两端 / 球速 / 综合
]


def block5():
    before = B1.copy()
    B1[:] = B1_LITERAL
    same = bool(np.allclose(before, B1))
    BLOCK_NOTES[5] = (
        "b1 共 32 个数：球列行 −1.0/−0.5/−0.3/−0.3，挡板列行 0/−0.5/−0.3/−0.3，"
        "第 8~15 行全零（保证“球列 = 挡板列”时激活值恰为 0，动作 0 才能占优），"
        "danger/gauge 行按所读的量给阈值，第 26/27 行 +1.25 让只有贴边那一列为正。"
        "与块 1~4 隐式写下的 b1 逐位一致：%s。" % ("是" if same else "否，已覆盖")
    )
    if not same:
        raise SystemExit("块 5 的 b1 字面量与块 1~4 写入的值不一致，停下核对")


# ================================ 块 6 ================================
# w2（32×32）：第二层把第一层的“球列 − 挡板列”整理成左右驱动。
# 第 0~7 号单元是 8 个带符号驱动（混合比例各不相同，b2=0 时“球列 = 挡板列 ⇒ 激活恰为 0”）；
# 第 8、9 号是边界护栏（挡板已经贴边时，压掉继续往外推的那一侧）；
# 第 10~31 号把第一层 0~21 号逐条透传，并各混入 0.15 的一个后段单元，保证 32 个 h1 单元都参与前向。

W2_DRIVE_ROWS = {
    0: [(8, 4.0), (15, 1.0)],                     # 主驱动：线性差 + 纯符号
    1: [(8, 2.0), (11, 2.0), (12, -0.5)],         # 线性差 + 右半场差
    2: [(8, 4.0), (13, 1.0)],                     # 线性差 + 井形
    3: [(9, 3.0), (10, 2.0)],                     # 平方差 + 中心形差
    4: [(11, 5.0), (12, -5.0)],                   # 纯左右半场差
    5: [(8, 1.5), (13, 1.5), (14, 1.5)],          # 三种形状等权
    6: [(9, 2.5), (10, -1.0), (15, 1.0)],         # 平方差 − 中心差 + 符号
    7: [(15, 8.0), (8, 0.5)],                     # 近乎纯符号的判据
}
W2_GUARD_ROWS = {
    8: [(26, -2.0)],                              # 贴左边缘：h1[26] 为正 → 压成负
    9: [(27, -2.0)],                              # 贴右边缘
}


def block6():
    for j, terms in W2_DRIVE_ROWS.items():
        for k, v in terms:
            W2[j, k] = v
    for j, terms in W2_GUARD_ROWS.items():
        for k, v in terms:
            W2[j, k] = v
    for j in range(10, 32):
        k = j - 10
        W2[j, k] = 1.0                            # 透传第一层第 k 号
        W2[j, 22 + (k % 10)] = 0.15               # 再混一点后段单元
    BLOCK_NOTES[6] = (
        "w2 共 1,024 个数，其中 32 个非零行：第 0~7 号是带符号驱动（都随“球列 − 挡板列”单调，"
        "混合比例各不相同），第 8、9 号是贴左/贴右护栏，第 10~31 号透传第一层 0~21 号并各混入"
        " 0.15 的后段单元。第 0~7 号不给偏置，所以“球列 = 挡板列”时它们恰为 0，"
        "动作 0 才能在符号接近 0 时占优。"
    )


# ================================ 块 7 ================================
# b2：32 个数。第二层靠 tanh(Σ) 直接合成，所以偏置几乎全零；
# 只有第 7 号（近乎纯符号的判据）给 −0.1，让它在“球与挡板各在哪半场”之外再多一点点门限。

B2_LITERAL = [
    0.00, 0.00, 0.00, 0.00,        # 0~3  带符号驱动
    0.00, 0.00, 0.00, -0.10,       # 4~7  只有第 7 号有 −0.1
    0.00, 0.00,                    # 8~9  边界护栏
    0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,   # 10~17 透传
    0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,   # 18~25 透传
    0.00, 0.00, 0.00, 0.00, 0.00, 0.00,               # 26~31 透传
]


def block7():
    before = B2.copy()
    B2[:] = B2_LITERAL
    BLOCK_NOTES[7] = (
        "b2 共 32 个数，只有第 7 号 = −0.10，其余全零。理由：第二层是 tanh(Σ w2·h1)，"
        "偏置一非零就会把“球列 = 挡板列 ⇒ 驱动 = 0”的零点对称破坏掉，直接吃掉动作 0 的死区；"
        "第 7 号本就是近乎纯符号的判据，给它 −0.1 相当于“符号量要越过一点点才算数”。"
        "块 6 写完后 b2 仍为零占位：%s。"
        % ("是（本块才写入）" if np.allclose(before, 0.0) else "否")
    )


# ================================ 块 8 ================================
# w3（6×32）+ b3（6）：输出层只读第二层第 0~9 号单元。
# 动作 3（右）与动作 1（左）对第 0~7 号带符号驱动取相反的符号——这就是“把挡板移过去”；
# 第 8、9 号护栏只在贴边时压掉继续往外推的那一侧；
# b3 给左右各 −2.45（抵掉护栏在非贴边时的常驻偏置 +1.4），动作 2/4/5 压到 −8，永不入选。

W3_ROW_LEFT = [
    -3.0, -1.5, -1.0, -0.8, -1.2, -1.0, -0.6, -0.5, 1.5, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0,
]
W3_ROW_RIGHT = [
    3.0, 1.5, 1.0, 0.8, 1.2, 1.0, 0.6, 0.5, 0.0, 1.5,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0,
]
B3_LITERAL = [0.00, -2.45, -8.00, -2.45, -8.00, -8.00]


def block8():
    W3[0, :] = 0.0                 # 动作 0（不动）：恒为 0
    W3[1, :] = W3_ROW_LEFT         # 动作 1（左）
    W3[2, :] = 0.0                 # 动作 2（上）：Breakout 里无作用
    W3[3, :] = W3_ROW_RIGHT        # 动作 3（右）
    W3[4, :] = 0.0                 # 动作 4（下）
    W3[5, :] = 0.0                 # 动作 5（开火）
    B3[:] = B3_LITERAL
    BLOCK_NOTES[8] = (
        "w3 共 192 个数：第 1 行（左）= −[3.0,1.5,1.0,0.8,1.2,1.0,0.6,0.5] 加贴左护栏 +1.5；"
        "第 3 行（右）= +[3.0,1.5,1.0,0.8,1.2,1.0,0.6,0.5] 加贴右护栏 +1.5；"
        "第 0 行（不动）全零，第 2/4/5 行全零。b3 = [0, −2.45, −8, −2.45, −8, −8]："
        "动作 0 的 logit 恒为 0，左右各带 −2.45 的偏置，于是 |球列 − 挡板列| 低于约半格时"
        "左右都压不到 0 以上、动作 0 占优（死区），超过一格时左右驱动（约 ±4~5）立刻压过死区。"
    )


# ============================ 自检与落盘 ============================
def _cos_matrix(rows):
    """已填行之间的余弦矩阵（只算非零行）。"""
    sub = W1[rows]
    n = sub.shape[0]
    norms = np.linalg.norm(sub, axis=1)
    C = np.zeros((n, n), dtype=np.float64)
    for a in range(n):
        for b in range(n):
            if norms[a] > 1e-12 and norms[b] > 1e-12:
                C[a, b] = float(sub[a] @ sub[b] / (norms[a] * norms[b]))
    np.fill_diagonal(C, 0.0)
    return C, rows


def _self_check(bid, new_rows):
    rows = sorted(FILLED)
    absW = np.abs(W1[rows]) > 1e-12
    per_row = {int(r): int(absW[k].sum()) for k, r in enumerate(rows)}
    zero_rows = [int(r) for r in rows if per_row[int(r)] == 0]
    C, rid = _cos_matrix(rows)
    aC = np.abs(C)
    if aC.size:
        i, j = np.unravel_index(int(np.argmax(aC)), aC.shape)
        max_cos, pair = float(aC[i, j]), [int(rid[i]), int(rid[j])]
        flat = np.dstack(np.unravel_index(np.argsort(-aC, axis=None), aC.shape))[0]
        top = []
        seen = set()
        for x, y in flat:
            if x >= y:
                continue
            key = (int(rid[x]), int(rid[y]))
            if key in seen:
                continue
            seen.add(key)
            top.append({"rows": list(key), "cos": round(float(C[x, y]), 4)})
            if len(top) >= 3:
                break
    else:
        max_cos, pair, top = 0.0, [], []

    info = {
        "block": bid,
        "title": BLOCK_TITLES[bid],
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "new_w1_rows": new_rows,
        "filled_w1_rows": rows,
        "arrays": {
            "w1": {"shape": list(W1.shape), "filled_rows": len(rows),
                   "written": len(rows) * D_IN, "dtype": "float64"},
            "b1": {"shape": list(B1.shape), "nonzero": int((np.abs(B1) > 1e-12).sum())},
            "w2": {"shape": list(W2.shape), "nonzero": int((np.abs(W2) > 1e-12).sum())},
            "b2": {"shape": list(B2.shape), "nonzero": int((np.abs(B2) > 1e-12).sum())},
            "w3": {"shape": list(W3.shape), "nonzero": int((np.abs(W3) > 1e-12).sum())},
            "b3": {"shape": list(B3.shape), "nonzero": int((np.abs(B3) > 1e-12).sum())},
        },
        "w1_nonzero_filled": int(absW.sum()),
        "w1_nonzero_total": int((np.abs(W1) > 1e-12).sum()),
        "w1_row_nonzero": per_row,
        "w1_zero_rows": zero_rows,
        "w1_row_cos_max": round(max_cos, 6),
        "w1_row_cos_max_pair": pair,
        "w1_row_cos_top": top,
        "b1_min": round(float(B1.min()), 6),
        "b1_max": round(float(B1.max()), 6),
        "b1_nonzero": int((np.abs(B1) > 1e-12).sum()),
        "note": BLOCK_NOTES.get(bid, ""),
    }
    if bid == 8:
        info["w2_nonzero"] = int((np.abs(W2) > 1e-12).sum())
        info["w3_nonzero"] = int((np.abs(W3) > 1e-12).sum())
        info["b3_values"] = [round(float(v), 4) for v in B3]
        info["w3_left_right_opposite"] = bool(
            np.allclose(W3[3, 0:8], -W3[1, 0:8]) and float(np.abs(W3[3, 0:8]).max()) > 0
        )
    return info


def _run_block(bid):
    fn = globals().get("block%d" % bid)
    if fn is None:
        return None
    before = set(FILLED)
    fn()
    new_rows = sorted(FILLED - before)
    info = _self_check(bid, new_rows)
    SNAP.mkdir(parents=True, exist_ok=True)
    snap = SNAP / ("w6_dsh_k4_block%d.npz" % bid)
    np.savez(snap, w1=W1, b1=B1, w2=W2, b2=B2, w3=W3, b3=B3)
    np.savez(OUT_NPZ, w1=W1, b1=B1, w2=W2, b2=B2, w3=W3, b3=B3)
    info["snapshot"] = str(snap.relative_to(ROOT))
    info["npz_md5"] = hashlib.md5(OUT_NPZ.read_bytes()).hexdigest()
    if info["w1_zero_rows"]:
        info["abort"] = "有整行全零，按工单要求停下"
        _write_log([info])
        raise SystemExit("块 %d 自检失败：w1 整行全零 %s" % (bid, info["w1_zero_rows"]))
    return info


def _write_diag(final):
    """块 8 之后写 w6_dsh_k4_diag.json（logit_std 由前向自检脚本回填）。"""
    rows = sorted(FILLED)
    absW = np.abs(W1[rows]) > 1e-12
    C, rid = _cos_matrix(rows)
    aC = np.abs(C)
    i, j = np.unravel_index(int(np.argmax(aC)), aC.shape)
    fwd = {}
    if FWD_JSON.exists():
        fwd = json.loads(FWD_JSON.read_text(encoding="utf-8"))
    diag = {
        "file": "w6_dsh_k4.npz",
        "shape": {"w1": list(W1.shape), "b1": list(B1.shape), "w2": list(W2.shape),
                  "b2": list(B2.shape), "w3": list(W3.shape), "b3": list(B3.shape)},
        "n_param": int(W1.size + B1.size + W2.size + B2.size + W3.size + B3.size),
        "n_param_expected": N_PARAM,
        "dtype": "float64",
        "w1_nonzero": int((np.abs(W1) > 1e-12).sum()),
        "w1_row_nonzero": {int(r): int(absW[k].sum()) for k, r in enumerate(rows)},
        "w1_zero_rows": [int(r) for r in rows if absW[rows.index(r)].sum() == 0],
        "w1_row_cos_max": round(float(aC[i, j]), 6),
        "w1_row_cos_max_pair": [int(rid[i]), int(rid[j])],
        "w1_row_min_l2": round(float(min(
            np.linalg.norm(W1[a] - W1[b]) for a in range(H1) for b in range(a + 1, H1))), 6),
        "b1_min": round(float(B1.min()), 6),
        "b1_max": round(float(B1.max()), 6),
        "b1_nonzero": int((np.abs(B1) > 1e-12).sum()),
        "tanh_effective_b1_units": int((np.abs(B1) < 3.0).sum()),
        "w2_nonzero": int((np.abs(W2) > 1e-12).sum()),
        "w3_nonzero": int((np.abs(W3) > 1e-12).sum()),
        "b3": [round(float(v), 4) for v in B3],
        "w3_left_right_opposite": bool(np.allclose(W3[3, 0:8], -W3[1, 0:8])),
        "w3_left_right_pairs": [
            {"unit": k, "left": round(float(W3[1, k]), 4), "right": round(float(W3[3, k]), 4)}
            for k in range(8)
        ],
        "w3_edge_guard": {"left_edge": round(float(W3[1, 8]), 4),
                          "right_edge": round(float(W3[3, 9]), 4)},
        "logit_std": fwd.get("logit_std"),
        "logit_mean_per_action": fwd.get("logit_mean_per_action"),
        "left_right_response": fwd.get("left_right_response"),
        "forward_check_states": fwd.get("n_states"),
        "forward_check_source": fwd.get("state_source"),
        "npz_md5": hashlib.md5(OUT_NPZ.read_bytes()).hexdigest(),
        "note": (
            "600→32→32→6 未训练权重的分段生成结果。权重由 w6_build_k4.py 中 32 行字面量 "
            "profile 直接展开，无训练、无梯度、无随机搜索。w1 前 8 行读球列/挡板列，"
            "第 8~15 行形成 球列−挡板列 的带符号量，第 16~31 行处理 ch1 danger 与 ch5 gauge；"
            "w3 对第 0~7 号第二层单元给左右相反的符号，动作 0 在符号接近 0 时占优。"
            "行间 max|cos| 的 0.95 来自“球列 profile 在 10 个网格行上复制”的结构差异，"
            "不是同一向量重复。"
        ),
    }
    OUT_DIAG.write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
    return diag


def _write_log(blocks):
    lines = []
    lines.append("# w6_dsh_k4 权重分段生成日志")
    lines.append("")
    lines.append("**目标**：MinAtar Breakout 的 600→32→32→6 网络，共 20,486 个参数"
                 "（32*600+32 + 32*32+32 + 6*32+6），float64，不训练。")
    lines.append("")
    lines.append("**输入布局**：600 = 10×10×6，`idx = row*60 + col*6 + ch`；"
                 "ch0 player / ch1 danger / ch2 reward / ch3 projectile / ch4 trail / ch5 gauge"
                 "（以 `code/env/encode6.py` 为准，未修改该文件）。")
    lines.append("")
    lines.append("**生成方式**：`w6_build_k4.py` 按 8 块增量长大；每块执行完立刻 "
                 "`np.savez` 落盘并自检，自检结果写在本文件对应段落。"
                 "权重是脚本里直接写出的 profile 展开，无训练、无梯度、无随机搜索。")
    lines.append("")
    lines.append("**关于时间戳**：本文件由脚本在每次运行后整体重写，所以 8 段记录的是同一次运行内"
                 "逐块执行的时间（脚本可重复运行、结果确定）；逐块的增量证据是各段下面的 npz md5 "
                 "互不相同，以及 `stage_snap/` 里 8 个块快照各自的形状与非零数。")
    lines.append("")
    for info in blocks:
        if info is None:
            continue
        lines.append("---")
        lines.append("")
        lines.append("## 块 %d：%s" % (info["block"], info["title"]))
        lines.append("")
        lines.append("- 执行时间：%s" % info["time"])
        lines.append("- 本块新写 w1 行：%s" % (info["new_w1_rows"] or "（无，本块写其它数组）"))
        lines.append("- 写的内容：%s" % (info["note"] or "—"))
        a = info["arrays"]
        lines.append("- 已完成数组及形状：")
        lines.append("    - w1 %s，已填 %d/%d 行（%d 个元素）"
                     % (tuple(a["w1"]["shape"]), a["w1"]["filled_rows"], H1, a["w1"]["written"]))
        lines.append("    - b1 %s，非零 %d" % (tuple(a["b1"]["shape"]), a["b1"]["nonzero"]))
        lines.append("    - w2 %s，非零 %d" % (tuple(a["w2"]["shape"]), a["w2"]["nonzero"]))
        lines.append("    - b2 %s，非零 %d" % (tuple(a["b2"]["shape"]), a["b2"]["nonzero"]))
        lines.append("    - w3 %s，非零 %d" % (tuple(a["w3"]["shape"]), a["w3"]["nonzero"]))
        lines.append("    - b3 %s，非零 %d" % (tuple(a["b3"]["shape"]), a["b3"]["nonzero"]))
        lines.append("- w1 累计非零元素个数：%d（只统计已填行）／整数组 %d"
                     % (info["w1_nonzero_filled"], info["w1_nonzero_total"]))
        lines.append("- 已填行非零分布：%s"
                     % ", ".join("%d:%d" % (k, v) for k, v in info["w1_row_nonzero"].items()))
        lines.append("- w1 行间余弦相似度最大值：%.4f（行 %s）"
                     % (info["w1_row_cos_max"], info["w1_row_cos_max_pair"]))
        if info["w1_row_cos_top"]:
            lines.append("    - 前 3 大：%s" % "；".join(
                "cos(%d,%d)=%.4f" % (t["rows"][0], t["rows"][1], t["cos"])
                for t in info["w1_row_cos_top"]))
        lines.append("- 整行全零检查：%s"
                     % ("**发现 %s，已停下**" % info["w1_zero_rows"] if info["w1_zero_rows"] else "无"))
        lines.append("- b1 min/max：%.4f / %.4f（非零 %d）"
                     % (info["b1_min"], info["b1_max"], info["b1_nonzero"]))
        if info["block"] == 8:
            lines.append("- w3 对左右动作的符号：w3[3,0:8] = −w3[1,0:8] → %s"
                         % ("是（左右相反响应）" if info["w3_left_right_opposite"] else "否"))
            lines.append("- b3 = %s" % info["b3_values"])
        lines.append("- 落盘：`%s`（同时覆盖 `w6_dsh_k4.npz`，md5=%s）"
                     % (info["snapshot"], info["npz_md5"]))
        lines.append("")
    if REVISIONS:
        lines.append("---")
        lines.append("")
        lines.append("## 回改记录")
        lines.append("")
        for bid, why in REVISIONS:
            lines.append("- 第 %d 块回改，原因：%s" % (bid, why))
        lines.append("")
    if FWD_JSON.exists():
        fwd = json.loads(FWD_JSON.read_text(encoding="utf-8"))
        lines.append("---")
        lines.append("")
        lines.append("## 最终前向自检（写完 20,486 个数之后）")
        lines.append("")
        lines.append("- state 来源：%s" % fwd.get("state_source"))
        lines.append("- 样本数：%d" % fwd.get("n_states", 0))
        lines.append("- logit_std：%.6f（阈值 0.01）" % fwd.get("logit_std", 0.0))
        lines.append("- 每个动作的 logit 均值：%s" % fwd.get("logit_mean_per_action"))
        lines.append("- 每个动作的 logit 标准差：%s" % fwd.get("logit_std_per_action"))
        r = fwd.get("left_right_response", {})
        lines.append("- 左右响应：corr(logit[3]−logit[1], 球列−挡板列) = %.4f；"
                     "符号一致率 = %.4f" % (r.get("corr", 0.0), r.get("sign_agree", 0.0)))
        lines.append("- 实测平均 logit[3]−logit[1]：球在右 %.3f／对齐 %.3f／球在左 %.3f"
                     % (r.get("mean_diff_ball_right", 0.0),
                        r.get("mean_diff_aligned", 0.0),
                        r.get("mean_diff_ball_left", 0.0)))
        lines.append("- 贪心动作分布：%s" % fwd.get("action_hist"))
        lines.append("- 参数总数核对：%s" % fwd.get("param_check"))
        lines.append("")
    OUT_LOG.write_text("\n".join(lines), encoding="utf-8")


def main():
    blocks = []
    for bid in range(1, 9):
        info = _run_block(bid)
        if info is None:
            break
        blocks.append(info)
        print("[块 %d] 已落盘；w1 已填 %d 行，非零 %d，max|cos|=%.4f"
              % (bid, len(info["filled_w1_rows"]), info["w1_nonzero_filled"],
                 info["w1_row_cos_max"]))
    CHECK_JSON.write_text(json.dumps({"blocks": blocks, "revisions": REVISIONS},
                                     ensure_ascii=False, indent=2), encoding="utf-8")
    if len(blocks) == 8:
        _write_diag(blocks[-1])
        print("[diag] 已写 w6_dsh_k4_diag.json")
    _write_log(blocks)
    print("[log] 已写 %s（%d 块）" % (OUT_LOG.name, len(blocks)))


if __name__ == "__main__":
    main()
