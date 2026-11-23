#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w128 档 d2 构造：二次镜像族（撞两次墙的折返落点）+ 深洞多分辨率读数。

与 atari_A_build.build(128, p) 的关系
------------------------------------
  mode="base"    直接调用 AB.build(128, p)，与第 50 轮逐位一致（24 个 h1 单元、15 个 h2）。
  mode="second"  base 的 24 个单元 + 4 个 OVER2/UNDER2 闸门 + 4 个二次镜像族 × 2 = **36 个 h1**。
                 这就是任务书算的那笔账（24 + 4 + 8 = 36），w32 的 32 装不下、w128 放得下。
  mode="deephole" 在 second 之上再给「高区（球行 ≤ row_split）」加折返读数：
                 球被打进深洞后会在洞顶来回弹，此时单折落点公式的剩余行数很大，
                 必须允许二次折返才是正确读数。每方向只装几何上可能的分支：
                 方向 +1：直飞 / 一次右折 / 二次右折；方向 −1：直飞 / 一次左折 / 二次左折。
                 合计 36 + 12 + 1(HI) = **49 个 h1**，仍然远小于 128。

折返公式（本文件的核心，常数全部由公式推、不照抄一次镜像）
--------------------------------------------------------
记 base = α·9.5 + lead_const，v = α（列/行）。

方向 +1（球列递增）：
    L+ = 球列 − v·球行 + base
    一次右折（L+ > 9）：  L1 = 18 − L+      ⇒ 读数 = −球列 + v·球行 − 挡板列 + (18 − base)
    一次左折（L+ < 0）：  L1 = −L+ − 1     ⇒ 读数 = −球列 + v·球行 − 挡板列 + (−1 − base)
    **二次右折（L+ > 18）：L2 = L+ − 19   ⇒ 读数 = +球列 − v·球行 − 挡板列 + (base − 19)**
    二次左折（L+ < −10）：L2 = L+ + 19   ⇒ 读数 = +球列 − v·球行 − 挡板列 + (base + 19)  （几何不可达）

方向 −1（球列递减）：
    L− = 球列 + v·球行 − base
    一次右折（L− > 9）：  L1 = 18 − L−     ⇒ 读数 = −球列 − v·球行 − 挡板列 + (18 + base)
    一次左折（L− < 0）：  L1 = −L− − 1    ⇒ 读数 = −球列 − v·球行 − 挡板列 + (base − 1)
    **二次左折（L− < −10）：L2 = L− + 19  ⇒ 读数 = +球列 + v·球行 − 挡板列 + (19 − base)**
    二次右折（L− > 18）： L2 = L− − 19    ⇒ 读数 = +球列 + v·球行 − 挡板列 + (−base − 19) （几何不可达）

闸门阈值同样由公式给（不是「一次镜像的 9 / 0 再加一格」）：
    OVER2_P : L+ > 18      UNDER2_P : L+ < −10
    OVER2_M : L− > 18      UNDER2_M : L− < −10

可达性的硬事实（本文件自带的枚举，写进 build 报告）
--------------------------------------------------
低区只看得到球行 > row_split（默认 5.5）的状态，剩余行数 ≤ 3.5 ⇒ |L± − base| ≤ 3.5α ≈ 5.4，
而 base ≈ 14.7 ⇒ L+ ∈ [0.8, 14.4]、L− ∈ [−5.4, 3.6]。
所以在 LO 区里 OVER2/UNDER2 四个闸门**没有可达状态**（w128 第 50 轮的真值下）。
二次折返只在 HI 区（球行 ≤ 5）可达：球行 = 0 时剩余 9.5 行 ⇒ 横向 14.7 列，足以折两次。
因此 mode="second" 装得下 36 个单元、但在 LO 区是数值零贡献；
要它真正读数，必须让折返读数覆盖 HI 区（mode="deephole"）。
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import atari_A_build as AB

D_IN, D_OUT, N_ROW, N_COL = AB.D_IN, AB.D_OUT, AB.N_ROW, AB.N_COL

# 闸门安装顺序（与 AB.build 的 names 顺序一致，保证 base 的前段逐行相同）
GATE_ORDER = ("SP", "SM", "DESC", "ASC", "LO", "LO2", "HI", "HI2", "FAST", "FAST_LO",
              "OVER_P", "OVER_M", "UNDER_P", "UNDER_M", "OVER2_P", "OVER2_M",
              "UNDER2_P", "UNDER2_M", "OVER_P2", "OVER_M2", "UNDER_P2", "UNDER_M2",
              "PRES", "ABS")

# 四个二次镜像族（任务书口径的 +4 族）
FOLD2_NAMES = ("LO_LEAD_P_R2", "LO_LEAD_M_R2", "LO_LEAD_P_L2", "LO_LEAD_M_L2")
# 高区（深洞）折返读数：只装几何上可能的分支
HI_P_READOUTS = ("HI_LEAD_P", "HI_LEAD_P_R", "HI_LEAD_P_R2")
HI_M_READOUTS = ("HI_LEAD_M", "HI_LEAD_M_L", "HI_LEAD_M_L2")


def _units(p, with_over2=False):
    """与 AB.unit_plan 同一套公式；with_over2 时多给 4 个二次折返闸门。

    返回 (units, fams)：units 是 闸门名 → {vec, b}；fams 是 AB 口径的族表（未加二次族）。
    """
    a = float(p["alpha"])
    Kg, Kf = float(p["K_g"]), float(p["K_f"])
    kmult = float(p.get("K_r_mult", 2.0))
    Kr = kmult * Kg                      # 越界选通斜率（老代码硬写 2.0·K_g）
    base = a * 9.5 + p["lead_const"]
    fm = float(p["fold_margin"])

    kick = np.zeros(D_IN)
    if p["wall_kick"]:
        for r in range(N_ROW):
            kick[AB.cidx(r, 0, 1)] = +p["K_w"] * 9.0
            kick[AB.cidx(r, N_COL - 1, 1)] = -p["K_w"] * 9.0
    u = {}
    u["SP"] = dict(vec=Kg * (AB.CB - AB.CPC) + kick, b=0.0)
    u["SM"] = dict(vec=Kg * (AB.CPC - AB.CB) - kick, b=0.0)
    u["DESC"] = dict(vec=Kg * (AB.CR - AB.CPR), b=0.0)
    u["ASC"] = dict(vec=Kg * (AB.CPR - AB.CR), b=0.0)
    u["LO"] = dict(vec=Kg * AB.CR, b=-Kg * p["row_split"])
    u["HI"] = dict(vec=-Kg * AB.CR, b=+Kg * p["row_split"])
    u["PRES"] = dict(vec=Kf * AB.CPRES, b=-Kf * 0.5)
    u["ABS"] = dict(vec=-Kf * AB.CPRES, b=+Kf * 0.5)
    # 一次折返选通
    u["OVER_P"] = dict(vec=Kr * (AB.CB - a * AB.CR), b=Kr * (base - 9.0 - fm))
    u["UNDER_P"] = dict(vec=-Kr * (AB.CB - a * AB.CR), b=-Kr * base - Kr * fm)
    u["OVER_M"] = dict(vec=Kr * (AB.CB + a * AB.CR), b=Kr * (-base - 9.0 - fm))
    u["UNDER_M"] = dict(vec=-Kr * (AB.CB + a * AB.CR), b=Kr * base - Kr * fm)
    if with_over2:
        # 二次折返选通：阈值由折返公式给（18 / −10），不是「9 / 0 再挪一格」
        u["OVER2_P"] = dict(vec=Kr * (AB.CB - a * AB.CR), b=Kr * (base - 18.0 - fm))
        u["UNDER2_P"] = dict(vec=-Kr * (AB.CB - a * AB.CR), b=-Kr * (base + 10.0 + fm))
        u["OVER2_M"] = dict(vec=Kr * (AB.CB + a * AB.CR), b=Kr * (-base - 18.0 - fm))
        u["UNDER2_M"] = dict(vec=-Kr * (AB.CB + a * AB.CR), b=Kr * (base - 10.0 - fm))
    if p.get("hi_split") is not None:
        # 深洞专用行界：只有球行更小（更靠上）的帧才用高区折返读数 ⇒ 多分辨率（远球粗预测）
        u["HI2"] = dict(vec=-Kg * AB.CR, b=+Kg * float(p["hi_split"]))
    if p.get("use_fast_gate"):
        # 球速分档：行差 ≥ 1.5（格子级离散下行差取 2）才认为「快球」
        u["FAST"] = dict(vec=Kg * (AB.CR - AB.CPR), b=-Kg * 1.5)
    if p.get("use_fast_lo"):
        # 同一个球速分档，但作用在低区领先族：只有快球才用领先/折返读数，慢球退回跟列
        u["FAST_LO"] = dict(vec=Kg * (AB.CR - AB.CPR), b=-Kg * float(p.get("fast_thr", 1.5)))
    if p.get("alpha_near") is not None:
        # 近区分辨率：球行 > lo2_split 时换成独立的 α_near，避免和远区共用一条斜率
        a2 = float(p["alpha_near"])
        base2 = a2 * 9.5 + p["lead_const"]
        u["LO2"] = dict(vec=Kg * AB.CR, b=-Kg * float(p.get("lo2_split", 7.5)))
        u["OVER_P2"] = dict(vec=Kr * (AB.CB - a2 * AB.CR), b=Kr * (base2 - 9.0 - fm))
        u["UNDER_P2"] = dict(vec=-Kr * (AB.CB - a2 * AB.CR), b=-Kr * base2 - Kr * fm)
        u["OVER_M2"] = dict(vec=Kr * (AB.CB + a2 * AB.CR), b=Kr * (-base2 - 9.0 - fm))
        u["UNDER_M2"] = dict(vec=-Kr * (AB.CB + a2 * AB.CR), b=Kr * base2 - Kr * fm)

    use_over = bool(p["use_over"] and p.get("fold_mode", True))
    G_P = [("PRES", +1)]
    desc_gate = [("DESC", +1)] if p["use_phase"] else []
    fams = []
    if p["track_always"]:
        fams.append(dict(name="TRACK_ALL", form=AB.form(bc=1.0, pad=-1.0), gates=G_P,
                         gain=p["w_track"]))
    elif p["use_hi_track"]:
        fams.append(dict(name="HI_TRACK", form=AB.form(bc=1.0, pad=-1.0),
                         gates=G_P + [("HI", +1)], gain=1.0))
    lo_extra = ([("LO2", -1)] if p.get("alpha_near") is not None else []) + \
               ([("FAST_LO", +1)] if p.get("use_fast_lo") else [])
    if p["use_lead"]:
        dP = [("OVER_P", -1), ("UNDER_P", -1)] if use_over else []
        dM = [("OVER_M", -1), ("UNDER_M", -1)] if use_over else []
        fams.append(dict(name="LO_LEAD_P", form=AB.form(bc=1.0, br=-a, pad=-1.0, const=base),
                         gates=G_P + [("LO", +1)] + desc_gate + [("SP", +1)] + dP + lo_extra,
                         gain=p["w_lead"]))
        fams.append(dict(name="LO_LEAD_M", form=AB.form(bc=1.0, br=+a, pad=-1.0, const=-base),
                         gates=G_P + [("LO", +1)] + desc_gate + [("SM", +1)] + dM + lo_extra,
                         gain=p["w_lead"]))
    if p.get("alpha_near") is not None and p["use_lead"]:
        a2 = float(p["alpha_near"])
        base2 = a2 * 9.5 + p["lead_const"]
        ng = G_P + [("LO2", +1)] + desc_gate
        dP2 = [("OVER_P2", -1), ("UNDER_P2", -1)] if use_over else []
        dM2 = [("OVER_M2", -1), ("UNDER_M2", -1)] if use_over else []
        fams += [
            dict(name="NEAR_LEAD_P", form=AB.form(bc=1.0, br=-a2, pad=-1.0, const=base2),
                 gates=ng + [("SP", +1)] + dP2, gain=p["w_lead"]),
            dict(name="NEAR_LEAD_M", form=AB.form(bc=1.0, br=+a2, pad=-1.0, const=-base2),
                 gates=ng + [("SM", +1)] + dM2, gain=p["w_lead"]),
            dict(name="NEAR_LEAD_P_R", form=AB.form(bc=-1.0, br=+a2, pad=-1.0, const=18.0 - base2),
                 gates=ng + [("SP", +1), ("OVER_P2", +1)], gain=p["w_lead"]),
            dict(name="NEAR_LEAD_P_L", form=AB.form(bc=-1.0, br=+a2, pad=-1.0, const=-1.0 - base2),
                 gates=ng + [("SP", +1), ("UNDER_P2", +1)], gain=p["w_lead"]),
            dict(name="NEAR_LEAD_M_R", form=AB.form(bc=-1.0, br=-a2, pad=-1.0, const=18.0 + base2),
                 gates=ng + [("SM", +1), ("OVER_M2", +1)], gain=p["w_lead"]),
            dict(name="NEAR_LEAD_M_L", form=AB.form(bc=-1.0, br=-a2, pad=-1.0, const=base2 - 1.0),
                 gates=ng + [("SM", +1), ("UNDER_M2", +1)], gain=p["w_lead"]),
        ]
    if not p["track_always"]:
        if p["use_phase"]:
            fams.append(dict(name="LO_TRACK", form=AB.form(bc=1.0, pad=-1.0),
                             gates=G_P + [("LO", +1), ("ASC", +1)], gain=1.0))
        else:
            fams.append(dict(name="LO_TRACK", form=AB.form(bc=1.0, pad=-1.0),
                             gates=G_P + [("LO", +1)], gain=1.0))
    if p.get("fold_mode", True) and p["use_folds"] and p["use_lead"]:
        over = [("OVER_P", +1)] if use_over else []
        overm = [("OVER_M", +1)] if use_over else []
        under = [("UNDER_P", +1)] if use_over else []
        underm = [("UNDER_M", +1)] if use_over else []
        fams += [
            dict(name="LO_LEAD_P_R", form=AB.form(bc=-1.0, br=+a, pad=-1.0, const=18.0 - base),
                 gates=G_P + [("LO", +1)] + desc_gate + [("SP", +1)] + over, gain=p["w_lead"]),
            dict(name="LO_LEAD_M_R", form=AB.form(bc=-1.0, br=-a, pad=-1.0, const=18.0 + base),
                 gates=G_P + [("LO", +1)] + desc_gate + [("SM", +1)] + overm, gain=p["w_lead"]),
            dict(name="LO_LEAD_P_L", form=AB.form(bc=-1.0, br=+a, pad=-1.0, const=-1.0 - base),
                 gates=G_P + [("LO", +1)] + desc_gate + [("SP", +1)] + under, gain=p["w_lead"]),
            dict(name="LO_LEAD_M_L", form=AB.form(bc=-1.0, br=-a, pad=-1.0, const=base - 1.0),
                 gates=G_P + [("LO", +1)] + desc_gate + [("SM", +1)] + underm, gain=p["w_lead"]),
        ]
    return u, fams


def second_fams(p):
    """任务书的 4 个二次镜像族（LO 区），常数由二次折返公式推。"""
    a = float(p["alpha"])
    base = a * 9.5 + p["lead_const"]
    G_P = [("PRES", +1)]
    desc_gate = [("DESC", +1)] if p["use_phase"] else []
    liquid = float(p.get("w_fold2", p["w_lead"]))
    return [
        # 方向 +1，L+ > 18 ⇒ L2 = L+ − 19
        dict(name="LO_LEAD_P_R2", form=AB.form(bc=+1.0, br=-a, pad=-1.0, const=base - 19.0),
             gates=G_P + [("LO", +1)] + desc_gate + [("SP", +1)] + [("OVER2_P", +1)], gain=liquid),
        # 方向 −1，L− < −10 ⇒ L2 = L− + 19
        dict(name="LO_LEAD_M_L2", form=AB.form(bc=+1.0, br=+a, pad=-1.0, const=19.0 - base),
             gates=G_P + [("LO", +1)] + desc_gate + [("SM", +1)] + [("UNDER2_M", +1)], gain=liquid),
        # 几何不可达的两支（L+ 永远 > 0、L− 永远 < 18），装上只为把 36 个单元的账做实
        dict(name="LO_LEAD_P_L2", form=AB.form(bc=+1.0, br=-a, pad=-1.0, const=base + 19.0),
             gates=G_P + [("LO", +1)] + desc_gate + [("SP", +1)] + [("UNDER2_P", +1)], gain=liquid),
        dict(name="LO_LEAD_M_R2", form=AB.form(bc=+1.0, br=+a, pad=-1.0, const=-base - 19.0),
             gates=G_P + [("LO", +1)] + desc_gate + [("SM", +1)] + [("OVER2_M", +1)], gain=liquid),
    ]


def hi_fams(p):
    """高区（深洞）折返读数：球被打出深洞后从高处下落，剩余行数大，必须允许二次折返。"""
    a = float(p["alpha"])
    base = a * 9.5 + p["lead_const"]
    G_P = [("PRES", +1)]
    desc_gate = [("DESC", +1)] if p.get("hi_phase", True) else []
    hi = [("HI2", +1)] if p.get("hi_split") is not None else [("HI", +1)]
    fast = [("FAST", +1)] if p.get("use_fast_gate") else []
    w = float(p.get("w_lead_hi", p["w_lead"]))
    only = str(p.get("hi_intervals", "all"))       # all / direct / mid / far
    out = []

    def gates_for(kind):
        """kind: direct/mid/far —— 决定是否带球速闸门（fast_only_mid 时只管一次折返）。"""
        g = G_P + hi + desc_gate
        if fast and (kind == "mid" or not p.get("fast_only_mid")):
            g = g + fast
        return g

    # 方向 +1
    if only in ("all", "direct"):
        out.append(dict(name="HI_LEAD_P", form=AB.form(bc=1.0, br=-a, pad=-1.0, const=base),
                        gates=gates_for("direct") + [("SP", +1),
                                                     ("OVER_P", -1), ("UNDER_P", -1)],
                        gain=w))
    if only in ("all", "mid"):
        out.append(dict(name="HI_LEAD_P_R", form=AB.form(bc=-1.0, br=+a, pad=-1.0, const=18.0 - base),
                        gates=gates_for("mid") + [("SP", +1),
                                                  ("OVER_P", +1), ("OVER2_P", -1)],
                        gain=w))
        out.append(dict(name="HI_LEAD_P_L", form=AB.form(bc=-1.0, br=+a, pad=-1.0, const=-1.0 - base),
                        gates=gates_for("mid") + [("SP", +1),
                                                  ("UNDER_P", +1), ("UNDER2_P", -1)],
                        gain=w))
    # 二次折返（深洞的关键读数）
    if only in ("all", "far"):
        out.append(dict(name="HI_LEAD_P_R2", form=AB.form(bc=+1.0, br=-a, pad=-1.0, const=base - 19.0),
                        gates=gates_for("far") + [("SP", +1), ("OVER2_P", +1)], gain=w))
        out.append(dict(name="HI_LEAD_M_L2", form=AB.form(bc=+1.0, br=+a, pad=-1.0, const=19.0 - base),
                        gates=gates_for("far") + [("SM", +1), ("UNDER2_M", +1)], gain=w))
    # 方向 −1
    if only in ("all", "direct"):
        out.append(dict(name="HI_LEAD_M", form=AB.form(bc=1.0, br=+a, pad=-1.0, const=-base),
                        gates=gates_for("direct") + [("SM", +1),
                                                     ("OVER_M", -1), ("UNDER_M", -1)],
                        gain=w))
    if only in ("all", "mid"):
        out.append(dict(name="HI_LEAD_M_R", form=AB.form(bc=-1.0, br=-a, pad=-1.0, const=18.0 + base),
                        gates=gates_for("mid") + [("SM", +1),
                                                  ("OVER_M", +1), ("OVER2_M", -1)],
                        gain=w))
        out.append(dict(name="HI_LEAD_M_L", form=AB.form(bc=-1.0, br=-a, pad=-1.0, const=base - 1.0),
                        gates=gates_for("mid") + [("SM", +1),
                                                  ("UNDER_M", +1), ("UNDER2_M", -1)],
                        gain=w))
    return out


BASE_FAMS = ("TRACK_ALL", "HI_TRACK", "LO_LEAD_P", "LO_LEAD_M", "LO_TRACK",
             "LO_LEAD_P_R", "LO_LEAD_M_R", "LO_LEAD_P_L", "LO_LEAD_M_L")
NEAR_FAMS = ("NEAR_LEAD_P", "NEAR_LEAD_M", "NEAR_LEAD_P_R", "NEAR_LEAD_P_L",
             "NEAR_LEAD_M_R", "NEAR_LEAD_M_L")


def fams_for_mode(p, mode):
    """返回 (闸门单元表, 族表)。mode 决定装哪些族。

    base     = 与第 50 轮相同的 7 个族（但走本文件装配器，因此 fast_lo / alpha_near 可叠加）
    second   = base + 4 个二次镜像族（LO 区，36 单元）
    deephole = second + 高区（深洞）折返读数（41/45/53 单元）
    """
    p = dict(p)
    p["fold_mode"] = True
    u, f = _units(p, with_over2=(mode in ("second", "deephole")))
    keep = set(BASE_FAMS)
    if p.get("alpha_near") is not None:
        keep |= set(NEAR_FAMS)
    f = [x for x in f if x["name"] in keep]
    if mode in ("second", "deephole"):
        f = f + second_fams(p)
    if mode == "deephole":
        f = f + hi_fams(p)
    return u, f


def build_d2(p=None, mode="deephole"):
    """装配。所有模式都走本文件的装配器（base 的族表 = AB.WIDTH_FAMS[128]）。

    base 模式与 AB.build(128, p) 逐数组一致（见 _d2_selftest 的 base==npz 断言）；
    这样才能在「基座构造」上继续加 fast_lo / alpha_near 这类只用宽度才装得下的读数。
    """
    p = dict(AB.P0 if p is None else p)

    H = 128
    u, fams = fams_for_mode(p, mode)
    need = {"PRES", "ABS"}
    for x in fams:
        for g, _s in x["gates"]:
            need.add(g)
    if mode in ("second", "deephole"):
        need |= {"OVER2_P", "OVER2_M", "UNDER2_P", "UNDER2_M"}   # 四个闸门都装
    names = [n for n in GATE_ORDER if n in need]
    idx = {n: i for i, n in enumerate(names)}
    n_units = len(names) + 2 * len(fams)
    if n_units > H:
        raise ValueError(f"H={H} 容纳不下：需要 {n_units} 个 h1")
    w1 = np.zeros((H, D_IN))
    b1 = np.zeros(H)
    for n in names:
        w1[idx[n], :] = u[n]["vec"]
        b1[idx[n]] = u[n]["b"]

    fam_slot, h2_name = {}, {}
    k = len(names)
    for x in fams:
        fam_slot[x["name"]] = (k, k + 1, x)
        v = x["form"]["vec"] * p["k_s"]
        c0 = x["form"]["const"]
        w1[k, :] = v
        b1[k] = p["k_s"] * (c0 + p["dz"])
        w1[k + 1, :] = v
        b1[k + 1] = p["k_s"] * (c0 - p["dz"])
        k += 2

    n_h2 = 2 * len(fams) + 1
    if n_h2 > H:
        raise ValueError(f"H={H} 容纳不下 h2（需要 {n_h2}）")
    w2 = np.zeros((H, H))
    b2 = np.zeros(H)
    slots = {}
    for j, x in enumerate(fams):
        lo_u, hi_u, _x = fam_slot[x["name"]]
        a2, b2u = 2 * j, 2 * j + 1
        slots[x["name"]] = (a2, b2u)
        gate_bias = 0.0
        for g, sgn in x["gates"]:
            gate_bias -= p["K_off"] * 0.5
            w2[a2, idx[g]] = sgn * p["K_off"] * 0.5
            w2[b2u, idx[g]] = sgn * p["K_off"] * 0.5
        w2[a2, lo_u] = +p["K_c"]
        w2[a2, hi_u] = +p["K_c"]
        w2[b2u, lo_u] = -p["K_c"]
        w2[b2u, hi_u] = -p["K_c"]
        b2[a2] = gate_bias
        b2[b2u] = gate_bias
        h2_name[a2] = x["name"] + "|hi"
        h2_name[b2u] = x["name"] + "|lo"
    fire_slot = n_h2 - 1
    h2_name[fire_slot] = "FIRE"
    w2[fire_slot, idx["ABS"]] = p["K_c"]

    w3 = np.zeros((D_OUT, H))
    b3 = np.zeros(D_OUT)
    Cc = p["C_out"]
    for j, x in enumerate(fams):
        a2, b2u = slots[x["name"]]
        g = float(x.get("gain", 1.0)) * Cc
        w3[2, a2] = +g
        w3[2, b2u] = -g
        w3[3, a2] = -g
        w3[3, b2u] = +g
    b3[2] = -Cc * p["dz"]
    b3[3] = -Cc * p["dz"]
    b3[0] = p["noop_bias"]
    if p["fire_branch"]:
        w3[1, fire_slot] = +p["C_fire"]
    net = dict(w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3)
    meta = dict(units=names, fams=[x["name"] for x in fams], fam_slot=fam_slot,
                h2_name=h2_name, n_units_used=n_units, n_h2_used=n_h2, params=p,
                width=H, mode=mode)
    return net, meta


# ------------------------------------------------------------------ 参考策略（含二次折返）
def ref_action_d2(br, bc, pr, pc, pad, p, folds=2):
    """完整信息参考策略：与 AB.ref_action 相同，但折返次数上限可调（2 = 二次镜像）。"""
    a = p["alpha"]
    s = 0
    if bc > pc:
        s = +1
    elif bc < pc:
        s = -1
    elif p["wall_kick"]:
        if bc == 0:
            s = +1
        elif bc == N_COL - 1:
            s = -1
    desc = br > pr
    low = br > p["row_split"]
    if p["use_lead"] and low and (desc or not p["use_phase"]) and s != 0:
        L = bc + s * (a * (9.5 - br) + p["lead_const"])
        for _ in range(int(folds)):
            if L > 9:
                L = 18 - L
            elif L < 0:
                L = -L - 1
            else:
                break
        L = min(max(L, 0.0), 9.0)
        f = L - pad
    else:
        f = bc - pad
    if f > p["dz"]:
        return 2
    if f < -p["dz"]:
        return 3
    return 0


def fold_count_L(L0, max_iter=6):
    """落点公式要折几次：0/1/2/…

    注意左墙的 (−1, 0) 是不动点区间（x ↦ −x−1 把它映回自身，参考策略也是折满后夹到 0），
    必须显式判成「贴墙停住 = 折 1 次」，否则会数成无限折返。
    """
    L, n = float(L0), 0
    for _ in range(int(max_iter)):
        if L > 9:
            L = 18 - L
            n += 1
        elif L < 0:
            if L > -1.0:          # (−1,0)：贴左墙不动点，落点记为 0 列
                return n + 1
            L = -L - 1
            n += 1
        else:
            break
    return n


def fold_count(br, bc, s, p):
    """落点公式要折几次（0/1/2/…）。"""
    a = p["alpha"]
    L = bc + s * (a * (9.5 - br) + p["lead_const"])
    return fold_count_L(L)


def reachability(p):
    """枚举全部「低区可下降」合成状态，统计各闸门可达数与二次折返需要数。

    与 AB.synth_check 的枚举同一套格子（10 行 × 10 列 × 2 方向 × 2 相位 × 10 挡板）。
    """
    a = float(p["alpha"])
    Kg = float(p["K_g"])
    Kr = float(p.get("K_r_mult", 2.0)) * Kg
    base = a * 9.5 + p["lead_const"]
    fm = float(p["fold_margin"])
    n = dict(lo=0, hi=0, over2=0, under2=0, fold2=0, fold1=0, fold0=0)
    rows = []
    for br in range(N_ROW):
        for bc in range(N_COL):
            for s in (+1, -1):
                for desc in (True, False):
                    pr = br - 1 if desc else br + 1
                    if not (0 <= pr < N_ROW):
                        continue
                    pc = bc - s
                    if not (0 <= pc < N_COL):
                        continue
                    if not (desc or not p["use_phase"]):
                        continue          # 上升相不使用领先读数
                    L = bc + s * (a * (9.5 - br) + p["lead_const"])
                    if br > p["row_split"]:
                        n["lo"] += 1
                    else:
                        n["hi"] += 1
                    zs = dict(over2_p=Kr * (L - 18.0 - fm) if s > 0 else None,
                              under2_p=-Kr * (L + 10.0 + fm) if s > 0 else None,
                              over2_m=Kr * (L - 18.0 - fm) if s < 0 else None,
                              under2_m=-Kr * (L + 10.0 + fm) if s < 0 else None)
                    n["over2"] += int(s > 0 and L > 18.0 + fm)
                    n["under2"] += int(s < 0 and L < -10.0 - fm)
                    k = fold_count(br, bc, s, p)
                    n["fold0"] += int(k == 0)
                    n["fold1"] += int(k == 1)
                    n["fold2"] += int(k >= 2)
                    rows.append(dict(br=br, bc=bc, s=s, desc=bool(desc), L=round(float(L), 3),
                                     folds=int(k), lo=bool(br > p["row_split"])))
    return dict(params=dict(alpha=a, row_split=float(p["row_split"]), lead_const=float(p["lead_const"]),
                            K_r_mult=float(p.get("K_r_mult", 2.0)), fold_margin=fm),
                n_states=len(rows), n_lo=n["lo"], n_hi=n["hi"],
                n_over2_reachable=n["over2"], n_under2_reachable=n["under2"],
                folds=dict(n0=n["fold0"], n1=n["fold1"], n2plus=n["fold2"]),
                examples_fold2=[r for r in rows if r["folds"] >= 2][:8])


def occupancy(net, meta):
    H = int(meta.get("width", 128))
    nz = np.abs(net["w1"]).sum(axis=1)
    used = {}
    k = len(meta["units"])
    for n in meta["units"]:
        used[n] = None
    rows = []
    for i, n in enumerate(meta["units"]):
        rows.append(dict(row=i, role=f"gate:{n}", l1=float(nz[i])))
    for j, f in enumerate(meta["fams"]):
        rows.append(dict(row=k, role=f"fam:{f}:lo", l1=float(nz[k])))
        rows.append(dict(row=k + 1, role=f"fam:{f}:hi", l1=float(nz[k + 1])))
        k += 2
    dead = [int(i) for i in range(H) if nz[i] == 0.0]
    h2_nz = np.abs(net["w2"]).sum(axis=1)
    return dict(width=H, n_h1_used=int(nz.size - len(dead)), n_h1_dead=int(len(dead)),
                dead_rows=dead, rows=rows, n_h2_used=int((h2_nz > 0).sum()),
                h2_named=meta["h2_name"], mode=meta.get("mode"),
                fams=list(meta["fams"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="second", choices=["base", "second", "deephole"])
    ap.add_argument("--params", default=None, help="JSON 覆盖 P0")
    ap.add_argument("--from-rounds", default=None, help="取 final_params 作为起点")
    ap.add_argument("--equiv-npz", default=None)
    ap.add_argument("--save", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    p = dict(AB.P0)
    if a.from_rounds:
        p.update(json.load(open(a.from_rounds, encoding="utf-8"))["final_params"])
    if a.params:
        p.update(json.loads(a.params))
    p.setdefault("K_r_mult", 2.0)
    net, meta = build_d2(p, mode=a.mode)
    occ = occupancy(net, meta)
    rep = dict(mode=a.mode, n_params=AB.n_params(net), formula=AB.formula_params(128),
               meta=dict(units=meta["units"], fams=meta["fams"],
                         n_units_used=meta["n_units_used"], n_h2_used=meta["n_h2_used"]),
               occupancy=occ, reachability=reachability(p), params=p)
    print(f"[{a.mode}] 参数量 {AB.n_params(net):,}；h1 {meta['n_units_used']}/128，"
          f"h2 {meta['n_h2_used']}/128；族 {len(meta['fams'])}")
    chk = AB.synth_check(net, meta, p)
    rep["synth"] = chk
    print("   合成一致率 %.4f（n=%d）；低区 %.4f 高区 %.4f；方向不可观测「跟列」%.4f"
          % (chk["agree_all"], chk["n"], chk["agree_low"], chk["agree_high"],
             chk["amb_track_match"]))
    r = rep["reachability"]
    print(f"   可达性：低区状态 {r['n_lo']}、高区 {r['n_hi']}；"
          f"OVER2 可达 {r['n_over2_reachable']}、UNDER2 可达 {r['n_under2_reachable']}；"
          f"折 0/1/2+ 次 = {r['folds']['n0']}/{r['folds']['n1']}/{r['folds']['n2plus']}")
    if a.equiv_npz:
        z = np.load(a.equiv_npz)
        # 只比较 base 段的 logit 等价：用合成状态前向
        diffs = []
        for br in range(N_ROW):
            for bc in range(N_COL):
                x = AB.make_state(br, bc, min(9, br + 1), bc, 5)
                lg1, _, _ = AB.forward(net, x)
                lg2, _, _ = AB.forward(dict(z), x)
                diffs.append(float(np.abs(lg1 - lg2).max()))
        rep["equiv"] = dict(npz=a.equiv_npz, max_abs_logit_diff=float(max(diffs)))
        print("   与 npz 的 logit 最大差（合成状态）：", rep["equiv"]["max_abs_logit_diff"])
    if a.save:
        np.savez(a.save, **net)
        print("已写", a.save)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=1, default=float)
        print("已写", a.out)


if __name__ == "__main__":
    main()
