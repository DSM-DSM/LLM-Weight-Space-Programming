#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""瞄准构造：在 A+ 24 单元防守底座上加「残砖质量分区 + 偏心接球瞄准」族（v2 800 维）。

为什么需要「分区」而不是简单加偏置
--------------------------------
A+ 的读数是饱和投票的胜者通吃：RIGHT logit = Σ_j gain_j·u_j − C_out·dz（u_j ∈ {+2,0,−2}），
每个族的决策边界由它自己的 tanh 阈值（const）决定。往体系里**另加**一个 const 偏移 δ 的族，
边界只会取两族的并集（更松的那个赢），等于没搬；把偏置加到 b3 上则是**全局**偏置，
不分阶段。所以「接球偏心 δ」只有在**替掉**原来的直飞族时才生效：
    直飞族阈值 f > dz        → 瞄准族阈值 f > dz + δ（瞄准右：挡板停在落点左 δ）
其中 aim-右 的 const = base − δ，aim-左 的 const = base + δ。

替掉就需要一个「什么时候替」的开关，且必须是**线性可读**的。这里用残砖质量分区：
    质量 mass = Σ ch2（10x10 砖块通道的面积占比和；满砖 ≈ 15.6，打空 = 0）
    MANY = tanh(K·(mass − thr))   → 早中期（砖多、各列密度天然相同，瞄准无意义）
    FEW  = tanh(K·(thr − mass))   → 后期（砖少、各列密度开始分化，瞄准有意义）
  早中期：直飞族（带 MANY 闸门）照旧 = A+ 原样；后期：直飞族关、瞄准族开。
  后期但左右残砖几乎对称（|g| 小）时 AIM 处于过渡带，两个瞄准族都关 → 退回跟列族
  （TRACK_ALL 常开），这就是「没有明确目标时退回纯防守」。

瞄准方向由残砖列密度重心给出（线性泛函）：
    g = Σ_{r,c} ch2[r,c]·(c − 4.5)·w(r)，w(r) = 1（默认）或 (5−r)/5（aim_row_w，偏上排）
    AIM = tanh(K_aim·g)     AIM>0 ⇒ 右侧残砖更密 ⇒ 想把球往右送 ⇒ 挡板停在落点左 δ
偏心 δ 的安全上限直接取 Step 2 的实测阶段容差（|δ| ≤ tol/2），由调用方注入。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

# 远端（/data2/atari_work）把 A 路构造放在 a/ 下，本地在同目录；两处都挂上
_HERE = os.path.dirname(os.path.abspath(__file__))
# A 路构造器已重组到 code/route_a/，本文件在 code/aim/，两处都挂上
for _p in ("/data2/atari_work/a", _HERE, os.path.join(_HERE, os.pardir, "route_a")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import atari_A_build as AB      # noqa: E402
try:
    import atari_A_build_d2 as D2   # noqa: E402
except ImportError:                 # 远端没有 d2 构造器时不影响 build_aim
    D2 = None

N_ROW, N_COL = 10, 10
C_V1, C_V2 = 6, 8
D_IN2 = N_ROW * N_COL * C_V2      # 800
D_OUT = 4
H = 128

GATE_ORDER2 = ("SP", "SM", "DESC", "ASC", "LO", "HI", "OVER_P", "OVER_M",
               "UNDER_P", "UNDER_M", "PRES", "ABS", "DENSKEW", "AIM", "FEW", "MANY", "FAST")


def cidx2(r, c, ch):
    return (r * N_COL + c) * C_V2 + ch


def plane2(ch, fn):
    v = np.zeros(D_IN2)
    for r in range(N_ROW):
        for c in range(N_COL):
            v[cidx2(r, c, ch)] = fn(r, c)
    return v


CB2 = plane2(1, lambda r, c: c)
CR2 = plane2(1, lambda r, c: r)
CPRES2 = plane2(1, lambda r, c: 1.0)
CPC2 = plane2(3, lambda r, c: c)
CPR2 = plane2(3, lambda r, c: r)
CPAD2 = plane2(4, lambda r, c: 9.0 / 100.0)
DENS2 = plane2(2, lambda r, c: 1.0)
PAD2 = plane2(0, lambda r, c: 1.0)


def denskew_vec(row_w="uniform"):
    def w(r):
        if row_w == "top":
            return (5.0 - r) / 5.0 if r <= 5 else 0.0
        return 1.0
    return plane2(2, lambda r, c: (c - 4.5) * w(r))


def form(bc=0.0, br=0.0, pad=0.0, const=0.0):
    return dict(vec=bc * CB2 + br * CR2 + pad * CPAD2, const=float(const))


# ------------------------------------------------------------------ 单元表
def units(p):
    """A+ 的 10 个闸门（与 D2 同公式，只是换成 800 维平面）+ 瞄准用的 DENSKEW/AIM/FEW/MANY。"""
    a = float(p["alpha"])
    Kg, Kf = float(p["K_g"]), float(p["K_f"])
    Kr = float(p.get("K_r_mult", 2.0)) * Kg
    base = a * 9.5 + p["lead_const"]
    fm = float(p["fold_margin"])
    kick = np.zeros(D_IN2)
    if p["wall_kick"]:
        for r in range(N_ROW):
            kick[cidx2(r, 0, 1)] = +p["K_w"] * 9.0
            kick[cidx2(r, N_COL - 1, 1)] = -p["K_w"] * 9.0
    u = {}
    u["SP"] = dict(vec=Kg * (CB2 - CPC2) + kick, b=0.0)
    u["SM"] = dict(vec=Kg * (CPC2 - CB2) - kick, b=0.0)
    u["DESC"] = dict(vec=Kg * (CR2 - CPR2), b=0.0)
    u["ASC"] = dict(vec=Kg * (CPR2 - CR2), b=0.0)
    u["LO"] = dict(vec=Kg * CR2, b=-Kg * p["row_split"])
    u["HI"] = dict(vec=-Kg * CR2, b=+Kg * p["row_split"])
    u["PRES"] = dict(vec=Kf * CPRES2, b=-Kf * 0.5)
    u["ABS"] = dict(vec=-Kf * CPRES2, b=+Kf * 0.5)
    u["OVER_P"] = dict(vec=Kr * (CB2 - a * CR2), b=Kr * (base - 9.0 - fm))
    u["UNDER_P"] = dict(vec=-Kr * (CB2 - a * CR2), b=-Kr * base - Kr * fm)
    u["OVER_M"] = dict(vec=Kr * (CB2 + a * CR2), b=Kr * (-base - 9.0 - fm))
    u["UNDER_M"] = dict(vec=-Kr * (CB2 + a * CR2), b=Kr * base - Kr * fm)
    if p.get("use_aim"):
        Kaim = float(p.get("K_aim", 1.0))
        Kfew = float(p.get("K_few", 3.0))
        thr = float(p.get("aim_bricks_thr", 8.0))
        u["DENSKEW"] = dict(vec=denskew_vec(str(p.get("aim_row_w", "uniform"))), b=0.0)
        # aim_sign=-1 是「反号对照」：把目标方向反过来，用于检验方向符号是否真的有用
        u["AIM"] = dict(vec=Kaim * float(p.get("aim_sign", 1.0)) * u["DENSKEW"]["vec"], b=0.0)
        u["FEW"] = dict(vec=-Kfew * DENS2, b=+Kfew * thr)
        u["MANY"] = dict(vec=+Kfew * DENS2, b=-Kfew * thr)
    return u


# ------------------------------------------------------------------ 族表
def fams(p):
    """A+ 的 7 个族；use_aim 时直飞族加 MANY 闸门，并追加 4 个瞄准直飞族（FEW + AIM 方向）。"""
    a = float(p["alpha"])
    base = a * 9.5 + p["lead_const"]
    G_P = [("PRES", +1)]
    desc = [("DESC", +1)] if p["use_phase"] else []
    use_over = bool(p["use_over"])
    out = []
    target = str(p.get("aim_target", "lead"))
    if p.get("use_aim") and target == "fixed_asym":
        # 消融：**不做**瞄准决策，只把跟列族的死区做成固定不对称（永远偏向一侧）。
        # 用来分离两件事：① 偏心这个物理杠杆到底有多大 ② 「选哪一侧」这个决策有没有收益。
        d = float(p.get("aim_delta", 0.3)) * float(p.get("aim_sign", 1.0))
        dz = float(p["dz"])
        out.append(dict(name="TRACK_FIXED", form=form(bc=1.0, pad=-1.0), gates=G_P,
                        gain=p["w_track"], dz_hi=dz + d, dz_lo=max(0.05, dz - d)))
    elif p.get("use_aim") and target == "track_asym":
        # 不对称死区接线：每族仍然覆盖左右两侧（跟列能力不丢），只把死区 [−dz_lo, +dz_hi]
        # 做成不对称 ⇒ 稳态偏心 f 的均值被推到 +δ 或 −δ 一侧。
        #   f = 球列 − 挡板列，f > 0 表示挡板停在球的左侧（球撞挡板右段 ⇒ 出射向右）。
        # 瞄准右：放大上界、收紧下界 ⇒ dz_hi = dz + δ, dz_lo = dz − δ。
        d = float(p.get("aim_delta", 0.3))
        dz = float(p["dz"])
        g0 = G_P
        out.append(dict(name="TRACK_AIM_R", form=form(bc=1.0, pad=-1.0),
                        gates=g0 + [("AIM", +1)], gain=p["w_track"],
                        dz_hi=dz + d, dz_lo=max(0.05, dz - d)))
        out.append(dict(name="TRACK_AIM_L", form=form(bc=1.0, pad=-1.0),
                        gates=g0 + [("AIM", -1)], gain=p["w_track"],
                        dz_hi=max(0.05, dz - d), dz_lo=dz + d))
    elif p.get("use_aim") and target == "track":
        # 瞄准接在**主导槽位**上：跟列族的常数项直接偏移 ∓δ ⇒ 挡板停在「球列 ∓ δ」，
        # 从而在接球帧拿到确定的偏心。A+ 的实测 h2 开启率显示跟列族是唯一常开的族
        # （23–24% 的帧），落点领先族只开 0.1–2.5%，把瞄准放在领先族上等于没有权限。
        d = float(p.get("aim_delta", 0.3))
        gt = G_P + ([("LO", +1), ("DESC", +1)] if p.get("aim_track_gate_lo", True) else [])
        if p.get("aim_late_only"):
            gt = gt + [("FEW", +1)]
        out.append(dict(name="TRACK_AIM_R", form=form(bc=1.0, pad=-1.0, const=-d),
                        gates=gt + [("AIM", +1)], gain=p["w_track"]))
        out.append(dict(name="TRACK_AIM_L", form=form(bc=1.0, pad=-1.0, const=+d),
                        gates=gt + [("AIM", -1)], gain=p["w_track"]))
    else:
        out.append(dict(name="TRACK_ALL", form=form(bc=1.0, pad=-1.0), gates=G_P,
                        gain=p["w_track"]))
    many = ([("MANY", +1)] if str(p.get("aim_target", "lead")) == "lead" else []) if p.get("use_aim") else []
    dP = [("OVER_P", -1), ("UNDER_P", -1)] if use_over else []
    dM = [("OVER_M", -1), ("UNDER_M", -1)] if use_over else []
    out.append(dict(name="LO_LEAD_P", form=form(bc=1.0, br=-a, pad=-1.0, const=base),
                    gates=G_P + [("LO", +1)] + desc + [("SP", +1)] + dP + many,
                    gain=p["w_lead"]))
    out.append(dict(name="LO_LEAD_M", form=form(bc=1.0, br=+a, pad=-1.0, const=-base),
                    gates=G_P + [("LO", +1)] + desc + [("SM", +1)] + dM + many,
                    gain=p["w_lead"]))
    over = [("OVER_P", +1)] if use_over else []
    overm = [("OVER_M", +1)] if use_over else []
    under = [("UNDER_P", +1)] if use_over else []
    underm = [("UNDER_M", +1)] if use_over else []
    out += [
        dict(name="LO_LEAD_P_R", form=form(bc=-1.0, br=+a, pad=-1.0, const=18.0 - base),
             gates=G_P + [("LO", +1)] + desc + [("SP", +1)] + over, gain=p["w_lead"]),
        dict(name="LO_LEAD_M_R", form=form(bc=-1.0, br=-a, pad=-1.0, const=18.0 + base),
             gates=G_P + [("LO", +1)] + desc + [("SM", +1)] + overm, gain=p["w_lead"]),
        dict(name="LO_LEAD_P_L", form=form(bc=-1.0, br=+a, pad=-1.0, const=-1.0 - base),
             gates=G_P + [("LO", +1)] + desc + [("SP", +1)] + under, gain=p["w_lead"]),
        dict(name="LO_LEAD_M_L", form=form(bc=-1.0, br=-a, pad=-1.0, const=base - 1.0),
             gates=G_P + [("LO", +1)] + desc + [("SM", +1)] + underm, gain=p["w_lead"]),
    ]
    if p.get("use_aim") and str(p.get("aim_target", "lead")) == "lead":
        d = float(p.get("aim_delta", 0.3))
        few = [("FEW", +1)]
        extra = [("FAST", -1)] if p.get("aim_off_fast") else []
        G = G_P + [("LO", +1)] + desc + few + extra
        out += [
            dict(name="AIM_LEAD_P_R", form=form(bc=1.0, br=-a, pad=-1.0, const=base - d),
                 gates=G + [("SP", +1)] + dP + [("AIM", +1)], gain=p.get("w_aim", p["w_lead"])),
            dict(name="AIM_LEAD_P_L", form=form(bc=1.0, br=-a, pad=-1.0, const=base + d),
                 gates=G + [("SP", +1)] + dP + [("AIM", -1)], gain=p.get("w_aim", p["w_lead"])),
            dict(name="AIM_LEAD_M_R", form=form(bc=1.0, br=+a, pad=-1.0, const=-base - d),
                 gates=G + [("SM", +1)] + dM + [("AIM", +1)], gain=p.get("w_aim", p["w_lead"])),
            dict(name="AIM_LEAD_M_L", form=form(bc=1.0, br=+a, pad=-1.0, const=-base + d),
                 gates=G + [("SM", +1)] + dM + [("AIM", -1)], gain=p.get("w_aim", p["w_lead"])),
        ]
    if p.get("use_aim") and p.get("aim_off_fast"):
        u_extra = True
    return out


# ------------------------------------------------------------------ 装配
def build_aim(p=None):
    p = dict(AB.P0 if p is None else p)
    u = units(p)
    fams_ = fams(p)
    if p.get("use_aim") and p.get("aim_off_fast"):
        # FAST 闸门：行差 ≥ fast_thr 视为快球（与 d2 同定义）
        Kg = float(p["K_g"])
        u["FAST"] = dict(vec=Kg * (CR2 - CPR2), b=-Kg * float(p.get("fast_thr", 1.5)))
    need = {"PRES", "ABS"}
    for f in fams_:
        for g, _s in f["gates"]:
            need.add(g)
    names = [n for n in GATE_ORDER2 if n in need]
    idx = {n: i for i, n in enumerate(names)}
    n_units = len(names) + 2 * len(fams_)
    if n_units > H:
        raise ValueError(f"H={H} 容纳不下：需要 {n_units} 个 h1")
    w1 = np.zeros((H, D_IN2))
    b1 = np.zeros(H)
    for n in names:
        w1[idx[n], :] = u[n]["vec"]
        b1[idx[n]] = u[n]["b"]
    fam_slot = {}
    k = len(names)
    for f in fams_:
        fam_slot[f["name"]] = (k, k + 1, f)
        v = f["form"]["vec"] * p["k_s"]
        c0 = f["form"]["const"]
        dz_lo = float(f.get("dz_lo", p["dz"]))
        dz_hi = float(f.get("dz_hi", p["dz"]))
        w1[k, :] = v
        b1[k] = p["k_s"] * (c0 + dz_lo)
        w1[k + 1, :] = v
        b1[k + 1] = p["k_s"] * (c0 - dz_hi)
        k += 2
    n_h2 = 2 * len(fams_) + 1
    if n_h2 > H:
        raise ValueError(f"H={H} 容纳不下 h2（需要 {n_h2}）")
    w2 = np.zeros((H, H))
    b2 = np.zeros(H)
    slots, h2_name = {}, {}
    for j, f in enumerate(fams_):
        lo_u, hi_u, _f = fam_slot[f["name"]]
        a2, b2u = 2 * j, 2 * j + 1
        slots[f["name"]] = (a2, b2u)
        gate_bias = 0.0
        for g, sgn in f["gates"]:
            gate_bias -= p["K_off"] * 0.5
            w2[a2, idx[g]] = sgn * p["K_off"] * 0.5
            w2[b2u, idx[g]] = sgn * p["K_off"] * 0.5
        w2[a2, lo_u] = +p["K_c"]
        w2[a2, hi_u] = +p["K_c"]
        w2[b2u, lo_u] = -p["K_c"]
        w2[b2u, hi_u] = -p["K_c"]
        b2[a2] = gate_bias
        b2[b2u] = gate_bias
        h2_name[a2] = f["name"] + "|hi"
        h2_name[b2u] = f["name"] + "|lo"
    fire_slot = n_h2 - 1
    h2_name[fire_slot] = "FIRE"
    w2[fire_slot, idx["ABS"]] = p["K_c"]
    w3 = np.zeros((D_OUT, H))
    b3 = np.zeros(D_OUT)
    Cc = p["C_out"]
    for f in fams_:
        a2, b2u = slots[f["name"]]
        g = float(f.get("gain", 1.0)) * Cc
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
    meta = dict(units=names, fams=[f["name"] for f in fams_], fam_slot=fam_slot,
                h2_name=h2_name, n_units_used=n_units, n_h2_used=n_h2, params=p, width=H,
                aim=bool(p.get("use_aim")))
    return net, meta


def forward(net, x):
    h1 = np.tanh(net["w1"] @ x + net["b1"])
    h2 = np.tanh(net["w2"] @ h1 + net["b2"])
    return net["w3"] @ h2 + net["b3"], h1, h2


# ------------------------------------------------------------------ 基线复现自检
def expand_x(x600):
    out = np.zeros(D_IN2)
    for r in range(N_ROW):
        for c in range(N_COL):
            for ch in range(C_V1):
                out[cidx2(r, c, ch)] = x600[(r * N_COL + c) * C_V1 + ch]
    return out


def to_v2(net_v1):
    w1 = np.zeros((net_v1["w1"].shape[0], D_IN2))
    for r in range(N_ROW):
        for c in range(N_COL):
            for ch in range(C_V1):
                w1[:, cidx2(r, c, ch)] = net_v1["w1"][:, (r * N_COL + c) * C_V1 + ch]
    out = dict(w1=w1)
    for k in ("b1", "w2", "b2", "w3", "b3"):
        out[k] = np.array(net_v1[k], copy=True)
    return out


if __name__ == "__main__":
    rounds100 = json.load(open("atari_A_w128_rounds100.json", encoding="utf-8"))
    p0 = dict(rounds100["final_params"])
    p0["use_aim"] = False
    base_v1, _ = D2.build_d2(dict(p0), mode="base")
    base_v2 = to_v2(base_v1)
    mine, meta = build_aim(p0)
    same = {k: bool(np.array_equal(np.asarray(mine[k]), np.asarray(base_v2[k])))
            for k in ("w1", "b1", "w2", "b2", "w3", "b3")}
    print("aim-off 与 A+ 移植版逐数组相同：", same)
    print("h1", meta["n_units_used"], "h2", meta["n_h2_used"], "fams", len(meta["fams"]))
    p1 = dict(p0); p1.update(use_aim=True, aim_delta=0.3)
    net_aim, meta_aim = build_aim(p1)
    print("aim-on：h1", meta_aim["n_units_used"], "h2", meta_aim["n_h2_used"],
          "fams", meta_aim["fams"], "units", meta_aim["units"])