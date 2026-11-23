#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A 路 Atari Breakout 解析权重构造：600 → H → H → 4（NOOP/FIRE/RIGHT/LEFT）。

移植自 MinAtar 的 w96_build.py / w128b_build.py 的四类构造，输入换成 Atari 像素编码器
的 600 维（10x10x6：ch0 挡板 / ch1 球 / ch2 砖块 / ch3 上一帧球 / ch4 挡板列灰阶 / ch5 球列灰阶）：

一、乘积项（落点 = 球列 + 方向 × 剩余行数 × 斜率 α）
    编码器只给格子，球速又是亚格子的（每 step 6 px / 14.4 px ≈ 0.42 列），所以「方向」
    与「剩余行数」的乘积单靠一层线性形做不出。照 w96 的办法写成**按方向分家的阈值族**：
    同一条落点恒等式，方向 +1 一族、方向 −1 一族，各是一个 (球列, 球行, 挡板列) 的线性形
        f± = (球列 − 挡板列) ± α·(9.5 − 球行)
    每族两个 tanh 阈值单元（±死区）做「读数符号」，第二层用大斜率合取成 ±1。
    编码器有 ch4 挡板列灰阶、ch5 球列灰阶，所以「挡板列」「球列」都是精确线性读出，
    不需要 MinAtar 那套 10 个阈值累加的反演。

二、相位例外
    Atari 的接球帧（球行 9、挡板弹回后球转上升）与砖块弹回的帧在「行差」上同形，
    必须用「球行高低 + 升降」两个判别单元分开：球在低区（行 > row_split）且判下降 →
    用带领先的落点族；球在低区但判上升 → 退回「跟当前列」；球在高区（含砖块带与
    回弹过程）→ 一律「跟当前列」（此时剩余行数大，领先量会算出场地外，不可靠）。

三、方向墙修正
    球撞墙那一帧「球列 = 轨迹列」，方向不可观测；落点算出边界时还要镜像。
    ① 方向单元加球列端偏置（球在第 0 列 → 更可能 +1，第 9 列 → −1）；
    ② 落点超出 [0,9] 时启用镜像族（右墙 L→18−L，左墙 L→−L−1），OVER/UNDER 单元选通。

四、硬合取
    每个族在第二层都是「阈值单元 + 方向 + 相位 + 在场」的硬合取（K_c = 6、K_off = 150，
    与 w96 同一口径）：任一闸门不满足（方向不可观测、相位不对、球不在场）就把该族关掉，
    读数退回 0 → NOOP。这是「方向不可观测时不乱动」的安全默认。

FIRE 分支（Atari 特有）
    编码器把「未发球 / 掉球待发」编码成球通道全零；实测不按 FIRE 球永远不发（探针
    atari_probe_kinematics 的 noop_auto_launch_frame = null），所以必须有一条解析分支：
    球通道全零 → FIRE。用「球不在场」单元 + 一个合取单元，只抬 FIRE 的 logit。

参数量的口径说明
    实测 = H·600+H + H·H+H + 4·H+4。任务书表格给的是 20,420 / 42,948 / 67,524 / 94,148，
    其中 32 档与算式一致，64/96/128 三档比算式各多 64/128/192（= H·(k−1)，k 为档位序号），
    属表格笔误；本文件按算式核对并同时打印两套数字（build_report.json 里有 par
    ams_ticket / params_formula 两个字段）。

纪律：不含梯度 / 训练 / 随机搜索；所有数字是结构常数与实测常数的解析函数。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

N_ROW, N_COL, N_CH = 10, 10, 6
D_IN, D_OUT = 600, 4
PARAM_TICKET = {32: 20420, 64: 42948, 96: 67524, 128: 94148}

P0 = dict(
    alpha=1.55,       # 落点斜率（列 / 网格行），初值由 atari_probe_landing 的实测网格拟合给
    row_split=5.5,    # 高区/低区分界（球行）
    dz=0.40,          # 死区半宽（列）
    k_s=10.0,         # 族阈值软化尺度：须使 k_s·dz ≳ 4，否则 ±死区两个 tanh 在 f=0 处不抵消
    K_c=6.0,          # 第二层合取斜率
    K_off=150.0,      # 选通惩罚（须 > K_c·max|Σh1|）
    K_g=6.0,          # 方向/相位/区间判别斜率
    K_f=6.0,          # 球在场判别斜率
    K_w=4.0,          # 墙端偏置（作用在球列上，单位「列」）
    C_out=8.0,        # 读数斜率
    C_fire=6.0,       # FIRE 投票
    use_lead=True,
    use_folds=True,
    use_phase=True,
    use_over=True,
    wall_kick=True,
    fire_branch=True,
    use_hi_track=True,
    track_always=False,   # 低区/方向不可观测时也跟列（第 2 轮结构性修复，见 A 路记录）
    w_track=0.75,         # 跟列族在读数里的权重（相对领先族 1.0）
    w_lead=1.0,           # 领先族权重；w_lead > w_track 才能让领先压过跟列
    fold_margin=0.0,
    lead_const=0.0,   # 领先量的常数附加（列），与 α(9.5−球行) 相加
    noop_bias=0.0,    # 给 NOOP 的额外偏置（正数 = 更倾向不动）
)


# ------------------------------------------------------------------ 特征系数
def cidx(r: int, c: int, ch: int) -> int:
    return (r * N_COL + c) * N_CH + ch


def _plane(ch, fn):
    v = np.zeros(D_IN)
    for r in range(N_ROW):
        for c in range(N_COL):
            v[cidx(r, c, ch)] = fn(r, c)
    return v


CB = _plane(1, lambda r, c: c)      # 球列
CR = _plane(1, lambda r, c: r)      # 球行
CPRES = _plane(1, lambda r, c: 1.0)  # 球在场（0/1）
CPC = _plane(3, lambda r, c: c)     # 轨迹列
CPR = _plane(3, lambda r, c: r)     # 轨迹行
CPAD = _plane(4, lambda r, c: 9.0 / 100.0)   # 挡板列（= Σ → 挡板格号）


def form(bc=0.0, br=0.0, pad=0.0, const=0.0):
    return dict(vec=bc * CB + br * CR + pad * CPAD, const=float(const))


# ------------------------------------------------------------------ 单元与族
def unit_plan(p, with_folds=True):
    a = float(p["alpha"])
    Kg, Kf = p["K_g"], p["K_f"]
    Kr = 2.0 * Kg          # 越界选通要更陡：L 在边界 ±0.25 列内才含糊
    units = {}
    # 方向：S± = tanh(Kg·(球列 − 轨迹列) + 墙端偏置)
    kick = np.zeros(D_IN)
    if p["wall_kick"]:
        for r in range(N_ROW):
            kick[cidx(r, 0, 1)] = +p["K_w"] * 9.0     # 球在第 0 列 → 偏 +1
            kick[cidx(r, N_COL - 1, 1)] = -p["K_w"] * 9.0
    units["SP"] = dict(vec=Kg * (CB - CPC) + kick, b=0.0)
    units["SM"] = dict(vec=Kg * (CPC - CB) - kick, b=0.0)
    # 升降相：球行 − 轨迹行（行差为 0 时两者都不饱和 → 相位判不出，族全关，安全默认）
    units["DESC"] = dict(vec=Kg * (CR - CPR), b=0.0)
    units["ASC"] = dict(vec=Kg * (CPR - CR), b=0.0)
    # 高低区
    units["LO"] = dict(vec=Kg * CR, b=-Kg * p["row_split"])
    units["HI"] = dict(vec=-Kg * CR, b=+Kg * p["row_split"])
    # 球在场 / 不在场
    units["PRES"] = dict(vec=Kf * CPRES, b=-Kf * 0.5)
    units["ABS"] = dict(vec=-Kf * CPRES, b=+Kf * 0.5)
    # 落点越界选通：L± = 球列 ± [α(9.5 − 球行) + c0]
    base = a * 9.5 + p["lead_const"]
    units["OVER_P"] = dict(vec=Kr * (CB - a * CR), b=Kr * (base - 9.0 - p["fold_margin"]))
    units["UNDER_P"] = dict(vec=-Kr * (CB - a * CR), b=-Kr * base - Kr * p["fold_margin"])
    units["OVER_M"] = dict(vec=Kr * (CB + a * CR), b=Kr * (-base - 9.0 - p["fold_margin"]))
    units["UNDER_M"] = dict(vec=-Kr * (CB + a * CR), b=Kr * base - Kr * p["fold_margin"])

    use_over = bool(p["use_over"] and with_folds)
    G_P = [("PRES", +1)]
    desc_gate = [("DESC", +1)] if p["use_phase"] else []
    fams = []
    # 跟列族：track_always 打开时**常开**（低区/方向不可观测时也跟当前列，不再冻住）；
    # 关掉时退回「只在高区跟列」，低区完全交给领先族（第 1 轮的原始构造）。
    if p["track_always"]:
        fams.append(dict(name="TRACK_ALL", form=form(bc=1.0, pad=-1.0), gates=G_P,
                         gain=p["w_track"]))
    elif p["use_hi_track"]:
        fams.append(dict(name="HI_TRACK", form=form(bc=1.0, pad=-1.0),
                         gates=G_P + [("HI", +1)], gain=1.0))
    if p["use_lead"]:
        # 直飞族要显式排除越界（否则镜像族与直飞族同时打开、读数互相抵消）
        dP = [("OVER_P", -1), ("UNDER_P", -1)] if use_over else []
        dM = [("OVER_M", -1), ("UNDER_M", -1)] if use_over else []
        fams.append(dict(name="LO_LEAD_P", form=form(bc=1.0, br=-a, pad=-1.0, const=base),
                         gates=G_P + [("LO", +1)] + desc_gate + [("SP", +1)] + dP,
                         gain=p["w_lead"]))
        fams.append(dict(name="LO_LEAD_M", form=form(bc=1.0, br=+a, pad=-1.0, const=-base),
                         gates=G_P + [("LO", +1)] + desc_gate + [("SM", +1)] + dM,
                         gain=p["w_lead"]))
    if not p["track_always"]:
        if p["use_phase"]:
            fams.append(dict(name="LO_TRACK", form=form(bc=1.0, pad=-1.0),
                             gates=G_P + [("LO", +1), ("ASC", +1)], gain=1.0))
        else:
            fams.append(dict(name="LO_TRACK", form=form(bc=1.0, pad=-1.0),
                             gates=G_P + [("LO", +1)], gain=1.0))
    if p["use_folds"] and p["use_lead"]:
        over = [("OVER_P", +1)] if p["use_over"] else []
        overm = [("OVER_M", +1)] if p["use_over"] else []
        under = [("UNDER_P", +1)] if p["use_over"] else []
        underm = [("UNDER_M", +1)] if p["use_over"] else []
        fams += [
            dict(name="LO_LEAD_P_R", form=form(bc=-1.0, br=+a, pad=-1.0, const=18.0 - base),
                 gates=G_P + [("LO", +1)] + desc_gate + [("SP", +1)] + over, gain=p["w_lead"]),
            dict(name="LO_LEAD_M_R", form=form(bc=-1.0, br=-a, pad=-1.0, const=18.0 + base),
                 gates=G_P + [("LO", +1)] + desc_gate + [("SM", +1)] + overm, gain=p["w_lead"]),
            dict(name="LO_LEAD_P_L", form=form(bc=-1.0, br=+a, pad=-1.0, const=-1.0 - base),
                 gates=G_P + [("LO", +1)] + desc_gate + [("SP", +1)] + under, gain=p["w_lead"]),
            dict(name="LO_LEAD_M_L", form=form(bc=-1.0, br=-a, pad=-1.0, const=base - 1.0),
                 gates=G_P + [("LO", +1)] + desc_gate + [("SM", +1)] + underm, gain=p["w_lead"]),
        ]
    return units, fams


WIDTH_FAMS = {
    32: ["TRACK_ALL", "HI_TRACK", "LO_LEAD_P", "LO_LEAD_M", "LO_TRACK"],
    64: ["TRACK_ALL", "HI_TRACK", "LO_LEAD_P", "LO_LEAD_M", "LO_TRACK",
         "LO_LEAD_P_R", "LO_LEAD_M_R", "LO_LEAD_P_L", "LO_LEAD_M_L"],
    96: ["TRACK_ALL", "HI_TRACK", "LO_LEAD_P", "LO_LEAD_M", "LO_TRACK",
         "LO_LEAD_P_R", "LO_LEAD_M_R", "LO_LEAD_P_L", "LO_LEAD_M_L"],
    128: ["TRACK_ALL", "HI_TRACK", "LO_LEAD_P", "LO_LEAD_M", "LO_TRACK",
          "LO_LEAD_P_R", "LO_LEAD_M_R", "LO_LEAD_P_L", "LO_LEAD_M_L"],
}


def build(width: int, p=None):
    p = dict(P0 if p is None else p)
    H = int(width)
    with_folds = any(f.endswith("_R") or f.endswith("_L") for f in WIDTH_FAMS[H])
    units, fams = unit_plan(p, with_folds=with_folds)
    # 容量表只允许「裁掉镜像族」（32 档刻意不买镜像族的容量）；其它族被表丢掉就是表过期，
    # 曾经把 w128 的 TRACK_ALL 静默丢掉导致 r2 表现异常，这里直接炸掉。
    dropped = [f["name"] for f in fams if f["name"] not in WIDTH_FAMS[H]]
    bad = [n for n in dropped if not (n.endswith("_R") or n.endswith("_L"))]
    if bad:
        raise ValueError(f"H={H}: 族 {bad} 不在该档容量表 WIDTH_FAMS 里（表过期），拒绝构建")
    fams = [f for f in fams if f["name"] in WIDTH_FAMS[H]]
    need = {"PRES", "ABS"}
    for f in fams:
        for g, _s in f["gates"]:
            need.add(g)
    names = [n for n in ("SP", "SM", "DESC", "ASC", "LO", "HI", "OVER_P", "OVER_M",
                         "UNDER_P", "UNDER_M", "PRES", "ABS") if n in need]
    idx = {n: i for i, n in enumerate(names)}
    n_units = len(names) + 2 * len(fams)
    if n_units > H:
        raise ValueError(f"H={H} 容纳不下：需要 {n_units} 个 h1 单元")
    w1 = np.zeros((H, D_IN))
    b1 = np.zeros(H)
    for n in names:
        w1[idx[n], :] = units[n]["vec"]
        b1[idx[n]] = units[n]["b"]

    fam_slot, h2_name = {}, {}
    k = len(names)
    for f in fams:
        fam_slot[f["name"]] = (k, k + 1, f)
        v = f["form"]["vec"] * p["k_s"]
        c0 = f["form"]["const"]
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
    # 每个族用两个 h2 单元：h2_hi = tanh(K_c·(阈值和 + 闸门))、h2_lo 取其相反数。
    # 读数取 h2_hi − h2_lo ⇒ 闸门全开且 f>dz → +2；f<−dz → −2；死区内 → 0；闸门关 → 0（两个都饱和到 −1，
    # 差值恰为 0，这正是 w128b 用「角落常数补偿」处理的那个漂移，这里用反对称对自动抵消）。
    slots = {}
    for j, f in enumerate(fams):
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
    for j, f in enumerate(fams):
        a2, b2u = slots[f["name"]]
        g = float(f.get("gain", 1.0)) * Cc
        w3[2, a2] = +g      # RIGHT
        w3[2, b2u] = -g
        w3[3, a2] = -g      # LEFT
        w3[3, b2u] = +g
    b3[2] = -Cc * p["dz"]
    b3[3] = -Cc * p["dz"]
    b3[0] = p["noop_bias"]
    if p["fire_branch"]:
        w3[1, fire_slot] = +p["C_fire"]
    net = dict(w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3)
    meta = dict(units=names, fams=[f["name"] for f in fams], fam_slot=fam_slot,
                h2_name=h2_name, n_units_used=n_units, n_h2_used=n_h2, params=p)
    return net, meta


def n_params(net):
    return sum(int(net[k].size) for k in ("w1", "b1", "w2", "b2", "w3", "b3"))


def formula_params(H):
    return H * 600 + H + H * H + H + 4 * H + 4


def forward(net, x):
    h1 = np.tanh(net["w1"] @ x + net["b1"])
    h2 = np.tanh(net["w2"] @ h1 + net["b2"])
    return net["w3"] @ h2 + net["b3"], h1, h2


# ------------------------------------------------------------------ 合成状态自检
def make_state(br, bc, pr, pc, pad, bricks_rows=(2, 3, 4), present=True):
    x = np.zeros((N_ROW, N_COL, N_CH), dtype=np.float64)
    if present:
        x[br, bc, 1] = 1.0
        x[pr, pc, 3] = 1.0
        x[:, :, 5] = bc / 9.0
    x[9, pad, 0] = 1.0
    for r in bricks_rows:
        x[r, :, 2] = 1.0
    x[:, :, 4] = pad / 9.0
    return x.reshape(-1)


def ref_action(br, bc, pr, pc, pad, p, fold=True):
    """参考策略（完整信息）：RIGHT=2 / LEFT=3 / NOOP=0。fold=False 表示不建镜像族（w32 档）。"""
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
        if fold:
            # 折返：右墙 L→18−L，左墙 L→−L−1；最多折 4 次再夹紧（避免不动点）
            for _ in range(4):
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


def explain(net, meta, x):
    lg, h1, h2 = forward(net, x)
    print("  logits(NOOP/FIRE/RIGHT/LEFT) =", np.round(lg, 2))
    for n, i in zip(meta["units"], range(len(meta["units"]))):
        print(f"   h1 {n:8s} = {h1[i]:+.3f}")
    for j, nm in meta["h2_name"].items():
        print(f"   h2 {nm:14s} = {h2[j]:+.3f}")


def synth_check(net, meta, p, verbose=False):
    fold = any("|_R" in f or "|_L" in f or f.endswith("_R") or f.endswith("_L")
               for f in meta["fams"])
    ok = tot = 0
    per, fails = {}, []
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
                    for pad in range(N_COL):
                        x = make_state(br, bc, pr, pc, pad)
                        lg, _, _ = forward(net, x)
                        got = int(np.argmax(lg))
                        want = ref_action(br, bc, pr, pc, pad, p, fold=fold)
                        tot += 1
                        hit = int(got == want)
                        ok += hit
                        key = "low" if br > p["row_split"] else "high"
                        per.setdefault(key, [0, 0])
                        per[key][0] += hit
                        per[key][1] += 1
                        if not hit and len(fails) < 10:
                            fails.append(dict(br=br, bc=bc, pr=pr, pc=pc, pad=pad, got=got,
                                              want=want, d=round(float(lg[2] - lg[3]), 2)))
    # 方向不可观测（球列 = 轨迹列、不在墙端）**且正在下降**时：track_always 打开则应与
    # 「跟当前列」一致；关掉时（第 1 轮原始构造）应 NOOP。两种都记下来。
    amb_ok = amb_n = 0
    amb_noop = 0
    for br in range(int(np.ceil(p["row_split"])) + 1, 9):
        for bc in range(1, N_COL - 1):
            pr = br - 1
            for pad in range(N_COL):
                x = make_state(br, bc, pr, bc, pad)
                lg, _, _ = forward(net, x)
                a = int(np.argmax(lg))
                f = bc - pad
                want = 2 if f > p["dz"] else (3 if f < -p["dz"] else 0)
                amb_n += 1
                amb_ok += int(a == want)
                amb_noop += int(a == 0)
    res = dict(agree_all=ok / max(1, tot), n=tot,
               agree_low=per.get("low", [0, 1])[0] / max(1, per.get("low", [0, 1])[1]),
               agree_high=per.get("high", [0, 1])[0] / max(1, per.get("high", [0, 1])[1]),
               amb_track_match=amb_ok / max(1, amb_n), amb_noop_rate=amb_noop / max(1, amb_n),
               amb_n=amb_n, fails=fails)
    if verbose:
        print("   合成状态一致率 全体 %.4f（n=%d）低区 %.4f 高区 %.4f；"
              "方向不可观测时「跟列」一致 %.4f、NOOP 率 %.4f（n=%d）"
              % (res["agree_all"], res["n"], res["agree_low"], res["agree_high"],
                 res["amb_track_match"], res["amb_noop_rate"], res["amb_n"]))
        for z in fails:
            print("     失配", z)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=0, help="0 = 四档全跑")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--params", default=None, help="JSON 覆盖 P0")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--debug", default=None, help="打印单个合成状态的逐单元读数，如 8,5,7,4,5")
    a = ap.parse_args()
    p = dict(P0)
    if a.params:
        p.update(json.loads(a.params))
    widths = [32, 64, 96, 128] if a.width == 0 else [a.width]
    out = {}
    for H in widths:
        net, meta = build(H, p)
        np_ = n_params(net)
        ft = formula_params(H)
        print(f"H={H:3d} 参数量实测 = {np_:,}｜算式 {ft:,}｜任务书表 {PARAM_TICKET[H]:,}"
              f"｜族={meta['fams']}")
        print(f"      闸门单元 {meta['units']}，用 h1={meta['n_units_used']}/{H}，"
              f"h2={meta['n_h2_used']}/{H}")
        assert np_ == ft, (np_, ft)
        chk = synth_check(net, meta, p, verbose=True)
        if a.debug and H == widths[0]:
            br, bc, pr, pc, pad = [int(v) for v in a.debug.split(",")]
            print(f"   逐单元读数（球 {br},{bc} 轨迹 {pr},{pc} 挡板 {pad}）：")
            explain(net, meta, make_state(br, bc, pr, pc, pad))
        out[H] = dict(n_params=np_, params_formula=ft, params_ticket=PARAM_TICKET[H],
                      meta=dict(units=meta["units"], fams=meta["fams"],
                                n_units_used=meta["n_units_used"],
                                n_h2_used=meta["n_h2_used"]),
                      synth={k: v for k, v in chk.items()}, params=p)
        if a.save:
            fn = Path(a.outdir) / f"atari_A_w{H}_init.npz"
            np.savez(fn, **net)
            print("   已写", fn.name)
    with open(Path(a.outdir) / "atari_A_build_report.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print("已写 atari_A_build_report.json")


if __name__ == "__main__":
    main()
