#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2 构造：800 → H → H → 4（NOOP/FIRE/RIGHT/LEFT），落点式从「格子差分」改为「像素级反射」。

与 A 路（atari_A_build.py）的关系
-------------------------------
移植 A 路全套结构，一件不改：乘积项、相位例外、墙折返镜像族、硬合取（K_c / K_off）、
跟列族常开、领先族 : 跟列 = 1.0 : 0.75、k_s=16、lead_const=0、dz=0.75。
唯一替换的是**落点式**：

    A 路（格子差分）：L = 球格列 + s·α·(9.5 − 球行)，s 从「本帧球格列 − 上帧球格列」读，
                     方向有 65% 的步读不出来（s=0），α 只能是单值 1.55
    v2（像素级反射）：L = 球格列 + s·α_c·(r2c − 球行)，s = sign(vx)（ch6，每步都有），
                     α_c = 1.25·|vx|/|vy| 由**速度类别**给出（r2c = 球格中心到触板行的格行数）

为什么 α 要按类别给：网络一层线性 + tanh，拿不到 (vx/vy)×(剩余行数) 这种乘积。A 路的办法是
「按方向分家的阈值族」，v2 再加一维「按速度类别分家的族」：每类一族（直飞 + 右墙折返 + 左墙折返），
类别用 (|vx|,|vy|) 的阈值单元做硬合取闸门。类别表按实测 (|vx|,|vy|) 联合分布从高到低取前 K 个，
未覆盖类别的帧由常开的跟列族兜底（= A 路「方向不可观测就退回跟列」的同一安全默认）。

单元账（每类 16 个 h1：4 个越界选通 + 6 族 × 2）
    闸门 14 = PRES ABS SP SM DESC ASC LO HI VX5+ VX6+ VX5− VX6− AY5 AY6
    每类   4 = OVER+/UNDER+/OVER−/UNDER−
    每类  12 = 6 族 × 2（直飞 P/M、右折返 P/M、左折返 P/M）
    跟列族 2 = TRACK_ALL
    h1 = 14 + 16K + 2，h2 = 12K + 3
    K=1: h1 32 / h2 15（H=32 恰好装满）  K=2: 48/27  K=4: 80/51  K=5: 96/63

参数量的口径：实测 = H·800+H + H·H+H + 4·H+4（输入是 800 维，不是 A 路的 600）。

纪律：不含梯度 / 训练 / 随机搜索；所有数字都是结构常数与实测常数的解析函数。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

N_ROW, N_COL, N_CH = 10, 10, 8
D_IN, D_OUT = 800, 4

# 每档买多少个速度类别（按实测分布从高到低取）。
# 实测（atari_encoder_v2.json / npz 原始帧）在「下降且已过砖块带」的 21,169 帧里只有三个
# (|vx|,|vy|) 组合真的出现：(4,4) 72.28%、(6,4) 19.37%、(4,6) 7.57%，累计 99.22%；
# 第 4 个组合 0.27%，其余为 0。门控只能区分 a∈{≤4,5,≥6} × b∈{≤4,5,≥6} 这 9 个组合，
# 所以 64 档买满 3 类（h1 恰好 64/64）之后，96/128 档的余量买不到任何新信息。
# 这本身就是 v2 相对 A 路的一个结论：容量阶梯依旧无效，但这次是因为编码器信息吃干净了。
WIDTH_CLASSES = {32: 1, 64: 3, 96: 3, 128: 3}

# 类别全表（按实测频率降序；前 3 个是真的出现过的组合，后面 6 个是零频组合，
# 只用于「多买一个类别」的容量实验）
CLASS_TABLE = [(4, 4), (6, 4), (4, 6), (5, 5), (5, 4), (4, 5), (5, 6), (6, 5), (6, 6)]

P0 = dict(
    row_split=5.5,        # 高区/低区分界（球行）：低区才用领先/折返族
    dz=0.75,              # 死区半宽（列）——A 路第 50 轮定稿值
    k_s=16.0,             # 族阈值软化尺度（A 路第 50 轮接受值）
    K_c=6.0,              # 第二层合取斜率
    K_off=150.0,          # 选通惩罚（须 > K_c·max|Σh1|）
    K_g=6.0,              # 方向/相位/类别判别斜率（v2 的方向与类别都是饱和的离散量，取陡一些让硬合取精确；A 路用 3.0 是因为它的方向靠亚格子推断）
    K_f=6.0,              # 球在场判别斜率
    K_r=6.0,              # 越界选通斜率（A 路是 2·K_g，这里显式写出）
    C_out=8.0,            # 读数斜率
    C_fire=6.0,           # FIRE 投票
    lead_const=0.0,       # 领先量常数附加（列）——A 路第 50 轮定稿值
    alpha_scale=1.25,     # 斜率换算：α = alpha_scale·|vx|/|vy|（18 px/行 ÷ 14.4 px/列）
    row_to_contact=8.9444,  # 球格中心到触板行（187）的格行数 = (187−17)/18 − 0.5
    fold_margin=0.0,      # 越界选通余量（列）
    w_track=0.75,         # 跟列族读数权重（相对领先族 1.0）——A 路定稿比值
    w_lead=1.0,
    use_lead=True,
    use_folds=True,
    track_always=True,
    use_over=True,
    fire_branch=True,
    noop_bias=0.0,
    fold_phase=True,      # 折返族带 DESC 闸门（接球帧退回跟列）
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


CB = _plane(1, lambda r, c: c)          # 球格列（ch1 上只有球格非零 ⇒ Σ = 球列）
CR = _plane(1, lambda r, c: r)          # 球格行
CPRES = _plane(1, lambda r, c: 1.0)     # 球在场（0/1）
CVX6 = _plane(6, lambda r, c: 1.0)      # Σ = vx/6
CVY6 = _plane(7, lambda r, c: 1.0)      # Σ = vy/6
CPAD = _plane(4, lambda r, c: 9.0 / 100.0)   # Σ = 挡板格列号


def vx_px():
    return 6.0 * CVX6     # Σ = vx（像素/agent step）


def vy_px():
    return 6.0 * CVY6


# ------------------------------------------------------------------ 单元
def build_units(p, classes):
    """闸门单元（h1 的前 14 个 + 每类 4 个越界选通）。"""
    Kg, Kf = float(p["K_g"]), float(p["K_f"])
    Kr = float(p["K_r"])
    u = {}
    vx = vx_px()
    vy = vy_px()
    u["PRES"] = dict(vec=Kf * CPRES, b=-Kf * 0.5)
    u["ABS"] = dict(vec=-Kf * CPRES, b=+Kf * 0.5)
    # 方向：直接读 ch6（像素速度），不再是「球格列 − 上帧球格列」
    u["SP"] = dict(vec=Kg * vx, b=0.0)
    u["SM"] = dict(vec=-Kg * vx, b=0.0)
    # 升降：直接读 ch7（像素速度），不再是「球格行 − 上帧球格行」
    u["DESC"] = dict(vec=Kg * vy, b=0.0)
    u["ASC"] = dict(vec=-Kg * vy, b=0.0)
    # 高低区
    u["LO"] = dict(vec=Kg * CR, b=-Kg * p["row_split"])
    u["HI"] = dict(vec=-Kg * CR, b=+Kg * p["row_split"])
    # 速度类别阈值：VX5+ = tanh(Kg(vx−4.5))、VX6+ = tanh(Kg(vx−5.5))，负方向对称
    u["VX5P"] = dict(vec=Kg * vx, b=-Kg * 4.5)
    u["VX6P"] = dict(vec=Kg * vx, b=-Kg * 5.5)
    u["VX5M"] = dict(vec=-Kg * vx, b=-Kg * 4.5)
    u["VX6M"] = dict(vec=-Kg * vx, b=-Kg * 5.5)
    u["AY5"] = dict(vec=Kg * vy, b=-Kg * 4.5)
    u["AY6"] = dict(vec=Kg * vy, b=-Kg * 5.5)
    # 每类的越界选通：L± = 球列 ± [α_c(r2c − 球行) + c0]
    a_s = float(p["alpha_scale"])
    r2c = float(p["row_to_contact"])
    fm = float(p["fold_margin"])
    lc = float(p["lead_const"])
    for (a_, b_) in classes:
        al = a_s * a_ / b_
        base = al * r2c + lc
        tag = class_tag(a_, b_)
        u["OVER_P_" + tag] = dict(vec=Kr * (CB - al * CR), b=Kr * (base - 9.0 - fm))
        u["UNDER_P_" + tag] = dict(vec=-Kr * (CB - al * CR), b=-Kr * base - Kr * fm)
        u["OVER_M_" + tag] = dict(vec=Kr * (CB + al * CR), b=Kr * (-base - 9.0 - fm))
        u["UNDER_M_" + tag] = dict(vec=-Kr * (CB + al * CR), b=Kr * base - Kr * fm)
    return u


def class_tag(a_, b_):
    return f"v{a_}_{b_}"


def class_gates(a_, b_, sign, p):
    """某速度类别的闸门：|vx|=a_、|vy|=b_ 的硬合取（sign 决定用 + 还是 − 的幅度单元）。"""
    g = []
    if a_ >= 5:
        g.append(("VX5P" if sign > 0 else "VX5M", +1))
    else:
        g.append(("VX5P" if sign > 0 else "VX5M", -1))
    if a_ >= 6:
        g.append(("VX6P" if sign > 0 else "VX6M", +1))
    elif a_ == 5:
        g.append(("VX6P" if sign > 0 else "VX6M", -1))
    if b_ >= 5:
        g.append(("AY5", +1))
    else:
        g.append(("AY5", -1))
    if b_ >= 6:
        g.append(("AY6", +1))
    elif b_ == 5:
        g.append(("AY6", -1))
    return g


def build(classes, p=None, H=None):
    """装配网络。classes = [(|vx|, |vy|), ...]（有序，前 K 个买进来）。"""
    p = dict(P0 if p is None else p)
    classes = [tuple(int(v) for v in c) for c in classes]
    K = len(classes)
    n_h1_need = 14 + 16 * K + 2
    n_h2_need = 12 * K + 3
    if H is None:
        H = min(h for h in (32, 64, 96, 128, 256) if h >= max(n_h1_need, n_h2_need))
    if n_h1_need > H or n_h2_need > H:
        raise ValueError(f"H={H} 容纳不下：需要 h1 {n_h1_need}、h2 {n_h2_need}")
    units = build_units(p, classes)

    a_s = float(p["alpha_scale"])
    r2c = float(p["row_to_contact"])
    lc = float(p["lead_const"])
    fams = []
    for (a_, b_) in classes:
        al = a_s * a_ / b_
        base = al * r2c + lc
        tag = class_tag(a_, b_)
        cg = class_gates(a_, b_, +1, p)
        cgm = class_gates(a_, b_, -1, p)
        op, un, om, unm = (("OVER_P_" + tag), ("UNDER_P_" + tag),
                           ("OVER_M_" + tag), ("UNDER_M_" + tag))
        # 直飞族显式排除越界（否则与折返族同时打开、读数互相抵消）
        dP = [(op, -1), (un, -1)] if p["use_over"] else []
        dM = [(om, -1), (unm, -1)] if p["use_over"] else []
        ph = [("DESC", +1)] if p["fold_phase"] else []
        fams.append(dict(name=f"LO_LEAD_P_{tag}", kind="lead",
                         form=dict(bc=1.0, br=-al, pad=-1.0, const=base),
                         gates=[("PRES", +1), ("LO", +1), ("DESC", +1), ("SP", +1)] + cg + dP,
                         gain=p["w_lead"], cls=(a_, b_)))
        fams.append(dict(name=f"LO_LEAD_M_{tag}", kind="lead",
                         form=dict(bc=1.0, br=+al, pad=-1.0, const=-base),
                         gates=[("PRES", +1), ("LO", +1), ("DESC", +1), ("SM", +1)] + cgm + dM,
                         gain=p["w_lead"], cls=(a_, b_)))
        if p["use_folds"]:
            over = [(op, +1)] if p["use_over"] else []
            overm = [(om, +1)] if p["use_over"] else []
            under = [(un, +1)] if p["use_over"] else []
            underm = [(unm, +1)] if p["use_over"] else []
            fams.append(dict(name=f"LO_LEAD_P_R_{tag}", kind="fold",
                             form=dict(bc=-1.0, br=+al, pad=-1.0, const=18.0 - base),
                             gates=[("PRES", +1), ("LO", +1)] + ph + [("SP", +1)] + cg + over,
                             gain=p["w_lead"], cls=(a_, b_)))
            fams.append(dict(name=f"LO_LEAD_M_R_{tag}", kind="fold",
                             form=dict(bc=-1.0, br=-al, pad=-1.0, const=18.0 + base),
                             gates=[("PRES", +1), ("LO", +1)] + ph + [("SM", +1)] + cgm + overm,
                             gain=p["w_lead"], cls=(a_, b_)))
            fams.append(dict(name=f"LO_LEAD_P_L_{tag}", kind="fold",
                             form=dict(bc=-1.0, br=+al, pad=-1.0, const=-1.0 - base),
                             gates=[("PRES", +1), ("LO", +1)] + ph + [("SP", +1)] + cg + under,
                             gain=p["w_lead"], cls=(a_, b_)))
            fams.append(dict(name=f"LO_LEAD_M_L_{tag}", kind="fold",
                             form=dict(bc=-1.0, br=-al, pad=-1.0, const=base - 1.0),
                             gates=[("PRES", +1), ("LO", +1)] + ph + [("SM", +1)] + cgm + underm,
                             gain=p["w_lead"], cls=(a_, b_)))
    if p["track_always"]:
        fams.append(dict(name="TRACK_ALL", kind="track",
                         form=dict(bc=1.0, br=0.0, pad=-1.0, const=0.0),
                         gates=[("PRES", +1)], gain=p["w_track"], cls=None))
    if p["use_lead"] is False:
        fams = [f for f in fams if f["kind"] == "track"]
    if p["use_folds"] is False:
        fams = [f for f in fams if f["kind"] != "fold"]

    need = {"PRES", "ABS"}
    for f in fams:
        for g, _s in f["gates"]:
            need.add(g)
    order = ["SP", "SM", "DESC", "ASC", "LO", "HI", "VX5P", "VX6P", "VX5M", "VX6M",
             "AY5", "AY6"]
    order += [f"{pre}_{class_tag(*c)}" for c in classes for pre in ("OVER_P", "UNDER_P", "OVER_M", "UNDER_M")]
    order += ["PRES", "ABS"]
    names = [n for n in order if n in need]
    idx = {n: i for i, n in enumerate(names)}
    n_units = len(names) + 2 * len(fams)
    if n_units > H:
        raise ValueError(f"H={H} 容纳不下 h1：需要 {n_units}")

    w1 = np.zeros((H, D_IN))
    b1 = np.zeros(H)
    for n in names:
        w1[idx[n], :] = units[n]["vec"]
        b1[idx[n]] = units[n]["b"]

    fam_slot, h2_name = {}, {}
    k = len(names)
    for f in fams:
        fam_slot[f["name"]] = (k, k + 1, f)
        v = (f["form"]["bc"] * CB + f["form"]["br"] * CR
             + f["form"]["pad"] * CPAD + 0.0 * CPRES)
        v = v * p["k_s"]
        c0 = f["form"]["const"]
        w1[k, :] = v
        b1[k] = p["k_s"] * (c0 + p["dz"])
        w1[k + 1, :] = v
        b1[k + 1] = p["k_s"] * (c0 - p["dz"])
        k += 2

    n_h2 = 2 * len(fams) + 1
    if n_h2 > H:
        raise ValueError(f"H={H} 容纳不下 h2：需要 {n_h2}")
    w2 = np.zeros((H, H))
    b2 = np.zeros(H)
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
    meta = dict(width=H, classes=[list(c) for c in classes], K=K,
                units=names, fams=[f["name"] for f in fams],
                n_h1_need=n_h1_need, n_h2_need=n_h2_need,
                n_units_used=n_units, n_h2_used=n_h2, h2_name=h2_name, params=p)
    return net, meta


def n_params(net):
    return sum(int(net[k].size) for k in ("w1", "b1", "w2", "b2", "w3", "b3"))


def formula_params(H):
    return H * D_IN + H + H * H + H + 4 * H + 4


def forward(net, x):
    h1 = np.tanh(net["w1"] @ x + net["b1"])
    h2 = np.tanh(net["w2"] @ h1 + net["b2"])
    return net["w3"] @ h2 + net["b3"], h1, h2


# ------------------------------------------------------------------ 合成状态
def make_state(br, bc, pad, vx, vy, bricks_rows=(2, 3, 4), present=True, pr=None, pc=None):
    """造一个 800 维合成状态：球格 (br,bc)、挡板列 pad、像素速度 (vx,vy)、上一帧球格 (pr,pc)。"""
    x = np.zeros((N_ROW, N_COL, N_CH), dtype=np.float64)
    if present:
        x[br, bc, 1] = 1.0
        x[:, :, 5] = bc / 9.0
        x[br, bc, 6] = vx / 6.0
        x[br, bc, 7] = vy / 6.0
        if pr is None:
            pr, pc = max(0, min(N_ROW - 1, br - (1 if vy > 0 else -1))), bc
        x[pr, pc, 3] = 1.0
    x[9, pad, 0] = 1.0
    for r in bricks_rows:
        x[r, :, 2] = 1.0
    x[:, :, 4] = pad / 9.0
    return x.reshape(-1)


def ref_action(br, bc, pad, vx, vy, p, classes):
    """参考策略（构造想实现的东西，用网络能读到的量）：RIGHT=2 / LEFT=3 / NOOP=0。

    classes 之外的 (|vx|,|vy|) 由常开跟列族兜底 ⇒ 参考也退回跟列（与网络同一口径）。
    """
    s = 0 if vx == 0 else (1 if vx > 0 else -1)
    desc = vy > 0
    low = br > p["row_split"]
    cls = (abs(int(vx)), int(vy))
    has = cls in [tuple(c) for c in classes]
    if p["use_lead"] and low and desc and s != 0 and has:
        al = p["alpha_scale"] * cls[0] / cls[1]
        L = bc + s * (al * (p["row_to_contact"] - br) + p["lead_const"])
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


def synth_check(net, meta, p, verbose=False, max_fails=12):
    classes = [tuple(c) for c in meta["classes"]]
    ok = tot = 0
    per_cls, fails = {}, []
    # 速度类别：全部 9 种 (|vx|,|vy|) × 两个方向
    vels = [(a, b, sgn) for a in (4, 5, 6) for b in (4, 5, 6) for sgn in (1, -1)]
    for br in range(N_ROW):
        for bc in range(N_COL):
            for pad in range(N_COL):
                for (a_, b_, sgn) in vels:
                    vx, vy = sgn * a_, b_
                    x = make_state(br, bc, pad, vx, vy)
                    lg, _, _ = forward(net, x)
                    got = int(np.argmax(lg))
                    want = ref_action(br, bc, pad, vx, vy, p, classes)
                    tot += 1
                    hit = int(got == want)
                    ok += hit
                    key = "covered" if (a_, b_) in classes else "uncovered"
                    per_cls.setdefault(key, [0, 0])
                    per_cls[key][0] += hit
                    per_cls[key][1] += 1
                    if not hit and len(fails) < max_fails:
                        fails.append(dict(br=br, bc=bc, pad=pad, vx=vx, vy=vy,
                                          got=got, want=want,
                                          d=round(float(lg[2] - lg[3]), 2)))
    # 未发球态必须 FIRE
    fire_ok = 0
    n_fire = 0
    for pad in range(N_COL):
        x = make_state(0, 0, pad, 0, 0, present=False)
        lg, _, _ = forward(net, x)
        n_fire += 1
        fire_ok += int(int(np.argmax(lg)) == 1)
    # 方向不可观测（vx=0）/ 上升 / 高区 → 应退回跟列
    amb_ok = amb_n = 0
    for br in range(int(np.ceil(p["row_split"])) + 1, 9):
        for bc in range(N_COL):
            for pad in range(N_COL):
                for (vx, vy) in ((0, 6), (5, -6)):
                    x = make_state(br, bc, pad, vx, vy)
                    lg, _, _ = forward(net, x)
                    f = bc - pad
                    want = 2 if f > p["dz"] else (3 if f < -p["dz"] else 0)
                    amb_n += 1
                    amb_ok += int(int(np.argmax(lg)) == want)
    res = dict(agree_all=ok / max(1, tot), n=tot,
               agree_covered=per_cls.get("covered", [0, 1])[0] / max(1, per_cls.get("covered", [0, 1])[1]),
               agree_uncovered=per_cls.get("uncovered", [0, 1])[0] / max(1, per_cls.get("uncovered", [0, 1])[1]),
               n_covered=per_cls.get("covered", [0, 0])[1],
               n_uncovered=per_cls.get("uncovered", [0, 0])[1],
               fire_agree=fire_ok / max(1, n_fire),
               track_fallback_agree=amb_ok / max(1, amb_n), track_fallback_n=amb_n,
               fails=fails)
    if verbose:
        print(f"   合成状态一致率 全体 {res['agree_all']:.4f}（n={tot}）"
              f"已覆盖类别 {res['agree_covered']:.4f}（n={res['n_covered']}）"
              f"未覆盖类别 {res['agree_uncovered']:.4f}（n={res['n_uncovered']}）"
              f"｜FIRE {res['fire_agree']:.4f}｜跟列兜底 {res['track_fallback_agree']:.4f}")
        for z in fails:
            print("     失配", z)
    return res


def occupancy(net, meta):
    H = int(meta["width"])
    nz = np.abs(net["w1"]).sum(axis=1)
    h2_nz = np.abs(net["w2"]).sum(axis=1)
    return dict(width=H, n_h1_used=int((nz > 0).sum()), n_h1_dead=int((nz == 0).sum()),
                dead_rows=[int(i) for i in range(H) if nz[i] == 0.0],
                n_h2_used=int((h2_nz > 0).sum()), h2_used=int(meta["n_h2_used"]))


def pick_classes(npz_path, K, desc_only=True):
    """从校验 npz 里按 (|vx|,|vy|) 联合分布取前 K 个类别（下降且已过砖块带的帧）。"""
    d = np.load(npz_path)
    vx = d["vx_t"].astype(int)
    vy = d["vy_t"].astype(int)
    x_t = d["x_t"]
    present = d["present_t"] == 1
    sel = present & (vy > 0) & (x_t >= 0)
    if desc_only:
        sel &= (d["y_t"] > 94)
    from collections import Counter
    cnt = Counter((abs(int(a)), int(b)) for a, b in zip(vx[sel], vy[sel]) if a != 0)
    return [k for k, _ in cnt.most_common(K)], cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=0, help="0 = 四档全跑")
    ap.add_argument("--classes", default=None,
                    help='"6,4;4,6" 形式；省略则按 WIDTH_CLASSES 从 --npz 的分布取')
    ap.add_argument("--npz", default="/data2/atari_work/v2/atari_v2_validate.npz")
    ap.add_argument("--params", default=None, help="JSON 覆盖 P0")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--debug", default=None, help="打印单个合成状态的逐单元读数，如 8,5,5,6,4")
    a = ap.parse_args()
    p = dict(P0)
    if a.params:
        p.update(json.loads(a.params))
    widths = [32, 64, 96, 128] if a.width == 0 else [a.width]
    out = {}
    maxK = max(WIDTH_CLASSES[h] for h in widths)
    if a.classes:
        all_cls = [tuple(int(v) for v in part.split(",")) for part in a.classes.split(";")]
        cnt = None
    else:
        all_cls, cnt = pick_classes(a.npz, maxK)
    print("速度类别（按实测分布从高到低）：", all_cls)
    if cnt is not None:
        tot_ = sum(cnt.values())
        cum = 0
        for c in all_cls:
            cum += cnt.get(c, 0)
            print(f"   {c}: {cnt.get(c, 0)} 帧（{cnt.get(c, 0) / max(1, tot_):.4f}），累计 {cum / max(1, tot_):.4f}")
        print("   全部分布：", cnt.most_common())
    for H in widths:
        K = WIDTH_CLASSES[H]
        classes = all_cls[:K]
        net, meta = build(classes, p, H=H)
        np_ = n_params(net)
        ft = formula_params(H)
        print(f"H={H:3d} K={K} 类别={classes}")
        print(f"      参数量实测 = {np_:,}｜算式 = {ft:,}｜h1 {meta['n_units_used']}/{H}"
              f"｜h2 {meta['n_h2_used']}/{H}｜族 {len(meta['fams'])} 个")
        assert np_ == ft, (np_, ft)
        chk = synth_check(net, meta, p, verbose=True)
        if a.debug and H == widths[0]:
            br, bc, pad, vx, vy = [int(v) for v in a.debug.split(",")]
            x = make_state(br, bc, pad, vx, vy)
            lg, h1, h2 = forward(net, x)
            print("   逐单元读数：logits(NOOP/FIRE/RIGHT/LEFT) =", np.round(lg, 2))
            for n, i in zip(meta["units"], range(len(meta["units"]))):
                print(f"     h1 {n:14s} = {h1[i]:+.3f}")
            for j, nm in meta["h2_name"].items():
                print(f"     h2 {nm:20s} = {h2[j]:+.3f}")
        out[H] = dict(K=K, classes=[list(c) for c in classes], n_params=np_,
                      params_formula=ft, occupancy=occupancy(net, meta),
                      meta=dict(units=meta["units"], fams=meta["fams"],
                                n_units_used=meta["n_units_used"], n_h2_used=meta["n_h2_used"]),
                      synth=chk, params=p)
        if a.save:
            fn = Path(a.outdir) / f"atari_v2_w{H}.npz"
            np.savez(fn, **net)
            print("   已写", fn.name)
    with open(Path(a.outdir) / "atari_v2_build_report.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print("已写 atari_v2_build_report.json")


if __name__ == "__main__":
    main()
