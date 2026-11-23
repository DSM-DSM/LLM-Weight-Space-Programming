#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w32 档「撞墙折返落点镜像族」接入（p2）。

背景
----
atari_A_build.WIDTH_FAMS[32] 刻意不含镜像族，所以 w32 档的 50 轮里
「落点 = 球列 ± (α(9.5−球行) + c0)」一旦越过 [0,9]，OVER/UNDER 闸门就把领先族
整个关掉，退回纯跟列 —— 这正是 w32(49.2260) 比 w128(56.7930) 低 7.567 分的结构性原因。

本模块**不改 atari_A_build.py**（保持 w64/96/128 与既有 50 轮口径不动），只在内存里
放宽 w32 的族表，并把同一套装配逻辑复用一遍。

单元账（H=32）
-------------
track_always=True（第 50 轮的定稿参数）：
    闸门单元 10 个 = PRES ABS LO DESC SP SM OVER_P OVER_M UNDER_P UNDER_M
    族        7 个 = TRACK_ALL / LO_LEAD_P / LO_LEAD_M / LO_LEAD_P_R /
                     LO_LEAD_M_R / LO_LEAD_P_L / LO_LEAD_M_L
    每族 2 个 h1 单元 ⇒ 10 + 14 = 24 ≤ 32；h2 = 2×7+1 = 15 ≤ 32  ✔ 装得下
track_always=False：
    闸门 12 个（多 HI）+ 族 8 个（多 HI_TRACK / LO_TRACK）⇒ 28 ≤ 32，h2 = 17  ✔

二次镜像（撞两次墙，ref_action 里的第 2、3 次折返）：
    还需 OVER2_P/UNDER2_P/OVER2_M/UNDER2_M 四个闸门 + 4 族×2 = 12 个单元
    ⇒ 24 + 12 = 36 > 32  ✘ 装不下（这就是「需要多少单元」的下界：≥36）

新增参数（默认值与 atari_A_build.P0 语义一致，不写就等于老口径）
--------------------------------------------------------------
    K_r_mult   越界选通斜率倍数（老代码硬写 2.0×K_g），默认 2.0
    w_fold     镜像族读数权重，None ⇒ 沿用 w_lead
    fold_phase 镜像族是否带 DESC 闸门（接球帧退回跟列），默认 True
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import atari_A_build as AB

D_IN, N_ROW, N_COL = AB.D_IN, AB.N_ROW, AB.N_COL

FAMS_32_NOFOLD = ["TRACK_ALL", "HI_TRACK", "LO_LEAD_P", "LO_LEAD_M", "LO_TRACK"]
FAMS_32_FOLD = ["TRACK_ALL", "HI_TRACK", "LO_LEAD_P", "LO_LEAD_M", "LO_TRACK",
                "LO_LEAD_P_R", "LO_LEAD_M_R", "LO_LEAD_P_L", "LO_LEAD_M_L"]
FOLD_NAMES = ("LO_LEAD_P_R", "LO_LEAD_M_R", "LO_LEAD_P_L", "LO_LEAD_M_L")


def _unit_plan(p, with_folds):
    """复用 AB.unit_plan，只把越界选通斜率换成可调倍数。"""
    q = dict(p)
    kg = float(q["K_g"])
    kmult = float(q.get("K_r_mult", 2.0))
    # AB.unit_plan 里 Kr 是硬写的 2.0*Kg；这里等价换算：先把 Kg 临时设成 Kr 再算 OVER/UNDER，
    # 但那样会污染其它单元，所以直接自己算这四个单元、其余仍走 AB.unit_plan。
    units, fams = AB.unit_plan(q, with_folds=with_folds)
    if abs(kmult - 2.0) > 1e-12:
        Kr = kmult * kg
        a = float(q["alpha"])
        base = a * 9.5 + q["lead_const"]
        fm = q["fold_margin"]
        units["OVER_P"] = dict(vec=Kr * (AB.CB - a * AB.CR), b=Kr * (base - 9.0 - fm))
        units["UNDER_P"] = dict(vec=-Kr * (AB.CB - a * AB.CR), b=-Kr * base - Kr * fm)
        units["OVER_M"] = dict(vec=Kr * (AB.CB + a * AB.CR), b=Kr * (-base - 9.0 - fm))
        units["UNDER_M"] = dict(vec=-Kr * (AB.CB + a * AB.CR), b=Kr * base - Kr * fm)
    return units, fams


def build_p2(p=None, fams_allowed=None, width=32):
    """与 AB.build 同一装配逻辑，但族表可由本模块指定（含镜像族）。"""
    p = dict(AB.P0 if p is None else p)
    H = int(width)
    fams_allowed = FAMS_32_FOLD if fams_allowed is None else list(fams_allowed)
    # 与 AB.build 同口径：族表里有镜像族才开越界选通（w32 的 50 轮没有镜像族，也没有 OVER 闸门）
    with_folds = any(n in FOLD_NAMES for n in fams_allowed)
    units, fams = _unit_plan(p, with_folds=with_folds)
    fams = [dict(f) for f in fams if f["name"] in fams_allowed]
    # 镜像族的读数权重 / 相位闸门可单独调
    w_fold = p.get("w_fold", None)
    for f in fams:
        if f["name"] in FOLD_NAMES:
            if w_fold is not None:
                f["gain"] = float(w_fold)
            if not p.get("fold_phase", True):
                f["gates"] = [g for g in f["gates"] if g[0] != "DESC"]
    need = {"PRES", "ABS"}
    for f in fams:
        for g, _s in f["gates"]:
            need.add(g)
    names = [n for n in ("SP", "SM", "DESC", "ASC", "LO", "HI", "OVER_P", "OVER_M",
                         "UNDER_P", "UNDER_M", "PRES", "ABS") if n in need]
    idx = {n: i for i, n in enumerate(names)}
    n_units = len(names) + 2 * len(fams)
    if n_units > H:
        raise ValueError(f"H={H} 容纳不下：需要 {n_units} 个 h1 单元（族={[f['name'] for f in fams]}）")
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

    w3 = np.zeros((AB.D_OUT, H))
    b3 = np.zeros(AB.D_OUT)
    Cc = p["C_out"]
    for j, f in enumerate(fams):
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
    meta = dict(units=names, fams=[f["name"] for f in fams], fam_slot=fam_slot,
                h2_name=h2_name, n_units_used=n_units, n_h2_used=n_h2, params=p,
                width=H)
    return net, meta


def occupancy(net, meta, width=32):
    """单元占用账：哪些 h1 行被谁占用、多少行是死的。"""
    H = int(width)
    used = {}
    nz = np.abs(net["w1"]).sum(axis=1)
    for n, i in zip(meta["units"], range(len(meta["units"]))):
        used[f"gate:{n}"] = i
    k = len(meta["units"])
    for f in meta["fams"]:
        used[f"fam:{f}:lo"] = k
        used[f"fam:{f}:hi"] = k + 1
        k += 2
    rows = [dict(row=int(i), role=r, l1=float(nz[i])) for r, i in used.items()]
    dead = [int(i) for i in range(H) if nz[i] == 0.0]
    h2_nz = np.abs(net["w2"]).sum(axis=1)
    return dict(width=H, n_h1_used=int(len(used)), n_h1_dead=int(len(dead)),
                dead_rows=dead, rows=rows,
                n_h2_used=int((h2_nz > 0).sum()),
                h2_named=meta["h2_name"])


def capacity_table():
    """各构造需要多少单元（给「32 装不下」这类断言留硬数字）。"""
    base = dict(AB.P0)
    out = []
    for ta in (True, False):
        for folds in (False, True):
            p = dict(base, track_always=ta, use_folds=folds, use_lead=True)
            q = dict(p, use_folds=folds)
            units, fams = AB.unit_plan(q, with_folds=folds)
            fams = [f for f in fams if f["name"] in FAMS_32_FOLD]
            need = {"PRES", "ABS"}
            for f in fams:
                for g, _s in f["gates"]:
                    need.add(g)
            n_h1 = len(need) + 2 * len(fams)
            out.append(dict(track_always=ta, folds=folds, n_gates=len(need),
                            n_fams=len(fams), fams=[f["name"] for f in fams],
                            n_h1=n_h1, n_h2=2 * len(fams) + 1,
                            fits=n_h1 <= 32 and 2 * len(fams) + 1 <= 32))
    # 二次镜像：单折 24 单元 + 4 个 OVER2/UNDER2 闸门 + 4 族×2
    out.append(dict(track_always=True, folds="double", n_gates=14, n_fams=11,
                    fams=[], n_h1=14 + 2 * 11, n_h2=2 * 11 + 1, fits=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=None, help="JSON 覆盖 P0（或用 --from-rounds 取第 50 轮定稿参数）")
    ap.add_argument("--from-rounds", default=None, help="atari_A_w32_rounds.json，取 final_params")
    ap.add_argument("--fams", default="fold", choices=["fold", "nofold"])
    ap.add_argument("--equiv-npz", default=None, help="与给定 npz 逐数组比对（等价性自检）")
    ap.add_argument("--save", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    p = dict(AB.P0)
    if a.from_rounds:
        p.update(json.load(open(a.from_rounds, encoding="utf-8"))["final_params"])
    if a.params:
        p.update(json.loads(a.params))
    fams = FAMS_32_FOLD if a.fams == "fold" else FAMS_32_NOFOLD
    if a.fams == "nofold":
        p["use_folds"] = False
    net, meta = build_p2(p, fams_allowed=fams)
    occ = occupancy(net, meta)
    rep = dict(n_params=AB.n_params(net), formula=AB.formula_params(32),
               meta=dict(units=meta["units"], fams=meta["fams"],
                         n_units_used=meta["n_units_used"], n_h2_used=meta["n_h2_used"]),
               occupancy=occ, capacity=capacity_table(), params=p)
    print(f"参数量 {AB.n_params(net):,}（算式 {AB.formula_params(32):,}）")
    print(f"h1 单元 {meta['n_units_used']}/32，h2 单元 {meta['n_h2_used']}/32，"
          f"族 {meta['fams']}")
    print(f"占用 h1 {occ['n_h1_used']}，死行 {occ['n_h1_dead']}：{occ['dead_rows']}")
    chk = AB.synth_check(net, meta, p, verbose=True)
    rep["synth"] = chk
    if a.equiv_npz:
        z = np.load(a.equiv_npz)
        same = {}
        for k in ("w1", "b1", "w2", "b2", "w3", "b3"):
            same[k] = bool(np.array_equal(z[k], net[k]))
        rep["equiv"] = dict(npz=a.equiv_npz, same=same,
                            all_same=bool(all(same.values())),
                            max_abs_diff=float(max(np.abs(z[k] - net[k]).max()
                                                   for k in same)))
        print("等价性自检：", json.dumps(rep["equiv"], ensure_ascii=False))
    if a.save:
        np.savez(a.save, **net)
        print("已写", a.save)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=1, default=float)
        print("已写", a.out)


if __name__ == "__main__":
    main()
