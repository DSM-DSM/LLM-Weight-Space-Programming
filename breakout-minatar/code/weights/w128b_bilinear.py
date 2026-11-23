#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w128b 自证（不跑局、不改权重）：把「构造是否真的算出落点/回弹点」与「w3 是否真读回弹族」分开量。

四项判据（工单要求）：
  1 h2 对落点列 R² > 0.5
  2 h2 对回弹点列 R² > 0.4
  3 **w3 对回弹族的权重 L1 > 0**（上一版这里是 0，这是本单唯一的硬差别）
  4 合成状态下降相一致率 > 0.9

做法：在合成状态网格上按**相位分组**取「实际接线的 h2 单元」作特征（下降相只用下降四族、
上升相用上升四族 + 回弹四族、回弹点列只用回弹四族），岭回归拟合，按球列奇偶对半切报测试集 R²。
另给三个对照（原始 600 维、只用球列、把上升/回弹整块关掉的同容量版本），用来排除「R² 是容量堆出来的」。
输出 w128b_bilinear.json。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CODE = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\code")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


B = load("w128b_bi_build", ROOT / "w128b_build.py")
enc = load("w128b_bi_enc", CODE / "encode6.py")


def r2(y, yhat):
    y = np.asarray(y, dtype=np.float64)
    yhat = np.asarray(yhat, dtype=np.float64)
    ssr = float(((y - yhat) ** 2).sum())
    sst = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ssr / sst if sst > 0 else float("nan")


def fit_eval(X, y, split, lam=1e-2):
    """按奇偶切分拟合/评估；特征先标准化，加岭项（特征数与样本数同量级，必须正则）。"""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu, sd = X[~split].mean(0), X[~split].std(0)
    sd[sd < 1e-9] = 1.0
    Z = (X - mu) / sd
    A = np.hstack([Z, np.ones((Z.shape[0], 1))])
    Atr, ytr = A[~split], y[~split]
    Ate, yte = A[split], y[split]
    w = np.linalg.solve(Atr.T @ Atr + lam * len(ytr) * np.eye(A.shape[1]), Atr.T @ ytr)
    return dict(n_tr=int((~split).sum()), n_te=int(split.sum()), n_feat=int(X.shape[1]),
                r2_test=round(r2(yte, Ate @ w), 6),
                r2_insample=round(r2(ytr, Atr @ w), 6))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=None,
                    help="参数快照（相对 w128b_round_data/）；默认取交付权重对应的那一轮")
    a = ap.parse_args()
    budget = json.loads((ROOT / "w128b_forward_budget.json").read_text(encoding="utf-8-sig"))
    last = max(u["round"] for u in budget["used"])
    cand = ROOT / ("w128b_round_data/w128b_params_round%d.json" % last)
    if a.params:
        cand = ROOT / a.params
    pfile = cand
    params = json.loads(pfile.read_text(encoding="utf-8-sig"))
    net, p, comps = B.make_net(enc, params, verbose=False)
    L = B.layout(p)
    off_hi, off_bc, off_up2 = B.family_offsets(p)

    FEAT = {
        "desc": ["C_AD", "C_AR", "C_BD", "C_BR"],
        "asc": ["C_AUP_S", "C_AUP_F", "C_AUM_S", "C_AUM_F"],
        "bc": ["C_BCP", "C_BCP_F", "C_BCM", "C_BCM_F"],
    }
    rows = {k: [] for k in FEAT}
    y_land, y_bc, y_ball, split, ph = [], [], [], [], []
    Xraw = []
    for (r, c, tr, tc, s, dyv) in B.state_grid(include_asc=True, include_stale=True):
        Ltrue = B.true_landing(r, c, s, dyv, off_hi if dyv < 0 else 2.0)
        cb = B.bounce_col(r, c, s, off_bc)
        x = enc.flatten(enc.encode(B.make_state(r, c, tr, tc, 4))).astype(np.float64)
        _, _, h2 = B.forward(net, x)
        for k, names in FEAT.items():
            rows[k].append(np.concatenate([h2[L[n]] for n in names]))
        y_land.append(Ltrue)
        y_bc.append(cb)
        y_ball.append(c)
        split.append(bool(c % 2))
        ph.append(dyv)
        Xraw.append(x)
    y_land = np.asarray(y_land)
    y_bc = np.asarray(y_bc)
    split = np.asarray(split)
    ph = np.asarray(ph)
    y_ball = np.asarray(y_ball)
    Xraw = np.asarray(Xraw)

    tests = {}
    # 下降相：只用下降四族
    mD = ph > 0
    Xd = np.asarray(rows["desc"])
    tests["landing_desc"] = fit_eval(Xd[mD], y_land[mD], split[mD])
    # 上升相：上升四族 + 回弹四族
    mA = ph < 0
    Xa = np.concatenate([np.asarray(rows["asc"]), np.asarray(rows["bc"])], axis=1)
    tests["landing_asc"] = fit_eval(Xa[mA], y_land[mA], split[mA])
    # 回弹点列（上升相）：只用回弹四族
    Xbc = np.asarray(rows["bc"])
    tests["bounce_col_asc"] = fit_eval(Xbc[mA], y_bc[mA], split[mA])
    # 全部相位、全部接线单元（= 判据 1 的口径）
    Xall = np.concatenate([Xd, Xa], axis=1)
    tests["landing_all"] = fit_eval(Xall, y_land, split)
    # 对照
    tests["landing_ballcol_only"] = fit_eval(y_ball.reshape(-1, 1), y_land, split)
    tests["landing_raw600"] = fit_eval(Xraw, y_land, split, lam=1.0)

    # 对照：把上升族与回弹族整块关掉（单元仍在、读数权重 0）
    p_no = dict(p)
    p_no["use_bounce"] = False
    p_no["use_asc"] = False
    p_no["off_bias"] = 0.0
    net_no, p_no, _ = B.make_net(enc, p_no, verbose=False)
    L_no = B.layout(p_no)
    Xno = []
    for (r, c, tr, tc, s, dyv) in B.state_grid(include_asc=True, include_stale=True):
        x = enc.flatten(enc.encode(B.make_state(r, c, tr, tc, 4))).astype(np.float64)
        _, _, h2 = B.forward(net_no, x)
        Xno.append(np.concatenate([h2[L_no[n]] for n in FEAT["desc"] + FEAT["asc"]]))
    tests["landing_no_asc_no_bounce"] = fit_eval(np.asarray(Xno), y_land, split)

    # 读数精度（比代数恒等式更直接）：下降相逐帧 |L̂ − L| 的最大值与分位（r=9 不存在，排除）
    errs = []
    for (r, c, tr, tc, s, dyv) in B.state_grid(include_asc=False):
        if r >= 9:
            continue
        Ld = B.true_landing(r, c, s, 1, off_hi)
        x = enc.flatten(enc.encode(B.make_state(r, c, tr, tc, 4))).astype(np.float64)
        lg = B.forward(net, x)[0]
        errs.append(abs(4 + float(lg[3] - lg[1]) / (4.0 * p["C_out"]) - Ld))
    errs = np.asarray(errs)
    ident = dict(n=int(errs.size), max_abs_err=round(float(errs.max()), 4),
                 p99_abs_err=round(float(np.percentile(errs, 99)), 4),
                 share_within_05=round(float((errs <= 0.5).mean()), 4))

    ev = B.evaluate(net, enc, off_hi if p["use_asc"] else 2.0)
    ev_nofix = B.evaluate(B.build({**p, "phase_fix": False, "dir_wall_fix": False}), enc,
                          off_hi if p["use_asc"] else 2.0)
    l1 = B.readout_l1(p)

    passes = dict(
        landing_gt05=bool(tests["landing_all"]["r2_test"] > 0.5),
        bounce_gt04=bool(tests["bounce_col_asc"]["r2_test"] > 0.4),
        w3_bounce_l1_gt0=bool(l1["bounce"] > 0.0),
        agree_dn_gt09=bool(ev["agree_dn"] > 0.9),
    )
    out = dict(
        params_snapshot=str(pfile.relative_to(ROOT)).replace("\\", "/"),
        n_params=B.n_params(net),
        criterion=dict(landing_gt=0.5, bounce_gt=0.4, w3_bounce_l1_gt=0.0, agree_dn_gt=0.9,
                       split="合成状态按球列奇偶对半切，报测试集 R²；特征只用实际接线的 h2 单元；"
                             "岭回归（特征数与样本数同量级，必须正则）"),
        tests=tests,
        readout_accuracy_desc=ident,
        readout_l1=l1,
        agree_descending=round(ev["agree_dn"], 6),
        agree_ascending=round(ev["agree_up"], 6),
        agree_all=round(ev["agree_all"], 6),
        agree_descending_without_phase_dir_fix=round(ev_nofix["agree_dn"], 6),
        precision_dn=round(ev["tight_dn"], 6),
        precision_up=round(ev["tight_up"], 6),
        bias_dn=round(ev["bias_dn"], 6),
        bias_up=round(ev["bias_up"], 6),
        n_states=ev["n"],
        comps=comps,
        beta=p["beta0"],
        passes=passes,
    )
    out["verdict"] = "；".join("%s：%s" % (k, "过" if v else "不过") for k, v in passes.items())
    (ROOT / "w128b_bilinear.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                              encoding="utf-8")

    print("参数快照：%s（β=%.3f，%d 状态）" % (out["params_snapshot"], p["beta0"], ev["n"]))
    print("R² 测试集：")
    for k, v in tests.items():
        print("  %-26s R² = %+8.4f（样本内 %+8.4f，%d 特征，n_tr=%d n_te=%d）"
              % (k, v["r2_test"], v["r2_insample"], v["n_feat"], v["n_tr"], v["n_te"]))
    print("下降相读数 |L̂−L|：最大 %.3f 列、p99 %.3f 列、≤0.5 列占 %.4f（n=%d）"
          % (ident["max_abs_err"], ident["p99_abs_err"], ident["share_within_05"], ident["n"]))
    print("w3 L1：上升 %.1f / **回弹 %.1f** / 深度2 %.1f" % (l1["asc"], l1["bounce"], l1["depth2"]))
    print("合成状态一致率：下降 %.4f（关掉相位/方向修正后 %.4f） / 上升 %.4f / 全体 %.4f"
          % (ev["agree_dn"], ev_nofix["agree_dn"], ev["agree_up"], ev["agree_all"]))
    print("读数精度（≤0.5 列）：下降 %.4f / 上升 %.4f；偏置 %+.3f / %+.3f"
          % (ev["tight_dn"], ev["tight_up"], ev["bias_dn"], ev["bias_up"]))
    print("判据：" + out["verdict"])
    print("已写 w128b_bilinear.json")


if __name__ == "__main__":
    main()
