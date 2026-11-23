#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w32b 乘积项自证：h2 的 32 维特征对「落点列」做线性回归，判据 R² > 0.5。

三个层面
--------
1. **落点可线性读出**：在合成下降相状态上，用 h2（已接线的单元）对真实落点列 L
   做岭回归，按球列奇偶对半切，报测试集 R²。两个对照：
   - 直接用 600 维输入做线性回归（单层线性读出的上限）；
   - 只用「球列」一个特征（w6c 那种 PD 律能看到的量）。
2. **动作一致率**：同一批状态上比较「网络 argmax」与「理想动作」（落点 > 挡板 → 右，
   < → 左，= → 不动），报下降相 / 上升相。
3. **去掉乘积项会掉到哪**：把四条线性形全部退化成「球列」（即只做 PD），
   同样口径再测 R² 与一致率 —— 两者之差就是乘积项的贡献，而不是容量。

本脚本只做离线计算（合成状态 + 前向 + 回归），不跑对局、不消耗前向预算。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "w32b_bilinear.json"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


b = load("w32b_build", ROOT / "w32b_build.py")
enc = b._load_encode()


def r2(y, yhat):
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def ridge_coef(X, y, lam=1.0):
    X1 = np.hstack([np.asarray(X, float), np.ones((len(X), 1))])
    A = X1.T @ X1 + lam * np.eye(X1.shape[1])
    A[-1, -1] -= lam
    return np.linalg.solve(A, X1.T @ np.asarray(y, float))


def split_r2(X, y, tr, lam):
    coef = ridge_coef(X[tr], y[tr], lam)
    yhat = np.hstack([X[~tr], np.ones(((~tr).sum(), 1))]) @ coef
    return r2(y[~tr], yhat)


def collect(net, p, phase="desc", pad=None):
    """合成状态 → (x600, h2, 真实落点, 球列, 动作)。"""
    rows = []
    for (r, c, tr_, tc, s, ph) in b.state_grid(p):
        if ph != phase:
            continue
        pads = [pad] if pad is not None else list(range(b.N_COL))
        for pad_v in pads:
            st = b.make_state(r, c, tr_, tc, pad_v)
            x = enc.flatten(enc.encode(st)).astype(np.float64)
            lg, h1, h2 = b.forward(net, x)
            L = b.true_landing(r, c, s, ph, p)
            rows.append((x, h2, L, c, int(np.argmax(lg)), pad_v))
    return rows


def active_units(net):
    """已接线的 h2 单元 = w2 该行非零（空行是恒 0 的备用单元，会让最小二乘病态）。"""
    return np.where(np.abs(net["w2"]).sum(1) > 1e-12)[0].tolist()


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else max(b.ROUND_EDITS)
    net, p, meta = b.build_round(k)
    print("核验轮次 R%d（%s），参数量 %d" % (k, meta["mode"], b.n_params(net)))

    rows = collect(net, p, "desc")
    Xh = np.array([z[1] for z in rows])
    yh = np.array([z[2] for z in rows])
    Xr = np.array([z[0] for z in rows])
    col = np.array([z[3] for z in rows], float)
    act = np.array([z[4] for z in rows])
    pad = np.array([z[5] for z in rows], float)
    want = np.where(yh > pad, 3, np.where(yh < pad, 1, 0))

    # 只用「对读数有贡献」的 h2 单元（空单元恒为 0 会让最小二乘病态）
    act_u = active_units(net)
    Xhu = Xh[:, act_u]
    tr = (col.astype(int) % 2 == 0)

    r2_h2 = split_r2(Xhu, yh, tr, 1e-3)
    r2_raw = split_r2(Xr, yh, tr, 1.0)
    r2_col = split_r2(col.reshape(-1, 1), yh, tr, 1e-6)
    coef = ridge_coef(Xhu, yh, 1e-3)
    r2_h2_in = r2(yh, np.hstack([Xhu, np.ones((len(yh), 1))]) @ coef)
    agree_desc = float((act == want).mean())

    # 上升相（只报一致率：t_up 是可调常数，合成状态的真值也随它变，不能当物理真值）
    rows_up = collect(net, p, "asc")
    agree_asc = float((np.array([z[4] for z in rows_up]) ==
                       np.where(np.array([z[2] for z in rows_up]) > np.array([z[5] for z in rows_up]), 3,
                                np.where(np.array([z[2] for z in rows_up]) < np.array([z[5] for z in rows_up]), 1, 0))).mean())

    # ---- 对照：把四条线性形退化成「球列」，即只做 PD ----
    p_pd = dict(p)
    p_pd["use_product"] = False
    net_pd = b.build(p_pd)
    rows_pd = collect(net_pd, p_pd, "desc")
    Xh_pd = np.array([z[1] for z in rows_pd])[:, active_units(net_pd)]
    Xr_pd = np.array([z[0] for z in rows_pd])
    col_pd = np.array([z[3] for z in rows_pd], float)
    act_pd = np.array([z[4] for z in rows_pd])
    pad_pd = np.array([z[5] for z in rows_pd], float)
    yh_pd = np.array([z[2] for z in rows_pd])
    want_pd = np.where(yh_pd > pad_pd, 3, np.where(yh_pd < pad_pd, 1, 0))
    r2_h2_pd = split_r2(Xh_pd, yh_pd, (col_pd.astype(int) % 2 == 0), 1e-3)
    agree_pd = float((act_pd == want_pd).mean())

    out = dict(
        round=k,
        mode=meta["mode"],
        n_params=b.n_params(net),
        n_states_desc=int(len(rows)),
        n_states_asc=int(len(rows_up)),
        active_h2_units=act_u,
        criterion="r2_h2_vs_landing_test > 0.5",
        r2_h2_vs_landing_test=round(float(r2_h2), 6),
        r2_h2_vs_landing_insample=round(float(r2_h2_in), 6),
        r2_raw600_vs_landing_test=round(float(r2_raw), 6),
        r2_ballcol_vs_landing_test=round(float(r2_col), 6),
        agree_desc=round(agree_desc, 6),
        agree_asc=round(agree_asc, 6),
        r2_h2_vs_landing_test_without_product=round(float(r2_h2_pd), 6),
        agree_desc_without_product=round(agree_pd, 6),
        split_note="按球列奇偶对半切；测试集上的 R²",
        params={k2: p[k2] for k2 in ("t_up", "t_off", "stay", "C", "dz", "k_sig", "k_g", "k_w",
                                     "k_f", "k_v", "Kc", "K_off", "use_fold", "use_wall", "use_meas")},
    )
    out["verdict"] = (
        "乘积项成立：h2 对落点列的线性 R² = %.4f（测试集）> 0.5，下降相动作一致率 %.4f；"
        "把四条线性形退化成「球列」（只做 PD）后 R² 掉到 %.4f、一致率掉到 %.4f"
        % (r2_h2, agree_desc, r2_h2_pd, agree_pd)
    ) if r2_h2 > 0.5 else (
        "乘积项未达到 R² > 0.5 的门槛（实测 %.4f），如实记录" % r2_h2
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for key in ("r2_h2_vs_landing_test", "r2_h2_vs_landing_insample", "r2_raw600_vs_landing_test",
                "r2_ballcol_vs_landing_test", "agree_desc", "agree_asc",
                "r2_h2_vs_landing_test_without_product", "agree_desc_without_product", "verdict"):
        print("%-42s %s" % (key, out[key]))
    print("已写", OUT.name)


if __name__ == "__main__":
    main()
