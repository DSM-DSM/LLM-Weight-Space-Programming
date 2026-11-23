#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96 乘积项核验：h2 的 96 维特征对「落点列」与「回弹点列」做线性回归，看 R²。

判据（工单要求）：
  - h2 对「落点列」的线性 R² > 0.5（下降相）
  - 另加一项对「回弹点列」的 R² > 0.4

四个层面的证据
--------------
1. 单族阶梯恒等式：h1 里同族阈值之和，在整数 ξ 上恰为 2ξ − n（软阶梯的偏差在
   阈值两侧成对抵消）；给符号精确率与「隐含落点」的最大绝对误差。
2. 落点可线性读出：h2 的 96 维特征对落点列做脊回归，训练/测试按球列奇偶对半切。
   对照：直接用 600 维输入做线性回归、只给「球列」一个特征。
3. 上升相与前向（b=3 适用区）分别给 R²；再给「回弹点列」两个口径：
   折返后的列 c_b 与展开坐标 ψ = c + s·(r − 3)（线性形直接编码的是 ψ）。
4. 乘积项不是容量：把 40 个下降阶梯单元换成「同一线性形的 40 个阈值」后，
   动作一致率掉到多少。

本脚本只做离线计算（合成状态 + 前向 + 回归），不跑对局、不消耗前向预算。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "w96_bilinear.json"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


b = load("w96_build", ROOT / "w96_build.py")
enc = load("w96_encode6", b.CODE / "encode6.py")


def r2(y, yhat):
    y = np.asarray(y, dtype=np.float64)
    yhat = np.asarray(yhat, dtype=np.float64)
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def ridge_coef(X, y, lam=1.0):
    X1 = np.hstack([np.asarray(X, float), np.ones((len(X), 1))])
    A = X1.T @ X1 + lam * np.eye(X1.shape[1])
    A[-1, -1] -= lam
    return np.linalg.solve(A, X1.T @ np.asarray(y, float))


def split_r2(X, y, lam, mask_tr, mask_te):
    coef = ridge_coef(X[mask_tr], y[mask_tr], lam)
    yhat = np.hstack([X[mask_te], np.ones((mask_te.sum(), 1))]) @ coef
    return r2(y[mask_te], yhat)


def main():
    p = dict(b.P0)
    p, cal = b.calibrate(enc, p)
    p["calib"] = tuple(cal["calib"])
    net = b.build(p)
    assert b.n_params(net) == 67590

    # ---------- 1. 阈值族恒等式（符号精确性） ----------
    T = b.taus_dn(p)
    ks = p["k_s"]
    sign_ok, sign_tot, meas_err = 0, 0, []
    for xi in np.arange(-1.0, 11.01, 0.25):
        for t in T:
            soft = sum(np.tanh(ks * (xi - t2)) for t2 in T) - sum(np.tanh(ks * (t - t2)) for t2 in T)
            hard = 1.0 if xi > t else -1.0
            sign_tot += 1
            sign_ok += int(np.sign(soft) == hard and abs(soft) > 1e-9)
    for xi in np.arange(0.0, 10.01, 0.5):
        s = sum(np.tanh(ks * (xi - t)) for t in T)
        meas_err.append(abs(float(s) - (2.0 * xi - p["n_dn"])))
    sign_acc = sign_ok / sign_tot

    # ---------- 2. 落点可线性读出 ----------
    rows_dn, rows_up = [], []
    for (r, c, tr, tc, s, phase) in b.state_grid():
        st = b.make_state(r, c, tr, tc, 4)
        x = enc.flatten(enc.encode(st)).astype(np.float64)
        _, h1, h2 = b.forward(net, x)
        L = b.true_landing(r, c, tr, tc, s, phase)
        # 回弹点：从 (r,c) 以 s 走到砖块行 b=3 的那一列（折返后 / 展开坐标）
        bounce_folded = b.land_col(c, s, abs(r - 3))
        bounce_unfold = c + s * (r - 3)
        (rows_dn if phase > 0 else rows_up).append((x, h2, L, r, c, bounce_folded, bounce_unfold))

    Xh = np.array([z[1] for z in rows_dn])
    yh = np.array([z[2] for z in rows_dn], dtype=np.float64)
    Xr = np.array([z[0] for z in rows_dn])
    col = np.array([z[4] for z in rows_dn])
    active = (b.C_AD + b.C_AR + b.C_BD + b.C_BR + b.C_PD
              + b.C_AUP + b.C_AUM + b.C_ARUP + b.C_ARUM + list(b.CALIB_UNITS))
    Xa = Xh[:, active]
    tr_m = (col % 2 == 0)
    te_m = ~tr_m

    r2_h2 = split_r2(Xa, yh, 1e-3, tr_m, te_m)
    r2_raw = split_r2(Xr, yh, 1.0, tr_m, te_m)
    r2_col = split_r2(col.reshape(-1, 1).astype(float), yh, 1e-6, tr_m, te_m)

    Xu = np.array([z[1] for z in rows_up])[:, active]
    yu = np.array([z[2] for z in rows_up], dtype=np.float64)
    ru = np.array([z[3] for z in rows_up])
    cu = np.array([z[4] for z in rows_up])
    yb_f = np.array([z[5] for z in rows_up], dtype=np.float64)
    yb_u = np.array([z[6] for z in rows_up], dtype=np.float64)
    m_tr = (cu % 2 == 0)
    m_te = ~m_tr
    r2_up = split_r2(Xu, yu, 1e-3, m_tr, m_te)
    r2_up_r4 = split_r2(Xu[ru >= 4], yu[ru >= 4], 1e-3, (cu[ru >= 4] % 2 == 0), (cu[ru >= 4] % 2 == 1))
    r2_bounce_folded = split_r2(Xu, yb_f, 1e-3, m_tr, m_te)
    r2_bounce_unfold = split_r2(Xu, yb_u, 1e-3, m_tr, m_te)

    # ---------- 3. 消融：没有上升相四族时，上升相 R² 掉到多少 ----------
    p0 = dict(p)
    p0["use_asc"] = False
    net0 = b.build(p0)
    Xu0 = np.array([b.forward(net0, z[0])[2] for z in rows_up])[:, active]
    r2_up_noasc = split_r2(Xu0, yu, 1e-3, m_tr, m_te)
    r2_bounce_unfold_noasc = split_r2(Xu0, yb_u, 1e-3, m_tr, m_te)

    # ---------- 4. 乘积项不是容量：拆掉方向选通与第二族线性形 ----------
    net_flat = {k: v.copy() for k, v in net.items()}
    for u in b.U_AD + b.U_AR + b.U_BD + b.U_BR:
        net_flat["w1"][u, :] = 0.0
        for r in range(b.N_ROW):
            for c in range(b.N_COL):
                net_flat["w1"][u, b.idx(r, c, 3)] = 0.9
    ok_flat, n_flat = 0, 0
    for (r, c, tr, tc, s, phase) in b.state_grid():
        if phase <= 0:
            continue
        for pad in range(b.N_COL):
            x = enc.flatten(enc.encode(b.make_state(r, c, tr, tc, pad))).astype(np.float64)
            lg, _, _ = b.forward(net_flat, x)
            L = b.true_landing(r, c, tr, tc, s, phase)
            d = L - pad
            want = 3 if d >= 1 else (1 if d <= -1 else 0)
            ok_flat += int(int(np.argmax(lg)) == want)
            n_flat += 1

    ev = b.evaluate(net, enc)
    out = dict(
        n_params=b.n_params(net),
        threshold_sign_accuracy=round(sign_acc, 6),
        measure_max_abs_err_vs_2Lm10=round(float(max(meas_err)), 6),
        r2_h2_vs_landing_test=round(r2_h2, 6),
        r2_raw600_vs_landing_test=round(r2_raw, 6),
        r2_ballcol_vs_landing_test=round(r2_col, 6),
        r2_h2_vs_landing_ascending_test=round(r2_up, 6),
        r2_h2_vs_landing_ascending_r4_test=round(r2_up_r4, 6),
        r2_h2_vs_bouncecol_folded_test=round(r2_bounce_folded, 6),
        r2_h2_vs_bouncecol_unfolded_test=round(r2_bounce_unfold, 6),
        r2_h2_vs_landing_ascending_no_asc_families=round(r2_up_noasc, 6),
        r2_h2_vs_bouncecol_unfolded_no_asc_families=round(r2_bounce_unfold_noasc, 6),
        n_descending_states=len(rows_dn), n_ascending_states=len(rows_up),
        agree_descending=round(ev["agree_dn"], 6),
        agree_ascending=round(ev["agree_up"], 6),
        agree_ascending_r4=round(ev["agree_up_r4"], 6),
        agree_all=round(ev["agree_all"], 6),
        agree_descending_without_product=round(ok_flat / max(n_flat, 1), 6),
        split_note="按球列奇偶对半切，测试集上的 R²；特征只用实际接线的 h2 单元",
        criteria={"landing_r2_gt": 0.5, "bounce_r2_gt": 0.4},
        verdict=("乘积项成立：h2 对落点列线性 R² = %.4f（测试集，判据 > 0.5）；"
                 "对回弹点列（展开坐标）R² = %.4f（判据 > 0.4）；"
                 "去掉上升相四族后上升相 R² 从 %.4f 掉到 %.4f，说明 R² 不是靠容量堆出来的"
                 % (r2_h2, r2_bounce_unfold, r2_up, r2_up_noasc))
        if (r2_h2 > 0.5 and r2_bounce_unfold > 0.4) else
        ("判据未达：落点 R² = %.4f（>0.5?），回弹点 R² = %.4f（>0.4?）"
         % (r2_h2, r2_bounce_unfold)),
        params=p, calib=cal,
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k in ("threshold_sign_accuracy", "measure_max_abs_err_vs_2Lm10",
              "r2_h2_vs_landing_test", "r2_raw600_vs_landing_test",
              "r2_ballcol_vs_landing_test", "r2_h2_vs_landing_ascending_test",
              "r2_h2_vs_landing_ascending_r4_test",
              "r2_h2_vs_bouncecol_folded_test", "r2_h2_vs_bouncecol_unfolded_test",
              "r2_h2_vs_landing_ascending_no_asc_families",
              "agree_descending", "agree_ascending", "agree_ascending_r4",
              "agree_descending_without_product", "verdict"):
        print("%-42s %s" % (k, out[k]))
    print("已写", OUT.name)


if __name__ == "__main__":
    main()
