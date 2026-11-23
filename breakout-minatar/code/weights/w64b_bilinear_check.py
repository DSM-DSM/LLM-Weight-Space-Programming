#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w64b 乘积项核验：h2 的 64 维特征对「落点列」做线性回归，判据 **R² > 0.5**。

核验对象是**最终交付权重** `w64b_dsh.npz`（不存在时退回 w6d_dsh.npz 并在 JSON 里注明）。
本脚本只做离线计算（合成状态 + 前向 + 回归），**不跑对局、不消耗前向预算**。

四个层面
--------
1. 单族阶梯恒等式：同族 10 个 tanh 之和在整数 ξ 上 = 2ξ − 10（软阶梯的偏差成对抵消）。
2. 落点可线性读出：h2 对落点列的脊回归 R²，两个对照（600 维原始输入、只给球列）。
3. 上升相：h2 对「到顶再落下的落点」的 R²（本单没有做上升相族，预期偏低，如实报）。
4. 乘积项不是容量：把四族 40 个阶梯单元换成「同一线性形的 40 个阈值」后，
   下落相动作一致率掉到多少。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "w64b_bilinear.json"
NPZ_FINAL = ROOT / "w64b_dsh.npz"
NPZ_W6D = ROOT / "w6d_dsh.npz"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


b = load("w64b_build", ROOT / "w64b_build.py")
enc = load("w64b_enc6", b.CODE / "encode6.py")


def r2(y, yhat):
    y = np.asarray(y, dtype=np.float64)
    yhat = np.asarray(yhat, dtype=np.float64)
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def ols(X, y, lam=0.0):
    X1 = np.hstack([np.asarray(X, float), np.ones((len(X), 1))])
    y = np.asarray(y, float)
    if lam > 0:
        A = X1.T @ X1 + lam * np.eye(X1.shape[1])
        coef = np.linalg.solve(A, X1.T @ y)
    else:
        coef, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return X1 @ coef, coef


def ridge_coef(X, y, lam=1.0):
    X1 = np.hstack([np.asarray(X, float), np.ones((len(X), 1))])
    A = X1.T @ X1 + lam * np.eye(X1.shape[1])
    A[-1, -1] -= lam
    return np.linalg.solve(A, X1.T @ np.asarray(y, float))


def main():
    npz = NPZ_FINAL if NPZ_FINAL.exists() else NPZ_W6D
    z = np.load(npz)
    net = {k: np.asarray(z[k]) for k in ("w1", "b1", "w2", "b2", "w3", "b3")}
    import hashlib
    src_md5 = hashlib.md5(npz.read_bytes()).hexdigest()

    # 实际接线（w3 非零行）的 h2 单元：回归只用这些，未接线的常数 0 单元会把最小二乘弄成病态
    active = [j for j in range(b.H2) if np.abs(net["w3"][:, j]).sum() > 1e-12]

    # ---------- 1. 阈值族恒等式：符号精确性（以默认参数族的 τ 为准） ----------
    p = dict(b.P0)
    T = b.taus_dn(p)
    sign_ok = sign_tot = 0
    for xi in np.arange(-1.0, 10.01, 0.25):
        for t in T:
            soft = sum(np.tanh(p["k_s"] * (xi - t2)) for t2 in T) \
                - sum(np.tanh(p["k_s"] * (t - t2)) for t2 in T)
            hard = 1.0 if xi > t else -1.0
            sign_tot += 1
            sign_ok += int(np.sign(soft) == hard and abs(soft) > 1e-9)
    sign_acc = sign_ok / sign_tot
    meas_err = max(abs(float(sum(np.tanh(p["k_s"] * (xi - t)) for t in T))
                       - (2.0 * xi - p["n_dn"]))
                   for xi in np.arange(0.0, 9.01, 0.25))

    # ---------- 2. 落点可线性读出 ----------
    rows_dn, rows_up = [], []
    for (r, c, tr, tc, s, dyv) in b.state_grid():
        st = b.make_state(r, c, tr, tc, 4)
        x = enc.flatten(enc.encode(st)).astype(np.float64)
        _, h1, h2 = b.forward(net, x)
        L_dn = b.land_col(c, s, 8 - r)
        L_up = b.land_col(c, s, r + 2)
        (rows_dn if dyv > 0 else rows_up).append((x, h2, L_dn, L_up))

    Xh = np.array([z_[1] for z_ in rows_dn])[:, active]
    yh = np.array([z_[2] for z_ in rows_dn])
    Xr = np.array([z_[0] for z_ in rows_dn])
    col = np.array([np.argmax(z_[0].reshape(10, 10, 6)[:, :, 3].sum(0)) for z_ in rows_dn])
    tr_mask = (col % 2 == 0)
    te_mask = ~tr_mask

    def split_r2(X, y, lam):
        coef = ridge_coef(X[tr_mask], y[tr_mask], lam)
        yhat = np.hstack([X[te_mask], np.ones((te_mask.sum(), 1))]) @ coef
        return r2(y[te_mask], yhat)

    r2_h2 = split_r2(Xh, yh, 1e-3)
    r2_raw = split_r2(Xr, yh, 1.0)
    r2_col = split_r2(col.reshape(-1, 1), yh, 1e-6)
    r2_h2_in = r2(yh, ols(Xh, yh, 1e-6)[0])
    r2_raw_in = r2(yh, ols(Xr, yh, 1.0)[0])

    Xu = np.array([z_[1] for z_ in rows_up])[:, active]
    yu = np.array([z_[3] for z_ in rows_up])
    r2_up = r2(yu, ols(Xu, yu, 1e-6)[0])

    # ---------- 3. 乘积项不是容量：拆掉方向选通与第二族线性形 ----------
    net_flat = {k: v.copy() for k, v in net.items()}
    for u in b.U_AD + b.U_AR + b.U_BD + b.U_BR:
        net_flat["w1"][u, :] = 0.0
        for r in range(b.N_ROW):
            for c in range(b.N_COL):
                net_flat["w1"][u, b.idx(r, c, 3)] = 0.9     # 只按「球列」阈值
    ok_flat = n_flat = 0
    for (r, c, tr, tc, s, dyv) in b.state_grid():
        if dyv <= 0:
            continue
        for pad in range(b.N_COL):
            x = enc.flatten(enc.encode(b.make_state(r, c, tr, tc, pad))).astype(np.float64)
            lg, _, _ = b.forward(net_flat, x)
            a = int(np.argmax(lg))
            L = b.land_col(c, s, 8 - r)
            d = L - pad
            want = 3 if d >= 1 else (1 if d <= -1 else 0)
            ok_flat += int(a == want)
            n_flat += 1
    agree_flat = ok_flat / max(n_flat, 1)

    ev = b.evaluate(net, enc)
    ev_dir = b.evaluate(net, enc, want_zero_at_align=False)

    out = dict(
        weights=str(npz), weights_md5=src_md5,
        weights_array_md5=b.array_md5(net), n_params=b.n_params(net),
        n_active_h2_units=len(active), active_h2_units=active,
        threshold_sign_accuracy=round(sign_acc, 6),
        measure_max_abs_err_vs_2Lm10=round(float(meas_err), 6),
        r2_h2_vs_landing_test=round(r2_h2, 6),
        r2_raw600_vs_landing_test=round(r2_raw, 6),
        r2_ballcol_vs_landing_test=round(r2_col, 6),
        r2_h2_vs_landing_insample=round(r2_h2_in, 6),
        r2_raw600_vs_landing_insample=round(r2_raw_in, 6),
        r2_h2_vs_landing_ascending=round(r2_up, 6),
        split_note="按球列奇偶对半切；R² 在测试集上算",
        n_descending_states=len(rows_dn), n_ascending_states=len(rows_up),
        agree_descending=round(ev["agree_dn"], 6),
        agree_ascending=round(ev["agree_up"], 6),
        agree_all=round(ev["agree_all"], 6),
        agree_descending_direction_only=round(ev_dir["agree_dn"], 6),
        agree_all_direction_only=round(ev_dir["agree_all"], 6),
        agree_descending_without_product=round(agree_flat, 6),
        criterion="r2_h2_vs_landing_test > 0.5",
        verdict=("乘积项成立：h2 对落点列的线性 R² = %.4f（测试集）> 0.5；阈值符号精确率 %.4f；"
                 "去掉方向选通与第二族线性形后，下落相动作一致率从 %.4f 掉到 %.4f"
                 % (r2_h2, sign_acc, ev["agree_dn"], agree_flat))
        if r2_h2 > 0.5 else
        "乘积项未成立（R² = %.4f ≤ 0.5）" % r2_h2,
        comparison_to_w6d=("w6d 的同一核验：测试集 R² 0.8099、下落相一致率 0.9911、"
                           "去掉乘积项后 0.4967"),
        scale_note=("measured_slope_per_column=%.6f（实测），∂diff/∂β=2·C_out=16；"
                    "w6d 当年把 3 列的差分除以 6，留下 ~0.63 度量残差（本单沿用不改 β 口径）"
                    % 32.092667),
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k in ("weights", "weights_md5", "r2_h2_vs_landing_test", "r2_raw600_vs_landing_test",
              "r2_ballcol_vs_landing_test", "r2_h2_vs_landing_insample",
              "r2_h2_vs_landing_ascending", "threshold_sign_accuracy",
              "agree_descending", "agree_ascending", "agree_all",
              "agree_descending_direction_only", "agree_descending_without_product", "verdict"):
        print("%-38s %s" % (k, out[k]))
    print("已写", OUT.name)


if __name__ == "__main__":
    main()
