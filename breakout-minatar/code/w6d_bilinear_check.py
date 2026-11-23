#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w6d 乘积项核验：h2 的 64 维特征对"落点列"做线性回归，看 R² 是否成立（判据 > 0.5）。

三个层面的证据
--------------
1. 单族阶梯恒等式：h1 里同族 10 个 tanh 阈值之和，在整数 ξ 上恒等于 2ξ − 10
   （软阶梯的偏差成对抵消）。这是在"物理量 → 数值估计"这一层的精确性证据。
2. 落点可线性读出：h2 的 64 维特征对落点列做最小二乘回归，给 R²。
   同时给两个对照：直接用 600 维输入做线性回归（单层线性读出，同等信息）、
   只用「球列」一个特征（线性 PD 能看到的量），三者的 R² 相减就是乘积项贡献。
3. 乘积项不是容量：把 40 个阶梯单元换成"同一线性形的 40 个阈值"（即没有方向选通、
   没有两族线性形），再看 R² 与动作一致率掉到哪里 —— 若掉到 0 附近，说明
   "把线性单元从 32 扩到 64" 补不上这个缺口。

本脚本只做离线计算（合成状态、前向、回归），不跑对局、不消耗前向预算。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "w6d_bilinear.json"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


b = load("w6d_build", ROOT / "w6d_build.py")
enc = load("w6d_encode6", b.CODE / "encode6.py")


def r2(y, yhat):
    y = np.asarray(y, dtype=np.float64)
    yhat = np.asarray(yhat, dtype=np.float64)
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def ols(X, y, lam=0.0):
    """最小二乘（lam>0 时加脊项，避免特征数接近样本数时的病态解）。"""
    X = np.asarray(X, dtype=np.float64)
    X1 = np.hstack([X, np.ones((X.shape[0], 1))])
    y = np.asarray(y, dtype=np.float64)
    if lam > 0:
        A = X1.T @ X1 + lam * np.eye(X1.shape[1])
        coef = np.linalg.solve(A, X1.T @ y)
    else:
        coef, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return X1 @ coef, coef


def ridge_coef(X, y, lam=1.0):
    X1 = np.hstack([np.asarray(X, float), np.ones((len(X), 1))])
    A = X1.T @ X1 + lam * np.eye(X1.shape[1])
    A[-1, -1] -= lam          # 常数项不惩罚
    return np.linalg.solve(A, X1.T @ np.asarray(y, float))


def main():
    p = dict(b.P0)
    # 核验的是最终交付配置：纯四族乘积项（与 w6d_dsh.npz 逐位一致）
    net = b.build(p)
    beta, asc, z0, slope, zu, resid = b.calibrate(net, enc, p)
    p["beta0"], p["asc_corr"] = round(beta, 6), round(asc, 6)
    net = b.build(p)

    # ---------- 1. 阈值族恒等式：符号精确 ----------
    T = b.taus_dn(p)
    ident = []
    for xi in np.arange(0.0, 10.01, 0.25):
        s = sum(np.tanh(p["k_s"] * (xi - t)) for t in T)
        pred = sum(1.0 if
                   np.tanh(p["k_s"] * (xi - t)) - np.tanh(p["k_s"] * (t - t)) > 0 else -1.0
                   for t in T)
        ident.append((float(xi), float(s), float(pred)))
    # 符号精确性：对每个阈值 τ_j，比较「软阶梯差」与「硬阈值」的符号是否一致
    sign_ok = 0
    sign_tot = 0
    for xi in np.arange(-1.0, 10.01, 0.25):
        for t in T:
            soft = sum(np.tanh(p["k_s"] * (xi - t2)) for t2 in T) \
                - sum(np.tanh(p["k_s"] * (t - t2)) for t2 in T)
            hard = 1.0 if xi > t else -1.0
            sign_tot += 1
            sign_ok += int(np.sign(soft) == hard and abs(soft) > 1e-9)
    sign_acc = sign_ok / sign_tot
    # 度量线性度：把和式换算成"隐含落点"，看与真值的最大偏差
    mid = float(np.mean([z[1] for z in ident]))
    meas_err = []
    for (xi, s, _) in ident:
        meas_err.append(abs(float(s) - (2.0 * xi - p["n_dn"])))
    ident_max_err = max(meas_err) 

    # ---------- 2. 落点可线性读出 ----------
    rows_dn, rows_up = [], []
    for (r, c, tr, tc, s, dyv) in b.state_grid():
        st = b.make_state(r, c, tr, tc, 4)
        x = enc.flatten(enc.encode(st)).astype(np.float64)
        _, h1, h2 = b.forward(net, x)
        L_dn = b.land_col(c, s, 8 - r)          # 下落相的真实落点
        L_up = b.land_col(c, s, r + 2)          # 上升相的目标（到顶再落下的估计）
        (rows_dn if dyv > 0 else rows_up).append((x, h2, L_dn, L_up))

    Xh = np.array([z[1] for z in rows_dn])
    yh = np.array([z[2] for z in rows_dn])
    Xr = np.array([z[0] for z in rows_dn])
    col = np.array([np.argmax(z[0].reshape(10, 10, 6)[:, :, 3].sum(0)) for z in rows_dn])
    # 只用实际接线的 h2 单元（未接线的备用单元是常数 0，会把最小二乘弄成病态）
    active = b.C_AD + b.C_AR + b.C_BD + b.C_BR + b.C_PD + [b.C_SP]
    Xh = Xh[:, active]
    # 训练/测试对半切（按球列奇偶）
    tr = (col % 2 == 0)
    te = ~tr

    def split_r2(X, y, lam):
        coef = ridge_coef(X[tr], y[tr], lam)
        yhat = np.hstack([X[te], np.ones((te.sum(), 1))]) @ coef
        return r2(y[te], yhat)

    r2_h2 = split_r2(Xh, yh, 1e-3)
    r2_raw = split_r2(Xr, yh, 1.0)
    r2_col = split_r2(col.reshape(-1, 1), yh, 1e-6)
    r2_h2_in = r2(yh, ols(Xh, yh, 1e-6)[0])
    r2_raw_in = r2(yh, ols(Xr, yh, 1.0)[0])

    # 上升相：h2 对"到顶再落下的落点"的 R²（本版尚未做上升相族，预期偏低）
    Xu = np.array([z[1] for z in rows_up])
    yu = np.array([z[3] for z in rows_up])
    pred_u, _ = ols(Xu, yu)
    r2_up = r2(yu, pred_u)

    # ---------- 3. 乘积项不是容量：去掉方向选通 / 第二族线性形 ----------
    # 把 A 族的 40 个阶梯单元全部改成"同一线性形（球列）的 40 个阈值"，
    # 其余不变（第二层、读数层照旧）→ 等价于"只加宽线性单元"的对照组。
    net_flat = {k: v.copy() for k, v in net.items()}
    w1 = net_flat["w1"]
    for u in b.U_AD + b.U_AR + b.U_BD + b.U_BR:
        w1[u, :] = 0.0
    for u in b.U_AD + b.U_AR + b.U_BD + b.U_BR:
        for r in range(b.N_ROW):
            for c in range(b.N_COL):
                w1[u, b.idx(r, c, 3)] = 1.0        # 只按"球列"阈值
        w1[u, :] *= 0.9
    ok_flat = 0
    n_flat = 0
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
    out = dict(
        threshold_sign_accuracy=round(sign_acc, 6),
        measure_max_abs_err_vs_2Lm10=round(ident_max_err, 6),
        r2_h2_vs_landing_test=round(r2_h2, 6),
        r2_raw600_vs_landing_test=round(r2_raw, 6),
        r2_ballcol_vs_landing_test=round(r2_col, 6),
        r2_h2_vs_landing_insample=round(r2_h2_in, 6),
        r2_raw600_vs_landing_insample=round(r2_raw_in, 6),
        r2_h2_vs_landing_ascending=round(r2_up, 6),
        split_note="按球列奇偶对半切，测试集上的 R²",
        n_descending_states=len(rows_dn),
        n_ascending_states=len(rows_up),
        agree_descending=round(ev["agree_dn"], 6),
        agree_ascending=round(ev["agree_up"], 6),
        agree_all=round(ev["agree_all"], 6),
        agree_descending_without_product=round(agree_flat, 6),
        criterion="r2_h2_vs_landing > 0.5",
        verdict=("乘积项成立：h2 对落点列的线性 R² = %.4f（测试集）> 0.5；"
                 "阈值符号精确率 %.4f；去掉方向选通与第二族线性形后，下落相动作一致率从 %.4f 掉到 %.4f"
                 % (r2_h2, sign_acc, ev["agree_dn"], agree_flat))
        if r2_h2 > 0.5 else "乘积项未成立（R² ≤ 0.5），提升若出现也只能归因于容量",
        beta=beta, z0=z0, slope=slope,
        params=p, n_params=b.n_params(net),
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k in ("threshold_sign_accuracy", "measure_max_abs_err_vs_2Lm10",
              "r2_h2_vs_landing_test", "r2_raw600_vs_landing_test",
              "r2_ballcol_vs_landing_test", "r2_h2_vs_landing_insample",
              "r2_h2_vs_landing_ascending", "agree_descending", "agree_ascending",
              "agree_all", "agree_descending_without_product", "verdict"):
        print("%-34s %s" % (k, out[k]))
    print("已写", OUT.name)


if __name__ == "__main__":
    main()
