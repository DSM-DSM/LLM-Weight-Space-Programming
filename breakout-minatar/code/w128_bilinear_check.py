#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w128 乘积项与回弹族核验：h2 特征对三个量做线性回归，看 R² 是否过判据。

三个被判的自证量（都在合成状态上算，不跑局、不消耗前向预算）
  1 落点列 L      ：到第 8 行时的球列 = path(c, dx, t)
  2 回弹点列 cb   ：球折返那一帧所在的列
  3 撞顶后第一帧列：折返之后第一帧所在的列

判据（工单要求）
  h2 → 落点列   R² > 0.5
  h2 → 回弹点列 R² > 0.4
  h2 → 撞顶后第一帧列 R² > 0.4

三层证据
  1 单族阶梯恒等式：同族 n 个软阈值之和 ≈ 2·k − n，与硬阈值计数逐点比，给符号精确率与最大偏差。
  2 可线性读出：h2（128 维里已接线的那些）对三个量做最小二乘（测试集按球列奇偶对半切），
    另给两个对照：600 维原始输入直接线性回归、只用「球列」一个特征。
  3 乘积项不是容量：把下降四族的 40 个阶梯单元换成「同一线性形（球列）的 40 个阈值」
    （等于没有方向选通、没有第二族线性形），再看下降相动作一致率掉到哪。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "w128_bilinear.json"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


b = load("w128_build", ROOT / "w128_build.py")
enc = load("w128_encode6", b.CODE / "encode6.py")


def r2(y, yhat):
    y = np.asarray(y, dtype=np.float64)
    yhat = np.asarray(yhat, dtype=np.float64)
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def ridge_fit(X, y, lam=1.0):
    X1 = np.hstack([np.asarray(X, float), np.ones((len(X), 1))])
    A = X1.T @ X1 + lam * np.eye(X1.shape[1])
    A[-1, -1] -= lam
    return np.linalg.solve(A, X1.T @ np.asarray(y, float))


def split_r2(X, y, mask_tr, mask_te, lam=1e-3):
    coef = ridge_fit(X[mask_tr], y[mask_tr], lam)
    yhat = np.hstack([X[mask_te], np.ones((int(mask_te.sum()), 1))]) @ coef
    return r2(y[mask_te], yhat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=None,
                    help="用哪一轮的参数快照（默认取已跑过的最后一轮）")
    a = ap.parse_args()

    # 取参数快照：默认最后一轮
    if a.round is None:
        ks = [int(p.stem.split("round")[-1])
              for p in (ROOT / "w128_round_data").glob("w128_params_round*.json")]
        a.round = max(ks) if ks else 0
    snap = ROOT / "w128_round_data" / ("w128_params_round%d.json" % a.round)
    params = dict(b.P0)
    if snap.exists():
        params.update(json.loads(snap.read_text(encoding="utf-8")))
    net, p, comps = b.make_net(enc, params, verbose=False)
    print("用第 %d 轮参数快照：%s（参数量 %d）" % (a.round, snap.name, b.n_params(net)))

    # ---------- 1. 阈值阶梯恒等式 ----------
    T = b.taus_dn(p)
    TU = b.taus_up(p)
    dn_err, dn_sign_ok, dn_sign_tot = [], 0, 0
    for xi in np.arange(-1.0, 10.01, 0.25):
        s = sum(np.tanh(p["k_s"] * (xi - t)) for t in T)
        k = int(sum(1 for t in T if xi > t))
        dn_err.append(abs(float(s) - (2.0 * k - len(T))))
        for t in T:
            soft = s - sum(np.tanh(p["k_s"] * (t - t2)) for t2 in T)
            hard = 1.0 if xi > t else -1.0
            dn_sign_tot += 1
            dn_sign_ok += int(np.sign(soft) == hard and abs(soft) > 1e-9)
    up_err = []
    for xi in np.arange(-1.0, 12.01, 0.25):
        s = sum(np.tanh(p["k_s"] * (xi - t)) for t in TU)
        k = int(sum(1 for t in TU if xi > t))
        up_err.append(abs(float(s) - (2.0 * k - len(TU))))

    # ---------- 2. 三个量的可线性读出 ----------
    active = sorted(set(b.C_AD + b.C_AR + b.C_BD + b.C_BR + b.C_PD + [b.C_SP]
                        + b.C_AUP_S + b.C_AUP_F + b.C_AUM_S + b.C_AUM_F
                        + b.C_BCP + b.C_BCM + b.C_MASKS
                        + b.C_AUP0_S + b.C_AUP0_F + b.C_AUM0_S + b.C_AUM0_F))
    rows = []
    for (r, c, tr, tc, s, dyv) in b.state_grid(include_asc=True):
        st = b.make_state(r, c, tr, tc, 4)
        x = enc.flatten(enc.encode(st)).astype(np.float64)
        _, h1, h2 = b.forward(net, x)
        T_turn = p["turn_hi"] if r >= p["turn_hi"] else p["turn_lo"]
        L = b.true_landing(r, c, s, dyv, p["turn_hi"])
        cb = b.path(c, s, max(r - T_turn, 0))
        f1 = b.path(c, s, max(r - T_turn, 0) + 1)
        rows.append((x, h2, L, cb, f1, dyv, c))

    Xh = np.array([z[1] for z in rows])[:, active]
    Xr = np.array([z[0] for z in rows])
    yL = np.array([z[2] for z in rows], dtype=float)
    ycb = np.array([z[3] for z in rows], dtype=float)
    yf1 = np.array([z[4] for z in rows], dtype=float)
    dyv = np.array([z[5] for z in rows])
    ccol = np.array([z[6] for z in rows], dtype=float)
    tr_mask = (ccol % 2 == 0)
    te_mask = ~tr_mask

    out_tests = {}
    for name, y, sub in (("landing", yL, np.ones(len(yL), bool)),
                         ("landing_dn", yL, dyv > 0),
                         ("landing_up", yL, dyv < 0),
                         ("bounce_col_up", ycb, dyv < 0),
                         ("first_after_top_up", yf1, dyv < 0),
                         ("bounce_col_all", ycb, np.ones(len(ycb), bool))):
        mtr = tr_mask & sub
        mte = te_mask & sub
        h2_r2 = split_r2(Xh, y, mtr, mte, 1e-3)
        raw_r2 = split_r2(Xr, y, mtr, mte, 1.0)
        col_r2 = split_r2(ccol.reshape(-1, 1), y, mtr, mte, 1e-6)
        in_r2 = r2(y[sub], np.hstack([Xh[sub], np.ones((int(sub.sum()), 1))])
                   @ ridge_fit(Xh[sub], y[sub], 1e-3))
        out_tests[name] = dict(
            n=int(sub.sum()),
            r2_h2=round(h2_r2, 6),
            r2_raw600=round(raw_r2, 6),
            r2_ballcol=round(col_r2, 6),
            r2_h2_insample=round(in_r2, 6),
        )

    # ---------- 3. 乘积项不是容量 ----------
    ev = b.evaluate(net, enc)
    net_flat = {k: v.copy() for k, v in net.items()}
    w1 = net_flat["w1"]
    for u in b.U_AD + b.U_AR + b.U_BD + b.U_BR:
        w1[u, :] = 0.0
        for r in range(b.N_ROW):
            for c in range(b.N_COL):
                w1[u, b.idx(r, c, 3)] = p["k_s"] * c     # 只按球列阈值（无方向/第二线性形）
    ok_flat, n_flat = 0, 0
    for (r, c, tr, tc, s, dyv) in b.state_grid(include_asc=True):
        if dyv <= 0:
            continue
        L = b.true_landing(r, c, s, dyv)
        for pad in range(b.N_COL):
            x = enc.flatten(enc.encode(b.make_state(r, c, tr, tc, pad))).astype(np.float64)
            lg, _, _ = b.forward(net_flat, x)
            want = 3 if L - pad >= 1 else (1 if L - pad <= -1 else 0)
            ok_flat += int(int(np.argmax(lg)) == want)
            n_flat += 1
    agree_flat = ok_flat / max(n_flat, 1)

    crit = dict(landing=r2 is not None, note="")
    verdicts = []
    passes = {
        "landing>0.5": out_tests["landing"]["r2_h2"] > 0.5,
        "bounce>0.4": out_tests["bounce_col_all"]["r2_h2"] > 0.4,
        "first_after_top>0.4": out_tests["first_after_top_up"]["r2_h2"] > 0.4,
    }
    for k, v in passes.items():
        verdicts.append("%s：%s" % (k, "过" if v else "未过"))

    out = dict(
        params_round=a.round,
        n_params=b.n_params(net),
        criterion=dict(landing_gt=0.5, bounce_gt=0.4, first_after_top_gt=0.4,
                       split="合成状态按球列奇偶对半切，报测试集 R²"),
        threshold_identity=dict(
            dn_max_abs_err_vs_2k_minus_n=round(max(dn_err), 6),
            dn_sign_accuracy=round(dn_sign_ok / max(dn_sign_tot, 1), 6),
            up_max_abs_err_vs_2k_minus_n=round(max(up_err), 6),
        ),
        tests=out_tests,
        passes=passes,
        verdict="；".join(verdicts),
        agree_descending=round(ev["agree_dn"], 6),
        agree_ascending=round(ev["agree_up"], 6),
        agree_all=round(ev["agree_all"], 6),
        agree_descending_without_product=round(agree_flat, 6),
        n_states=ev["n"],
        comps={k: comps[k] for k in ("consts", "const_after", "const_spread", "mask_w")},
        beta=p["beta0"],
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, t in out_tests.items():
        print("  %-22s n=%4d  R2(h2)=%+0.4f  R2(raw600)=%+0.4f  R2(球列)=%+0.4f  样本内 %+0.4f"
              % (name, t["n"], t["r2_h2"], t["r2_raw600"], t["r2_ballcol"],
                 t["r2_h2_insample"]))
    print("  阈值恒等式：下降族最大偏差 %.4f、符号精确率 %.4f；上升族最大偏差 %.4f"
          % (out["threshold_identity"]["dn_max_abs_err_vs_2k_minus_n"],
             out["threshold_identity"]["dn_sign_accuracy"],
             out["threshold_identity"]["up_max_abs_err_vs_2k_minus_n"]))
    print("  动作一致率：下降 %.4f / 上升 %.4f / 全体 %.4f；去掉乘积项（只按球列阈值）下降相 %.4f"
          % (ev["agree_dn"], ev["agree_up"], ev["agree_all"], agree_flat))
    print("  判据：%s" % out["verdict"])
    print("已写", OUT.name)


if __name__ == "__main__":
    main()
