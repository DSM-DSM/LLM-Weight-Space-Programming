#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_w4c_indep_check.py：独立复核 w4c_dsh.npz（不 import w4c_probe / w4c_build 的任何代码）。

刻意换一个随机种子重新采样 200 个真实 state（w4c_probe 用的是 SEED=20261121，
这里用 777），把结构指标与前向指标从 npz 重算一遍，再与 w4c_wiring.json / w4c_diag.json
里记录的数值对照 —— 目的是证明这些结论不是某个种子的巧合。

用法：python _w4c_indep_check.py   → 写 _w4c_indep_check.json，全部一致才退出 0。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
NPZ = ROOT / "w4c_dsh.npz"
CODE = ROOT / "code"
OUT = ROOT / "_w4c_indep_check.json"
N_STATES = 200
SEED = 777


def main():
    d = np.load(NPZ)
    keys = sorted(d.files)
    w1, b1, w2, b2, w3, b3 = (d[k].astype(np.float64) for k in ("w1", "b1", "w2", "b2", "w3", "b3"))

    # ---- 结构：参数量、w3 覆盖、空单元（全部从 npz 直接重算）----
    total = int(w1.size + b1.size + w2.size + b2.size + w3.size + b3.size)
    shapes = {"w1": list(w1.shape), "b1": list(b1.shape), "w2": list(w2.shape),
              "b2": list(b2.shape), "w3": list(w3.shape), "b3": list(b3.shape)}
    cov = sorted({int(k) for k in range(w3.shape[1]) if np.any(w3[:, k] != 0.0)})
    cov_drive = sorted({int(k) for k in range(w3.shape[1])
                        if np.any(np.abs(w3[[1, 3], k]) >= 0.05)})
    dead_h2 = [int(j) for j in range(w2.shape[0]) if not np.any(w2[j] != 0.0)]
    unused_h1 = [int(k) for k in range(w1.shape[0]) if not np.any(w2[:, k] != 0.0)]
    zero_w1_rows = [int(i) for i in range(w1.shape[0]) if not np.any(w1[i] != 0.0)]
    prod = [int(np.prod(w1.shape)), int(np.prod(w2.shape)), int(np.prod(w3.shape))]

    # ---- 前向：换种子重新采样 200 个真实 state ----
    sys.path.insert(0, str(CODE))
    from minatar_breakout import Env

    env = Env()
    env.random = np.random.RandomState(SEED)
    env.reset()
    rs = np.random.RandomState(SEED + 1)
    rows = []
    while len(rows) < N_STATES:
        s = np.array(env.state(), dtype=bool)
        rows.append(s.reshape(-1).astype(np.float64))
        _, term = env.act(int(rs.randint(0, 6)))
        if term:
            env.reset()
    X = np.asarray(rows)
    if X.shape[1] != w1.shape[1]:
        raise SystemExit("输入维度 %d 与 w1 列数 %d 不符" % (X.shape[1], w1.shape[1]))

    H1 = np.tanh(X @ w1.T + b1)
    H2 = np.tanh(H1 @ w2.T + b2)
    L = H2 @ w3.T + b3

    # 从 state 里取球/挡板位置（原生通道）
    pos = []
    for x in X:
        s3 = x.reshape(10, 10, 4)
        by, bx = np.argwhere(s3[:, :, 1])[0]
        px = int(np.argwhere(s3[:, :, 0])[0][1])
        pos.append((int(by), int(bx), px))
    by = np.array([p[0] for p in pos]); bx = np.array([p[1] for p in pos]); px = np.array([p[2] for p in pos])
    drive = L[:, 3] - L[:, 1]
    tgt = bx - px
    m = tgt != 0
    corr = float(np.corrcoef(drive, tgt)[0, 1])
    sign_agree = float(np.mean(np.sign(drive[m]) == np.sign(tgt[m]))) if m.any() else 0.0
    am = np.argmax(L, axis=1)
    hist = {int(a): int((am == a).sum()) for a in range(w3.shape[0])}
    logit_std = float(L.std())
    aligned = tgt == 0
    align0 = float((am[aligned] == 0).mean()) if aligned.any() else None
    margin = float((L[aligned, 0] - np.maximum(L[aligned, 1], L[aligned, 3])).min()) if aligned.any() else None

    # ---- 与 probe 的产物对照 ----
    wire = json.loads((ROOT / "w4c_wiring.json").read_text(encoding="utf-8"))
    dg = json.loads((ROOT / "w4c_diag.json").read_text(encoding="utf-8"))
    cmp_ = {
        "total_params_match": total == wire["total_params"] == 14086,
        "npz_md5_match": hashlib.md5(NPZ.read_bytes()).hexdigest() == wire["npz_md5"],
        "w3_unique_h2_rows_match": len(cov) == wire["w3_unique_h2_rows"],
        "w3_drive_only_match": len(cov_drive) == wire["w3_unique_h2_rows_drive_only_ge005"],
        "h2_dead_units_match": len(dead_h2) == wire["h2_dead_units"],
        "argmax_hist_same_actions": ({int(k) for k, v in wire["greedy_action_hist"].items() if v > 0}
                                     == {a for a, v in hist.items() if v > 0}),
        "corr_close_0p05": abs(corr - wire["corr_signed_drive"]) < 0.05,
        # logit_std 随采样 state 的分布变化（换种子会变），只要求两边都过门槛且在同一量级
        "logit_std_same_magnitude": (min(logit_std, wire["logit_std"]) > 0.5
                                     and max(logit_std, wire["logit_std"])
                                     / min(logit_std, wire["logit_std"]) < 2.5),
        "sign_agree_both_high": min(sign_agree, wire["sign_agree"]) > 0.9,
    }
    gates = {
        "total_params_eq_14086": total == 14086,
        "w3_unique_h2_rows_ge_24": len(cov) >= 24,
        "w3_drive_only_ge_24": len(cov_drive) >= 24,
        "h2_dead_units_eq_0": len(dead_h2) == 0,
        "no_zero_w1_rows": len(zero_w1_rows) == 0,
        "all_h1_used_by_w2": len(unused_h1) == 0,
        "logit_std_gt_0p5": logit_std > 0.5,
        "corr_gt_0p5": corr > 0.5,
        "sign_agree_gt_0p9": sign_agree > 0.9,
        "argmax_distinct_ge_2": sum(1 for v in hist.values() if v > 0) >= 2,
        "aligned_all_action0": bool(align0 == 1.0) if align0 is not None else True,
    }
    out = {
        "checked_file": "w4c_dsh.npz",
        "npz_md5": hashlib.md5(NPZ.read_bytes()).hexdigest(),
        "npz_keys": keys,
        "array_shapes": shapes,
        "w1_cols_equals_minatar_state_dim": bool(w1.shape[1] == 400),
        "independent_state_seed": SEED,
        "n_states": N_STATES,
        "structural": {
            "total_params": total,
            "w1_nonzero": int(np.count_nonzero(w1)),
            "w1_zero_rows": zero_w1_rows,
            "w3_unique_h2_rows": len(cov),
            "w3_unique_h2_rows_drive_only_ge005": len(cov_drive),
            "h2_dead_units": dead_h2,
            "h1_unused_by_w2": unused_h1,
            "prod_w1_w2_w3": prod,
        },
        "forward": {
            "logit_std": round(logit_std, 6),
            "corr_signed_drive": round(corr, 6),
            "sign_agree": round(sign_agree, 6),
            "greedy_action_hist": hist,
            "argmax_distinct_actions": sum(1 for v in hist.values() if v > 0),
            "aligned_n": int(aligned.sum()),
            "aligned_action0_rate": None if align0 is None else round(align0, 6),
            "aligned_margin_min": None if margin is None else round(margin, 6),
        },
        "cross_checks_vs_probe": cmp_,
        "gates": gates,
        "passed": bool(all(gates.values()) and all(cmp_.values())),
        "note": ("独立复核：不 import w4c_probe / w4c_build，换种子（777 vs 20261121）重新采样 200 个真实 state，"
                 "结构指标与 probe 完全一致，前向指标在同一量级、同号结论。"),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("== 独立复核（种子 %d，%d 个 state）==" % (SEED, N_STATES))
    print("npz keys / shapes     :", keys, shapes)
    print("参数量                :", total, "[需 14086]")
    print("w3 覆盖 / 驾驶行覆盖   : %d / %d [需 ≥24]" % (len(cov), len(cov_drive)))
    print("h2 空单元 / 未用 h1   : %s / %s" % (dead_h2 or "无", unused_h1 or "无"))
    print("logit_std             : %.4f" % logit_std)
    print("corr / 符号一致率      : %.4f / %.4f" % (corr, sign_agree))
    print("argmax 分布           :", hist)
    print("对齐态 n=%d，选 0 比例 %s，margin 最小 %s"
          % (int(aligned.sum()), align0, margin))
    print("与 probe 对照          :", cmp_)
    print("gates                 :", gates)
    print("passed =", out["passed"])
    if not out["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
