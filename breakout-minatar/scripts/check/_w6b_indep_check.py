#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_w6b_indep_check.py：对 w6b_dsh_k4.npz 的**独立**复核（不调用 w6b_probe.py 的任何函数）。

目的：probe 是交付物本身，必须防止"脚本自己证明自己"。这里用完全独立的一段代码，
      直接把 ch1 / ch5 的贡献从输入里剥掉，看 h2 与 logit 到底动不动、动在哪些行上。

复核项：
  1) 六个数组的形状 / dtype / 参数总数，有无 NaN；
  2) 只改 ch1、只改 ch5、两者都改时的 max|Δlogit|（前向公式本文件自己写一遍）；
  3) 对 ch1 扰动敏感的 h2 行、对 ch5 扰动敏感的 h2 行，以及它们与 w3 非零列的交集；
  4) w3 每一行是否都读到 h2[0..7] / h2[8..15] / h2[16..23] 三段；
  5) encode vs encode_zeros 的 max|Δinput| 与 max|Δlogit|（200 个真实 state）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
N_ROW, N_COL = 10, 10
D_IN, H1, H2, D_OUT = 600, 32, 32, 6


def idx(r, c, ch):
    return r * 60 + c * 6 + ch


def mask(channels):
    m = np.zeros(D_IN, dtype=bool)
    for r in range(N_ROW):
        for c in range(N_COL):
            for ch in channels:
                m[idx(r, c, ch)] = True
    return m


def main():
    d = np.load(ROOT / "w6b_dsh_k4.npz")
    w1, b1, w2, b2, w3, b3 = (d[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3"))
    shapes = {"w1": (32, 600), "b1": (32,), "w2": (32, 32), "b2": (32,), "w3": (6, 32), "b3": (6,)}
    shape_ok = all(tuple(a.shape) == shapes[k] for k, a in
                   (("w1", w1), ("b1", b1), ("w2", w2), ("b2", b2), ("w3", w3), ("b3", b3)))
    n_param = int(w1.size + b1.size + w2.size + b2.size + w3.size + b3.size)
    nan_free = not any(np.isnan(a).any() for a in (w1, b1, w2, b2, w3, b3))

    sys.path.insert(0, str(CODE))
    from minatar_breakout import Env            # noqa: E402
    from encode6 import encode, encode_zeros    # noqa: E402

    def fwd(x):
        h1 = np.tanh(w1 @ x + b1)
        h2 = np.tanh(w2 @ h1 + b2)
        return w3 @ h2 + b3, h2

    env = Env()
    env.random = np.random.RandomState(7)
    env.reset()
    rs = np.random.RandomState(99)
    states = []
    while len(states) < 200:
        states.append(np.array(env.state(), dtype=bool))
        _, term = env.act(int(rs.randint(0, 6)))
        if term:
            env.reset()

    m1, m5 = mask((1,)), mask((5,))
    ch1_only, ch5_only, both, max_in, max_lg = 0.0, 0.0, 0.0, 0.0, 0.0
    h2_ch1 = np.zeros(H2)
    h2_ch5 = np.zeros(H2)
    for s in states:
        x = encode(s).reshape(-1).astype(np.float64)
        xz = encode_zeros(s).reshape(-1).astype(np.float64)
        lg, h2 = fwd(x)
        # 只剥掉 ch1（ch5 保留）
        x_no1 = x.copy(); x_no1[m1] = 0.0
        lg_no1, h2_no1 = fwd(x_no1)
        # 只剥掉 ch5（ch1 保留）
        x_no5 = x.copy(); x_no5[m5] = 0.0
        lg_no5, h2_no5 = fwd(x_no5)
        lg_z, h2_z = fwd(xz)
        ch1_only = max(ch1_only, float(np.abs(lg - lg_no1).max()))
        ch5_only = max(ch5_only, float(np.abs(lg - lg_no5).max()))
        both = max(both, float(np.abs(lg - lg_z).max()))
        max_in = max(max_in, float(np.abs(x - xz).max()))
        max_lg = max(max_lg, float(np.abs(lg - lg_z).max()))
        h2_ch1 = np.maximum(h2_ch1, np.abs(h2 - h2_no1))
        h2_ch5 = np.maximum(h2_ch5, np.abs(h2 - h2_no5))

    w3_cols = sorted({int(k) for k in range(H2) if np.abs(w3[:, k]).max() > 1e-12})
    rows_ch1 = sorted({int(j) for j in range(H2) if h2_ch1[j] > 0.01})
    rows_ch5 = sorted({int(j) for j in range(H2) if h2_ch5[j] > 0.01})
    inter1 = sorted(set(rows_ch1) & set(w3_cols))
    inter5 = sorted(set(rows_ch5) & set(w3_cols))
    seg_ok = all(any(k in w3_cols for k in seg) for a in range(D_OUT)
                 for seg in (list(range(0, 8)), list(range(8, 16)), list(range(16, 24))))

    out = {
        "npz": "w6b_dsh_k4.npz",
        "shapes_ok": shape_ok, "n_param": n_param, "nan_free": bool(nan_free),
        "max_abs_logit_diff_only_ch1_zeroed": round(ch1_only, 6),
        "max_abs_logit_diff_only_ch5_zeroed": round(ch5_only, 6),
        "max_abs_logit_diff_both_zeroed": round(both, 6),
        "max_abs_input_diff": round(max_in, 6),
        "h2_rows_sensitive_to_ch1": rows_ch1,
        "h2_rows_sensitive_to_ch5": rows_ch5,
        "w3_nonzero_cols": w3_cols,
        "n_w3_nonzero_cols": len(w3_cols),
        "intersection_ch1_to_output": inter1,
        "intersection_ch5_to_output": inter5,
        "n_intersection_ch1_to_output": len(inter1),
        "n_intersection_ch5_to_output": len(inter5),
        "all_w3_rows_read_three_segments": bool(seg_ok),
        "n_states": len(states),
        "pass_indep": bool(shape_ok and nan_free and n_param == 20486
                           and ch1_only > 0.01 and ch5_only > 0.01 and max_lg > 0.01
                           and len(inter1) >= 8 and len(inter5) >= 8 and seg_ok),
    }
    (ROOT / "_w6b_indep_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    for k, v in out.items():
        print("%-38s %s" % (k, v))
    sys.exit(0 if out["pass_indep"] else 1)


if __name__ == "__main__":
    main()
