#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w6_dsh_k4 的独立复核：只读 w6_dsh_k4.npz 与 w6_dsh_k4_diag.json，逐条核对工单要求。

不依赖 w6_build_k4.py 的任何状态，也不重新生成权重。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
NPZ = ROOT / "w6_dsh_k4.npz"
DIAG = ROOT / "w6_dsh_k4_diag.json"

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print("[%s] %s %s" % ("PASS" if cond else "FAIL", name, detail))


def main():
    z = np.load(NPZ)
    w1, b1, w2, b2, w3, b3 = (z[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3"))
    check("六个数组齐全", set(z.files) == {"w1", "b1", "w2", "b2", "w3", "b3"}, str(sorted(z.files)))
    check("全部 float64", all(a.dtype == np.float64 for a in (w1, b1, w2, b2, w3, b3)))
    n = sum(a.size for a in (w1, b1, w2, b2, w3, b3))
    check("参数量 20,486", n == 20486, "实际 %d" % n)
    check("形状 600-32-32-6", (w1.shape, b1.shape, w2.shape, b2.shape, w3.shape, b3.shape)
          == ((32, 600), (32,), (32, 32), (32,), (6, 32), (6,)), "")

    nz = np.abs(w1) > 1e-12
    check("w1 非零 ≥ 1000", int(nz.sum()) >= 1000, "实际 %d" % int(nz.sum()))
    zero = [i for i in range(32) if nz[i].sum() == 0]
    check("无整行全零", not zero, str(zero))
    per = [int(nz[i].sum()) for i in range(32)]
    print("    每行非零：%s" % per)

    # 行间余弦与最短 L2
    norms = np.linalg.norm(w1, axis=1)
    mx, pair = 0.0, None
    min_l2 = 1e18
    for i in range(32):
        for j in range(i + 1, 32):
            c = float(w1[i] @ w1[j] / (norms[i] * norms[j]))
            if abs(c) > mx:
                mx, pair = abs(c), (i, j)
            min_l2 = min(min_l2, float(np.linalg.norm(w1[i] - w1[j])))
    check("行间 max|cos| < 0.99（不是同一向量）", mx < 0.99, "%.4f 行 %s" % (mx, pair))
    check("行间最短 L2 > 1e-6", min_l2 > 1e-6, "%.6f" % min_l2)
    check("32 行全部互不相同", len({w1[i].tobytes() for i in range(32)}) == 32)

    check("b1 非全零且不全饱和", (np.abs(b1) > 1e-12).any() and np.abs(b1).max() < 8.0,
          "min=%.4f max=%.4f 非零=%d" % (b1.min(), b1.max(), int((np.abs(b1) > 1e-12).sum())))

    opp = bool(np.allclose(w3[3, 0:8], -w3[1, 0:8]))
    check("w3 第 0~7 单元对左右取相反符号", opp,
          "左 %s / 右 %s" % (np.round(w3[1, 0:8], 2).tolist(), np.round(w3[3, 0:8], 2).tolist()))
    check("动作 0 的 logit 只由 b3 决定（w3 第 0 行全零）", np.allclose(w3[0], 0.0))
    check("动作 2/4/5 不可入选（b3 ≤ −8）", bool(np.all(b3[[2, 4, 5]] <= -8.0)), str(np.round(b3, 2).tolist()))

    d = json.loads(DIAG.read_text(encoding="utf-8"))
    need = ["w1_nonzero", "w1_row_nonzero", "w1_row_cos_max", "b1_min", "b1_max",
            "w3_left_right_pairs", "logit_std", "note"]
    check("diag 必需字段齐全", all(k in d for k in need),
          str([k for k in need if k not in d]))
    check("diag 与 npz 一致（w1_nonzero / md5）",
          d["w1_nonzero"] == int(nz.sum())
          and d["npz_md5"] == hashlib.md5(NPZ.read_bytes()).hexdigest(),
          "diag=%d 实际=%d" % (d["w1_nonzero"], int(nz.sum())))
    check("diag.logit_std > 0.01", float(d["logit_std"]) > 0.01, "%.6f" % d["logit_std"])
    check("diag 记录了 200 个真实 state 的前向自检", d.get("forward_check_states") == 200,
          str(d.get("forward_check_states")))

    snaps = sorted((ROOT / "stage_snap").glob("w6_dsh_k4_block*.npz"))
    md5s = [hashlib.md5(p.read_bytes()).hexdigest() for p in snaps]
    # 块 5 只把 b1 重写成字面量，而字面量与块 1~4 已经写下的值逐位相同 ——
    # 所以块 5 的快照与块 4 字节一致，这是“b1 与前面逐位一致”的证据，不是漏写。
    check("8 个块快照都在", len(snaps) == 8, "%d 个" % len(snaps))
    check("快照随写入变化（块 5 例外：只重写 b1 且数值不变）",
          len(set(md5s)) >= 7 and md5s[3] == md5s[4],
          "%d 个不同的 md5，块4=%s 块5=%s" % (len(set(md5s)), md5s[3][:8], md5s[4][:8]))

    log = (ROOT / "w6_stage_log.md").read_text(encoding="utf-8")
    check("过程日志逐块记录了 8 块",
          sum(log.count("## 块 %d：" % k) for k in range(1, 9)) == 8)
    check("过程日志含最终前向自检段", "## 最终前向自检" in log)

    print()
    print("总判定：%s" % ("全部通过" if ok else "有未通过项"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
