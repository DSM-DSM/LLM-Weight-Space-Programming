# -*- coding: utf-8 -*-
"""check_k4.py — 400->4->6 手写权重的独立验收脚本。

说明：工单 STEP 4 第 6 条要求"把 ACCEPTANCE 第 2 条给出的脚本内容原样逐字符保存"，
但工单 ACCEPTANCE 第 2 条本身只有一行 `python check_k4.py`，并没有给出脚本全文，
因此这里按验收要求自行实现等价检查（该偏差已在报告中说明）。

它不复用 diag_k4.py 的任何中间量，只从磁盘重新读取产物，独立完成：
  1) 六个必需文件是否存在；
  2) npz 的键名、形状、dtype；
  3) npz 与 w_k4_literal.py 是否逐元素 array_equal；
  4) w1_size == 1600 且 np.count_nonzero(w1) >= 800；
  5) json 的必需键是否齐全、类型是否正确；
  6) 用 npz 里的权重重跑前向（同一 seed 20261119、N=400），
     把 h_std / logit_std / 六个动作均值 / 两个左右差与 json 里的数逐一比对；
  7) 判据：logit_std > 0.01、h_std > 0.01、6 个均值、act1*act3 < 0 且各自 |.| >= 0.01。

任何一条不满足就打印 CHECK_FAIL 并以非 0 退出。
"""

import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SEED = 20261119
N = 400
TOL = 1e-12

REQUIRED_FILES = [
    "bn_dsh_k4_rep0.npz",
    "bn_dsh_k4_diag.json",
    "w_k4_literal.py",
    "diag_k4.py",
    "diag_k4_output.txt",
]

FAILS = []


def ok(msg):
    print("  [PASS] %s" % msg)


def bad(msg):
    print("  [FAIL] %s" % msg)
    FAILS.append(msg)


def main():
    print("=" * 72)
    print("check_k4.py  ——  独立验收")
    print("=" * 72)
    print("workspace:", ROOT)
    print("numpy    :", np.__version__)

    # ---------------------------------------------------------- 1. 文件存在
    print("\n[1] files")
    for name in REQUIRED_FILES:
        p = os.path.join(ROOT, name)
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            ok("%-24s %8d B  sha256=%s" % (name, os.path.getsize(p), h[:16] + "..."))
        else:
            bad("missing or empty: %s" % name)
    if FAILS:
        return finish()

    # ------------------------------------------------------------- 2. npz
    print("\n[2] npz")
    npz_path = os.path.join(ROOT, "bn_dsh_k4_rep0.npz")
    with np.load(npz_path) as z:
        keys = sorted(z.files)
        data = {k: z[k] for k in z.files}
    if keys == ["b1", "b2", "w1", "w2"]:
        ok("keys = %s" % keys)
    else:
        bad("unexpected keys: %s" % keys)

    want = {"w1": (4, 400), "b1": (4,), "w2": (6, 4), "b2": (6,)}
    for k, shape in want.items():
        a = data.get(k)
        if a is None:
            bad("npz missing key %s" % k)
            continue
        if a.shape != shape:
            bad("%s shape %s != %s" % (k, a.shape, shape))
        elif a.dtype != np.float64:
            bad("%s dtype %s != float64" % (k, a.dtype))
        else:
            ok("%s shape=%s dtype=float64" % (k, a.shape))
    total = sum(v.size for v in data.values())
    (ok if total == 1634 else bad)("total numbers = %d (expect 1634)" % total)

    # ------------------------------------------- 3. npz vs 字面量文件一致性
    print("\n[3] npz == w_k4_literal.py")
    sys.path.insert(0, ROOT)
    import w_k4_literal as L          # noqa: E402

    lit = {
        "w1": np.array(L.w1, dtype=np.float64),
        "b1": np.array(L.b1, dtype=np.float64),
        "w2": np.array(L.w2, dtype=np.float64),
        "b2": np.array(L.b2, dtype=np.float64),
    }
    same = True
    for k in ("w1", "b1", "w2", "b2"):
        eq = np.array_equal(data[k], lit[k])
        same = same and eq
        (ok if eq else bad)("np.array_equal(%s, literal)" % k)
    if not same:
        pass

    # -------------------------------------------------- 4. 非零率硬约束
    print("\n[4] w1 nonzero")
    w1 = data["w1"]
    nz = int(np.count_nonzero(w1))
    (ok if w1.size == 1600 else bad)("w1_size = %d (expect 1600)" % w1.size)
    (ok if nz >= 800 else bad)("w1_nonzero = %d (>= 800 required)" % nz)
    rows_same = any(np.array_equal(w1[i], w1[j])
                    for i in range(4) for j in range(i + 1, 4))
    (bad if rows_same else ok)("w1 rows are pairwise distinct")

    # ------------------------------------------------------------ 5. json
    print("\n[5] json schema")
    json_path = os.path.join(ROOT, "bn_dsh_k4_diag.json")
    with open(json_path, "r", encoding="utf-8") as fh:
        d = json.load(fh)

    need = ["w1_nonzero", "w1_size", "ch0_mean_abs", "ch1_mean_abs", "ch3_mean_abs",
            "h_std", "logit_std", "logit_mean_by_action", "left_right_delta",
            "w2", "b2", "note"]
    miss = [k for k in need if k not in d]
    (ok if not miss else bad)("required keys present (%d/%d)" % (len(need) - len(miss), len(need)))
    if miss:
        bad("missing keys: %s" % miss)
    if "left_right_delta" in d:
        for k in ("act1_left_minus_right", "act3_left_minus_right"):
            (ok if k in d["left_right_delta"] else bad)("left_right_delta.%s" % k)
    if isinstance(d.get("note"), str) and d["note"].strip():
        ok("note is a non-empty string")
    else:
        bad("note missing/empty")
    (ok if len(d.get("w2", [])) == 6 and all(len(r) == 4 for r in d.get("w2", []))
     else bad)("json w2 is 6x4 nested list")
    (ok if len(d.get("b2", [])) == 6 else bad)("json b2 has 6 numbers")

    # ------------------------------- 6. 从 npz 独立重算前向并比对 json 数值
    print("\n[6] independent forward recompute")
    w1 = data["w1"]; b1 = data["b1"]; w2 = data["w2"]; b2 = data["b2"]
    rng = np.random.default_rng(SEED)
    pos = rng.integers(0, 10, N)
    by = rng.integers(0, 10, N)
    bx = rng.integers(0, 10, N)
    x = np.zeros((N, 400), dtype=np.float64)
    idx = np.arange(N)
    x[idx, 9 * 40 + pos * 4 + 0] = 1.0
    x[idx, by * 40 + bx * 4 + 1] = 1.0

    h = np.tanh(x @ w1.T + b1)
    o = h @ w2.T + b2
    h_std = float(np.std(h))
    logit_std = float(np.std(o))
    means = [float(v) for v in o.mean(axis=0)]
    left = pos < bx
    right = pos > bx
    d1 = float(o[left, 1].mean() - o[right, 1].mean())
    d3 = float(o[left, 3].mean() - o[right, 3].mean())

    def cmp(name, got, want_v):
        e = abs(got - want_v)
        (ok if e <= TOL else bad)("%s: recomputed=%.12f json=%.12f |diff|=%.3e"
                                  % (name, got, want_v, e))

    cmp("h_std", h_std, float(d["h_std"]))
    cmp("logit_std", logit_std, float(d["logit_std"]))
    for k in range(6):
        cmp("logit_mean_by_action[%d]" % k, means[k], float(d["logit_mean_by_action"][k]))
    cmp("act1_left_minus_right", d1, float(d["left_right_delta"]["act1_left_minus_right"]))
    cmp("act3_left_minus_right", d3, float(d["left_right_delta"]["act3_left_minus_right"]))

    for k, arr in (("w2", w2), ("b2", b2)):
        j = np.array(d[k], dtype=np.float64)
        (ok if np.array_equal(j, arr) else bad)("json %s == npz %s" % (k, k))

    for name, got, key in (("ch0_mean_abs", float(np.abs(w1[:, 0::4]).mean()), "ch0_mean_abs"),
                           ("ch1_mean_abs", float(np.abs(w1[:, 1::4]).mean()), "ch1_mean_abs"),
                           ("ch3_mean_abs", float(np.abs(w1[:, 3::4]).mean()), "ch3_mean_abs")):
        cmp(name, got, float(d[key]))
    (ok if int(d["w1_nonzero"]) == nz else bad)("json w1_nonzero == recount (%d)" % nz)
    (ok if int(d["w1_size"]) == 1600 else bad)("json w1_size == 1600")

    # ------------------------------------------------------------ 7. 判据
    print("\n[7] criteria")
    (ok if logit_std > 0.01 else bad)("logit_std=%.6f > 0.01" % logit_std)
    (ok if h_std > 0.01 else bad)("h_std=%.6f > 0.01" % h_std)
    (ok if len(d["logit_mean_by_action"]) == 6 else bad)("len(logit_mean_by_action) == 6")
    (ok if len(set(round(v, 9) for v in means)) == 6 else bad)("六个动作均值互不相同")
    (ok if d1 * d3 < 0 else bad)("act1*act3 = %.6f < 0（左右差符号相反）" % (d1 * d3))
    (ok if abs(d1) >= 0.01 else bad)("|act1 delta| = %.6f >= 0.01" % abs(d1))
    (ok if abs(d3) >= 0.01 else bad)("|act3 delta| = %.6f >= 0.01" % abs(d3))
    (ok if float(np.std(o)) > 0.01 and float(np.std(o[:, 0])) >= 0.0 else bad)("logit 不是常数")

    print("\n-- key values --")
    print("  w1_nonzero            :", nz)
    print("  h_std                 : %.6f" % h_std)
    print("  logit_std             : %.6f" % logit_std)
    print("  logit_mean_by_action  :", ["%.6f" % v for v in means])
    print("  act1_left_minus_right : %+.6f" % d1)
    print("  act3_left_minus_right : %+.6f" % d3)
    return finish()


def finish():
    print("\n" + "=" * 72)
    if FAILS:
        print("CHECK_FAIL (%d issue(s))" % len(FAILS))
        for f in FAILS:
            print("  -", f)
        return 1
    print("CHECK_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
