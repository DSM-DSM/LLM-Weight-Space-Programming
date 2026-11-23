# -*- coding: utf-8 -*-
"""diag_k4.py — 400 -> 4 -> 6 手写权重的前向自检（可复现诊断脚本）。

做四件事：
  1) 从 w_k4_literal.py 读入 1634 个字面量权重，校验形状与 dtype；
  2) 用种子 20261119 造 400 个**合法** Breakout 观测（挡板只在第 9 行、球任意格子），
     按 h = tanh(x @ w1.T + b1)、o = h @ w2.T + b2 做前向；
  3) 实测 h_std、logit_std、六个动作的均值、以及"挡板在球左侧 vs 右侧"的两个差值，
     逐条判定判据，并把数值落进 bn_dsh_k4_diag.json 与 bn_dsh_k4_rep0.npz；
  4) 每次运行都往 diag_k4_attempts.json 追加一条 attempt 记录（append-only），
     所以"失败重写"如果真发生过，日志里一定留有那次失败的 logit_std。

判据（工单 STEP 3）：
    logit_std > 0.01
    h_std > 0.01
    act1_left_minus_right 与 act3_left_minus_right 符号相反，且各自绝对值 >= 0.01
"""

import hashlib
import json
import os
import platform
import sys
from datetime import datetime

import numpy as np

import w_k4_literal as L

ROOT = os.path.dirname(os.path.abspath(__file__))
SEED = 20261119
N = 400

NPZ_PATH = os.path.join(ROOT, "bn_dsh_k4_rep0.npz")
JSON_PATH = os.path.join(ROOT, "bn_dsh_k4_diag.json")
ATTEMPTS_PATH = os.path.join(ROOT, "diag_k4_attempts.json")
LITERAL_PATH = os.path.join(ROOT, "w_k4_literal.py")

EPS_STD = 0.01
EPS_DELTA = 0.01


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for buf in iter(lambda: fh.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def main():
    print("=" * 74)
    print("diag_k4.py  ——  400->4->6 手写权重前向自检")
    print("=" * 74)
    print("python      :", sys.version.split()[0])
    print("numpy       :", np.__version__)
    print("platform    :", platform.platform())
    print("workspace   :", ROOT)
    print("seed / N    :", SEED, "/", N)

    # ---------------------------------------------------------------- 1. 权重
    w1 = np.array(L.w1, dtype=np.float64)
    b1 = np.array(L.b1, dtype=np.float64)
    w2 = np.array(L.w2, dtype=np.float64)
    b2 = np.array(L.b2, dtype=np.float64)

    assert w1.shape == (4, 400), w1.shape
    assert b1.shape == (4,), b1.shape
    assert w2.shape == (6, 4), w2.shape
    assert b2.shape == (6,), b2.shape
    total = w1.size + b1.size + w2.size + b2.size
    print("\n-- weights ------------------------------------------------")
    print("w1 / b1 / w2 / b2 shapes :", w1.shape, b1.shape, w2.shape, b2.shape)
    print("total literal numbers    :", total)
    print("w1_size                  :", w1.size)
    print("w1_nonzero               :", int(np.count_nonzero(w1)))
    print("w1 nnz rate              : %.4f" % (np.count_nonzero(w1) / w1.size))
    print("rows of w1 identical?    :",
          any(np.array_equal(w1[i], w1[j]) for i in range(4) for j in range(i + 1, 4)))

    ch_mean_abs = [float(np.abs(w1[:, k::4]).mean()) for k in range(4)]
    print("mean|w1[:, ch]| ch0..ch3 :", ["%.6f" % v for v in ch_mean_abs])

    # ------------------------------------------------- 2. 合法 Breakout 观测
    rng = np.random.default_rng(SEED)
    pos = rng.integers(0, 10, N)          # 挡板列（挡板永远在第 9 行）
    by = rng.integers(0, 10, N)           # 球行
    bx = rng.integers(0, 10, N)           # 球列

    x = np.zeros((N, 400), dtype=np.float64)
    idx = np.arange(N)
    x[idx, 9 * 40 + pos * 4 + 0] = 1.0    # ch0 = 挡板
    x[idx, by * 40 + bx * 4 + 1] = 1.0    # ch1 = 球
    # ch2（轨迹）/ ch3（砖块）留 0：结构上不影响"挡板 vs 球"的左右关系
    print("\n-- observations -------------------------------------------")
    print("x shape / dtype          :", x.shape, x.dtype)
    print("active cells per sample  :", int(np.count_nonzero(x[0])))
    print("paddle row always 9?     :", bool(np.all(x[:, 360:400][:, 0::4].sum(axis=1) == 1)))
    print("ball one-hot?            :", bool(np.all(x[:, 1::4].sum(axis=1) == 1)))

    # ---------------------------------------------------------------- 3. 前向
    h = np.tanh(x @ w1.T + b1)
    o = h @ w2.T + b2

    h_std = float(np.std(h))
    logit_std = float(np.std(o))
    logit_mean_by_action = [float(v) for v in o.mean(axis=0)]
    h_mean_by_unit = [float(v) for v in h.mean(axis=0)]
    h_std_by_unit = [float(v) for v in h.std(axis=0)]

    left = pos < bx    # 挡板在球左侧
    right = pos > bx   # 挡板在球右侧
    act1_delta = float(o[left, 1].mean() - o[right, 1].mean())
    act3_delta = float(o[left, 3].mean() - o[right, 3].mean())

    print("\n-- hidden layer h -----------------------------------------")
    print("h shape                  :", h.shape)
    print("h min / max              : %.6f / %.6f" % (h.min(), h.max()))
    print("h mean by unit           :", ["%.6f" % v for v in h_mean_by_unit])
    print("h std  by unit           :", ["%.6f" % v for v in h_std_by_unit])
    print("h_std (all elements)     : %.6f" % h_std)

    print("\n-- logits o -----------------------------------------------")
    print("o shape                  :", o.shape)
    print("o min / max              : %.6f / %.6f" % (o.min(), o.max()))
    print("logit_std (all elements) : %.6f" % logit_std)
    print("logit_mean_by_action     :", ["%.6f" % v for v in logit_mean_by_action])
    print("distinct action means?   :",
          len(set(round(v, 9) for v in logit_mean_by_action)) == 6)

    print("\n-- left/right response ------------------------------------")
    print("n(left) / n(right)       : %d / %d" % (int(left.sum()), int(right.sum())))
    print("act1_left_minus_right    : %+.6f" % act1_delta)
    print("act3_left_minus_right    : %+.6f" % act3_delta)
    print("opposite signs?          :", (act1_delta * act3_delta) < 0)

    crit = {
        "w1_size_is_1600": bool(w1.size == 1600),
        "w1_nonzero_ge_800": bool(int(np.count_nonzero(w1)) >= 800),
        "h_std_gt_0.01": bool(h_std > EPS_STD),
        "logit_std_gt_0.01": bool(logit_std > EPS_STD),
        "logit_mean_len_6": bool(len(logit_mean_by_action) == 6),
        "act1_act3_opposite_sign": bool(act1_delta * act3_delta < 0),
        "act1_abs_ge_0.01": bool(abs(act1_delta) >= EPS_DELTA),
        "act3_abs_ge_0.01": bool(abs(act3_delta) >= EPS_DELTA),
    }
    passed = all(crit.values())

    print("\n-- criteria -----------------------------------------------")
    for k, v in crit.items():
        print("  %-26s : %s" % (k, "PASS" if v else "FAIL"))
    print("  %-26s : %s" % ("ALL", "PASS" if passed else "FAIL"))

    # ------------------------------------------- 4. attempt 日志（仅追加）
    attempts = []
    if os.path.exists(ATTEMPTS_PATH):
        with open(ATTEMPTS_PATH, "r", encoding="utf-8") as fh:
            attempts = json.load(fh)
    attempt_no = len(attempts) + 1
    attempts.append({
        "attempt": attempt_no,
        "when": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed": SEED,
        "n_obs": N,
        "logit_std": logit_std,
        "h_std": h_std,
        "act1_left_minus_right": act1_delta,
        "act3_left_minus_right": act3_delta,
        "passed": bool(passed),
        "note": ("首版 400->4->6 手写权重（列/行探测器 + 左右差 w2）"
                 if attempt_no == 1 else "重写后重跑"),
    })
    with open(ATTEMPTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(attempts, fh, ensure_ascii=False, indent=2)
    print("\n-- attempt log --------------------------------------------")
    for a in attempts:
        print("  attempt %d  logit_std=%.6f  h_std=%.6f  passed=%s"
              % (a["attempt"], a["logit_std"], a["h_std"], a["passed"]))
    print("  (append-only: 每次运行 diag_k4.py 都会新增一条)")

    if not passed:
        print("\nSELF-CHECK FAILED: 判据未全部满足，不写出 npz/json，先重写权重。")
        return 2

    # ------------------------------------------------------------ 5. 落盘
    np.savez(NPZ_PATH, w1=w1, b1=b1, w2=w2, b2=b2)

    diag = {
        "w1_nonzero": int(np.count_nonzero(w1)),
        "w1_size": int(w1.size),
        "ch0_mean_abs": float(ch_mean_abs[0]),
        "ch1_mean_abs": float(ch_mean_abs[1]),
        "ch3_mean_abs": float(ch_mean_abs[3]),
        "h_std": h_std,
        "logit_std": logit_std,
        "logit_mean_by_action": logit_mean_by_action,
        "left_right_delta": {
            "act1_left_minus_right": act1_delta,
            "act3_left_minus_right": act3_delta,
        },
        "w2": [[float(v) for v in row] for row in w2.tolist()],
        "b2": [float(v) for v in b2.tolist()],
        "note": ("w1 用列斜坡 A[c]=0.2*(c-4.5) 在 ch0(挡板,第9行)/ch1(球) 上放线性探测器，"
                 "w2 让 act1 = +1.2*(h0-h1)、act3 = -1.2*(h0-h1) 取相反符号，"
                 "b2 六个分量互不相同，因此六个 logit 随局面连续变化、不是常数。"),
        # 补充信息（不影响验收判据）
        "n_obs": N,
        "seed": SEED,
        "h_std_by_unit": h_std_by_unit,
        "ch2_mean_abs": float(ch_mean_abs[2]),
        "ch_mean_abs_order": "ch0,ch1,ch2,ch3",
        "attempt": attempt_no,
        "criteria": crit,
    }
    with open(JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(diag, fh, ensure_ascii=False, indent=2)

    print("\n-- artifacts ----------------------------------------------")
    for p in (NPZ_PATH, JSON_PATH, LITERAL_PATH, ATTEMPTS_PATH):
        print("  %-24s %8d B  sha256=%s"
              % (os.path.basename(p), os.path.getsize(p), sha256_of(p)))

    # 落盘后重新读回，确认 npz 与字面量逐元素相同
    with np.load(NPZ_PATH) as z:
        same = (np.array_equal(z["w1"], w1) and np.array_equal(z["b1"], b1)
                and np.array_equal(z["w2"], w2) and np.array_equal(z["b2"], b2))
    print("\nnpz == literal (roundtrip):", same)
    print("DIAG_OK" if same else "DIAG_ROUNDTRIP_FAIL")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
