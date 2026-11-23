# -*- coding: utf-8 -*-
"""
audit_a1_k4.py —— 对 bn_repro_a1_k4_rep0.npz / bn_repro_a1_k4_diag.json 的只读独立审计。

设计原则：
1) 不信任 diag 里的自报值，所有关键量都从 npz 重新算一遍；
2) 前向用**新随机种子 777**（不复用 diag 里的 20261119），500 个合法 Breakout 局面；
3) 全程只读：仅 np.load / open(...,'rb') 读原文件，只新建 a1_k4_audit.json；
   不写 npz、不改 diag、不重跑权重生成、不调用任何外部 API、不联网。

断言失败时打印 FAIL 并 exit 1；全部通过 exit 0。无论通过与否都写出 a1_k4_audit.json。
"""

import hashlib
import json
import sys

import numpy as np

NPZ_PATH = r"bn_repro_a1_k4_rep0.npz"
DIAG_PATH = r"bn_repro_a1_k4_diag.json"
OUT_PATH = r"a1_k4_audit.json"

SEED = 777           # 新种子，必须是 777（不得复用 20261119）
N_BOARDS = 500       # 前向局面数
N_TRAJ = 200         # 其中带“轨迹通道”的样本数

EPS_ZERO = 1e-9      # 判定“非零”的阈值

failures = []        # 每条失败断言的原文
checks = []          # 每条断言的通过/失败记录，便于人读


def check(name, ok, detail):
    """记录一条断言；失败时追加到 failures。"""
    checks.append({"check": name, "ok": bool(ok), "detail": str(detail)})
    if not ok:
        failures.append("%s: %s" % (name, detail))
    print(("PASS " if ok else "FAIL ") + name + " -> " + str(detail))
    return ok


# ---------------------------------------------------------------- 读入（只读）
with open(NPZ_PATH, "rb") as f:
    npz_bytes = f.read()
npz_sha256 = hashlib.sha256(npz_bytes).hexdigest()
npz_size = len(npz_bytes)

with open(DIAG_PATH, "rb") as f:
    diag_bytes = f.read()
diag_sha256 = hashlib.sha256(diag_bytes).hexdigest()
diag = json.loads(diag_bytes.decode("utf-8"))

z = np.load(NPZ_PATH)
w1 = np.asarray(z["w1"])
b1 = np.asarray(z["b1"])
w2 = np.asarray(z["w2"])
b2 = np.asarray(z["b2"])

# ---------------------------------------------------------------- A. 结构
keys = sorted(z.files)
check("A1.keys", keys == ["b1", "b2", "w1", "w2"], keys)
check("A1.shape.w1", w1.shape == (4, 400), w1.shape)
check("A1.shape.b1", b1.shape == (4,), b1.shape)
check("A1.shape.w2", w2.shape == (6, 4), w2.shape)
check("A1.shape.b2", b2.shape == (6,), b2.shape)
dtypes = {k: str(z[k].dtype) for k in keys}
check("A1.dtype", all(str(z[k].dtype) == "float64" for k in keys), dtypes)
total_numbers = int(sum(z[k].size for k in keys))
check("A1.total_numbers", total_numbers == 1634, total_numbers)
check("A2.isfinite", bool(np.isfinite(w1).all() and np.isfinite(b1).all()
                          and np.isfinite(w2).all() and np.isfinite(b2).all()),
      "NaN/Inf = %d" % int(sum((~np.isfinite(a)).sum() for a in (w1, b1, w2, b2))))

# ---------------------------------------------------------------- B. w1 非零与稀疏形态
abs_w1 = np.abs(w1)
mask = abs_w1 > EPS_ZERO
w1_nonzero = int(mask.sum())
row_nonzero = [int(mask[r].sum()) for r in range(4)]
row_zeros = [400 - n for n in row_nonzero]
check("B1.w1_nonzero>=1400", w1_nonzero >= 1400, w1_nonzero)
check("B2.row_nonzero>=320", all(n >= 320 for n in row_nonzero), row_nonzero)


def longest_zero_run(row_mask):
    """按列序 i=0..399 扫，返回最长连续“全零（|w|<=1e-9）”段长度。"""
    best = cur = 0
    for i in range(row_mask.shape[0]):
        if not row_mask[i]:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return int(best)


max_zero_run_per_row = [longest_zero_run(mask[r]) for r in range(4)]
zero_frac = [row_zeros[r] / 400.0 for r in range(4)]
check("B3.zero_frac<=0.20", all(f <= 0.20 for f in zero_frac),
      ["%.4f" % f for f in zero_frac])
check("B3.max_zero_run<=80", all(v <= 80 for v in max_zero_run_per_row),
      max_zero_run_per_row)

# ---------------------------------------------------------------- C. 各通道 mean|w|
ch_mean_abs = []
for c in range(4):
    cols = np.arange(400) % 4 == c
    ch_mean_abs.append(float(abs_w1[:, cols].mean()))
for c in range(4):
    print("      ch%d_mean_abs = %.17g" % (c, ch_mean_abs[c]))
diag_ch_pairs = [("ch0_mean_abs", 0), ("ch1_mean_abs", 1), ("ch3_mean_abs", 3)]
ch_diffs = {}
for fname, c in diag_ch_pairs:
    present = fname in diag
    d = abs(float(diag[fname]) - ch_mean_abs[c]) if present else float("inf")
    ch_diffs[fname] = d
    check("C.%s" % fname, present and d < 1e-9, "recomputed=%.17g diff=%.3e"
          % (ch_mean_abs[c], d) if present else "diag 缺字段")

# ---------------------------------------------------------------- D. diag 一致性
required_fields = ["w1_nonzero", "w1_size", "ch0_mean_abs", "ch1_mean_abs",
                   "ch3_mean_abs", "w2", "b2", "note"]
missing = [f for f in required_fields if f not in diag]
check("D.fields", not missing, "missing=%s" % missing)
check("D.note_nonempty", bool(str(diag.get("note", "")).strip()),
      "len=%d" % len(str(diag.get("note", ""))))
check("D.w1_size==1600", int(diag.get("w1_size", -1)) == 1600, diag.get("w1_size"))
check("D.w1_nonzero_match", int(diag.get("w1_nonzero", -1)) == w1_nonzero,
      "diag=%s recomputed=%d" % (diag.get("w1_nonzero"), w1_nonzero))

diag_w2 = np.asarray(diag.get("w2", []), dtype=np.float64)
diag_b2 = np.asarray(diag.get("b2", []), dtype=np.float64)
w2_max_abs_diff = float(np.abs(diag_w2 - w2).max()) if diag_w2.shape == w2.shape else float("inf")
b2_max_abs_diff = float(np.abs(diag_b2 - b2).max()) if diag_b2.shape == b2.shape else float("inf")
check("D.w2_match<1e-12", w2_max_abs_diff < 1e-12, "max|diff|=%.3e" % w2_max_abs_diff)
check("D.b2_match<1e-12", b2_max_abs_diff < 1e-12, "max|diff|=%.3e" % b2_max_abs_diff)

diag_matches = bool(not missing and all(d < 1e-9 for d in ch_diffs.values())
                    and w2_max_abs_diff < 1e-12 and b2_max_abs_diff < 1e-12)

# ---------------------------------------------------------------- E. 四单元是否真分工
def cos(a, b):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


pairwise_row_cosine = []
pairs = []
for i in range(4):
    for j in range(i + 1, 4):
        c = cos(w1[i], w1[j])
        pairwise_row_cosine.append(c)
        pairs.append("row%d-row%d" % (i, j))
check("E1.pairwise_|cos|<0.99",
      all(np.isfinite(c) and abs(c) < 0.99 for c in pairwise_row_cosine),
      ", ".join("%s=%.6f" % (p, c) for p, c in zip(pairs, pairwise_row_cosine)))

# 每行在 ch0 / ch1 上的正负号计数（zeros 不计）
def sign_counts_on(row, ch):
    cols = np.arange(400) % 4 == ch
    v = row[cols]
    return [int((v > 0).sum()), int((v < 0).sum()), int((v == 0).sum())]


sign_counts_ch0 = [sign_counts_on(w1[r], 0) for r in range(4)]
sign_counts_ch1 = [sign_counts_on(w1[r], 1) for r in range(4)]
sign_counts = [[sign_counts_ch0[r][0], sign_counts_ch0[r][1]] for r in range(4)]
sign_counts_both = [[sign_counts_ch0[r][0], sign_counts_ch0[r][1],
                     sign_counts_ch1[r][0], sign_counts_ch1[r][1]] for r in range(4)]
e2_ok = True
for r in range(4):
    p0, n0, _ = sign_counts_ch0[r]
    p1, n1, _ = sign_counts_ch1[r]
    ok = (p0 > 0 and n0 > 0 and p1 > 0 and n1 > 0)
    e2_ok = e2_ok and ok
    print("      unit%d ch0: +%d -%d | ch1: +%d -%d" % (r, p0, n0, p1, n1))
check("E2.signs_both_channels", e2_ok, sign_counts_both)

row_l2_norm = [float(np.linalg.norm(w1[r])) for r in range(4)]
print("      row_l2_norm = %s" % ["%.6f" % v for v in row_l2_norm])

# ---------------------------------------------------------------- F. 前向（新种子 777）
rng = np.random.default_rng(SEED)
pos = rng.integers(0, 10, size=N_BOARDS)     # 挡板列
by = rng.integers(0, 9, size=N_BOARDS)       # 球行（0..8）
bx = rng.integers(0, 10, size=N_BOARDS)      # 球列

x = np.zeros((N_BOARDS, 400), dtype=np.float64)
x[np.arange(N_BOARDS), 9 * 40 + pos * 4 + 0] = 1.0        # 挡板固定 row=9，通道 0
x[np.arange(N_BOARDS), by * 40 + bx * 4 + 1] = 1.0        # 球，通道 1
has_traj = by + 1 <= 9
traj_idx = np.arange(min(N_TRAJ, N_BOARDS))
traj_ok = traj_idx[has_traj[traj_idx]]
x[traj_ok, (by[traj_ok] + 1) * 40 + bx[traj_ok] * 4 + 2] = 1.0  # 轨迹，通道 2

h = np.tanh(x @ w1.T + b1)
o = h @ w2.T + b2

logit_std = float(o.std())
check("F1.logit_std>0.01", logit_std > 0.01, "logit_std=%.17g" % logit_std)

logit_std_by_action = [float(o[:, a].std()) for a in range(6)]
logit_mean_by_action = [float(o[:, a].mean()) for a in range(6)]
check("F2.act1_act3_std>0.05",
      logit_std_by_action[1] > 0.05 and logit_std_by_action[3] > 0.05,
      "std=%s" % ["%.6f" % v for v in logit_std_by_action])

# 左右关系：挡板列 vs 球列
left = pos < bx     # 挡板在球左边
right = pos > bx    # 挡板在球右边
equal = ~(left | right)
n_left = int(left.sum())
n_right = int(right.sum())
n_equal = int(equal.sum())
act1_lmr = float(o[left, 1].mean() - o[right, 1].mean()) if n_left and n_right else float("nan")
act3_lmr = float(o[left, 3].mean() - o[right, 3].mean()) if n_left and n_right else float("nan")
check("F4.classes_nonempty", n_left > 0 and n_right > 0,
      "left=%d right=%d equal=%d" % (n_left, n_right, n_equal))
check("F4.act1/act3_signs_opposite_and_|v|>0.05",
      np.isfinite(act1_lmr) and np.isfinite(act3_lmr)
      and act1_lmr * act3_lmr < 0
      and abs(act1_lmr) > 0.05 and abs(act3_lmr) > 0.05,
      "act1_lmr=%.17g act3_lmr=%.17g" % (act1_lmr, act3_lmr))

am = np.argmax(o, axis=1)
argmax_unique = sorted(int(v) for v in np.unique(am))
argmax_share = [float((am == a).mean()) for a in range(6)]
check("F5.argmax_coverage>=2", len(argmax_unique) >= 2,
      "unique=%s share=%s" % (argmax_unique, ["%.4f" % v for v in argmax_share]))

h_mean = [float(h[:, u].mean()) for u in range(4)]
h_std = [float(h[:, u].std()) for u in range(4)]
n_units_active = int(sum(1 for v in h_std if v > 0.05))
check("F6.h_std_active>=2", n_units_active >= 2,
      "h_mean=%s h_std=%s" % (["%.6f" % v for v in h_mean], ["%.6f" % v for v in h_std]))

# 额外（只记录，不参与判定）：动作 1/3 在两张“等距”子样本上的均值 + 分档趋势
gap = bx - pos
act1_by_gap = {}
for g in sorted(set(int(v) for v in gap)):
    sel = gap == g
    act1_by_gap[str(g)] = {"n": int(sel.sum()),
                           "act1": float(o[sel, 1].mean()),
                           "act3": float(o[sel, 3].mean())}

# ---------------------------------------------------------------- 结果落盘
ok_all = (len(failures) == 0)
result = {
    # 未改动佐证
    "npz_path": NPZ_PATH,
    "npz_sha256": npz_sha256,
    "npz_bytes": npz_size,
    "diag_path": DIAG_PATH,
    "diag_sha256": diag_sha256,
    # A. 结构
    "keys": keys,
    "shapes": {k: list(z[k].shape) for k in keys},
    "dtypes": dtypes,
    "total_numbers": total_numbers,
    "all_finite": True,
    # B. 非零与稀疏形态
    "w1_nonzero": w1_nonzero,
    "w1_size": int(w1.size),
    "row_nonzero": row_nonzero,
    "row_zeros": row_zeros,
    "row_zero_frac": zero_frac,
    "max_zero_run_per_row": max_zero_run_per_row,
    # C. 通道均值
    "ch_mean_abs": ch_mean_abs,
    "ch_mean_abs_diag_diff": ch_diffs,
    # D. diag 一致性
    "diag_matches": diag_matches,
    "diag_w2_max_abs_diff": w2_max_abs_diff,
    "diag_b2_max_abs_diff": b2_max_abs_diff,
    "diag_missing_fields": missing,
    # E. 四单元分工
    "pairwise_row_cosine": pairwise_row_cosine,
    "pairwise_row_pairs": pairs,
    "sign_counts": sign_counts,
    "sign_counts_ch0": sign_counts_ch0,
    "sign_counts_ch1": sign_counts_ch1,
    "sign_counts_layout": "ch0/ch1 每项 = [正, 负, 零]",
    "row_l2_norm": row_l2_norm,
    "row_nonzero_count": row_nonzero,
    # F. 前向
    "forward_seed": SEED,
    "n_boards": N_BOARDS,
    "n_traj": int(traj_ok.size),
    "n_left": n_left,
    "n_right": n_right,
    "n_equal": n_equal,
    "h_mean": h_mean,
    "h_std": h_std,
    "h_std_active_units": n_units_active,
    "logit_std": logit_std,
    "logit_std_by_action": logit_std_by_action,
    "logit_mean_by_action": logit_mean_by_action,
    "act1_left_minus_right": act1_lmr,
    "act3_left_minus_right": act3_lmr,
    "argmax_unique": argmax_unique,
    "argmax_share": argmax_share,
    "act_by_gap": act1_by_gap,
    # 判定
    "pass": bool(ok_all),
    "failures": failures,
    "checks": checks,
}

with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)
    f.write("\n")

print("")
print("npz_sha256 = " + npz_sha256)
print("wrote " + OUT_PATH + "  pass=" + str(ok_all) + "  failures=" + str(len(failures)))
if failures:
    for s in failures:
        print("FAILED: " + s)
    sys.exit(1)
print("ALL CHECKS PASSED")
sys.exit(0)
