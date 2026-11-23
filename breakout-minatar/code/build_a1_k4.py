# -*- coding: utf-8 -*-
"""组装并自检 a1_k4 手写权重：400 -> 4 -> 6。

步骤（对应工单第 5 步）：
 1. 从 w_a1_k4 导入字面量，拼 w1(4,400)/b1(4)/w2(6,4)/b2(6)，全部 float64；
 2. 断言形状与长度自检；
 3. 保存 bn_repro_a1_k4_rep0.npz（键名 w1/b1/w2/b2）；
 4. 读回 npz 重新计算 w1_nonzero / row_nonzero / ch0,ch1,ch3 mean|w|；
 5. 用 200 个合法局面做前向自检（paddle row9 + ball by<=8，其余为 0）；
 6. 判据检查并打印原始值；
 7. 写 bn_repro_a1_k4_diag.json。
"""
import json

import numpy as np

import w_a1_k4 as m

rng = np.random.default_rng(20261119)

# ---------- 1. 组装 ----------
w1 = np.array([m.W1_R0, m.W1_R1, m.W1_R2, m.W1_R3], dtype=np.float64)
b1 = np.array(m.B1, dtype=np.float64)
w2 = np.array(m.W2, dtype=np.float64)
b2 = np.array(m.B2, dtype=np.float64)

# ---------- 2. 形状断言 ----------
lens = [len(m.W1_R0), len(m.W1_R1), len(m.W1_R2), len(m.W1_R3),
        len(m.B1), len(m.W2), len(m.W2[0]), len(m.B2)]
print("len_selfcheck =", lens)
assert lens == [400, 400, 400, 400, 4, 6, 4, 6], "长度自检失败"

assert w1.shape == (4, 400), w1.shape
assert b1.shape == (4,), b1.shape
assert w2.shape == (6, 4), w2.shape
assert b2.shape == (6,), b2.shape
assert w1.dtype == np.float64 and b1.dtype == np.float64
assert w2.dtype == np.float64 and b2.dtype == np.float64
print("npz_shapes  w1=%s b1=%s w2=%s b2=%s  dtypes=%s/%s/%s/%s"
      % (w1.shape, b1.shape, w2.shape, b2.shape,
         w1.dtype, b1.dtype, w2.dtype, b2.dtype))

# ---------- 3. 保存 ----------
np.savez("bn_repro_a1_k4_rep0.npz", w1=w1, b1=b1, w2=w2, b2=b2)
print("saved = bn_repro_a1_k4_rep0.npz")

# ---------- 4. 读回重算 ----------
with np.load("bn_repro_a1_k4_rep0.npz") as z:
    W1 = z["w1"]
    B1 = z["b1"]
    W2 = z["w2"]
    B2 = z["b2"]
print("readback keys =", sorted(z.files))
print("readback shapes =", W1.shape, B1.shape, W2.shape, B2.shape)
print("readback dtypes =", W1.dtype, B1.dtype, W2.dtype, B2.dtype)
print("readback total numbers =", W1.size + B1.size + W2.size + B2.size)

w1_nonzero = int((np.abs(W1) > 1e-9).sum())
w1_size = int(W1.size)
row_nonzero = [int((np.abs(W1[j]) > 1e-9).sum()) for j in range(4)]

ch_idx = {c: [i for i in range(400) if i % 4 == c] for c in range(4)}
ch0_mean_abs = float(np.abs(W1[:, ch_idx[0]]).mean())
ch1_mean_abs = float(np.abs(W1[:, ch_idx[1]]).mean())
ch2_mean_abs = float(np.abs(W1[:, ch_idx[2]]).mean())
ch3_mean_abs = float(np.abs(W1[:, ch_idx[3]]).mean())

print("w1_nonzero = %d / %d = %.4f" % (w1_nonzero, w1_size, w1_nonzero / w1_size))
print("row_nonzero =", row_nonzero)
print("ch0_mean_abs = %.6f" % ch0_mean_abs)
print("ch1_mean_abs = %.6f" % ch1_mean_abs)
print("ch2_mean_abs = %.6f" % ch2_mean_abs)
print("ch3_mean_abs = %.6f" % ch3_mean_abs)

# 通道 0 / 1 的正负号检查（每个单元都必须有正有负）
for j in range(4):
    for c in (0, 1):
        v = W1[j, ch_idx[c]]
        print("unit%d ch%d  min=%.4f max=%.4f  pos=%d neg=%d"
              % (j, c, v.min(), v.max(), int((v > 0).sum()), int((v < 0).sum())))

# ---------- 5. 前向自检 ----------
n = 200
pos = rng.integers(0, 10, n)
by = rng.integers(0, 9, n)
bx = rng.integers(0, 10, n)

x = np.zeros((n, 400), dtype=np.float64)
x[np.arange(n), 9 * 40 + pos * 4 + 0] = 1.0   # 挡板固定底行 row9
x[np.arange(n), by * 40 + bx * 4 + 1] = 1.0   # 球在 by<=8 的任意格

h = np.tanh(x @ W1.T + B1)
o = h @ W2.T + B2

logit_std = float(o.std())
act_means = [float(v) for v in o.mean(axis=0)]
left = pos < bx    # 挡板列 < 球列（球在挡板右侧）
right = pos > bx   # 挡板列 > 球列（球在挡板左侧）
act1_lmr = float(o[left, 1].mean() - o[right, 1].mean())
act3_lmr = float(o[left, 3].mean() - o[right, 3].mean())

print("n_boards = %d  (seed=20261119)" % n)
print("logit_std = %.8f" % logit_std)
print("action_logit_mean =", ["%.8f" % v for v in act_means])
print("n_left(pos<bx)=%d  n_right(pos>bx)=%d" % (int(left.sum()), int(right.sum())))
print("act1_left_minus_right = %.8f" % act1_lmr)
print("act3_left_minus_right = %.8f" % act3_lmr)

# 补充：更完整的合法局面（带轨迹通道 2 与砖块通道 3 第 1-3 行）
x2 = x.copy()
ty = np.minimum(by + 1, 9)
tx = np.where(bx > 0, bx - 1, np.minimum(bx + 1, 9))
x2[np.arange(n), ty * 40 + tx * 4 + 2] = 1.0
brick = np.zeros((n, 400), dtype=np.float64)
for rr in (1, 2, 3):
    for cc in range(10):
        brick[:, rr * 40 + cc * 4 + 3] = 1.0
x2 = np.clip(x2 + brick, 0.0, 1.0)
o2 = np.tanh(x2 @ W1.T + B1) @ W2.T + B2
logit_std_full = float(o2.std())
act1_lmr_full = float(o2[left, 1].mean() - o2[right, 1].mean())
act3_lmr_full = float(o2[left, 3].mean() - o2[right, 3].mean())
print("full_board: logit_std = %.8f  act1_lmr = %.8f  act3_lmr = %.8f"
      % (logit_std_full, act1_lmr_full, act3_lmr_full))

# ---------- 6. 判据 ----------
ok_rows = all(r >= 200 for r in row_nonzero)
ok_nz = w1_nonzero >= 1400
ok_std = logit_std > 0.01
ok_sign = act1_lmr * act3_lmr < 0
ok_sign_full = act1_lmr_full * act3_lmr_full < 0
print("CHECK w1_nonzero>=1400 : %s (%d)" % (ok_nz, w1_nonzero))
print("CHECK each_row>=200    : %s %s" % (ok_rows, row_nonzero))
print("CHECK logit_std>0.01   : %s (%.8f)" % (ok_std, logit_std))
print("CHECK lmr_sign_opposite: %s (act1=%.8f act3=%.8f)" % (ok_sign, act1_lmr, act3_lmr))
print("CHECK lmr_sign_full    : %s (act1=%.8f act3=%.8f)" % (ok_sign_full, act1_lmr_full, act3_lmr_full))
all_ok = all([ok_nz, ok_rows, ok_std, ok_sign])
print("ALL_CHECKS = %s" % all_ok)
assert all_ok, "自检未通过"

# ---------- 7. 写诊断 json ----------
diag = {
    "w1_nonzero": w1_nonzero,
    "w1_size": w1_size,
    "ch0_mean_abs": ch0_mean_abs,
    "ch1_mean_abs": ch1_mean_abs,
    "ch3_mean_abs": ch3_mean_abs,
    "w2": [[float(v) for v in row] for row in W2],
    "b2": [float(v) for v in B2],
    "note": ("四个隐层单元分工：unit0=球列-挡板列（水平差，全行统一响应）；"
             "unit1=挡板列-球列（幅度更大且只在球到 row8/9 时放大，与 unit0 不互为比例）；"
             "unit2=球的行位置/高度（判断球是否快到底线）；"
             "unit3=轨迹列-球列（来球方向）。"),
    "row_nonzero": row_nonzero,
    "logit_std": logit_std,
    "act1_left_minus_right": act1_lmr,
    "act3_left_minus_right": act3_lmr,
    "action_logit_mean": act_means,
    "n_boards": n,
    "boards_seed": 20261119,
    "ch2_mean_abs": ch2_mean_abs,
    "logit_std_full_board": logit_std_full,
    "act1_lmr_full_board": act1_lmr_full,
    "act3_lmr_full_board": act3_lmr_full,
}
with open("bn_repro_a1_k4_diag.json", "w", encoding="utf-8") as f:
    json.dump(diag, f, indent=2, ensure_ascii=False)
print("saved = bn_repro_a1_k4_diag.json")
print("DONE")
