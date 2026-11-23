#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 A+ 最优构造（v1 600 维）原样移植到 v2 800 维输入，并做等价性检查。

为什么要重映射而不是「索引不变地搬」
----------------------------------
工单给的假设是「v1/v2 都是 channel-major 展平，ch0-5 索引完全相同」。实测**不成立**：
两个编码器的 flatten 都是 `encode(obs).reshape(-1)`，数组形状是 (10,10,6) / (10,10,8)，
所以索引是「行优先、通道最内层」：
    v1: k = (r*10 + c)*6 + ch
    v2: k = (r*10 + c)*8 + ch
同一个 (r,c,ch) 在两套展平里的下标不同（ch>0 时差 2*(r*10+c)）。所以正确的移植是**置换**：
    w1_v2[:, (r*10+c)*8 + ch] = w1_v1[:, (r*10+c)*6 + ch]      (ch = 0..5)
    w1_v2[:, (r*10+c)*8 + 6] = 0,  w1_v2[:, (r*10+c)*8 + 7] = 0  (ch6/7 = vx/vy，不参与)
w2/w3/b1/b2/b3 原样复制。这样 v2 网络在 ch6/ch7 置零时与 v1 网络是**同一个函数**。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

# A 路构造器已重组到 code/route_a/（本文件在 code/aim/）
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "route_a"))

import atari_A_build as AB          # noqa: E402
import atari_A_build_d2 as D2      # noqa: E402

N_ROW, N_COL = 10, 10
C_V1, C_V2 = 6, 8


def idx_v1(r, c, ch):
    return (r * N_COL + c) * C_V1 + ch


def idx_v2(r, c, ch):
    return (r * N_COL + c) * C_V2 + ch


def to_v2_net(net_v1):
    """v1 600 维网络 -> v2 800 维网络（w1 列置换，其余原样）。"""
    w1 = np.zeros((net_v1["w1"].shape[0], N_ROW * N_COL * C_V2), dtype=net_v1["w1"].dtype)
    moved = []
    for r in range(N_ROW):
        for c in range(N_COL):
            for ch in range(C_V1):
                w1[:, idx_v2(r, c, ch)] = net_v1["w1"][:, idx_v1(r, c, ch)]
                moved.append((idx_v1(r, c, ch), idx_v2(r, c, ch)))
    out = dict(w1=w1)
    for k in ("b1", "w2", "b2", "w3", "b3"):
        out[k] = np.array(net_v1[k], copy=True)
    return out, np.asarray(moved, dtype=np.int64)


def expand_x(x600):
    """把 v1 的 600 维输入扩成 800 维（ch6/ch7 置零），用于同输入对比。"""
    x600 = np.asarray(x600, dtype=np.float64).reshape(-1)
    out = np.zeros(N_ROW * N_COL * C_V2, dtype=np.float64)
    for r in range(N_ROW):
        for c in range(N_COL):
            for ch in range(C_V1):
                out[idx_v2(r, c, ch)] = x600[idx_v1(r, c, ch)]
    return out


def forward(net, x):
    h1 = np.tanh(net["w1"] @ x + net["b1"])
    h2 = np.tanh(net["w2"] @ h1 + net["b2"])
    return net["w3"] @ h2 + net["b3"]


def synthetic_states(with_bricks=True):
    """一套覆盖所有闸门分支的合成状态（与 AB.synth_check 同一枚举，另加砖块与随机速度列）。"""
    rng = np.random.default_rng(7)
    states = []
    for br in range(N_ROW):
        for bc in range(N_COL):
            for s in (+1, -1):
                for desc in (True, False):
                    pr = br - 1 if desc else br + 1
                    if not (0 <= pr < N_ROW):
                        continue
                    pc = bc - s
                    if not (0 <= pc < N_COL):
                        continue
                    for pad in range(N_COL):
                        states.append(AB.make_state(br, bc, pr, pc, pad))
    # 再补一批：球不在场（FIRE 分支）、砖块被打空、随机挡板灰阶
    for _ in range(200):
        x = np.zeros((N_ROW, N_COL, C_V1))
        x[9, int(rng.integers(0, 10)), 0] = 1.0
        states.append(x.reshape(-1))
    for _ in range(200):
        br, bc = int(rng.integers(0, 10)), int(rng.integers(0, 10))
        pr, pc = int(rng.integers(0, 10)), int(rng.integers(0, 10))
        pad = int(rng.integers(0, 10))
        x = np.zeros((N_ROW, N_COL, C_V1))
        x[br, bc, 1] = 1.0
        x[pr, pc, 3] = 1.0
        x[:, :, 5] = bc / 9.0
        x[9, pad, 0] = 1.0
        x[:, :, 4] = pad / 9.0
        states.append(x.reshape(-1))
    return states


def seq_forward(net, x):
    """严格左到右顺序累加（np.add.accumulate 的最后一格），证明 5.67e-12 只是 BLAS 分块差异。"""
    s = np.add.accumulate(np.asarray(net["w1"], dtype=np.float64) * np.asarray(x, dtype=np.float64)[None, :],
                          axis=1)[:, -1] + np.asarray(net["b1"], dtype=np.float64)
    h1 = np.tanh(s)
    h2 = np.tanh(net["w2"] @ h1 + net["b2"])
    return net["w3"] @ h2 + net["b3"]

def main():
    rounds100 = json.load(open("atari_A_w128_rounds100.json", encoding="utf-8"))
    p = dict(rounds100["final_params"])
    net_v1, meta = D2.build_d2(p, mode="base")
    z = np.load("atari_A_w128_r100.npz")
    rebuild_ok = {k: float(np.abs(np.asarray(net_v1[k]) - z[k]).max()) for k in ("w1", "b1", "w2", "b2", "w3", "b3")}
    print("重建 A+ 与 atari_A_w128_r100.npz 的最大差：", rebuild_ok)

    net_v2, moved = to_v2_net(net_v1)
    # 1) 权重层面的恒等：按置换取回 v1 的列，应当逐位相同
    back = net_v2["w1"][:, moved[:, 1]]
    wdiff = float(np.abs(back - net_v1["w1"]).max())
    zcols = float(np.abs(net_v2["w1"][:, [idx_v2(r, c, 6) for r in range(10) for c in range(10)]]).max())
    zcols7 = float(np.abs(net_v2["w1"][:, [idx_v2(r, c, 7) for r in range(10) for c in range(10)]]).max())
    print(f"w1 列置换可逆性 maxdiff={wdiff}；ch6 列 max|w|={zcols}；ch7 列 max|w|={zcols7}")

    # 2) 函数层面：同一批合成状态，v1(600) vs v2(800)
    states = synthetic_states()
    diffs = []
    for x in states:
        lg1 = forward(net_v1, x)
        lg2 = forward(net_v2, expand_x(x))
        diffs.append(float(np.abs(lg1 - lg2).max()))
    diffs = np.asarray(diffs)
    print(f"合成状态 n={diffs.size}：logit 最大差 = {diffs.max():.3e}（要求 0.0）"
          f"；非零差的状态数 = {int((diffs > 0).sum())}")

    # 2b) 顺序累加对照：若两者都按严格左到右累加，应当逐位相等（证明差异只在 BLAS 分块）
    seq_diffs = np.asarray([float(np.abs(seq_forward(net_v1, x) - seq_forward(net_v2, expand_x(x))).max())
                            for x in states])
    print(f"顺序累加对照：logit 最大差 = {seq_diffs.max():.3e}（应为 0.0）")

    # 3) 反面对照：工单假设的「索引不变直接搬」会错到什么程度
    w1_naive = np.zeros_like(net_v2["w1"])
    w1_naive[:, :600] = net_v1["w1"]
    net_naive = dict(net_v2, w1=w1_naive)
    nd = np.asarray([float(np.abs(forward(net_v1, x) - forward(net_naive, expand_x(x))).max())
                     for x in states])
    print(f"「索引不变直搬」对照：logit 最大差 = {nd.max():.3f}，平均 {nd.mean():.3f}（说明必须置换）")

    rep = dict(
        source_npz="atari_A_w128_r100.npz",
        params=p,
        rebuild_maxdiff=rebuild_ok,
        meta=dict(units=meta["units"], fams=meta["fams"], n_h1=meta["n_units_used"],
                  n_h2=meta["n_h2_used"], width=meta["width"], mode=meta["mode"]),
        port=dict(rule="w1_v2[:, (r*10+c)*8+ch] = w1_v1[:, (r*10+c)*6+ch] (ch=0..5)；ch6/ch7 列置零",
                  note="工单假设 ch0-5 索引相同不成立：reshape(-1) 是通道最内层，步长 6 vs 8",
                  w1_col_roundtrip_maxdiff=wdiff, ch6_maxabs=zcols, ch7_maxabs=zcols7),
        synth=dict(n=int(diffs.size), max_abs_logit_diff=float(diffs.max()),
                   n_states_with_diff=int((diffs > 0).sum()),
                   naive_copy_max_abs_logit_diff=float(nd.max()),
                   naive_copy_mean_abs_logit_diff=float(nd.mean()),
                   sequential_accumulation_max_abs_logit_diff=float(seq_diffs.max())),
    )
    np.savez("atari_aim_base_w128.npz", **net_v2)
    with open("atari_aim_base_port_report.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=float)
    print("已写 atari_aim_base_w128.npz（800 维）与 atari_aim_base_port_report.json")
    # 判等口径：权重列置换逐位可逆（wdiff==0）+ 严格顺序累加下 logit 逐位相等（seq_diffs==0）。
    # 默认 BLAS 求和的 5.67e-12 是 800/600 累加树不同造成的分块差异，不是函数差异。
    ok = (wdiff == 0.0) and (float(seq_diffs.max()) == 0.0)
    print('判等结论：', '通过（权重列置换逐位可逆 + 顺序累加 logit 逐位相等）' if ok else '不通过')
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
