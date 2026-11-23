# -*- coding: utf-8 -*-
"""B1 权重自检（本地，不需要 ALE）：用合成输入验证「哪个动作会赢」。

合成输入按编码器公开布局构造：
    ch4 整平面 = 挡板格列/9，ch5 整平面 = 球格列/9，ch1 球格 = 1，ch6/ch7 球格处放 vx/6、vy/6。
用法：
    python b1_lint.py --spec b1_specs/r01.json
    python b1_lint.py --spec b1_specs/r02.json --base b1_local/r01.npz
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

import b1_materialize as M

ACT = {0: "NOOP", 1: "FIRE", 2: "R", 3: "L"}


def make_x(ball_row, ball_col, pad_col, vx=0.0, vy=5.0, present=True):
    x = np.zeros((10, 10, 8), dtype=np.float64)
    x[:, :, 4] = float(pad_col) / 9.0
    if present:
        x[:, :, 5] = float(ball_col) / 9.0
        x[int(ball_row), int(ball_col), 1] = 1.0
        x[int(ball_row), int(ball_col), 6] = float(vx) / 6.0
        x[int(ball_row), int(ball_col), 7] = float(vy) / 6.0
    return x.reshape(-1)


def forward(arrs, x):
    h1 = np.tanh(arrs["w1"] @ x + arrs["b1"])
    h2 = np.tanh(arrs["w2"] @ h1 + arrs["b2"])
    return arrs["w3"] @ h2 + arrs["b3"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--base", default=None)
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    spec = json.load(open(a.spec, encoding="utf-8"))
    if a.base and "base" in spec:
        spec = dict(spec)
        spec["base"] = a.base
    arrs, logs = M.build(spec)
    if a.save:
        os.makedirs(os.path.dirname(a.save), exist_ok=True)
        np.savez_compressed(a.save, **arrs)

    print("params:", {k: int(arrs[k].size) for k in M.LAYERS},
          "sum", int(sum(arrs[k].size for k in M.LAYERS)))

    print("\n[缺失球] 期望 FIRE")
    for pad in (0, 4, 9):
        z = forward(arrs, make_x(0, 0, pad, present=False))
        p = np.exp(z - z.max())
        p = p / p.sum()
        print(f"  pad_col={pad}: argmax={ACT[int(z.argmax())]} logits={np.round(z, 2)} "
              f"p={np.round(p, 3)}")

    print("\n[在场/球在挡板左(-)/右(+)] 期望 L 当负、R 当正、NOOP 当齐")
    for vx in (0.0, 5.0, -5.0):
        for row in (2, 5, 7, 8):
            cells = []
            for d in (-3, -2, -1, 0, 1, 2, 3):
                bc = int(np.clip(4 + d, 0, 9))
                z = forward(arrs, make_x(row, bc, 4, vx=vx))
                cells.append(f"{d:+d}:{ACT[int(z.argmax())]}")
            print(f"  row={row} vx={vx:+.0f}: " + " ".join(cells))


if __name__ == "__main__":
    main()
