#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在 new-5090 上批量评估 sweep 目录里的所有权重，按平均分排序输出。

用法：python3 eval_sweep.py [目录] [回合数]
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
from minatar import Environment


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def score(path, episodes, seed=0):
    d = np.load(path)
    w1, b1, w2, b2 = d["w1"], d["b1"], d["w2"], d["b2"]
    rng = np.random.default_rng(seed)
    env = Environment("breakout", sticky_action_prob=0.1)
    tot, lens = [], []
    for _ in range(episodes):
        env.reset()
        s, steps, done = 0.0, 0, False
        while not done and steps < 10000:
            x = env.state().reshape(-1).astype(np.float64)
            h = np.tanh(w1 @ x + b1)
            p = softmax(w2 @ h + b2)
            a = int(rng.choice(len(p), p=p))
            r, done = env.act(a)
            s += r
            steps += 1
        tot.append(s)
        lens.append(steps)
    return float(np.mean(tot)), float(np.max(tot)), float(np.mean(lens))


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "sweep"
    episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
        m, mx, ln = score(p, episodes)
        rows.append((os.path.basename(p)[:-4], m, mx, ln))
    rows.sort(key=lambda r: -r[1])
    print("%-16s %8s %8s %8s" % ("权重", "平均分", "最高", "存活步"))
    for n, m, mx, ln in rows:
        print("%-16s %8.2f %8.1f %8.1f" % (n, m, mx, ln))
    print()
    print(json.dumps({"summary": [[n, round(m, 2)] for n, m, _, _ in rows[:5]]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
