#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三层网络（400-32-32-6）的稳健评估。

与 eval_robust.py 同口径：显式 seed 环境、5 seed × 200 回合、报 95% CI。
区别只是前向多了第二隐层。
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from minatar import Environment

SEEDS = [1000, 1001, 1002, 1003, 1004]


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def forward(x, p):
    h1 = np.tanh(p["w1"] @ x + p["b1"])
    h2 = np.tanh(p["w2"] @ h1 + p["b2"])
    return p["w3"] @ h2 + p["b3"]


def eval_one(path, game, seed, episodes, sticky=0.1, max_steps=10000):
    d = np.load(path)
    p = {k: d[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3")}
    rng = np.random.default_rng(seed)
    env = Environment(game, sticky_action_prob=sticky)
    env.seed(seed)
    scores = []
    for _ in range(episodes):
        env.reset()
        tot, steps, done = 0.0, 0, False
        while not done and steps < max_steps:
            x = env.state().reshape(-1).astype(np.float64)
            logits = forward(x, p)
            pr = softmax(logits)
            a = int(rng.choice(len(pr), p=pr))
            r, done = env.act(a)
            tot += r
            steps += 1
        scores.append(tot)
    return np.array(scores)


def summarize(name, per_seed):
    cat = np.concatenate(per_seed)
    n = len(cat)
    m = float(cat.mean())
    sd = float(cat.std(ddof=1))
    se = sd / np.sqrt(n)
    return {
        "name": name,
        "mean": round(m, 3),
        "std": round(sd, 3),
        "ci95": [round(m - 1.96 * se, 3), round(m + 1.96 * se, 3)],
        "per_seed": [round(float(x.mean()), 3) for x in per_seed],
        "episodes": n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", nargs="?", default="breakout_weights/big/*.npz")
    ap.add_argument("--game", default="breakout")
    ap.add_argument("--episodes", type=int, default=200)
    a = ap.parse_args()

    out = []
    for path in sorted(glob.glob(a.pattern)):
        per = [eval_one(path, a.game, s, a.episodes) for s in SEEDS]
        row = summarize(os.path.basename(path)[:-4], per)
        row["game"] = a.game
        out.append(row)
        print("%-12s %-9s mean=%7.3f ci95=[%6.2f,%6.2f] per_seed=%s"
              % (row["name"], a.game, row["mean"], row["ci95"][0], row["ci95"][1],
                 row["per_seed"]), flush=True)
    with open("big_results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print("\n已写出 big_results.json", flush=True)


if __name__ == "__main__":
    main()
