#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B 方案（400-32-32-6）的评估：与 A 方案的两层结构不同，这里有三层权重。

权重格式：w1(32,400) b1(32) w2(32,32) b2(32) w3(6,32) b3(6)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from minatar import Environment


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--sticky", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    d = np.load(a.weights)
    w1, b1 = d["w1"], d["b1"]
    w2, b2 = d["w2"], d["b2"]
    w3, b3 = d["w3"], d["b3"]

    rng = np.random.default_rng(a.seed)
    env = Environment("breakout", sticky_action_prob=a.sticky)
    scores, lengths = [], []
    for _ in range(a.episodes):
        env.reset()
        total, steps, done = 0.0, 0, False
        while not done and steps < a.steps:
            s = env.state().reshape(-1).astype(np.float64)
            h1 = np.tanh(w1 @ s + b1)
            h2 = np.tanh(w2 @ h1 + b2)
            logits = w3 @ h2 + b3
            p = softmax(logits)
            act = int(rng.choice(len(p), p=p))
            r, done = env.act(act)
            total += r
            steps += 1
        scores.append(total)
        lengths.append(steps)

    sc = np.array(scores)
    print(json.dumps({
        "weights": a.weights,
        "episodes": a.episodes,
        "mean_score": float(sc.mean()),
        "median_score": float(np.median(sc)),
        "max_score": float(sc.max()),
        "std_score": float(sc.std()),
        "nonzero_score_eps": int((sc > 0).sum()),
        "mean_steps": float(np.mean(lengths)),
        "w1_nonzero": int((np.abs(w1) > 1e-9).sum()),
        "w1_size": int(w1.size),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
