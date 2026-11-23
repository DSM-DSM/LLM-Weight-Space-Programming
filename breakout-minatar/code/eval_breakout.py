#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在 new-5090 上评估手写权重玩 MinAtar Breakout。

用法：python3 eval_breakout.py weights.npz [--episodes 200]
权重格式：npz，含 w1(D_H,400) b1(D_H) w2(6,D_H) b2(6)。
评测口径照博客：动作从 softmax 采样（非 argmax），sticky actions 0.1，最多 10000 步。
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from minatar import Environment


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def run(weights, episodes=200, max_steps=10000, sticky=0.1, seed=0):
    d = np.load(weights)
    w1, b1, w2, b2 = d["w1"], d["b1"], d["w2"], d["b2"]
    rng = np.random.default_rng(seed)
    env = Environment("breakout", sticky_action_prob=sticky)
    scores, lengths = [], []
    for ep in range(episodes):
        env.reset()
        total, steps, done = 0.0, 0, False
        while not done and steps < max_steps:
            s = env.state().reshape(-1).astype(np.float64)
            h = np.tanh(w1 @ s + b1)
            logits = w2 @ h + b2
            p = softmax(logits)
            a = int(rng.choice(len(p), p=p))
            r, done = env.act(a)
            total += r
            steps += 1
        scores.append(total)
        lengths.append(steps)
    scores = np.array(scores)
    return {
        "weights": str(weights),
        "episodes": episodes,
        "mean_score": float(scores.mean()),
        "median_score": float(np.median(scores)),
        "max_score": float(scores.max()),
        "min_score": float(scores.min()),
        "std_score": float(scores.std()),
        "nonzero_score_eps": int((scores > 0).sum()),
        "mean_steps": float(np.mean(lengths)),
        "w1_nonzero": int((np.abs(w1) > 1e-9).sum()),
        "w1_size": int(w1.size),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    r = run(a.weights, episodes=a.episodes, seed=a.seed)
    print(json.dumps(r, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
