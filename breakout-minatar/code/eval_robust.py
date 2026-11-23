#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""稳健评估：同一份权重跑多个 seed × 每 seed 多回合，报告均值、标准差与置信区间。

起因：同一份 B_c12_d08_g+02 权重，100 回合测得 13.41、200 回合测得 10.16，
差 24%，说明单次评估的方差足以吞掉候选之间的真实差异。
后续任何「A 比 B 好」的结论都必须建立在这种稳健评估之上。

用法：python3 eval_robust.py <权重.npz> [游戏] [seeds] [每seed回合]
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


def run_once(w1, b1, w2, b2, game, episodes, seed, sticky=0.1, max_steps=10000):
    rng = np.random.default_rng(seed)
    env = Environment(game, sticky_action_prob=sticky)
    # 关键：Environment 内部的 RandomState 默认无种子，sticky action 用它判定。
    # 不显式 seed 的话，同一份权重重跑两次结果不同（实测 11.758 vs 10.729）。
    env.seed(seed)
    scores = []
    for _ in range(episodes):
        env.reset()
        tot, steps, done = 0.0, 0, False
        while not done and steps < max_steps:
            s = env.state().reshape(-1).astype(np.float64)
            h = np.tanh(w1 @ s + b1)
            p = softmax(w2 @ h + b2)
            a = int(rng.choice(len(p), p=p))
            r, done = env.act(a)
            tot += r
            steps += 1
        scores.append(tot)
    return np.array(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("game", nargs="?", default="breakout")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=200)
    a = ap.parse_args()

    d = np.load(a.weights)
    w1, b1, w2, b2 = d["w1"], d["b1"], d["w2"], d["b2"]

    per_seed = []
    all_scores = []
    for k in range(a.seeds):
        sc = run_once(w1, b1, w2, b2, a.game, a.episodes, seed=1000 + k)
        per_seed.append(float(sc.mean()))
        all_scores.append(sc)

    cat = np.concatenate(all_scores)
    n = len(cat)
    mean = float(cat.mean())
    sd = float(cat.std(ddof=1))
    se = sd / np.sqrt(n)
    print(json.dumps({
        "weights": a.weights,
        "game": a.game,
        "seeds": a.seeds,
        "episodes_per_seed": a.episodes,
        "total_episodes": n,
        "per_seed_means": [round(x, 3) for x in per_seed],
        "seed_mean_spread": round(max(per_seed) - min(per_seed), 3),
        "mean": round(mean, 3),
        "std": round(sd, 3),
        "se_95ci": [round(mean - 1.96 * se, 3), round(mean + 1.96 * se, 3)],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
