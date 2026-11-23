#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""通用评估脚本：对任意 MinAtar 游戏评估一份权重。

用于跨游戏对照：把为 Breakout 手写的权重原样搬到别的游戏上，
看这套「追着通道 1 的位置走」的控制律是通用的还是任务专属的。

用法：python3 eval_any.py <权重.npz> <游戏名> [回合数]
权重必须与游戏的展平维度一致（Breakout/Asterix 都是 400）。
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


def run(path, game, episodes, seed=0, sticky=0.1, max_steps=10000):
    d = np.load(path)
    w1, b1, w2, b2 = d["w1"], d["b1"], d["w2"], d["b2"]
    env = Environment(game, sticky_action_prob=sticky)
    # Environment 内部 RandomState 默认无种子，sticky action 靠它判定，
    # 不显式 seed 会导致同一权重两次评估结果不同。
    env.seed(seed)
    dim = int(np.prod(env.state_shape()))
    if w1.shape[1] != dim:
        return {"error": "维度不匹配", "weights_dim": int(w1.shape[1]), "game_dim": dim}
    rng = np.random.default_rng(seed)
    scores, lens = [], []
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
        lens.append(steps)
    sc = np.array(scores)
    return {
        "game": game,
        "weights": path,
        "episodes": episodes,
        "mean_score": float(sc.mean()),
        "median_score": float(np.median(sc)),
        "max_score": float(sc.max()),
        "std_score": float(sc.std()),
        "nonzero_score_eps": int((sc > 0).sum()),
        "mean_steps": float(np.mean(lens)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("game")
    ap.add_argument("--episodes", type=int, default=200)
    a = ap.parse_args()
    print(json.dumps(run(a.weights, a.game, a.episodes), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
