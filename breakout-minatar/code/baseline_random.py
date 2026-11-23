#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在 new-5090 上跑随机策略基线，作为手写权重的对照。

随机策略 = 每步在 6 个动作里均匀采样，与"全 0 权重"在网络上的行为等价，
但这里直接调用环境采样，排除网络实现的干扰。
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from minatar import Environment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--sticky", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    env = Environment("breakout", sticky_action_prob=a.sticky)
    scores, lengths = [], []
    for _ in range(a.episodes):
        env.reset()
        total, steps, done = 0.0, 0, False
        while not done and steps < a.steps:
            act = int(rng.integers(env.num_actions()))
            r, done = env.act(act)
            total += r
            steps += 1
        scores.append(total)
        lengths.append(steps)

    s = np.array(scores)
    print(json.dumps({
        "policy": "uniform-random",
        "episodes": a.episodes,
        "sticky": a.sticky,
        "mean_score": float(s.mean()),
        "median_score": float(np.median(s)),
        "max_score": float(s.max()),
        "std_score": float(s.std()),
        "nonzero_score_eps": int((s > 0).sum()),
        "mean_steps": float(np.mean(lengths)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
