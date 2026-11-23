#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统一重测：修复 seed 后，对全部关键候选做同一口径的稳健评估。

起因：MinAtar 的 Environment 内部 RandomState 默认无种子，而 sticky action
的判定正是用它，导致同一权重两次评估结果可差 1 分以上（实测 11.758 vs 10.729）。
本脚本对每个候选都显式 seed 环境，5 seed × 200 回合，报均值、标准差与 95% CI。

用法：python3 retest_all.py
"""
from __future__ import annotations

import json
import os

import numpy as np
from minatar import Environment

CANDIDATES = [
    ("h_diff", "breakout_weights/h_diff.npz"),
    ("h_pd", "breakout_weights/h_pd.npz"),
    ("pd_c08_d15", "sweep/pd_c08_d15.npz"),
    ("pd_c08_d12", "sweep/pd_c08_d12.npz"),
    ("pd_c10_d12", "sweep/pd_c10_d12.npz"),
    ("B_c12_d08_g+02", "v2/B_c12_d08_g+02.npz"),
    ("A_c08_d12", "v2/A_c08_d12.npz"),
    ("C_c12_d15_k-01", "v2/C_c12_d15_k-01.npz"),
    ("rawapi_v3", "a3.npz"),
    ("rawapi_v1", "a_k4_rep0.npz"),
]

SEEDS = [1000, 1001, 1002, 1003, 1004]
EPISODES = 200
STICKY = 0.1


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def eval_weights(path, game, seed, episodes=EPISODES, sticky=STICKY):
    d = np.load(path)
    w1, b1, w2, b2 = d["w1"], d["b1"], d["w2"], d["b2"]
    rng = np.random.default_rng(seed)
    env = Environment(game, sticky_action_prob=sticky)
    env.seed(seed)                      # 关键修复
    scores, lens = [], []
    for _ in range(episodes):
        env.reset()
        tot, steps, done = 0.0, 0, False
        while not done and steps < 10000:
            s = env.state().reshape(-1).astype(np.float64)
            h = np.tanh(w1 @ s + b1)
            p = softmax(w2 @ h + b2)
            a = int(rng.choice(len(p), p=p))
            r, done = env.act(a)
            tot += r
            steps += 1
        scores.append(tot)
        lens.append(steps)
    return np.array(scores), np.array(lens)


def eval_random(game, seed, episodes=EPISODES, sticky=STICKY):
    """随机策略基线，同样 seed 环境，保证与权重评估同口径。"""
    rng = np.random.default_rng(seed)
    env = Environment(game, sticky_action_prob=sticky)
    env.seed(seed)
    scores = []
    for _ in range(episodes):
        env.reset()
        tot, steps, done = 0.0, 0, False
        while not done and steps < 10000:
            a = int(rng.integers(env.num_actions()))
            r, done = env.act(a)
            tot += r
            steps += 1
        scores.append(tot)
    return np.array(scores)


def summarize(name, per_seed_scores):
    cat = np.concatenate(per_seed_scores)
    n = len(cat)
    mean = float(cat.mean())
    sd = float(cat.std(ddof=1))
    se = sd / np.sqrt(n)
    return {
        "name": name,
        "mean": round(mean, 3),
        "std": round(sd, 3),
        "ci95": [round(mean - 1.96 * se, 3), round(mean + 1.96 * se, 3)],
        "per_seed": [round(float(x.mean()), 3) for x in per_seed_scores],
        "episodes": n,
    }


def main():
    out = {"game": "breakout", "seeds": SEEDS, "episodes_per_seed": EPISODES,
           "sticky": STICKY, "results": []}

    # 随机基线
    rs = [eval_random("breakout", s) for s in SEEDS]
    out["results"].append(summarize("uniform_random", rs))
    print("random 完成", flush=True)

    for name, path in CANDIDATES:
        if not os.path.exists(path):
            print("跳过缺失:", path, flush=True)
            continue
        per = []
        for s in SEEDS:
            sc, _ = eval_weights(path, "breakout", s)
            per.append(sc)
        row = summarize(name, per)
        out["results"].append(row)
        print("%-18s mean=%7.3f ci95=[%6.2f,%6.2f] per_seed=%s"
              % (name, row["mean"], row["ci95"][0], row["ci95"][1], row["per_seed"]),
              flush=True)

    # 跨游戏：Asterix 对照（关键候选 + 随机）
    out["asterix"] = []
    ra = [eval_random("asterix", s) for s in SEEDS]
    out["asterix"].append(summarize("uniform_random", ra))
    for name, path in [("B_c12_d08_g+02", "v2/B_c12_d08_g+02.npz"),
                       ("pd_c08_d15", "sweep/pd_c08_d15.npz")]:
        if not os.path.exists(path):
            continue
        per = []
        for s in SEEDS:
            sc, _ = eval_weights(path, "asterix", s)
            per.append(sc)
        row = summarize(name, per)
        out["asterix"].append(row)
        print("asterix %-16s mean=%7.3f" % (name, row["mean"]), flush=True)

    with open("retest_results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print("\n已写出 retest_results.json", flush=True)


if __name__ == "__main__":
    main()
