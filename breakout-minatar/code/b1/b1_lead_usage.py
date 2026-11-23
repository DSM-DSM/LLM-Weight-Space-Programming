# -*- coding: utf-8 -*-
"""B1 行为测量：回答「有没有出现非跟列行为」。

对照两条参考策略（策略输入仍是 800 维编码器输出；参考策略只用 RAM 真值算「目标列」）：
    T  纯跟列：目标列 = 当前球列
    L  带速度前视：目标列 = 球列 + vx/|vy| * 到挡板行剩余像素 / 14.4
动作口径：RIGHT 当 目标列 - 挡板列 > dz；LEFT 当 < -dz；否则 NOOP。
只在「判别帧」（球在场且 T 与 L 给出不同动作）上统计：网络动作与 L 一致的比例 vs 与 T 一致的比例。
一致率显著偏向 L 才算「非跟列」证据；偏向 T 说明最终权重仍是纯跟列。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys

import numpy as np

Z95 = 1.959963984540054


def load_encoder(spec):
    s = importlib.util.spec_from_file_location("enc_lu", spec)
    mod = importlib.util.module_from_spec(s)
    sys.modules["enc_lu"] = mod
    s.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--encoder", default="/data2/atari_work/code/atari_encode_v2.py")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--sticky", type=float, default=0.1)
    ap.add_argument("--dz", type=float, default=0.5)
    ap.add_argument("--lead", type=float, default=0.25,
                    help="前视系数：目标列 = 球列 + lead*vx*(8-row)，即 px→格 的 18/14.4/|vy| 折算")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import ale_py
    import gymnasium as gym
    gym.register_envs(ale_py)
    mod = load_encoder(a.encoder)
    z = np.load(a.weights)
    w1, b1, w2, b2, w3, b3 = (z[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3"))

    def softmax(x):
        x = x - x.max()
        e = np.exp(x)
        return e / e.sum()

    env = gym.make("ALE/Breakout-v5", frameskip=4, repeat_action_probability=a.sticky)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=10000)
    ale = env.unwrapped.ale
    rng = np.random.default_rng(20261122)
    seeds = (1000, 1001, 1002, 1003, 1004)
    per = max(1, a.episodes // len(seeds))
    n = eqL = eqT = nLT = eqL_lt = eqT_lt = 0
    for s in seeds:
        for _ in range(per):
            obs, _ = env.reset(seed=int(s))
            enc = mod.AtariEncoder()
            enc.reset()
            done = False
            while not done:
                x8 = enc.encode(obs)
                x = x8.reshape(-1).astype(np.float64)
                p = softmax(w3 @ np.tanh(w2 @ np.tanh(w1 @ x + b1) + b2) + b3)
                act = int(rng.choice(4, p=p))
                if enc.prev_ball is not None:
                    br = int(enc.prev_ball[0])
                    ram = np.asarray(ale.getRAM())
                    bx = int(ram[99]) - 49          # 球左沿 px
                    px = int(ram[72]) - 47          # 挡板左沿 px
                    vx = float(enc.vx)              # px/step（与 ch6 同源）
                    vy = abs(float(enc.vy)) or 5.0  # px/step
                    # 列坐标：map_col(x)=(x-8)*10//144，即 14.4 px/格
                    pad_col = (px + 8 - 8) / 14.4   # 挡板中心列（格）
                    ball_col = (bx + 2 - 8) / 14.4  # 球心列（格）
                    land = ball_col + vx * (8 - br) * 18.0 / 14.4 / max(1.0, vy)
                    aT = 2 if (ball_col - pad_col) > a.dz else (3 if (ball_col - pad_col) < -a.dz else 0)
                    aL = 2 if (land - pad_col) > a.dz else (3 if (land - pad_col) < -a.dz else 0)
                    n += 1
                    eqL += int(act == aL)
                    eqT += int(act == aT)
                    if aL != aT:
                        nLT += 1
                        eqL_lt += int(act == aL)
                        eqT_lt += int(act == aT)
                obs, r, term, trunc, info = env.step(act)
                done = bool(term or trunc)
    env.close()
    res = {"weights": a.weights, "episodes": a.episodes, "sticky": a.sticky,
           "dz": a.dz, "frames_with_ball": n,
           "agree_with_lead": eqL / max(1, n), "agree_with_track": eqT / max(1, n),
           "frames_lead_differs_from_track": nLT,
           "agree_with_lead_when_differ": eqL_lt / max(1, nLT),
           "agree_with_track_when_differ": eqT_lt / max(1, nLT)}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
