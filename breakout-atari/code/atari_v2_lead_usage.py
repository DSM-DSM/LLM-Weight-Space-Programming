#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断：最终权重在**真实对局状态**上，行为更像「像素级反射落点」还是「跟当前列」。

做法：用最终 npz 跑 20 局（sticky 0.1、softmax 采样），每一步把状态记录下来，然后离线比较
三种参考策略的动作：
    L  像素级反射落点（v2 的构造目标：L = c + s·α_c·(r2c − r) + lc，折返后与挡板列比较）
    T  纯跟列（不看速度：直接用球格列与挡板列比）
    N  永远 NOOP
给出「网络动作 == L」「== T」的一致率，以及 L 与 T 本身就一致的比例。

这直接回答「v2 的新通道到底有没有被最终权重用上」：如果 == L 很高，说明用上了；
如果 == T 很高而 L≠T 的帧上跟着 T 走，说明 50 轮搜索把构造推回了纯反应式。
"""
from __future__ import annotations

import importlib.util
import json
import sys

import numpy as np

sys.path.insert(0, "/data2/atari_work/v2")
import atari_v2_build as VB  # noqa: E402

OUT = "/data2/atari_work/v2/out"
SEEDS = (1000, 1001, 1002, 1003, 1004)


def load_enc():
    spec = importlib.util.spec_from_file_location(
        "atari_encode_v2", "/data2/atari_work/code/atari_encode_v2.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["atari_encode_v2"] = m
    spec.loader.exec_module(m)
    return m


def run(H, episodes=20, sticky=0.1):
    import ale_py
    import gymnasium as gym
    gym.register_envs(ale_py)
    enc_mod = load_enc()
    z = np.load(f"{OUT}/atari_v2_w{H}.npz")
    net = {k: z[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3")}
    d = json.load(open(f"{OUT}/atari_v2_w{H}_rounds.json", encoding="utf-8"))
    p = dict(VB.P0)
    p.update(d["final_params"])
    cls = [tuple(c) for c in d["classes"][:d["final_K"]]]

    env = gym.make("ALE/Breakout-v5", frameskip=4, repeat_action_probability=sticky)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=10000)
    rng = np.random.default_rng(20261122)

    def softmax(x):
        x = x - x.max()
        e = np.exp(x)
        return e / e.sum()

    n = eqL = eqT = nLT = eqL_when_LT = eqT_when_LT = 0
    per_ep = episodes // len(SEEDS)
    for s in SEEDS:
        for _ in range(per_ep):
            obs, _ = env.reset(seed=int(s))
            enc = enc_mod.AtariEncoder()
            enc.reset()
            done = False
            while not done:
                x8 = enc.encode(obs)
                x = x8.reshape(-1).astype(np.float64)
                h1 = np.tanh(net["w1"] @ x + net["b1"])
                h2 = np.tanh(net["w2"] @ h1 + net["b2"])
                a = int(rng.choice(4, p=softmax(net["w3"] @ h2 + net["b3"])))
                ball = x8[:, :, 1]
                if ball.sum() > 0.5:
                    br, bc = np.unravel_index(int(np.argmax(ball)), (10, 10))
                    vx = float(x8[br, bc, 6]) * 6.0
                    vy = float(x8[br, bc, 7]) * 6.0
                    pad = int(round(float(x8[0, 0, 4]) * 9.0))
                    aL = VB.ref_action(int(br), int(bc), pad, int(round(vx)), int(round(vy)), p, cls)
                    f = bc - pad
                    aT = 2 if f > p["dz"] else (3 if f < -p["dz"] else 0)
                    n += 1
                    eqL += int(a == aL)
                    eqT += int(a == aT)
                    if aL != aT:
                        nLT += 1
                        eqL_when_LT += int(a == aL)
                        eqT_when_LT += int(a == aT)
                obs, r, term, trunc, info = env.step(a)
                done = bool(term or trunc)
    env.close()
    return dict(width=H, episodes=episodes, frames_with_ball=n,
                agree_with_lead=eqL / max(1, n), agree_with_track=eqT / max(1, n),
                frames_lead_differs_from_track=nLT,
                agree_with_lead_when_differ=eqL_when_LT / max(1, nLT),
                agree_with_track_when_differ=eqT_when_LT / max(1, nLT),
                final_params={k: p[k] for k in ("C_out", "lead_const", "K_g", "dz",
                                                "row_split", "alpha_scale", "row_to_contact",
                                                "use_folds", "w_track", "w_lead")},
                classes=[list(c) for c in cls])


if __name__ == "__main__":
    res = {H: run(H) for H in (32, 64, 96, 128)}
    with open(f"{OUT}/atari_v2_lead_usage.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for H, r in res.items():
        print(f"w{H}: 有球的帧 {r['frames_with_ball']}｜与落点策略一致 {r['agree_with_lead']:.4f}"
              f"｜与跟列策略一致 {r['agree_with_track']:.4f}"
              f"｜两者不同的帧 {r['frames_lead_differs_from_track']}"
              f"（其中跟落点 {r['agree_with_lead_when_differ']:.4f}、跟列 "
              f"{r['agree_with_track_when_differ']:.4f}）")
