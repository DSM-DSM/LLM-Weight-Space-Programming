# -*- coding: utf-8 -*-
"""B1 底部接触带逐帧追踪：确认 RAM 像素口径与「接住/掉球」判据是否自洽（诊断用）。"""
from __future__ import annotations

import argparse
import importlib.util
import sys

import numpy as np


def load_encoder(spec):
    path = spec
    modname = "enc_dbg"
    s = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(s)
    sys.modules[modname] = mod
    s.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--encoder", default="code/encoder/atari_encode_v2.py")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1000)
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

    env = gym.make("ALE/Breakout-v5", frameskip=4, repeat_action_probability=0.1)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=10000)
    ale = env.unwrapped.ale
    rng = np.random.default_rng(20261122)
    for e in range(a.episodes):
        obs, _ = env.reset(seed=a.seed + e)
        enc = mod.AtariEncoder()
        enc.reset()
        done = False
        print(f"--- ep{e} seed={a.seed + e} ---")
        while not done:
            x8 = enc.encode(obs)
            x = x8.reshape(-1).astype(np.float64)
            present = enc.prev_ball is not None
            ram = np.asarray(ale.getRAM())
            bx, by, px = int(ram[99]) - 49, int(ram[101]) + 9, int(ram[72]) - 47
            pad_col = float(x8[5, 5, 4]) * 9.0
            ball_col = float(x8[5, 5, 5]) * 9.0 if present else -1.0
            h1 = np.tanh(w1 @ x + b1)
            h2 = np.tanh(w2 @ h1 + b2)
            p = softmax(w3 @ h2 + b3)
            act = int(rng.choice(4, p=p))
            row = int(enc.prev_ball[0]) if present else -1
            if present and row >= 7:
                print(f"  st={env.unwrapped.ale.lives() if hasattr(env.unwrapped.ale,'lives') else -1} "
                      f"row={row} ball_col={ball_col:.2f} pad_col={pad_col:.2f} "
                      f"bx={bx} by={by} px={px} d_px={(bx + 2) - (px + 8):+d} act={act}")
            obs, r, term, trunc, info = env.step(act)
            done = bool(term or trunc)
    env.close()


if __name__ == "__main__":
    main()
