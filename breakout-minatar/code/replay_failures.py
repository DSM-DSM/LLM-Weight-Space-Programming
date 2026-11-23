# -*- coding: utf-8 -*-
"""复现校验里记录到的失败帧：按 npz 里保存的动作序列原样重放，存 PNG + ASCII 留档。

用法：
    python replay_failures.py <npz> <ep> <step> [<ep> <step> ...] --outdir DIR --seed0 7000
"""
from __future__ import annotations

import argparse
import json
import os

import ale_py
import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import atari_encode as E

gym.register_envs(ale_py)

ASCII = {
    (0, 0, 0): ".",
    (142, 142, 142): "W",
    (200, 72, 72): "R",
    (198, 108, 58): "r",
    (180, 122, 48): "o",
    (162, 162, 42): "y",
    (72, 160, 72): "g",
    (66, 72, 200): "b",
    (66, 158, 130): "c",
}


def ascii_dump(obs, r0, r1, c0, c1):
    o = np.asarray(obs)
    lines = []
    for r in range(max(0, r0), min(210, r1)):
        s = "".join(ASCII.get(tuple(int(v) for v in o[r, c]), "?") for c in range(max(0, c0), min(160, c1)))
        lines.append(f"{r:3d} {s}")
    return lines


def save_png(obs, path, title):
    fig, ax = plt.subplots(figsize=(6, 8), dpi=110)
    ax.imshow(np.asarray(obs))
    ax.set_title(title, fontsize=7)
    ax.set_xticks(range(0, 160, 10))
    ax.set_yticks(range(0, 210, 10))
    ax.tick_params(labelsize=4)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("cases", nargs="+", help="成对给出 ep step")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seed0", type=int, default=7000)
    ap.add_argument("--sticky", type=float, default=0.25)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    d = np.load(a.npz)
    eps = d["ep"]
    acts = d["action"]
    cases = [(int(a.cases[i]), int(a.cases[i + 1])) for i in range(0, len(a.cases), 2)]

    env = gym.make("ALE/Breakout-v5", repeat_action_probability=a.sticky)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=10000)
    out = {}
    # 按 ep 分组重放
    by_ep = {}
    for ep, st in cases:
        by_ep.setdefault(ep, []).append(st)
    for ep, steps in by_ep.items():
        obs, info = env.reset(seed=a.seed0 + ep)
        act_ep = acts[eps == ep]
        last = max(steps)
        cur = 0
        while True:
            if cur in steps:
                ram = np.asarray(env.unwrapped.ale.getRAM())
                det = E.detect(obs)
                truth_pad = int(ram[72]) - 47
                inplay = 8 <= int(ram[101]) <= 179
                truth_ball = (int(ram[99]) - 49, int(ram[101]) + 9) if inplay else None
                key = f"ep{ep}_step{cur}"
                save_png(obs, os.path.join(a.outdir, key + ".png"),
                         f"{key} det_ball={None if det['ball'] is None else (det['ball']['left'], det['ball']['top'], det['ball']['w'], det['ball']['h'])} truth={truth_ball}")
                focus = truth_ball or (0, 0)
                out[key] = {
                    "ram72": int(ram[72]), "truth_pad_left": truth_pad,
                    "ram99": int(ram[99]), "ram101": int(ram[101]),
                    "truth_ball": truth_ball,
                    "det_ball": det["ball"], "det_pad": det["paddle"],
                    "bricks_left": det["bricks_left"],
                    "ascii_around_truth": ascii_dump(obs, focus[1] - 6, focus[1] + 10,
                                                     focus[0] - 8, focus[0] + 10),
                    "ascii_paddle": ascii_dump(obs, 183, 198, max(0, truth_pad - 10), min(160, truth_pad + 24)),
                    # 球矩形被砖块覆盖的比例
                    "ball_rect_brick_cover": _cover(obs, det["bricks"], truth_ball),
                }
            if cur >= last:
                break
            obs, r, term, trunc, info = env.step(int(act_ep[cur]))
            cur += 1
            if term or trunc:
                out[f"ep{ep}_terminated_at_{cur}"] = True
                break
    env.close()
    print(json.dumps(out, ensure_ascii=False, indent=1))


def _cover(obs, bricks, truth_ball):
    """球 2x4 矩形内有几格被砖块像素占着（判断是否「被砖块盖住」）。"""
    if truth_ball is None:
        return None
    o = np.asarray(obs)
    mask = E.bricks_to_pixel_mask(bricks)
    left, top = truth_ball
    rect = mask[top:top + 4, left:left + 2]
    return {"n_cells": int(rect.size), "covered": int(rect.sum()),
            "rect_rgb": [[[int(v) for v in o[r, c]] for c in range(left, left + 2)]
                         for r in range(top, top + 4)]}


if __name__ == "__main__":
    main()
