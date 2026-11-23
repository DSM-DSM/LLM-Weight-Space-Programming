#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 3 前置：接球偏心量 → 出射 vx 实测映射（RAM 真值）+ RAM 击打计数偏移扫描。

为什么用 RAM 而不是像素检测算速度：像素检测在球贴砖块带时有 +1 行渲染标定与遮挡推断抖动，
差分出来的 vx 会出现 −3/+1 这类非物理值（真实档位是 {0,±4,±6,±8} px/step）。

每帧取 RAM 真值：RAM[99]−49 = 球 x，RAM[101]+9 = 球 y，RAM[72]−47 = 挡板左沿。
接球事件 = y 速度由 + 转 − 且接球前一帧球 y ≥ 150。

输出三张表检验三个假设：
  H1 偏心决定出射（工单假设）：按 offset 分档 / 按 offset/half_width 分四段
  H2 挡板运动方向决定出射：按接球时 Δ挡板 分段
  H3 入球 vx 决定出射：按 vin 符号分段
外加 RAM 128 字节全扫描：哪一字节等于「累计接球数」（另给增量次数/不同值个数）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys

import ale_py
import gymnasium as gym
import numpy as np

gym.register_envs(ale_py)


def load_encoder(path):
    spec = importlib.util.spec_from_file_location("atari_encode_v2", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["atari_encode_v2"] = mod
    spec.loader.exec_module(mod)
    return mod


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--sticky", type=float, default=0.1)
    ap.add_argument("--ram-episodes", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    enc_mod = load_encoder(a.encoder)
    d = np.load(a.weights)
    W1, b1, W2, b2, W3, b3 = (np.asarray(d[k], dtype=np.float64)
                              for k in ("w1", "b1", "w2", "b2", "w3", "b3"))
    rng = np.random.default_rng(20261122)
    env = gym.make("ALE/Breakout-v5", frameskip=4, repeat_action_probability=float(a.sticky))
    env = gym.wrappers.TimeLimit(env, max_episode_steps=10000)

    def state_of(obs):
        ram = np.asarray(env.unwrapped.ale.getRAM())
        y101 = int(ram[101]); x99 = int(ram[99])
        in_play = bool(8 <= y101 <= 179)
        st = dict(in_play=in_play, bx=(x99 - 49) if in_play else None,
                  by=(y101 + 9) if in_play else None, pad=int(ram[72]) - 47,
                  ram=ram.copy() if _ram else None, obs=obs if _pix else None)
        return st

    rows, ram_rows = [], []
    agree = [0, 0]
    for ep in range(a.episodes):
        _ram = ep < a.ram_episodes
        _pix = True
        seed = 1000 + ep
        obs, _ = env.reset(seed=seed)
        enc = enc_mod.AtariEncoder(); enc.reset()
        done = False
        prev1 = prev2 = None
        t = 0
        while not done:
            x = enc.flatten(obs)
            h1 = np.tanh(W1 @ x + b1); h2 = np.tanh(W2 @ h1 + b2)
            p = softmax(W3 @ h2 + b3)
            act = int(rng.choice(4, p=p))
            st = state_of(obs)
            if _ram:
                ram_rows.append(st["ram"].astype(np.uint8).tolist())
            if st["in_play"] and t % 20 == 0:
                det = enc_mod.detect(obs)
                if det["ball"] is not None and det["paddle"] is not None:
                    agree[0] += int(abs(det["ball"]["left"] - st["bx"]) <= 1
                                    and abs(det["paddle"]["left"] - st["pad"]) <= 1)
                    agree[1] += 1
            if (prev1 is not None and prev1["in_play"] and st["in_play"]
                    and prev2 is not None and prev2["in_play"]):
                vy1 = prev1["by"] - prev2["by"]
                vy2 = st["by"] - prev1["by"]
                vx1 = prev1["bx"] - prev2["bx"]
                if vy1 > 0 and vy2 < 0 and prev1["by"] >= 150:
                    det = enc_mod.detect(prev1["obs"])
                    padw = 16 if det["paddle"] is None else int(det["paddle"]["width"])
                    off = (prev1["bx"] + 1.0) - (prev1["pad"] + padw / 2.0)
                    rows.append(dict(ep=ep, t=t - 1, offset_px=float(off), pad_w=int(padw),
                                     pad_left=int(prev1["pad"]), ball_x=float(prev1["bx"]),
                                     vin=(float(vx1), float(vy1)),
                                     pad_v=float(prev1["pad"] - prev2["pad"]),
                                     vout=(float(st["bx"] - prev1["bx"]),
                                           float(st["by"] - prev1["by"]))))
            prev2, prev1 = prev1, st
            obs, r, term, trunc, info = env.step(act)
            t += 1
            done = bool(term or trunc)
        print(f"[phys] ep{ep} contacts={len(rows)}", file=sys.stderr, flush=True)
    env.close()

    offs = np.array([r["offset_px"] for r in rows], dtype=np.float64)
    vout = np.array([r["vout"][0] for r in rows], dtype=np.float64)
    vin = np.array([r["vin"][0] for r in rows], dtype=np.float64)
    padw = np.array([r["pad_w"] for r in rows], dtype=np.float64)
    padv = np.array([r["pad_v"] for r in rows], dtype=np.float64)
    rep = dict(config=dict(weights=a.weights, episodes=a.episodes, sticky=a.sticky,
                           seeds="1000+ep（每局不同）"),
               n_contacts=int(offs.size),
               detect_agreement_1px=round(agree[0] / max(1, agree[1]), 4),
               vx_out_values={str(float(u)): int(c) for u, c in
                              zip(*np.unique(vout, return_counts=True))})
    table = []
    for lo in range(-9, 10):
        m = (offs >= lo - 0.5) & (offs < lo + 0.5)
        if not m.any():
            continue
        table.append(dict(offset_px=lo, n=int(m.sum()),
                          p_right=round(float((vout[m] > 0).mean()), 3),
                          p_left=round(float((vout[m] < 0).mean()), 3),
                          p_zero=round(float((vout[m] == 0).mean()), 3),
                          vx_out_mean=round(float(vout[m].mean()), 3)))
    rep["by_offset_px"] = table
    ratio = offs / np.maximum(1.0, padw / 2.0)
    sections = {}
    for name, m in (("left_outer", ratio <= -0.5), ("left_inner", (ratio > -0.5) & (ratio < 0)),
                    ("right_inner", (ratio >= 0) & (ratio < 0.5)), ("right_outer", ratio >= 0.5)):
        if m.any():
            sections[name] = dict(n=int(m.sum()), p_right=round(float((vout[m] > 0).mean()), 3),
                                  p_left=round(float((vout[m] < 0).mean()), 3),
                                  p_zero=round(float((vout[m] == 0).mean()), 3),
                                  vx_out_mean=round(float(vout[m].mean()), 3))
    rep["by_section"] = sections
    sig = {}
    for thr_px in (0, 1, 2, 4):
        m = np.abs(offs) > thr_px
        if m.any():
            sig[str(thr_px)] = dict(n=int(m.sum()),
                                    agree=round(float((np.sign(offs[m]) == np.sign(vout[m])).mean()), 4))
    rep["h1_offset_determines_side"] = sig
    h2 = {}
    for name, m in (("pad_left", padv < 0), ("pad_static", padv == 0), ("pad_right", padv > 0)):
        if m.any():
            h2[name] = dict(n=int(m.sum()), p_right=round(float((vout[m] > 0).mean()), 3),
                            p_left=round(float((vout[m] < 0).mean()), 3),
                            vx_out_mean=round(float(vout[m].mean()), 3))
    rep["h2_paddle_velocity"] = h2
    h3 = {}
    for name, m in (("vin_left", vin < 0), ("vin_zero", vin == 0), ("vin_right", vin > 0)):
        if m.any():
            h3[name] = dict(n=int(m.sum()), p_right=round(float((vout[m] > 0).mean()), 3),
                            p_left=round(float((vout[m] < 0).mean()), 3),
                            vx_out_mean=round(float(vout[m].mean()), 3))
    rep["h3_incoming_vx"] = h3
    if offs.size > 3:
        rep["corr"] = dict(offset_vs_vout=round(float(np.corrcoef(offs, vout)[0, 1]), 4),
                           padv_vs_vout=round(float(np.corrcoef(padv, vout)[0, 1]), 4),
                           vin_vs_vout=round(float(np.corrcoef(vin, vout)[0, 1]), 4))
    # 挡板宽度与累计击打数的关系（RAM 口径复核 Step 2 的「不收缩」结论）
    rep["pad_width_values"] = {str(float(u)): int(c) for u, c in
                               zip(*np.unique(padw, return_counts=True))}

    ram = np.asarray(ram_rows, dtype=np.uint8) if ram_rows else np.zeros((0, 128), np.uint8)
    rep["ram_scan"] = dict(n_frames=int(ram.shape[0]))
    if ram.shape[0]:
        y = ram[:, 101].astype(np.int64) + 9
        inplay = (ram[:, 101] >= 8) & (ram[:, 101] <= 179)
        dy = np.diff(y, prepend=y[0])
        bounce = (dy < 0) & (np.roll(dy, 1) > 0) & inplay
        cum_b = np.cumsum(bounce)
        cand = []
        for b in range(128):
            col = ram[:, b].astype(np.int64)
            cand.append((b, dict(
                eq_cum_bounce=round(float((col == cum_b).mean()), 4),
                eq_cum_bounce_p1=round(float((col == cum_b + 1).mean()), 4),
                distinct=int(np.unique(col).size),
                increments=int((np.diff(col) != 0).sum()),
                corr_with_cumb=round(float(np.corrcoef(col, cum_b)[0, 1]), 4) if col.std() > 0 else None)))
        rep["ram_scan"]["bounce_frames"] = int(bounce.sum())
        rep["ram_scan"]["top10_by_corr"] = sorted(cand, key=lambda kv: -(kv[1]["corr_with_cumb"] or -9))[:10]
        rep["ram_scan"]["top10_by_eq"] = sorted(cand, key=lambda kv: -kv[1]["eq_cum_bounce"])[:10]
        rep["ram_scan"]["note"] = ("eq_cum_bounce = 该字节整帧等于累计接球数的比例；corr_with_cumb = 与累计接球数的"
                                   "相关系数；increments = 值变化次数。若增量次数远大于接球数 ⇒ 不是击打计数器")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: rep[k] for k in ("n_contacts", "by_section", "h1_offset_determines_side",
                                          "h2_paddle_velocity", "h3_incoming_vx", "corr",
                                          "detect_agreement_1px", "pad_width_values")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()