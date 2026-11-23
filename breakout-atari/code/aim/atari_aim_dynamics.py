#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 2：后期动态测量（挡板宽/球速随累计击打数的曲线 + 各阶段容差 + RAM 击打计数偏移）
外加 Step 3 的前置测量：接球偏心量 → 出射 vx 的实际映射（同一批局）。

口径
----
* 策略 = Step 1 的基线（A+ 构造移植到 800 维，忽略 ch6/ch7）；动作 softmax 采样，
  rng=default_rng(20261122)，reset 种子 1000+ep%5，frameskip=4，TimeLimit(10000)，sticky 可设。
* 逐帧记录（像素检测 + RAM 真值）：
    挡板 left/width（detect_paddle，RAM[72]-47 校验）、球像素 (left, top)、球速 vx/vy
    （像素/agent step，= 本帧 − 上帧左上角）、砖块剩余数、累计接球数、本局得分。
* 接球（paddle bounce）判定：vy 由正（下落）转负（上升）且本帧球 top 在挡板带附近（>150 px）。
* 出射 vx：接球那一帧的 vx，取之后两帧确认（vy<0 且 vx 稳定）。
* RAM 偏移扫描：前 --ram-episodes 局逐帧存整条 128 字节 RAM，与「累计接球数」「已打砖数」
  「得分」三种观测对齐，报匹配率最高的字节。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time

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
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--sticky", type=float, default=0.1)
    ap.add_argument("--ram-episodes", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    enc_mod = load_encoder(a.encoder)
    d = np.load(a.weights)
    W1, b1, W2, b2, W3, b3 = (np.asarray(d[k], dtype=np.float64) for k in ("w1", "b1", "w2", "b2", "w3", "b3"))
    rng = np.random.default_rng(20261122)
    env = gym.make("ALE/Breakout-v5", frameskip=4, repeat_action_probability=float(a.sticky))
    env = gym.wrappers.TimeLimit(env, max_episode_steps=10000)
    n_actions = env.action_space.n

    t0 = time.time()
    # 逐帧记录（清单数组，省内存）
    F = dict(ep=[], t=[], hits=[], bricks=[], pad_left=[], pad_w=[], ball_x=[], ball_y=[],
             vx=[], vy=[], score=[], present=[])
    ep_sum = []
    contacts = []           # 每次接球的偏心 → 出射
    ram_frames = []         # 前 N 局的整条 RAM
    ep_of_ram = []

    for ep in range(a.episodes):
        seed = 1000 + (ep % 5)
        obs, _ = env.reset(seed=seed)
        enc = enc_mod.AtariEncoder()
        enc.reset()
        hits = 0
        total = 0.0
        steps = 0
        done = False
        prev_vy = None
        prev_vx = 0.0
        prev_x = None
        prev_y = None
        prev_present = False
        pending = None      # 等确认的出射样本
        store_ram = ep < a.ram_episodes
        bricks0 = None
        while not done:
            det = enc.detect(obs)
            ball, paddle, bricks = det["ball"], det["paddle"], det["bricks"]
            x = enc.flatten(obs)
            h1 = np.tanh(W1 @ x + b1)
            h2 = np.tanh(W2 @ h1 + b2)
            p = softmax(W3 @ h2 + b3)
            act = int(rng.choice(n_actions, p=p))

            bx = None if ball is None else int(ball["left"])
            by = None if ball is None else int(ball["top"])
            present = ball is not None
            if bricks0 is None:
                bricks0 = int(bricks.sum())
            F["ep"].append(ep); F["t"].append(steps); F["hits"].append(hits)
            F["bricks"].append(int(bricks.sum()))
            F["pad_left"].append(-1 if paddle is None else int(paddle["left"]))
            F["pad_w"].append(-1 if paddle is None else int(paddle["width"]))
            F["ball_x"].append(-1 if bx is None else bx)
            F["ball_y"].append(-1 if by is None else by)
            F["vx"].append(float(enc.vx)); F["vy"].append(float(enc.vy))
            F["score"].append(float(total)); F["present"].append(present)
            if store_ram:
                ram_frames.append(np.asarray(env.unwrapped.ale.getRAM(), dtype=np.uint8).tolist())
                ep_of_ram.append(ep)

            obs, r, term, trunc, info = env.step(act)
            total += float(r)
            steps += 1

            # 接球判定：本帧速度（enc 在下一次 encode 时更新）——这里用相邻帧位置差自己算
            cur_present = enc.prev_px is not None
            vx, vy = enc.vx, enc.vy
            if prev_present and cur_present and prev_vy is not None and paddle is not None:
                if prev_vy > 0.0 and vy < 0.0 and (prev_y is not None) and prev_y > 140:
                    hits += 1
                    off = (prev_x + 1.0) - float(paddle["center"])
                    pending = dict(ep=ep, t=steps, hits=hits, offset_px=float(off),
                                   width=int(paddle["width"]), pad_center=float(paddle["center"]),
                                   ball_x=float(prev_x), vin=(float(prev_vx), float(prev_vy)),
                                   vout=[(float(vx), float(vy))], last_ball_y=float(prev_y))
            if pending is not None:
                if len(pending["vout"]) < 6:
                    pending["vout"].append((float(vx), float(vy)))
                if len(pending["vout"]) >= 6:
                    vouts = pending["vout"][1:5]
                    xs = [v[0] for v in vouts if abs(v[0]) > 0]
                    pending["vx_out"] = float(np.median(xs)) if xs else 0.0
                    pending["vy_out"] = float(np.median([v[1] for v in vouts]))
                    contacts.append(pending)
                    pending = None

            prev_vy = vy
            prev_vx = vx
            prev_x = enc.prev_px[0] if enc.prev_px is not None else None
            prev_y = enc.prev_px[1] if enc.prev_px is not None else None
            prev_present = cur_present
            done = bool(term or trunc)
        ep_sum.append(dict(ep=ep, seed=seed, steps=steps, hits=hits, score=float(total),
                           bricks0=bricks0, bricks_left=int(bricks.sum())))
        print(f"[dyn] ep{ep} seed{seed} steps={steps} hits={hits} score={total:.0f} "
              f"t={time.time()-t0:.0f}s", file=sys.stderr, flush=True)
    env.close()

    F = {k: np.asarray(v) for k, v in F.items()}
    # ---------------------------------------------------------------- 曲线
    def curve(ykey, by):
        k = by
        out = {}
        for val in np.unique(k):
            m = k == val
            v = F[ykey][m]
            v = v[v >= 0]
            if v.size == 0:
                out[int(val)] = None
                continue
            out[int(val)] = dict(n=int(v.size), mean=round(float(v.mean()), 3),
                                 median=round(float(np.median(v)), 3),
                                 min=int(v.min()), max=int(v.max()))
        return out

    speed = np.sqrt(F["vx"] ** 2 + F["vy"] ** 2)
    speed = np.where(F["present"], speed, np.nan)
    F["speed"] = speed
    width_curve = curve("pad_w", F["hits"])
    score_int = np.round(F["score"]).astype(np.int64)
    width_curve_score = curve("pad_w", score_int)
    speed_curve = {}
    for val in np.unique(F["hits"]):
        m = (F["hits"] == val) & np.isfinite(speed)
        v = speed[m]
        if v.size:
            speed_curve[int(val)] = dict(n=int(v.size), mean=round(float(v.mean()), 3),
                                         median=round(float(np.median(v)), 3),
                                         p10=round(float(np.percentile(v, 10)), 3),
                                         p90=round(float(np.percentile(v, 90)), 3))
    speed_curve_score = {}
    for val in np.unique(score_int):
        m = (score_int == val) & np.isfinite(speed)
        v = speed[m]
        if v.size:
            speed_curve_score[int(val)] = dict(n=int(v.size), mean=round(float(v.mean()), 3),
                                               median=round(float(np.median(v)), 3),
                                               p10=round(float(np.percentile(v, 10)), 3),
                                               p90=round(float(np.percentile(v, 90)), 3))
    # 阈值：首次出现 width < 16（标准宽）/ 首次速度档位上升
    shrink_at = None
    for val in sorted(width_curve):
        w = width_curve[val]
        if w is not None and w["max"] < 16:
            shrink_at = int(val)
            break
    # 速度档：把每步速度四舍五入到 0.5 px，看各 hits 档的主档位
    speed_mode = {}
    for val in sorted(speed_curve):
        m = (F["hits"] == val) & np.isfinite(speed)
        v = np.round(speed[m] * 2) / 2
        if v.size:
            u, c = np.unique(v, return_counts=True)
            speed_mode[int(val)] = dict(mode=float(u[int(np.argmax(c))]), share=round(float(c.max() / v.size), 3))
    accel_at = None
    base_mode = speed_mode[min(speed_mode)]["mode"] if speed_mode else None
    for val in sorted(speed_mode):
        if speed_mode[val]["mode"] > base_mode + 0.49:
            accel_at = int(val)
            break

    # 阶段与容差
    stages, stage_steps = {}, {k: 0 for k in ("init", "mid", "fast")}
    tol0 = 0.6                     # 初始容差（列），已知值
    for i in range(F["hits"].size):
        h = int(F["hits"][i])
        st = "init"
        if accel_at is not None and h >= accel_at:
            st = "mid"
        if accel_at is not None and h >= 12:
            st = "fast"
        stage_steps[st] += 1
    tot_steps = int(F["t"].size)
    for st in stage_steps:
        m = np.zeros(tot_steps, dtype=bool)
        for i in range(tot_steps):
            h = int(F["hits"][i])
            cur = "init"
            if accel_at is not None and h >= accel_at:
                cur = "mid"
            if accel_at is not None and h >= 12:
                cur = "fast"
            m[i] = cur == st
        wv = F["pad_w"][m]
        wv = wv[wv > 0]
        wmed = int(np.median(wv)) if wv.size else None
        tol = round(tol0 * (wmed / 16.0), 3) if wmed else None
        stages[st] = dict(steps=int(m.sum()), step_share=round(float(m.sum()) / max(1, tot_steps), 4),
                          pad_width_median_px=wmed,
                          tol_col=tol, delta_max_col=None if tol is None else round(tol / 2.0, 3),
                          episodes=int(len(set(F["ep"][m].tolist()))))

    # ---------------------------------------------------------------- 偏心 → 出射
    cont = [c for c in contacts if "vx_out" in c]
    offs = np.asarray([c["offset_px"] for c in cont])
    vout = np.asarray([c["vx_out"] for c in cont])
    vins = np.asarray([c["vin"][0] for c in cont])
    widths = np.asarray([c["width"] for c in cont])
    mapping = []
    for lo in range(-10, 11):
        m = (offs >= lo - 0.5) & (offs < lo + 0.5)
        if m.sum() == 0:
            continue
        mapping.append(dict(offset_px=lo, n=int(m.sum()),
                            vx_out_mean=round(float(vout[m].mean()), 3),
                            vx_out_modes={str(float(u)): int(c2) for u, c2 in
                                          zip(*np.unique(np.round(vout[m]), return_counts=True))},
                            vx_in_mean=round(float(vins[m].mean()), 3)))
    # 三段式假设：offset<0 → 出射向左、>0 → 向右
    left_m = offs < -0.5
    right_m = offs > 0.5
    mid_m = ~left_m & ~right_m
    seg = dict(n=int(offs.size),
               left=dict(n=int(left_m.sum()), p_vx_neg=round(float((vout[left_m] < 0).mean()), 3) if left_m.any() else None,
                         vx_out_mean=round(float(vout[left_m].mean()), 3) if left_m.any() else None),
               mid=dict(n=int(mid_m.sum()), p_vx_neg=round(float((vout[mid_m] < 0).mean()), 3) if mid_m.any() else None,
                        vx_out_mean=round(float(vout[mid_m].mean()), 3) if mid_m.any() else None),
               right=dict(n=int(right_m.sum()), p_vx_pos=round(float((vout[right_m] > 0).mean()), 3) if right_m.any() else None,
                          vx_out_mean=round(float(vout[right_m].mean()), 3) if right_m.any() else None))
    # 出射方向与偏心符号的一致率（按 px 与按列两种阈值）
    col_px = 14.4
    agree = {}
    for thr_col in (0.1, 0.2, 0.3, 0.5):
        thr = thr_col * col_px
        mm = np.abs(offs) >= thr
        if mm.sum() == 0:
            continue
        pred = np.sign(offs[mm])
        got = np.sign(vout[mm])
        agree[str(thr_col)] = dict(n=int(mm.sum()),
                                   sign_agree=round(float((pred == got).mean()), 4),
                                   vx_abs_mean=round(float(np.abs(vout[mm]).mean()), 3))

    # ---------------------------------------------------------------- RAM 偏移扫描
    ram = np.asarray(ram_frames, dtype=np.uint8) if ram_frames else np.zeros((0, 128), np.uint8)
    # 只在「有球的帧」上对齐（RAM 里的计数器不受球在场影响，但用全帧更稳）
    hits_arr = F["hits"][:ram.shape[0]]
    bricks_arr = F["bricks"][:ram.shape[0]]
    score_arr = F["score"][:ram.shape[0]]
    brick_hit = (int(bricks_arr[0]) - bricks_arr).astype(np.int64) if ram.shape[0] else np.zeros(0, np.int64)
    ram_scan = {"n_frames": int(ram.shape[0]), "hits": [], "brick_hits": [], "score": []}
    if ram.shape[0]:
        for b in range(128):
            col = ram[:, b].astype(np.int64)
            for key, tgt, out in (("hits", hits_arr.astype(np.int64), ram_scan["hits"]),
                                  ("brick_hits", brick_hit, ram_scan["brick_hits"]),
                                  ("score", score_arr.astype(np.int64), ram_scan["score"])):
                rate = float((col == tgt).mean())
                if rate > 0.98:
                    out.append(dict(byte=b, match_rate=round(rate, 5),
                                    uniq=int(np.unique(col).size),
                                    first_values=[int(v) for v in col[:5]]))
    for key in ram_scan:
        if isinstance(ram_scan[key], list):
            ram_scan[key] = sorted(ram_scan[key], key=lambda z: -z["match_rate"])[:6]

    rep = dict(
        config=dict(weights=a.weights, encoder=a.encoder, episodes=a.episodes,
                    sticky=a.sticky, frameskip=4, max_steps=10000, ram_episodes=a.ram_episodes,
                    seeds="1000 + ep%5"),
        episodes=ep_sum,
        width_vs_hits={str(k): v for k, v in width_curve.items()},
        speed_vs_hits={str(k): v for k, v in speed_curve.items()},
        width_vs_score={str(k): v for k, v in width_curve_score.items()},
        speed_vs_score={str(k): v for k, v in speed_curve_score.items()},
        speed_mode_vs_hits={str(k): v for k, v in speed_mode.items()},
        thresholds=dict(shrink_hits=shrink_at, accel_hits=accel_at, accel2_hits=12 if accel_at == 4 else None,
                        base_speed_mode=base_mode,
                        note="shrink_hits = 首次出现挡板 max 宽度 < 16 px 的累计接球数；"
                             "accel_hits = 首次速度主档位上跳 0.5 px/step 的累计接球数"),
        stages=stages,
        eccentric_to_vx=dict(n_contacts=int(offs.size), mapping=mapping, segments=seg,
                             sign_agreement_by_threshold=agree,
                             note="offset_px = 接球帧球中心 x − 挡板中心 x（像素）；"
                                  "vx_out = 接球后 4 帧 vx 中位数"),
        ram_scan=ram_scan,
        wall_seconds=round(time.time() - t0, 1),
    )
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps(dict(shrink=shrink_at, accel=accel_at, stages=stages,
                          n_contacts=int(offs.size), ram_hits=ram_scan["hits"][:2],
                          ram_brick=ram_scan["brick_hits"][:2], ram_score=ram_scan["score"][:2]),
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
