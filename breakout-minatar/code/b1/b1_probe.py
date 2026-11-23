# -*- coding: utf-8 -*-
"""B1 九项反馈探针：完全复刻 code/atari_eval.py 的评测协议，额外采集九项反馈。

协议（与 code/atari_eval.py 逐条对齐，nshards=1 时应与 atari_eval.py 输出同分）
----------------------------------------------------------------------------
* env = ALE/Breakout-v5, frameskip=4, repeat_action_probability=sticky；
* TimeLimit(10000 agent steps)；
* rng = np.random.default_rng(20261122)，整个 run 共用一个；
* 动作 = softmax(forward(x800)) 上按概率采样（非 argmax）；
* 每局 env.reset(seed=seeds[k])（--seed-mode group），enc.reset()；
* 前置判断 ball_present = (enc.prev_ball is not None)，即本帧是否检测到球。

九项反馈
--------
 1 均分（mean/std/ci95/per_seed_means，同 atari_eval）
 2 步数分布（mean/median/p10/p90/min/max + 分位数）
 3 四动作频率
 4 球在挡板左/右/对齐时（按格差 f=ball_col-pad_col）的动作分布
 5 掉球位置 10 档（球由在场转不在场时，最后一个已知球列与球行）
 6 未发球态 FIRE 率（与 atari_eval 同口径）
 7 每列残砖清除分布（ch2 逐列和在每局首帧/末帧的差）
 8 每次接球得分与偏心量 δ 的关系（δ 用 RAM 像素真值：球心 - 挡板心）
 9 接球成功率随 |δ| 的衰减（按 |δ| 分桶的 catch / (catch+miss)）

δ 的测量口径：策略输入**只有** 800 维编码器输出；δ 只用于离线统计，
取自 ALE RAM（RAM[99]-49 = 球左沿 px，RAM[72]-47 = 挡板左沿 px），
球心 = 球左沿+2、挡板心 = 挡板左沿+8（挡板标准宽 16px）。只读测量，不进网络。

用法
----
    python b1_probe.py --weights w.npz --encoder code/encoder/atari_encode_v2.py \
        --episodes 200 --sticky 0.1 --out fb.json
    # 10 路并行：--shard 0..9 --nshards 10，然后用 b1_merge.py 合并
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import platform
import sys
import time

import numpy as np

Z95 = 1.959963984540054
DEFAULT_SEEDS = (1000, 1001, 1002, 1003, 1004)
BOTTOM_ROW = 7          # 球进入该网格行及以下算「底部接触带」
DELTA_EDGES = [0, 4, 8, 12, 16, 24, 10 ** 6]


def load_encoder(spec):
    if spec.endswith(".py") or os.sep in spec or "/" in spec:
        path = os.path.abspath(spec)
        modname = os.path.splitext(os.path.basename(path))[0]
        s = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(s)
        sys.modules[modname] = mod
        s.loader.exec_module(mod)
        return mod, path
    mod = importlib.import_module(spec)
    return mod, getattr(mod, "__file__", spec)


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def build_forward(npz_path):
    d = np.load(npz_path)
    w1, b1, w2, b2 = d["w1"], d["b1"], d["w2"], d["b2"]
    has3 = "w3" in d and "b3" in d
    w3, b3 = (d["w3"], d["b3"]) if has3 else (None, None)
    info = {"weights": os.path.abspath(npz_path),
            "shapes": {k: list(np.asarray(d[k]).shape) for k in d.files},
            "dtypes": {k: str(np.asarray(d[k]).dtype) for k in d.files}}
    d.close()

    def forward(x):
        h1 = np.tanh(w1 @ x + b1)
        if has3:
            h2 = np.tanh(w2 @ h1 + b2)
            return w3 @ h2 + b3
        return w2 @ h1 + b2

    return forward, info


def dbucket(d):
    d = abs(float(d))
    for i in range(len(DELTA_EDGES) - 1):
        if DELTA_EDGES[i] <= d < DELTA_EDGES[i + 1]:
            return i
    return len(DELTA_EDGES) - 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--encoder", default="code/encoder/atari_encode_v2.py")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    ap.add_argument("--sticky", type=float, default=0.1)
    ap.add_argument("--seed-mode", default="group", choices=["group", "sweep"])
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--frameskip", type=int, default=4)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--shard-mode", default="stride", choices=["stride", "block"],
                    help="stride=按 gi%%nshards 取模分片（轮内默认口径）；block=连续块分片（仅用于噪声带估计）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import ale_py
    import gymnasium as gym
    gym.register_envs(ale_py)

    t0 = time.time()
    mod, enc_path = load_encoder(a.encoder)
    forward, winfo = build_forward(a.weights)
    if winfo["shapes"]["w1"][1] != mod.FLAT_DIM:
        raise ValueError(f"w1 输入维 {winfo['shapes']['w1'][1]} != 编码器 {mod.FLAT_DIM}")

    env = gym.make("ALE/Breakout-v5", frameskip=a.frameskip,
                   repeat_action_probability=float(a.sticky))
    env = gym.wrappers.TimeLimit(env, max_episode_steps=a.max_steps)
    ale = env.unwrapped.ale
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    per_seed = max(1, a.episodes // len(seeds))
    rng = np.random.default_rng(20261122)

    scores, lengths, ep_group = [], [], []
    acts = np.zeros(4, dtype=np.int64)
    cond = {"left": np.zeros(4, dtype=np.int64),
            "aligned": np.zeros(4, dtype=np.int64),
            "right": np.zeros(4, dtype=np.int64)}
    cond_frames = {"left": 0, "aligned": 0, "right": 0}
    drops_col = np.zeros(10, dtype=np.int64)
    drops_row = np.zeros(10, dtype=np.int64)
    unserved_steps = fire_unserved = 0
    bricks_cleared = np.zeros(10, dtype=np.float64)
    frames_with_ball = 0
    catch_n = np.zeros(len(DELTA_EDGES) - 1, dtype=np.int64)
    miss_n = np.zeros(len(DELTA_EDGES) - 1, dtype=np.int64)
    gain_sum = np.zeros(len(DELTA_EDGES) - 1, dtype=np.float64)
    gain_n = np.zeros(len(DELTA_EDGES) - 1, dtype=np.int64)

    ep = 0
    for k in range(len(seeds)):
        for i in range(per_seed):
            gi = k * per_seed + i
            if a.shard_mode == "stride":
                mine = (gi % a.nshards == a.shard)
            else:
                blk = max(1, (per_seed * len(seeds)) // a.nshards)
                mine = (gi // blk == a.shard)
            if not mine:
                ep += 1
                continue
            s = int(seeds[k]) if a.seed_mode == "group" else 1000 + gi
            obs, _ = env.reset(seed=s)
            enc = mod.AtariEncoder()
            enc.reset()
            total, steps, done = 0.0, 0, False
            prev_present = False
            prev_col = prev_row = 0
            brick0 = None
            last_delta_px = None
            bottom = None            # dict(score, delta_px, delta_cell)
            last_catch = None        # dict(delta, score)
            while not done:
                x8 = enc.encode(obs)
                x = x8.reshape(-1).astype(np.float64)
                present = enc.prev_ball is not None
                if brick0 is None:
                    brick0 = x8[:, :, 2].sum(axis=0).astype(np.float64)
                pad_col = float(x8[5, 5, 4]) * 9.0
                ball_col = float(x8[5, 5, 5]) * 9.0 if present else None
                if present:
                    frames_with_ball += 1
                    r_, c_ = enc.prev_ball
                    prev_col, prev_row = int(c_), int(r_)
                p = softmax(forward(x))
                act = int(rng.choice(4, p=p))
                acts[act] += 1
                if present:
                    f = ball_col - pad_col
                    key = "left" if f < -0.5 else ("right" if f > 0.5 else "aligned")
                    cond[key][act] += 1
                    cond_frames[key] += 1
                else:
                    unserved_steps += 1
                    if act == 1:
                        fire_unserved += 1
                # RAM 只读测量（不进网络）
                delta_px = None
                if present:
                    ram = np.asarray(ale.getRAM())
                    bx = int(ram[99]) - 49
                    px_ = int(ram[72]) - 47
                    delta_px = float((bx + 2) - (px_ + 8))
                row_now = int(enc.prev_ball[0]) if present else -1
                if present:
                    last_delta_px = delta_px
                # 底部接触带
                if present and row_now >= BOTTOM_ROW:
                    bottom = {"score": total, "delta_px": delta_px,
                              "delta_cell": (ball_col - pad_col)}
                elif present and bottom is not None:      # 球离开底部带且仍在场 -> 接住
                    d_ = bottom["delta_px"] if bottom["delta_px"] is not None else 0.0
                    b = dbucket(d_)
                    catch_n[b] += 1
                    if last_catch is not None:
                        gb = dbucket(last_catch["delta"])
                        gain_sum[gb] += total - last_catch["score"]
                        gain_n[gb] += 1
                    last_catch = {"delta": d_, "score": total}
                    bottom = None
                if prev_present and not present:      # 掉球（球在底部带消失）
                    drops_col[prev_col] += 1
                    drops_row[prev_row] += 1
                    if bottom is not None and bottom["delta_px"] is not None:
                        d_ = bottom["delta_px"]
                    elif last_delta_px is not None:
                        d_ = last_delta_px
                    else:
                        d_ = 0.0
                    miss_n[dbucket(d_)] += 1
                    if last_catch is not None:
                        gb = dbucket(last_catch["delta"])
                        gain_sum[gb] += total - last_catch["score"]
                        gain_n[gb] += 1
                    last_catch = None
                    bottom = None
                prev_present = present
                obs, r, term, trunc, info = env.step(act)
                total += float(r)
                steps += 1
                done = bool(term or trunc)
            if brick0 is not None:
                bricks_cleared += brick0 - x8[:, :, 2].sum(axis=0).astype(np.float64)
            if last_catch is not None:
                gb = dbucket(last_catch["delta"])
                gain_sum[gb] += total - last_catch["score"]
                gain_n[gb] += 1
            scores.append(total)
            lengths.append(steps)
            ep_group.append(k)
            ep += 1
    env.close()

    sc = np.asarray(scores, dtype=np.float64)
    ln = np.asarray(lengths, dtype=np.int64)
    sd = float(sc.std(ddof=1)) if sc.size > 1 else 0.0
    half = Z95 * sd / np.sqrt(sc.size) if sc.size > 0 else 0.0
    ep_vals = sorted(ep_group)
    per_seed_means = [float(np.mean([s_ for s_, g in zip(scores, ep_group) if g == k]))
                      for k in sorted(set(ep_group))]
    tot_acts = int(acts.sum())
    lo, hi = np.percentile(ln, [10, 90]) if ln.size else (0, 0)
    res = {
        "weights_info": winfo,
        "encoder": enc_path,
        "episodes": int(sc.size),
        "shard": int(a.shard),
        "nshards": int(a.nshards),
        "shard_mode": a.shard_mode,
        "seeds": seeds,
        "seed_mode": a.seed_mode,
        "sticky": float(a.sticky),
        "frameskip": int(a.frameskip),
        "max_agent_steps": int(a.max_steps),
        "fb1_score": {"mean": float(sc.mean()), "std": sd,
                      "ci95": [float(sc.mean() - half), float(sc.mean() + half)],
                      "median": float(np.median(sc)) if sc.size else None,
                      "min": float(sc.min()) if sc.size else None,
                      "max": float(sc.max()) if sc.size else None,
                      "per_seed_means": per_seed_means,
                      "nonzero_episodes": int((sc > 0).sum())},
        "fb2_lengths": {"mean": float(ln.mean()) if ln.size else None,
                        "median": float(np.median(ln)) if ln.size else None,
                        "p10": float(lo), "p90": float(hi),
                        "min": int(ln.min()) if ln.size else None,
                        "max": int(ln.max()) if ln.size else None,
                        "hist_200": np.histogram(ln, bins=max(1, int(ln.max() // 200) + 1)
                                                 if ln.size else 1)[0].tolist() if ln.size else []},
        "fb3_action_freq": {"counts": acts.tolist(),
                            "rates": (acts / max(1, tot_acts)).tolist(),
                            "action_meaning": ["NOOP", "FIRE", "RIGHT", "LEFT"]},
        "fb4_cond_action": {k: {"frames": int(cond_frames[k]),
                                "counts": cond[k].tolist(),
                                "rates": (cond[k] / max(1, int(cond[k].sum()))).tolist()}
                            for k in cond},
        "fb5_drop": {"by_col": drops_col.tolist(), "by_row": drops_row.tolist(),
                     "total_drops": int(drops_col.sum())},
        "fb6_fire_unserved": {"unserved_steps": int(unserved_steps),
                              "fire_when_unserved": int(fire_unserved),
                              "rate": (fire_unserved / unserved_steps) if unserved_steps else None},
        "fb7_bricks_cleared_by_col": {"cleared": bricks_cleared.tolist(),
                                      "share": (bricks_cleared / max(1e-9, bricks_cleared.sum())).tolist()},
        "fb8_gain_per_catch": {"edges_px": DELTA_EDGES,
                               "n": gain_n.tolist(),
                               "mean_gain": [float(gain_sum[i] / gain_n[i]) if gain_n[i] else None
                                             for i in range(len(gain_n))]},
        "fb9_catch_rate_by_delta": {"edges_px": DELTA_EDGES,
                                    "catch": catch_n.tolist(), "miss": miss_n.tolist(),
                                    "rate": [float(catch_n[i] / (catch_n[i] + miss_n[i]))
                                             if (catch_n[i] + miss_n[i]) else None
                                             for i in range(len(catch_n))]},
        "frames_with_ball": int(frames_with_ball),
        "scores": [float(s_) for s_ in scores],
        "lengths": [int(v) for v in lengths],
        "episode_groups": ep_group,
        "timing": {"wall_seconds": float(time.time() - t0),
                   "agent_steps": int(ln.sum()) if ln.size else 0},
        "env": {"python": platform.python_version(), "numpy": np.__version__,
                "host": platform.node(), "at": time.strftime("%Y-%m-%dT%H:%M:%S")},
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    b = {"mean": res["fb1_score"]["mean"], "episodes": res["episodes"],
         "shard": f"{a.shard}/{a.nshards}",
         "fire_unserved": res["fb6_fire_unserved"]["rate"],
         "wall_s": round(res["timing"]["wall_seconds"], 1)}
    print(json.dumps(b, ensure_ascii=False))


if __name__ == "__main__":
    main()
