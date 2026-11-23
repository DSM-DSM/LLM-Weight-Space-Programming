# -*- coding: utf-8 -*-
"""Atari Breakout 可复用评测脚本（1,000 局 = 5 seed x 200 局）。

口径（与 MinAtar 实验对齐，任务书要求）
------------------------------------
* 动作从 softmax 概率采样（不是 argmax），与 MinAtar 的 eval_breakout.py 一致；
* sticky actions 通过 ALE 的 repeat_action_probability 参数设置，默认 0.1，支持 0.25；
* TimeLimit(10000) 个 agent step（frameskip=4 => 40,000 帧）；
* 5 个 seed x 200 局，env.reset(seed=1000+k)，k=0..4（默认 --seed-mode group：
  第 k 组的 200 局都用同一个 env seed 1000+k，局与局之间的差异来自动作采样与 ALE
  自身的 sticky RNG；另一种 --seed-mode sweep 是 1,000 局各用不同 seed 1000..1199，
  仅作补充证据，不是任务书口径）；
* FIRE 不写死：编码器把「球不在场（未发球/掉球待发）」编码成球通道全零，
  策略用同一个网络输出自己决定按不按 FIRE；脚本只统计这一状态下的动作，
  供报告核对策略是否学会了发球。

用法
----
    # 1,000 局评测手写权重（softmax 采样，sticky 0.1，任务书口径 5 seed x 200 局）
    python atari_eval.py --weights w.npz --encoder atari_encode --episodes 1000 \
        --sticky 0.1 --out eval.json

    # 随机基线（动作均匀采样），sticky 0.1 与 0.25 各一次
    python atari_eval.py --policy random --episodes 1000 --sticky 0.25 --out rand025.json

权重格式（npz）
-------------
    w1 (H,600)  b1 (H)  w2 (H2,H)  b2 (H2)  w3 (4,H2)  b3 (4)     # 600->32->32->4
    h1 = tanh(w1 x + b1); h2 = tanh(w2 h1 + b2); logits = w3 h2 + b3
    只有两层时（w1,b1,w2,b2，w2 形状 (4,H)）：h1 = tanh(w1 x + b1); logits = w2 h1 + b2

输出 JSON
--------
    mean / std / ci95 / per_seed_means / scores（逐局分数）/ lengths / fire 统计 / 环境口径
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import platform
import sys
import time

import ale_py
import gymnasium as gym
import numpy as np

gym.register_envs(ale_py)

# 编码器已重组到 code/encoder/：挂上该子目录，--encoder atari_encode（模块名）继续可用
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "encoder"))

Z95 = 1.959963984540054
DEFAULT_SEEDS = (1000, 1001, 1002, 1003, 1004)


def load_encoder(spec):
    """支持 --encoder atari_encode（模块名）或 --encoder ./code/encoder/atari_encode.py（路径）。"""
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


def per_seed_ci95(vals):
    """单个 seed 组的 95% CI（同样的正态近似口径）。"""
    v = np.asarray(vals, dtype=np.float64)
    m = float(v.mean())
    sd = float(v.std(ddof=1)) if v.size > 1 else 0.0
    h = Z95 * sd / np.sqrt(max(1, v.size))
    return [m - h, m + h]


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_forward(npz_path):
    """读权重，返回 forward(x600) -> logits(4) 以及权重摘要。"""
    d = np.load(npz_path)
    missing = [k for k in ("w1", "b1", "w2", "b2") if k not in d]
    if missing:
        raise KeyError(f"{npz_path} 缺少 {missing}，实际键={list(d.keys())}")
    w1, b1, w2, b2 = d["w1"], d["b1"], d["w2"], d["b2"]
    has3 = "w3" in d and "b3" in d
    if has3:
        w3, b3 = d["w3"], d["b3"]
    flat_dim = int(w1.shape[1])
    info = {
        "weights": os.path.abspath(npz_path),
        "weights_sha256": sha256_of(npz_path),
        "layers": "600->{}->{}->4".format(w1.shape[0], w2.shape[0]) if has3
                  else "600->{}->4".format(w1.shape[0]),
        "flat_dim_expected": flat_dim,
        "shapes": {k: list(np.asarray(d[k]).shape) for k in d.files},
    }
    d.close()

    def forward(x):
        h1 = np.tanh(w1 @ x + b1)
        if has3:
            h2 = np.tanh(w2 @ h1 + b2)
            return w3 @ h2 + b3
        return w2 @ h1 + b2

    return forward, info


def evaluate(policy, weights=None, encoder="atari_encode", episodes=1000,
             seeds=DEFAULT_SEEDS, sticky=0.1, max_steps=10000, frameskip=4,
             fixed_seed_base=None, seed_mode="group", verbose=True):
    t0 = time.time()
    mod, enc_path = load_encoder(encoder)
    enc = mod.AtariEncoder()
    forward, winfo = (None, None)
    if policy == "softmax":
        if weights is None:
            raise ValueError("policy=softmax 必须给 --weights")
        forward, winfo = build_forward(weights)

    env = gym.make("ALE/Breakout-v5", frameskip=frameskip,
                   repeat_action_probability=float(sticky))
    env = gym.wrappers.TimeLimit(env, max_episode_steps=max_steps)
    action_meanings = list(env.unwrapped.get_action_meanings())
    n_actions = env.action_space.n
    if forward is not None and winfo["flat_dim_expected"] != mod.FLAT_DIM:
        raise ValueError(f"权重输入维度 {winfo['flat_dim_expected']} 与编码器 {mod.FLAT_DIM} 不一致")

    seeds = list(seeds)
    per_seed = max(1, episodes // len(seeds))
    rng = np.random.default_rng(20261122)

    scores, lengths, ep_seed, ep_index, ep_group = [], [], [], [], []
    fire_actions = 0
    unserved_steps = 0
    fire_when_unserved = 0
    served_after_unserved = []   # 每次「未发球」状态被打破前走了几步
    enc_steps_ms = 0.0
    ep = 0
    seed_start = int(fixed_seed_base) if fixed_seed_base is not None else int(seeds[0])
    group_seeds = []
    for k in range(len(seeds)):
        grp = []
        for i in range(per_seed):
            if seed_mode == "group":
                # 任务书口径：第 k 组 200 局都 env.reset(seed=1000+k)
                s = int(seeds[k])
            else:
                # 补充口径：1,000 局各用不同 seed，seed_start..seed_start+999
                s = seed_start + k * per_seed + i
            grp.append(s)
            obs, info = env.reset(seed=s)
            enc.reset()
            total, steps, done = 0.0, 0, False
            pending = 0
            while not done:
                t_enc = time.perf_counter()
                x = enc.flatten(obs)
                enc_steps_ms += (time.perf_counter() - t_enc) * 1000.0
                ball_present = enc.prev_ball is not None
                if not ball_present:
                    unserved_steps += 1
                    pending += 1
                if policy == "random":
                    a = int(rng.integers(0, n_actions))
                else:
                    p = softmax(forward(x))
                    a = int(rng.choice(n_actions, p=p))
                if a == 1:
                    fire_actions += 1
                    if not ball_present:
                        fire_when_unserved += 1
                obs, r, term, trunc, info = env.step(a)
                total += float(r)
                steps += 1
                if ball_present:
                    if pending:
                        served_after_unserved.append(pending)
                        pending = 0
                done = bool(term or trunc)
            scores.append(total)
            lengths.append(steps)
            ep_seed.append(int(s))
            ep_index.append(ep)
            ep_group.append(k)
            ep += 1
            if verbose and ep % 100 == 0:
                print(f"[{policy}] {ep}/{max(1, per_seed) * len(seeds)} eps "
                      f"mean={np.mean(scores):.4f} elapsed={time.time() - t0:.1f}s",
                      file=sys.stderr, flush=True)
        group_seeds.append(grp)
    env.close()

    sc = np.asarray(scores, dtype=np.float64)
    ln = np.asarray(lengths, dtype=np.int64)
    sd = float(sc.std(ddof=1)) if sc.size > 1 else 0.0
    half = Z95 * sd / np.sqrt(sc.size) if sc.size > 0 else 0.0
    per_seed_means = [float(np.mean([s for s, g in zip(scores, ep_group) if g == k]))
                      for k in range(len(seeds))]
    per_seed_scores = [[float(s) for s, g in zip(scores, ep_group) if g == k]
                       for k in range(len(seeds))]
    seed_gen_text = (
        (f"每组 200 局都 env.reset(seed=1000+k)，k=0..{len(seeds) - 1}（任务书口径）；"
         f"组内 200 局共用同一 env seed，差异来自动作采样与 ALE sticky RNG")
        if seed_mode == "group" else
        (f"env.reset(seed={seed_start}+j)，j 为全局局号 0..{sc.size - 1}，"
         f"每 {per_seed} 局为一组，共 {len(seeds)} 组；组内 seed 互不重复（补充口径）"))
    res = {
        "policy": policy,
        "encoder": enc_path,
        "encoder_flat_dim": int(mod.FLAT_DIM),
        "encoder_output_shape": [int(mod.N_ROW), int(mod.N_COL), int(mod.N_CH)],
        "weights_info": winfo,
        "episodes": int(sc.size),
        "episodes_per_seed": int(per_seed),
        "seeds": [int(s) for s in seeds],
        "seed_mode": seed_mode,
        "seed_generation": seed_gen_text,
        "episode_seed_groups": group_seeds,
        "sticky_repeat_action_probability": float(sticky),
        "sticky_effective_spec_kwargs": env.spec.kwargs if env.spec is not None else None,
        "max_agent_steps": int(max_steps),
        "frameskip": int(frameskip),
        "frames_budget": int(max_steps * frameskip),
        "action_space_n": int(n_actions),
        "action_meanings": action_meanings,
        "action_selection": "均匀随机采样" if policy == "random" else "softmax 概率采样（非 argmax）",
        "mean": float(sc.mean()),
        "std": sd,
        "median": float(np.median(sc)),
        "min": float(sc.min()),
        "max": float(sc.max()),
        "ci95": [float(sc.mean() - half), float(sc.mean() + half)],
        "ci95_half_width": float(half),
        "ci95_method": "正态近似 mean ± 1.959964 * std(ddof=1) / sqrt(n)，按局独立同分布",
        "per_seed_means": per_seed_means,
        "per_seed_ci95": [per_seed_ci95(v) if v else None for v in per_seed_scores],
        "nonzero_episodes": int((sc > 0).sum()),
        "scores": [float(s) for s in scores],
        "lengths": [int(v) for v in ln],
        "episode_seeds": ep_seed,
        "mean_steps": float(ln.mean()),
        "max_steps_reached": int((ln >= max_steps).sum()),
        "fire_stats": {
            "unserved_frames": int(unserved_steps),
            "fire_actions_total": int(fire_actions),
            "fire_actions_while_unserved": int(fire_when_unserved),
            "fire_rate_while_unserved": (fire_when_unserved / unserved_steps) if unserved_steps else None,
            "served_after_unserved_mean_steps": float(np.mean(served_after_unserved)) if served_after_unserved else None,
            "note": "unserved = 编码器判定球不在场（未发球或掉球待发）；FIRE 由策略网络自己输出，未写死",
        },
        "timing": {
            "wall_seconds": float(time.time() - t0),
            "encoder_ms_per_frame": float(enc_steps_ms / max(1, int(ln.sum()))),
            "agent_steps_total": int(ln.sum()),
        },
        "env": {
            "python": platform.python_version(),
            "gymnasium": gym.__version__,
            "ale_py": ale_py.__version__,
            "numpy": np.__version__,
            "host": platform.node(),
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
    }
    return res


def main():
    ap = argparse.ArgumentParser(description="Atari Breakout 可复用评测脚本")
    ap.add_argument("--weights", default=None, help="npz 权重；policy=softmax 时必填")
    ap.add_argument("--encoder", default="atari_encode", help="编码器模块名或 .py 路径")
    ap.add_argument("--policy", default="softmax", choices=["softmax", "random"])
    ap.add_argument("--episodes", type=int, default=1000, help="总局数（默认 1000 = 5 seed x 200）")
    ap.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    ap.add_argument("--fixed-seed-base", type=int, default=None,
                    help="可选：所有 seed 组都用同一个 base+i（用于严格同种子对比）")
    ap.add_argument("--sticky", type=float, default=0.1, help="repeat_action_probability，默认 0.1，可选 0.25")
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--seed-mode", default="group", choices=["group", "sweep"],
                    help="group=任务书口径（第 k 组 200 局都用 seed=1000+k）；"
                         "sweep=1,000 局各用不同 seed 1000..1199（补充证据）")
    ap.add_argument("--frameskip", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    res = evaluate(policy=a.policy, weights=a.weights, encoder=a.encoder,
                   episodes=a.episodes, seeds=seeds, sticky=a.sticky,
                   max_steps=a.max_steps, frameskip=a.frameskip,
                   fixed_seed_base=a.fixed_seed_base, seed_mode=a.seed_mode)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    brief = {k: res[k] for k in ("policy", "episodes", "sticky_repeat_action_probability",
                                 "seed_mode", "mean", "std", "ci95", "per_seed_means",
                                 "mean_steps", "nonzero_episodes", "max_steps_reached",
                                 "timing")}
    print(json.dumps(brief, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
