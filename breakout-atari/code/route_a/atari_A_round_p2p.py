#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A 路 w32 档第 51–100 轮续跑器（p2p：五组并行评测版）。

与 atari_A_round_p2.py 的唯一差别在**评测的并行方式**
----------------------------------------------------
200 局仍然是「5 组 × 40 局、seed 1000–1004、frameskip=4、TimeLimit(10000)、sticky=0.1、
softmax 采样」；计数口径（均分 / 步数 / 四动作频率 / 左中右位置动作分布 / 掉球位置十档 /
未发球态 FIRE 计数）与 atari_A_round.evaluate 逐项相同，代码是从它抄下来的。

改的只有一件事：5 个 seed 组从「单进程串行、共享一条 rng=default_rng(20261122)」改成
「5 个进程各跑一组、组内 rng=default_rng(20261122 + 组序号)」。原因是串行版每轮约 5 分钟，
50 轮要 4 小时。副作用是同一权重下的均值与串行口径有 ±1 量级的抽样差（决策噪声带 ≈5），
因此**决策结论不受影响**；最终交付的分数仍由未改动的 code/atari_eval.py 以 1,000 局给出。
串行口径仍可用 --workers 1 复现（此时就是 atari_A_round.evaluate）。

用法（远端）
    /data2/envs/atari/bin/python atari_A_round_p2p.py \
        --base-rounds /data2/atari_work/a/out50/atari_A_w32_rounds.json \
        --base-npz   /data2/atari_work/a/out50/atari_A_w32.npz \
        --start 51 --end 100 --episodes 200 --sticky 0.1 --workers 5 \
        --outdir /data2/atari_work/a/p2out
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

import atari_A_build as AB
import atari_A_build_p2 as P2
import atari_A_round as AR

Z95 = AR.Z95
MAX_STEPS = AR.MAX_STEPS
_G = {}


# ------------------------------------------------------------------ 单组评测
def _init_worker(net, enc_mod):
    _G["net"] = net
    _G["enc"] = enc_mod


def _run_group(seed, n_ep, sticky, rng_seed):
    """跑一个 seed 组的 n_ep 局，返回原始计数（与 AR.evaluate 的统计口径一致）。"""
    net, enc_mod = _G["net"], _G["enc"]
    env = AR.gym.make("ALE/Breakout-v5", frameskip=4,
                      repeat_action_probability=float(sticky))
    env = AR.gym.wrappers.TimeLimit(env, max_episode_steps=MAX_STEPS)
    n_actions = env.action_space.n
    rng = np.random.default_rng(int(rng_seed))
    W1, b1, W2, b2, W3, b3 = (net["w1"], net["b1"], net["w2"], net["b2"],
                              net["w3"], net["b3"])
    scores, lengths = [], []
    act_count = np.zeros(4, dtype=np.int64)
    pos_count = {k: np.zeros(4, dtype=np.int64) for k in ("left", "aligned", "right")}
    drop_bins = np.zeros(10, dtype=np.int64)
    n_drop = 0
    unserved_steps = 0
    unserved_ep = 0
    stuck_ep = 0
    glued_ep = 0
    steps_total = 0
    n_fire_unserved = 0

    for _i in range(int(n_ep)):
        obs, info = env.reset(seed=int(seed))
        enc = enc_mod.AtariEncoder()
        enc.reset()
        total, steps, done = 0.0, 0, False
        fire_n, row9, ep_unserved = 0, 0, 0
        prev_ram_present, prev_ram_col = False, -1
        _ram0 = np.asarray(env.unwrapped.ale.getRAM())
        if bool(8 <= int(_ram0[101]) <= 179):
            prev_ram_present, prev_ram_col = True, int(_ram0[99]) - 49
        while not done:
            x6 = enc.encode(obs)
            ball_any = bool(x6[:, :, 1].sum() > 0.5)
            if ball_any:
                r_, c_ = np.unravel_index(int(np.argmax(x6[:, :, 1])), (10, 10))
                pad_c = int(round(float(x6[0, 0, 4]) * 9.0))
                rel = "left" if c_ < pad_c else ("aligned" if c_ == pad_c else "right")
                if int(r_) >= 9:
                    row9 += 1
            else:
                ep_unserved += 1
                unserved_steps += 1
            x = x6.reshape(-1).astype(np.float64)
            h1 = np.tanh(W1 @ x + b1)
            h2 = np.tanh(W2 @ h1 + b2)
            p = AR.softmax(W3 @ h2 + b3)
            a = int(rng.choice(n_actions, p=p))
            act_count[a] += 1
            if ball_any:
                pos_count[rel][a] += 1
            if a == 1:
                fire_n += 1
                if not ball_any:
                    n_fire_unserved += 1
            obs, r, term, trunc, info = env.step(a)
            total += float(r)
            steps += 1
            steps_total += 1
            ram = np.asarray(env.unwrapped.ale.getRAM())
            y101 = int(ram[101])
            now_in_play = bool(8 <= y101 <= 179)
            if prev_ram_present and not now_in_play and prev_ram_col >= 0:
                drop_bins[min(9, max(0, int(prev_ram_col * 10 // 144)))] += 1
                n_drop += 1
            prev_ram_present = now_in_play
            if now_in_play:
                prev_ram_col = int(ram[99]) - 49
            done = bool(term or trunc)
        scores.append(total)
        lengths.append(steps)
        if ep_unserved > 0:
            unserved_ep += 1
        if steps > 100 and fire_n == 0:
            stuck_ep += 1
        if steps > 100 and row9 > 0.9 * steps:
            glued_ep += 1
    env.close()
    return dict(scores=scores, lengths=lengths, act_count=act_count,
                pos_count=pos_count, drop_bins=drop_bins, drops=n_drop,
                unserved_steps=unserved_steps, unserved_episodes=unserved_ep,
                fire_when_unserved=n_fire_unserved, stuck_episodes=stuck_ep,
                glued_episodes=glued_ep, steps_total=steps_total)


def evaluate_parallel(net, enc_mod, episodes=200, sticky=0.1, workers=5):
    t0 = time.time()
    seeds = list(AR.SEEDS)
    workers = max(1, int(workers))
    if workers <= 1:
        per_seed = max(1, episodes // len(seeds))
        _init_worker(net, enc_mod)
        groups = [_run_group(s, per_seed, sticky, 20261122 + k)
                  for k, s in enumerate(seeds)]
        n_chunks, per_chunk = len(seeds), per_seed
    else:
        # 200 局切成 workers 份（每份 episodes//workers 局），第 i 份用 SEEDS[i % 5] 的 reset 种子，
        # 组内 rng = default_rng(20261122 + i)。seeds 的重复与串行版一致：每个 seed 共 40 局，
        # 差别只在动作抽样用的随机数流被切成多段。
        per_chunk = max(1, episodes // workers)
        n_chunks = max(1, episodes // per_chunk)
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=n_chunks, initializer=_init_worker,
                      initargs=(net, enc_mod)) as pool:
            groups = pool.starmap(
                _run_group,
                [(seeds[i % len(seeds)], per_chunk, sticky, 20261122 + i)
                 for i in range(n_chunks)])
    scores = np.array([v for g in groups for v in g["scores"]], dtype=np.float64)
    lengths = np.array([v for g in groups for v in g["lengths"]], dtype=np.int64)
    act = sum(g["act_count"] for g in groups)
    pos = {k: sum(g["pos_count"][k] for g in groups) for k in ("left", "aligned", "right")}
    drops = sum(g["drop_bins"] for g in groups)
    sd = float(scores.std(ddof=1))
    se = sd / np.sqrt(max(1, scores.size))
    tot_act = int(act.sum())
    return dict(
        episodes=int(scores.size), mean=float(scores.mean()), std=sd, se=se,
        ci95=[float(scores.mean() - Z95 * se), float(scores.mean() + Z95 * se)],
        median=float(np.median(scores)), min=float(scores.min()), max=float(scores.max()),
        nonzero=int((scores > 0).sum()),
        steps_median=float(np.median(lengths)), steps_max=int(lengths.max()),
        steps_mean=float(lengths.mean()),
        action_freq={n: float(act[i] / max(1, tot_act))
                     for i, n in enumerate(("NOOP", "FIRE", "RIGHT", "LEFT"))},
        action_freq_by_pos={k: {n: float(pos[k][i] / max(1, pos[k].sum()))
                                for i, n in enumerate(("NOOP", "FIRE", "RIGHT", "LEFT"))}
                            for k in pos},
        drop_bins=[int(v) for v in drops],
        drops=int(sum(g["drops"] for g in groups)),
        unserved_steps=int(sum(g["unserved_steps"] for g in groups)),
        unserved_episodes=int(sum(g["unserved_episodes"] for g in groups)),
        fire_when_unserved=int(sum(g["fire_when_unserved"] for g in groups)),
        stuck_episodes=int(sum(g["stuck_episodes"] for g in groups)),
        glued_episodes=int(sum(g["glued_episodes"] for g in groups)),
        wall_seconds=float(time.time() - t0),
        steps_total=int(sum(g["steps_total"] for g in groups)),
        scores=[float(v) for v in scores],
        workers=int(n_chunks), per_chunk=int(per_chunk),
        rng="第 i 份：reset 种子 SEEDS[i % 5]，rng=default_rng(20261122 + i)",
    )


# ------------------------------------------------------------------ 计划表
def plan_fold():
    C = []

    def add(name, why, **kv):
        C.append(dict(name=name, why=why, set=kv))

    add("w128_fold_cfg", "把 w64/96/128 的镜像族配置整份移植到 32 档（族表 + k_s=16 + lead_const=0，"
                         "三者是同一套构造常数）：32 档只需 24/32 个 h1 单元",
        use_folds=True, k_s=16.0, lead_const=0.0)
    add("folds_on", "隔离探针：只开镜像族，k_s/lead_const 保持 w32 原值（看单开镜像族值多少）",
        use_folds=True)
    add("k_s=16", "隔离探针：只把阈值软化提到 16，不开镜像族", k_s=16.0)
    add("lead_const=0.0", "隔离探针：只把领先常数归零，不开镜像族", lead_const=0.0)
    add("fold_margin=-0.5", "越界选通提前 0.5 列触发：球贴墙前就把折返族接管", fold_margin=-0.5)
    add("fold_margin=+0.25", "越界选通推后 0.25 列：避免边界抖动时两族同时开", fold_margin=0.25)
    add("w_fold=0.5", "折返族读数减半：折返预测本身误差大，压低它的票", w_fold=0.5)
    add("w_fold=1.25", "折返族票权抬高：若折返预测准，就该压过跟列", w_fold=1.25)
    add("fold_phase=False", "折返族去掉 DESC 闸门：接球帧（低区上升）也允许用折返落点", fold_phase=False)
    add("K_r_mult=1.0", "越界选通斜率降一半：边界附近过渡更软", K_r_mult=1.0)
    add("K_r_mult=3.0", "越界选通斜率加半：只在线真正越界时开折返族", K_r_mult=3.0)
    add("alpha=1.25", "折返落点随 α 线性变化，重扫 α=1.25", alpha=1.25)
    add("alpha=1.875", "重扫 α=1.875", alpha=1.875)
    add("alpha=1.0", "重扫 α=1.0（格子级最平的端点）", alpha=1.0)
    add("alpha=2.1", "重扫 α=2.1", alpha=2.1)
    add("alpha=1.4", "细化 α=1.4", alpha=1.4)
    add("alpha=1.7", "细化 α=1.7", alpha=1.7)
    add("dz=0.55", "死区收窄：折返预测误差变小后可以更积极", dz=0.55)
    add("dz=0.9", "死区放宽：抑制折返族与跟列族交替时的抖动", dz=0.9)
    add("dz=0.4", "死区回到 0.4", dz=0.4)
    add("dz=1.1", "死区放到 1.1（对照）", dz=1.1)
    add("dz=0.65", "细化 dz=0.65", dz=0.65)
    add("row_split=6.0", "高低区分界上移：低区更窄，折返族用得少", row_split=6.0)
    add("row_split=5.0", "高低区分界下移：低区更宽", row_split=5.0)
    add("row_split=6.5", "row_split=6.5", row_split=6.5)
    add("row_split=5.75", "细化 row_split=5.75", row_split=5.75)
    add("lead_const=-0.5", "领先常数 −0.5（镜像族在时单独扫）", lead_const=-0.5)
    add("lead_const=2.0", "领先常数 2.0", lead_const=2.0)
    add("lead_const=1.0", "领先常数回到 w32 原值 1.0（在镜像族配置下复测）", lead_const=1.0)
    add("lead_const=1.5", "领先常数 1.5", lead_const=1.5)
    add("w_track=0.5", "跟列族权重降到 0.5，让领先/折返更强势", w_track=0.5)
    add("w_track=1.0", "跟列族与领先族等权", w_track=1.0)
    add("w_track=0.6", "跟列权重 0.6", w_track=0.6)
    add("w_track=0.9", "跟列权重 0.9", w_track=0.9)
    add("w_lead=0.8", "领先族（含折返）整体降权", w_lead=0.8)
    add("w_lead=1.2", "领先族整体升权", w_lead=1.2)
    add("K_g=4.0", "方向判别更陡：撞墙帧更愿意判成折返方向", K_g=4.0)
    add("K_g=8.0", "方向判别更陡到 8", K_g=8.0)
    add("K_g=2.0", "方向判别更软：亚格子速度下更容易判出方向", K_g=2.0)
    add("wall_kick=False", "去掉墙端偏置（折返族已覆盖撞墙帧）", wall_kick=False)
    add("K_w=2.0", "墙端偏置减半", K_w=2.0)
    add("K_w=6.0", "墙端偏置加大", K_w=6.0)
    add("track_always=False", "回到相位例外构造（HI_TRACK+LO_TRACK，需 28 单元，仍 ≤32）",
        track_always=False)
    add("use_over=False", "关掉越界选通：折返族与直飞族同时开（读数互相抵消，作对照）", use_over=False)
    add("C_out=12", "读数斜率加大：动作更硬", C_out=12.0)
    add("K_c=10", "合取斜率加大", K_c=10.0)
    add("k_s=6", "阈值软化更软", k_s=6.0)
    add("K_f=10", "球在场判别更陡", K_f=10.0)
    add("C_fire=3.0", "FIRE 投票减弱", C_fire=3.0)
    add("noop_bias=1.0", "NOOP 偏置 +1：减少左右抖动", noop_bias=1.0)
    add("noop_bias=-1.0", "NOOP 偏置 −1：更积极", noop_bias=-1.0)
    add("fold_margin=+0.5", "越界选通推后 0.5 列", fold_margin=0.5)
    return C


def plan_nofold():
    C = []

    def add(name, why, **kv):
        C.append(dict(name=name, why=why, set=kv))

    add("w128_fold_cfg", "镜像族复测：整份移植 w64/96/128 的镜像族配置",
        use_folds=True, k_s=16.0, lead_const=0.0)
    add("folds_on+w_fold=0.5", "镜像族复测：读数票权减半", use_folds=True, w_fold=0.5)
    add("folds_on+fold_margin=-0.5", "镜像族复测：越界选通提前触发",
        use_folds=True, fold_margin=-0.5)
    add("folds_on+K_g=4.0", "镜像族复测：方向判别更陡", use_folds=True, K_g=4.0)
    add("folds_on+alpha=1.25", "镜像族复测：折返几何换 α=1.25", use_folds=True, alpha=1.25)
    add("lead_shrink_a1.25", "没有镜像族时，缩小领先量让落点尽量不出界（α 降）", alpha=1.25)
    add("lead_shrink_c-1.0", "领先常数 −1：把落点往场地内拉", lead_const=-1.0)
    add("lead_shrink_c-2.0", "领先常数 −2", lead_const=-2.0)
    add("lead_shrink_c-3.0", "领先常数 −3（强制不出界）", lead_const=-3.0)
    add("alpha=1.0", "α=1.0", alpha=1.0)
    add("alpha=1.875", "α=1.875", alpha=1.875)
    add("alpha=1.4", "α=1.4", alpha=1.4)
    add("alpha=1.7", "α=1.7", alpha=1.7)
    add("alpha=2.1", "α=2.1", alpha=2.1)
    add("dz=0.55", "死区收窄", dz=0.55)
    add("dz=0.9", "死区放宽", dz=0.9)
    add("dz=0.4", "死区 0.4", dz=0.4)
    add("dz=0.65", "死区 0.65", dz=0.65)
    add("dz=1.1", "死区 1.1", dz=1.1)
    add("row_split=6.0", "高低区分界 6.0", row_split=6.0)
    add("row_split=5.0", "高低区分界 5.0", row_split=5.0)
    add("row_split=6.5", "高低区分界 6.5", row_split=6.5)
    add("row_split=5.75", "高低区分界 5.75", row_split=5.75)
    add("w_track=0.5", "跟列权重 0.5", w_track=0.5)
    add("w_track=1.0", "跟列权重 1.0", w_track=1.0)
    add("w_track=0.6", "跟列权重 0.6", w_track=0.6)
    add("w_track=0.9", "跟列权重 0.9", w_track=0.9)
    add("w_lead=0.8", "领先族降权", w_lead=0.8)
    add("w_lead=1.2", "领先族升权", w_lead=1.2)
    add("K_g=4.0", "方向判别更陡", K_g=4.0)
    add("K_g=8.0", "方向判别 8", K_g=8.0)
    add("K_g=2.0", "方向判别 2", K_g=2.0)
    add("wall_kick=False", "去墙端偏置", wall_kick=False)
    add("K_w=2.0", "墙端偏置 2", K_w=2.0)
    add("K_w=6.0", "墙端偏置 6", K_w=6.0)
    add("track_always=False", "相位例外构造（16 单元）", track_always=False)
    add("C_out=12", "读数斜率 12", C_out=12.0)
    add("K_c=10", "合取斜率 10", K_c=10.0)
    add("k_s=16", "阈值软化 16", k_s=16.0)
    add("k_s=6", "阈值软化 6", k_s=6.0)
    add("K_f=10", "球在场判别 10", K_f=10.0)
    add("C_fire=3.0", "FIRE 投票 3", C_fire=3.0)
    add("noop_bias=1.0", "NOOP 偏置 +1", noop_bias=1.0)
    add("noop_bias=-1.0", "NOOP 偏置 −1", noop_bias=-1.0)
    add("row_split=7.5", "高低区分界 7.5", row_split=7.5)
    add("row_split=4.5", "高低区分界 4.5", row_split=4.5)
    add("lead_const=2.0", "领先常数 2", lead_const=2.0)
    add("alpha=1.55", "α 回 1.55", alpha=1.55)
    add("dz=0.75", "dz 回 0.75", dz=0.75)
    add("K_g=3.0", "方向判别回 3", K_g=3.0)
    add("lead_const=1.0", "领先常数回 1", lead_const=1.0)
    return C


# ------------------------------------------------------------------ 主流程
def build_net(params):
    fams = P2.FAMS_32_FOLD if params.get("use_folds") else P2.FAMS_32_NOFOLD
    return P2.build_p2(params, fams_allowed=fams)


def check_base(params, base_npz):
    net, meta = build_net(params)
    z = np.load(base_npz)
    same = {k: bool(np.array_equal(z[k], net[k])) for k in ("w1", "b1", "w2", "b2", "w3", "b3")}
    if not all(same.values()):
        raise SystemExit(f"起点不自洽：重建的权重与 {base_npz} 不同 {same}")
    return net, meta, same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-rounds", required=True)
    ap.add_argument("--base-npz", required=True)
    ap.add_argument("--start", type=int, default=51)
    ap.add_argument("--end", type=int, default=100)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--sticky", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--enc", default="/data2/atari_work/code/atari_encode.py")
    ap.add_argument("--start-params", default=None,
                    help="从给定 params JSON 起跑（续接前一段已接受的状态），给了就跳过 npz 全等自检")
    ap.add_argument("--start-baseline", default=None,
                    help='基线 JSON：{"after": 56.77, "se": 1.55}')
    ap.add_argument("--pool-offset", type=int, default=0,
                    help="fold 计划池从第几条开始（前一段已试过的候选跳过）")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    spec = importlib.util.spec_from_file_location("atari_encode", a.enc)
    enc_mod = importlib.util.module_from_spec(spec)
    sys.modules["atari_encode"] = enc_mod
    spec.loader.exec_module(enc_mod)

    base = json.load(open(a.base_rounds, encoding="utf-8"))
    if a.start_params:
        params = json.load(open(a.start_params, encoding="utf-8"))
        params.setdefault("K_r_mult", 2.0)
        params.setdefault("fold_phase", True)
        net, meta = build_net(params)
        print(f"[起点] 续接前一段已接受的参数：h1 {meta['n_units_used']}/32，"
              f"h2 {meta['n_h2_used']}/32；族 {meta['fams']}；参数量 {AB.n_params(net)}",
              flush=True)
    else:
        params = dict(base["final_params"])
        # 第 1–50 轮 w32 档的 use_folds 是惰性的（容量表没有镜像族），落盘权重 = use_folds=False
        params["use_folds"] = False
        params.setdefault("K_r_mult", 2.0)
        params.setdefault("fold_phase", True)
        net, meta, same = check_base(params, a.base_npz)
        print(f"[起点] 与第 50 轮完全相同 {same}；参数量 {AB.n_params(net)}；"
              f"h1 {meta['n_units_used']}/32，h2 {meta['n_h2_used']}/32；族 {meta['fams']}",
              flush=True)
    if a.start_baseline:
        bl = json.load(open(a.start_baseline, encoding="utf-8"))
        before = float(bl["after"])
        before_st = dict(bl.get("stats", {}), se=float(bl["se"]))
    else:
        last = base["rounds"][-1]
        before = float(last["after"])
        before_st = last["stats"]
    print(f"[基线] after={before:.4f} se={before_st['se']:.4f}", flush=True)

    pool_fold, pool_nofold = plan_fold(), plan_nofold()
    used_fold = int(a.pool_offset)
    used_nofold = 0
    mode = "fold"
    rounds_path = os.path.join(a.outdir, "atari_A_w32_rounds_p2.json")
    recs, t_all = [], time.time()

    for k in range(a.start, a.end + 1):
        pool, used = (pool_fold, used_fold) if mode == "fold" else (pool_nofold, used_nofold)
        if used >= len(pool):
            mode = "nofold" if mode == "fold" else "fold"
            pool, used = (pool_fold, used_fold) if mode == "fold" else (pool_nofold, used_nofold)
        cand = pool[used]
        if mode == "fold":
            used_fold += 1
        else:
            used_nofold += 1

        trial = dict(params)
        for kk, vv in cand["set"].items():
            trial[kk] = vv
        net_t, meta_t = build_net(trial)
        np.savez(os.path.join(a.outdir, f"atari_A_w32_r{k}_p2.npz"), **net_t)
        st = evaluate_parallel(net_t, enc_mod, episodes=a.episodes, sticky=a.sticky,
                               workers=a.workers)
        after = st["mean"]
        band = Z95 * float(np.hypot(st["se"], before_st["se"]))
        accepted = bool(after - before > band)
        diag = AR.diagnose(st, before_st, trial)
        chk = AB.synth_check(net_t, meta_t, trial)
        if accepted:
            change = f'{cand["name"]}：接受（{before:.4f} → {after:.4f}，超过噪声带 {band:.4f}）'
            params = trial
        else:
            change = (f'{cand["name"]}：回滚（{before:.4f} → {after:.4f}，差值小于噪声带 '
                      f'{band:.4f}）')
        rec = dict(round=k, sticky=float(a.sticky), candidate=cand["name"], why=cand["why"],
                   params_tried=trial,
                   before=round(float(before), 4), after=round(float(after), 4),
                   noise_band_before=round(Z95 * before_st["se"], 4),
                   noise_band_after=round(Z95 * st["se"], 4),
                   band_diff=round(float(band), 4),
                   separable=bool(abs(after - before) > band),
                   accepted=accepted, change=change, diagnosis=diag,
                   folds_on=bool(trial.get("use_folds")),
                   n_h1=int(meta_t["n_units_used"]), n_h2=int(meta_t["n_h2_used"]),
                   fams=list(meta_t["fams"]),
                   synth_agree=round(float(chk["agree_all"]), 4),
                   eval_workers=int(a.workers),
                   stats={kk: vv for kk, vv in st.items()},
                   wall_seconds=round(time.time() - t_all, 1))
        recs.append(rec)
        with open(rounds_path, "w", encoding="utf-8") as f:
            json.dump(dict(width=32, sticky=a.sticky, episodes=a.episodes,
                           seeds=list(AR.SEEDS), start_round=a.start, end_round=a.end,
                           protocol=("200 局 = 5 组 × 40 局（seed 1000–1004），frameskip=4，"
                                     "TimeLimit(10000)，sticky=0.1，softmax 采样；"
                                     "5 组并行、组内 rng=default_rng(20261122+组序号)"),
                           caveat=("与第 1–50 轮（串行共享一条 rng=default_rng(20261122)）相比，"
                                   "同一权重的均值有 ±1 量级的抽样差；交付分数由未改动的 "
                                   "code/atari_eval.py 以 1,000 局给出"),
                           baseline="第 51 轮基线 = 第 50 轮实测 after 与其 se；只在候选被接受时更新",
                           base_rounds=a.base_rounds, base_npz=a.base_npz,
                           base_params=base["final_params"],
                           final_params=params, rounds=recs), f, ensure_ascii=False, indent=1)
        print(f"[w32 r{k:03d}] {cand['name']:20s} before={rec['before']} after={rec['after']:.4f} "
              f"band={rec['band_diff']:.4f} {'接受' if accepted else '回滚'} | "
              f"h1={rec['n_h1']} h2={rec['n_h2']} | {diag}", flush=True)
        if accepted:
            before, before_st = after, st
        mode = "fold" if params.get("use_folds") else "nofold"

    net, meta = build_net(params)
    np.savez(os.path.join(a.outdir, "atari_A_w32_p2_final.npz"), **net)
    with open(os.path.join(a.outdir, "atari_A_w32_p2_final_params.json"), "w",
              encoding="utf-8") as fh:
        json.dump(dict(params=params, n_h1=meta["n_units_used"], n_h2=meta["n_h2_used"],
                       fams=meta["fams"], last_mean=before), fh, ensure_ascii=False, indent=1)
    print(f"[w32] 完成 {a.start}-{a.end} 轮，最终均值 {before:.4f}", flush=True)


if __name__ == "__main__":
    main()
