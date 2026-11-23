#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A 路 w128 档第 51–100 轮续跑器（d2：二次镜像族 + 深洞高区读数）。

评测口径与 atari_A_round_p2p.py 相同
-----------------------------------
200 局 = 10 份 × 20 局，第 i 份 env.reset(seed=SEEDS[i%5])、rng=default_rng(20261122+i)；
frameskip=4、TimeLimit(10000)、sticky=0.1、softmax 采样。计数口径（均分 / 步数 / 四动作频率 /
左中右位置动作分布 / 掉球十档 / 未发球态 FIRE）与 atari_A_round.evaluate 逐项相同。
与第 1–50 轮的偏差只有「动作抽样随机数流被切成多段」这一条，轮内比较一律同一口径；
交付分数由未改动的 code/atari_eval.py 以 1,000 局给出。

本单额外统计（任务书要求的二次镜像 / 深洞诊断）
--------------------------------------------
* 深洞占比：球在场且球行 ≤ 4（砖块带在网格第 2–4 行）且该列砖块已打空 → 球在「洞」里；
  球行 ≤ 1 则一定是从洞里穿到砖带上方（深洞的直接证据）。
* 折返次数直方图：按 ref 落点公式（α、lead_const、当前方向）数折 0/1/2/3 次。
* OVER2/UNDER2 闸门实际打开步数：证明二次镜像族到底有没有读数。

用法（远端）
    /data2/envs/atari/bin/python atari_A_round_d2.py \
        --base-rounds out50/atari_A_w128_rounds.json \
        --base-npz   out50/atari_A_w128.npz \
        --start 51 --end 100 --episodes 200 --sticky 0.1 --workers 10 \
        --outdir /data2/atari_work/a/p2out_w128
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
import atari_A_build_d2 as D2
import atari_A_round as AR

Z95 = AR.Z95
MAX_STEPS = AR.MAX_STEPS
_G = {}


# ------------------------------------------------------------------ 单份评测
def _init_worker(net, enc_mod, cfg):
    _G["net"] = net
    _G["enc"] = enc_mod
    _G["cfg"] = cfg


def _run_group(seed, n_ep, sticky, rng_seed):
    net, enc_mod, cfg = _G["net"], _G["enc"], _G["cfg"]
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
    # 本单额外诊断
    ball_steps = high_steps = above_steps = hole_steps = hole_high_steps = 0
    hole_loose = 0
    eps_above = eps_hole = 0
    fold_hist = np.zeros(5, dtype=np.int64)
    over2_open = under2_open = over2p_open = under2m_open = 0
    hi_lead_steps = hi_steps = 0
    row_split = float(cfg.get("row_split", 5.5))
    alpha = float(cfg.get("alpha", 1.55))
    lead_const = float(cfg.get("lead_const", 0.0))
    i_over2p = cfg.get("i_over2p")
    i_under2m = cfg.get("i_under2m")
    i_over2m = cfg.get("i_over2m")
    i_under2p = cfg.get("i_under2p")
    i_lo = cfg.get("i_lo")
    i_hi = cfg.get("i_hi")
    i_sp = cfg.get("i_sp")
    i_sm = cfg.get("i_sm")
    i_desc = cfg.get("i_desc")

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
        prev_ball = None
        ep_above = ep_hole = 0
        while not done:
            x6 = enc.encode(obs)
            ball_any = bool(x6[:, :, 1].sum() > 0.5)
            r_, c_ = 0, 0
            if ball_any:
                r_, c_ = np.unravel_index(int(np.argmax(x6[:, :, 1])), (10, 10))
                pad_c = int(round(float(x6[0, 0, 4]) * 9.0))
                rel = "left" if int(c_) < pad_c else ("aligned" if int(c_) == pad_c else "right")
                if int(r_) >= 9:
                    row9 += 1
                ball_steps += 1
                if int(r_) <= 4:
                    high_steps += 1
                    # 砖块带在网格第 2–4 行；该列砖块打空 = 球在洞里
                    col_brick = float(x6[2:5, int(c_), 2].sum())
                    if col_brick < 0.5:
                        hole_steps += 1
                        ep_hole = 1
                        if int(r_) <= 1:
                            hole_high_steps += 1
                    if col_brick < 1.5:
                        hole_loose += 1
                if int(r_) <= 1:
                    above_steps += 1
                    ep_above = 1
                if int(r_) > row_split:
                    pass
                else:
                    hi_steps += 1
            else:
                ep_unserved += 1
                unserved_steps += 1
            x = x6.reshape(-1).astype(np.float64)
            h1 = np.tanh(W1 @ x + b1)
            if ball_any:
                if i_over2p is not None and h1[i_over2p] > 0.5:
                    over2p_open += 1
                if i_under2m is not None and h1[i_under2m] > 0.5:
                    under2m_open += 1
                if i_over2m is not None and h1[i_over2m] > 0.5:
                    over2_open += 1
                if i_under2p is not None and h1[i_under2p] > 0.5:
                    under2_open += 1
            h2 = np.tanh(W2 @ h1 + b2)
            p = AR.softmax(W3 @ h2 + b3)
            a = int(rng.choice(n_actions, p=p))
            act_count[a] += 1
            if ball_any:
                pos_count[rel][a] += 1
                # 折返次数诊断（与参考策略同一公式；只看方向可观测的下降帧）
                s = 0
                if prev_ball is not None:
                    pr_, pc_ = prev_ball
                    if int(c_) > int(pc_):
                        s = +1
                    elif int(c_) < int(pc_):
                        s = -1
                    elif int(c_) == 0:
                        s = +1
                    elif int(c_) == 9:
                        s = -1
                if s != 0:
                    L = float(c_) + s * (alpha * (9.5 - float(r_)) + lead_const)
                    k = D2.fold_count_L(L)
                    fold_hist[min(4, k)] += 1
                    if int(r_) <= row_split:
                        hi_lead_steps += 1
            prev_ball = (int(r_), int(c_)) if ball_any else None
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
        eps_above += ep_above
        eps_hole += ep_hole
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
                glued_episodes=glued_ep, steps_total=steps_total,
                ball_steps=ball_steps, high_steps=high_steps, above_steps=above_steps,
                hole_steps=hole_steps, hole_high_steps=hole_high_steps,
                hole_loose=hole_loose, eps_above=eps_above, eps_hole=eps_hole,
                fold_hist=fold_hist, over2p_open=over2p_open, under2m_open=under2m_open,
                over2m_open=over2_open, under2p_open=under2_open,
                hi_steps=hi_steps, hi_lead_steps=hi_lead_steps)


def evaluate_parallel(net, enc_mod, cfg, episodes=200, sticky=0.1, workers=10):
    t0 = time.time()
    seeds = list(AR.SEEDS)
    workers = max(1, int(workers))
    per_chunk = max(1, episodes // workers)
    n_chunks = max(1, episodes // per_chunk)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_chunks, initializer=_init_worker,
                  initargs=(net, enc_mod, cfg)) as pool:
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
    ball = int(sum(g["ball_steps"] for g in groups))
    st = dict(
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
    # 深洞 / 二次折返诊断（分母是「球在场的步数」或「方向可观测且下降的步数」）
    fold_hist = sum(g["fold_hist"] for g in groups)
    nfold = int(fold_hist.sum())
    st["diag2"] = dict(
        ball_steps=ball,
        share_high_row=float(sum(g["high_steps"] for g in groups) / max(1, ball)),
        share_above_bricks=float(sum(g["above_steps"] for g in groups) / max(1, ball)),
        share_deep_hole=float(sum(g["hole_steps"] for g in groups) / max(1, ball)),
        share_deep_hole_above=float(sum(g["hole_high_steps"] for g in groups) / max(1, ball)),
        share_deep_hole_loose=float(sum(g["hole_loose"] for g in groups) / max(1, ball)),
        episodes_with_above=int(sum(g["eps_above"] for g in groups)),
        episodes_with_hole=int(sum(g["eps_hole"] for g in groups)),
        fold_hist=[int(v) for v in fold_hist],
        fold_share_0=float(fold_hist[0] / max(1, nfold)),
        fold_share_1=float(fold_hist[1] / max(1, nfold)),
        fold_share_2plus=float(fold_hist[2:].sum() / max(1, nfold)),
        fold_steps=nfold,
        hi_steps=int(sum(g["hi_steps"] for g in groups)),
        hi_lead_steps=int(sum(g["hi_lead_steps"] for g in groups)),
        over2p_open=int(sum(g["over2p_open"] for g in groups)),
        under2m_open=int(sum(g["under2m_open"] for g in groups)),
        over2m_open=int(sum(g["over2m_open"] for g in groups)),
        under2p_open=int(sum(g["under2p_open"] for g in groups)),
    )
    return st


# ------------------------------------------------------------------ 计划表（第 52–100 轮）
def build_plan():
    """第 52–100 轮的候选表（每轮一处改动）。

    前 6 条与第一段（第 52–57 轮，已跑完）完全一致，续跑时用 --pool-offset 跳过；
    之后的候选改成：
      * 深洞候选显式带 mode="deephole"（第一段里只改参数的版本在 deephole 被拒后变成空操作）；
      * 新增「基座模式」下真正用得上宽度的两族：低区按球速分档的相位例外（FAST_LO）、
        近区多分辨率落点（球行 > 7.5 换独立 α_near）；
      * 其余是几何/读数常数重扫。
    """
    C = []

    def add(name, why, mode=None, **kv):
        C.append(dict(name=name, why=why, mode=mode, set=kv))

    # —— 第一段（第 52–57 轮，已跑完，原样保留以便 --pool-offset 对齐）
    add("second_36", "任务书口径：+4 个 OVER2/UNDER2 闸门 +4 个二次镜像族（24→36 个 h1）；"
                     "常数由二次折返公式推（base−19 / 19−base）", mode="second")
    add("deephole_all", "深洞读数接进高区：球行≤5.5 的下降帧改用折返落点（直飞/一次/二次全给）",
        mode="deephole")
    add("deephole_far_only", "只给二次折返读数（深洞最远的球），高区其余仍跟列",
        mode="deephole", hi_intervals="far")
    add("deephole_direct_only", "高区只给直飞读数（不折），看是不是『远球粗预测』本身有用",
        mode="deephole", hi_intervals="direct")
    add("deephole_mid_only", "高区只给一次折返读数", mode="deephole", hi_intervals="mid")
    add("hi_w0.5", "高区读数票权减半（远球预测误差大，压低票）", mode="deephole", w_lead_hi=0.5)

    # —— 第二段：任务书第 3 条的「按球速分档的相位例外」与「多分辨率落点」（基座模式）
    add("fast_lo", "低区领先族加球速闸门：只有快速下降（行差≥2）才用领先/折返读数，慢球退回跟列",
        use_fast_lo=True)
    add("fast_lo_thr2.5", "球速闸门放到行差≥2.5（只有最快的帧才用领先）",
        use_fast_lo=True, fast_thr=2.5)
    add("near_alpha1.25", "近区分辨率：球行>7.5 换 α_near=1.25（近球细预测），远区仍 1.55",
        alpha_near=1.25)
    add("near_alpha1.85", "近区分辨率：α_near=1.85", alpha_near=1.85)
    add("near_alpha1.25_split7.0", "近区分辨率：α_near=1.25 且近区从球行>7 起算",
        alpha_near=1.25, lo2_split=7.0)
    add("near_alpha1.0", "近区分辨率：α_near=1.0", alpha_near=1.0)

    # —— 第三段：深洞读数的常数（显式带 mode，避免退化成空操作）
    add("hi_w1.5", "深洞读数票权 1.5", mode="deephole", w_lead_hi=1.5)
    add("w_fold2_0.5", "二次镜像族票权减半（只影响二次读数）", mode="deephole", w_fold2=0.5)
    add("hi_phase_off", "深洞读数去掉 DESC 闸门（上升帧也用折返落点）", mode="deephole",
        hi_phase=False)
    add("hi_split4.0", "深洞读数只给球行≤4 的帧（更远=更粗）", mode="deephole", hi_split=4.0)
    add("hi_split3.0", "深洞读数只给球行≤3", mode="deephole", hi_split=3.0)
    add("fast_gate", "深洞读数加球速闸门（只有快球才用高区折返读数）", mode="deephole",
        use_fast_gate=True)

    # —— 第四段：几何/读数常数重扫（基座模式）
    add("alpha1.4", "重扫 α=1.4（一次+二次折返常数都跟着改）", alpha=1.4)
    add("alpha1.7", "重扫 α=1.7", alpha=1.7)
    add("alpha1.85", "重扫 α=1.85", alpha=1.85)
    add("alpha2.1", "重扫 α=2.1", alpha=2.1)
    add("alpha2.3", "重扫 α=2.3（低区二次折返开始勉强可达）", alpha=2.3)
    add("row_split6.0", "高低区分界上移", row_split=6.0)
    add("row_split5.0", "高低区分界下移", row_split=5.0)
    add("row_split4.5", "高低区分界 4.5（高区更深）", row_split=4.5)
    add("lead_const0.5", "领先常数 +0.5", lead_const=0.5)
    add("lead_const-0.5", "领先常数 −0.5", lead_const=-0.5)
    add("dz0.55", "死区收窄", dz=0.55)
    add("dz0.95", "死区放宽", dz=0.95)
    add("K_r_mult1.0", "折返选通更软", K_r_mult=1.0)
    add("K_r_mult3.0", "折返选通更硬", K_r_mult=3.0)
    add("fold_margin-0.5", "折返选通提前 0.5 列", fold_margin=-0.5)
    add("fold_margin0.5", "折返选通推后 0.5 列", fold_margin=0.5)
    add("w_track0.5", "跟列族权重 0.5", w_track=0.5)
    add("w_track1.0", "跟列族权重 1.0", w_track=1.0)
    add("w_lead0.8", "领先族整体降权", w_lead=0.8)
    add("w_lead1.2", "领先族整体升权", w_lead=1.2)
    add("C_out10", "读数斜率 10", C_out=10.0)
    add("C_out12", "读数斜率 12", C_out=12.0)
    add("K_c4", "合取斜率 4", K_c=4.0)
    add("K_c8", "合取斜率 8", K_c=8.0)
    add("k_s12", "阈值软化 12", k_s=12.0)
    add("k_s20", "阈值软化 20", k_s=20.0)
    add("K_g4", "方向判别更陡", K_g=4.0)
    add("K_g2", "方向判别更软", K_g=2.0)
    add("K_w2", "墙端偏置减半", K_w=2.0)
    add("K_w6", "墙端偏置加大", K_w=6.0)
    add("noop_bias1", "NOOP 偏置 +1", noop_bias=1.0)
    add("noop_bias-1", "NOOP 偏置 −1", noop_bias=-1.0)
    return C
# ------------------------------------------------------------------ 主流程
def net_cfg(params, net, meta):
    """把 params / 闸门行号打包给 worker。"""
    idx = {n: i for i, n in enumerate(meta["units"])}
    return dict(row_split=float(params.get("row_split", 5.5)),
                alpha=float(params.get("alpha", 1.55)),
                lead_const=float(params.get("lead_const", 0.0)),
                i_over2p=idx.get("OVER2_P"), i_under2m=idx.get("UNDER2_M"),
                i_over2m=idx.get("OVER2_M"), i_under2p=idx.get("UNDER2_P"),
                i_lo=idx.get("LO"), i_hi=idx.get("HI"),
                i_sp=idx.get("SP"), i_sm=idx.get("SM"), i_desc=idx.get("DESC"))


def build_net(params):
    mode = params.get("d2_mode", "base")
    return D2.build_d2(params, mode=mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-rounds", required=True)
    ap.add_argument("--base-npz", required=True)
    ap.add_argument("--start", type=int, default=51)
    ap.add_argument("--end", type=int, default=100)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--sticky", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--enc", default="/data2/atari_work/code/atari_encode.py")
    ap.add_argument("--pool-offset", type=int, default=0)
    ap.add_argument("--start-baseline", default=None,
                    help="JSON：{\"after\": 60.165, \"se\": 3.05}（续跑时承接已有基线）")
    ap.add_argument("--resume-from", default=None,
                    help="已有的 rounds_p2.json：把它的 rounds 原样接在前面，续写同一个文件")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    spec = importlib.util.spec_from_file_location("atari_encode", a.enc)
    enc_mod = importlib.util.module_from_spec(spec)
    sys.modules["atari_encode"] = enc_mod
    spec.loader.exec_module(enc_mod)

    base = json.load(open(a.base_rounds, encoding="utf-8"))
    params = dict(base["final_params"])
    params.setdefault("K_r_mult", 2.0)
    params.setdefault("fold_phase", True)
    params["d2_mode"] = "base"
    net, meta = build_net(params)
    z = np.load(a.base_npz)
    same = {k: bool(np.array_equal(z[k], net[k])) for k in ("w1", "b1", "w2", "b2", "w3", "b3")}
    if not all(same.values()):
        raise SystemExit(f"起点不自洽：重建权重与 {a.base_npz} 不同 {same}")
    print(f"[起点] 与第 50 轮完全相同 {same}；h1 {meta['n_units_used']}/128，"
          f"h2 {meta['n_h2_used']}/128；族 {meta['fams']}", flush=True)

    plan = build_plan()
    used = int(a.pool_offset)
    rounds_path = os.path.join(a.outdir, "atari_A_w128_rounds_p2.json")
    recs = []
    if a.resume_from:
        prev = json.load(open(a.resume_from, encoding="utf-8"))
        recs = list(prev["rounds"])
        print(f"[续跑] 已接上 {len(recs)} 条既有轮次记录（{a.resume_from}）", flush=True)
    t_all = time.time()
    before, before_st = None, None
    if a.start_baseline:
        bl = json.load(open(a.start_baseline, encoding="utf-8"))
        before = float(bl["after"])
        before_st = dict(bl.get("stats", {}) or {})
        before_st["se"] = float(bl["se"])
        _se = float(before_st["se"])
        print(f"[续跑基线] after={before:.4f} se={_se:.4f}", flush=True)

    for k in range(a.start, a.end + 1):
        if before is None:
            cand = dict(name="baseline_rep", why="第 51 轮：用并行口径复测第 50 轮权重本身，"
                                               "给后面的候选一个同口径基线（空操作对照）",
                        mode="base", set={})
        else:
            if used >= len(plan):
                cand = dict(name="idle_rep", why="候选池用尽：复测当前状态（空操作）",
                            mode=None, set={})
            else:
                cand = plan[used]
                used += 1

        trial = dict(params)
        if cand.get("mode"):
            trial["d2_mode"] = cand["mode"]
        for kk, vv in cand["set"].items():
            trial[kk] = vv
        net_t, meta_t = build_net(trial)
        np.savez(os.path.join(a.outdir, f"atari_A_w128_r{k}_p2.npz"), **net_t)
        cfg = net_cfg(trial, net_t, meta_t)
        st = evaluate_parallel(net_t, enc_mod, cfg, episodes=a.episodes,
                               sticky=a.sticky, workers=a.workers)
        after = st["mean"]
        if before is None:
            band = Z95 * st["se"]
            accepted = True
        else:
            band = Z95 * float(np.hypot(st["se"], before_st["se"]))
            accepted = bool(after - before > band)
        diag = AR.diagnose(st, before_st, trial)
        chk = AB.synth_check(net_t, meta_t, trial)
        if accepted:
            change = (f'{cand["name"]}：接受（{before if before is not None else "—"} → '
                      f'{after:.4f}，超过噪声带 {band:.4f}）')
            params = trial
        else:
            change = (f'{cand["name"]}：回滚（{before:.4f} → {after:.4f}，差值小于噪声带 '
                      f'{band:.4f}）')
        rec = dict(round=k, sticky=float(a.sticky), candidate=cand["name"], why=cand["why"],
                   mode=trial.get("d2_mode"),
                   params_tried=trial,
                   before=None if before is None else round(float(before), 4),
                   after=round(float(after), 4),
                   noise_band_before=round(Z95 * before_st["se"], 4) if before is not None else None,
                   noise_band_after=round(Z95 * st["se"], 4),
                   band_diff=round(float(band), 4),
                   separable=bool(before is not None and abs(after - before) > band),
                   accepted=accepted, change=change, diagnosis=diag,
                   n_h1=int(meta_t["n_units_used"]), n_h2=int(meta_t["n_h2_used"]),
                   fams=list(meta_t["fams"]),
                   fold2_installed=bool(any(n.endswith("_R2") or n.endswith("_L2")
                                            for n in meta_t["fams"])),
                   synth_agree=round(float(chk["agree_all"]), 4),
                   diag2=st["diag2"],
                   eval_workers=int(a.workers),
                   stats={kk: vv for kk, vv in st.items()},
                   wall_seconds=round(time.time() - t_all, 1))
        recs.append(rec)
        with open(rounds_path, "w", encoding="utf-8") as f:
            json.dump(dict(width=128, sticky=a.sticky, episodes=a.episodes,
                           seeds=list(AR.SEEDS), start_round=a.start, end_round=a.end,
                           protocol=("200 局 = 10 份 × 20 局（reset 种子 SEEDS[i%5]），"
                                     "frameskip=4，TimeLimit(10000)，sticky=0.1，softmax 采样；"
                                     "第 i 份 rng=default_rng(20261122+i)"),
                           caveat=("与第 1–50 轮（串行共享一条 rng）相比，同一权重的均值有 ±1 量级"
                                   "的抽样差；交付分数由未改动的 code/atari_eval.py 以 1,000 局给出"),
                           baseline="第 51 轮 = 用并行口径复测第 50 轮权重；只有候选被接受才更新基线",
                           base_rounds=a.base_rounds, base_npz=a.base_npz,
                           base_params=base["final_params"],
                           final_params=params, rounds=recs), f, ensure_ascii=False, indent=1)
        d2 = rec["diag2"]
        print(f"[w128 r{k:03d}] {cand['name']:16s} before={rec['before']} "
              f"after={rec['after']:.4f} band={rec['band_diff']:.4f} "
              f"{'接受' if accepted else '回滚'} | h1={rec['n_h1']} "
              f"| 深洞 {d2['share_deep_hole']:.3f} 二次折 {d2['fold_share_2plus']:.3f} "
              f"OVER2 {d2['over2p_open']}/{d2['under2m_open']} | {diag}", flush=True)
        if accepted:
            before, before_st = after, st

    net, meta = build_net(params)
    np.savez(os.path.join(a.outdir, "atari_A_w128_p2_final.npz"), **net)
    with open(os.path.join(a.outdir, "atari_A_w128_p2_final_params.json"), "w",
              encoding="utf-8") as fh:
        json.dump(dict(params=params, n_h1=meta["n_units_used"], n_h2=meta["n_h2_used"],
                       fams=meta["fams"], last_mean=before, mode=meta.get("mode")),
                  fh, ensure_ascii=False, indent=1)
    print(f"[w128] 完成 {a.start}-{a.end} 轮，最终均值 {before:.4f}", flush=True)


if __name__ == "__main__":
    main()
