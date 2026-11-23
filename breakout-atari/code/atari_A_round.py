#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A 路 50 次前向的执行器：每轮 = 建权重 → 200 局评测 → 六项反馈 → 诊断 → 一处改动 → 落盘。

与 atari_eval.py 的一致性
------------------------
评测口径完全照抄 code/atari_eval.py 的 evaluate()：
frameskip=4、TimeLimit(10000)、sticky=repeat_action_probability、5 组 x 200/5 局、
第 k 组 env.reset(seed=1000+k)、动作从 softmax 概率采样、rng=default_rng(20261122)。
因此同一份权重的 200 局均值与 `atari_eval.py --episodes 200` 逐位相同（第 1 轮就有对拍）。

六项反馈（任务书要求）
--------------------
1. 平均得分、标准差、95% CI
2. 步数分布：中位数、最长、平均
3. 四个动作频率
4. 球在挡板左/对齐/右时的动作分布
5. 掉球位置分布（球掉出底边时的 x，按 10 档网格列）
6. 是否卡在未发球态：步数 > 100 但一次 FIRE 都没按的局数；球一直黏在挡板上的局数

每轮决策
--------
候选改动按计划表逐个尝试（每轮只改一处），按「实测噪声带」判定是否可分：
    band = 1.96 * sqrt(se_before^2 + se_after^2)，se = sd/sqrt(n)
after - before > band 才接受，否则回滚。噪声带每轮由该轮实测 sd 现场估计，不用固定值。

用法（远端）
    /data2/envs/atari/bin/python atari_A_round.py --width 32 --sticky 0.1 \
        --rounds 50 --episodes 200 --outdir /data2/atari_work/a/out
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

import atari_A_build as AB

gym.register_envs(ale_py)

Z95 = 1.959963984540054
SEEDS = (1000, 1001, 1002, 1003, 1004)
MAX_STEPS = 10000


# ---------------------------------------------------------------- 计划表
def build_plan(width):
    """50 个候选改动（每轮一处）。宽网才有镜像族，所以按档裁掉不适用项。"""
    has_folds = any(f.endswith(("_R", "_L")) for f in AB.WIDTH_FAMS[width])
    P = []

    def add(name, why, **kv):
        P.append(dict(name=name, why=why, set=kv))

    # 1-11：Atari 特有的四条（发球 / 跟列 / 领先 / 相位 / 方向墙）
    add("fire_on", "未发球态必须按 FIRE（实测不按 FIRE 球永远不发）→ 否则全 0 分退化",
        fire_branch=True)
    add("track_on", "第 1 轮诊断：对齐态 86% NOOP、方向不可观测时低区族被闸门全关 → 跟列族改为常开",
        track_always=True)
    add("lead_off", "诊断探针：关掉领先项 = 纯跟踪基线", use_lead=False)
    add("lead_on", "恢复领先项（落点 = 球列 + 方向×(α×剩余行 + c0)）", use_lead=True)
    add("phase_off", "诊断探针：关掉相位例外（低区一律按下降算）", use_phase=False)
    add("phase_on", "恢复相位例外（接球帧退回跟列）", use_phase=True)
    add("kick_off", "诊断探针：去掉墙端偏置（撞墙帧方向不可观测）", wall_kick=False)
    add("kick_on", "恢复墙端偏置", wall_kick=True)
    add("w_track1.0", "跟列权重提到 1.0：领先族就压不过它（冲突时不再听领先）", w_track=1.0)
    add("w_track0.5", "跟列权重降到 0.5：让领先族更强势", w_track=0.5)
    add("C_fire3", "FIRE 投票弱一些（发球仍能赢，但余量变小）", C_fire=3.0)
    # 12-19：落点斜率 α
    for a in (1.25, 1.0, 1.875, 0.8, 1.5, 2.1, 1.55, 0.5):
        add(f"alpha={a}", "落点斜率 α（列/行）：格子级实测误差在 α≈1.0-1.9 最平", alpha=a)
    # 20-27：高低区分界
    for rs in (4.5, 6.5, 5.5, 3.5, 7.5, 5.0, 6.0, 5.5):
        add(f"row_split={rs}", "球行高低分界：决定何时用领先、何时退回跟列", row_split=rs)
    # 28-35：死区
    for dz in (0.25, 0.6, 0.4, 0.9, 0.2, 0.55, 0.75, 0.4):
        add(f"dz={dz}", "死区半宽：太窄会左右抖、太宽会跟不动", dz=dz)
    # 36-39：领先常数
    for c0 in (-1.0, 1.0, 0.0, -2.0):
        add(f"lead_const={c0}", "领先量的常数附加：补偿球速与 9.5 行口径的偏差", lead_const=c0)
    # 40-43：方向判别斜率
    for kg in (3.0, 12.0, 6.0, 9.0):
        add(f"K_g={kg}", "方向判别斜率：越小越容易在亚格子速度下判不出方向", K_g=kg)
    # 44-47：镜像族 / 越界余量
    if has_folds:
        for fo in (False, True):
            add(f"folds={fo}", "镜像族（撞墙折返落点）是否救回边沿球", use_folds=fo)
        add("over_off", "关掉越界选通（镜像族与直飞族同时开，读数互相抵消）", use_over=False)
        add("over_on", "恢复越界选通", use_over=True)
    else:
        for mg in (-1.0, 1.0, 0.0, 0.0):
            add(f"fold_margin={mg}", "本档没有镜像族，改扫越界余量（空操作对照）", fold_margin=mg)
    # 48-50：结构性收尾
    add("noop_bias2", "NOOP 偏置：控制左右抖动/动作过密", noop_bias=2.0)
    add("K_c=3", "合取斜率（读数陡度/软硬）", K_c=3.0)
    add("k_s=16", "阈值软化更陡：死区边界更硬", k_s=16.0)
    return P[:50]


# ---------------------------------------------------------------- 评测
def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def evaluate(net, enc_mod, episodes=200, sticky=0.1, verbose=False):
    t0 = time.time()
    env = gym.make("ALE/Breakout-v5", frameskip=4, repeat_action_probability=float(sticky))
    env = gym.wrappers.TimeLimit(env, max_episode_steps=MAX_STEPS)
    n_actions = env.action_space.n
    seeds = list(SEEDS)
    per_seed = max(1, episodes // len(seeds))
    rng = np.random.default_rng(20261122)

    scores, lengths, fire_counts = [], [], []
    act_count = np.zeros(4, dtype=np.int64)
    pos_count = {"left": np.zeros(4, dtype=np.int64), "aligned": np.zeros(4, dtype=np.int64),
                 "right": np.zeros(4, dtype=np.int64)}
    drop_bins = np.zeros(10, dtype=np.int64)
    n_drop = 0
    unserved_steps = 0
    unserved_ep = 0
    stuck_ep = 0
    glued_ep = 0
    steps_total = 0
    n_fire_unserved = 0

    W1, b1, W2, b2, W3, b3 = (net["w1"], net["b1"], net["w2"], net["b2"],
                              net["w3"], net["b3"])

    for k in range(len(seeds)):
        s = int(seeds[k])
        for _i in range(per_seed):
            obs, info = env.reset(seed=s)
            enc = enc_mod.AtariEncoder()
            enc.reset()
            total, steps, done = 0.0, 0, False
            fire_n = 0
            row9 = 0
            ep_unserved = 0
            prev_ram_present = False
            prev_ram_col = -1
            _ram0 = np.asarray(env.unwrapped.ale.getRAM())
            ram_in_play = bool(8 <= int(_ram0[101]) <= 179)
            if ram_in_play:
                prev_ram_present, prev_ram_col = True, int(_ram0[99]) - 49
            while not done:
                x6 = enc.encode(obs)                 # (10,10,6)，同时更新轨迹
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
                p = softmax(W3 @ h2 + b3)
                a = int(rng.choice(n_actions, p=p))
                act_count[a] += 1
                if ball_any:
                    pos_count[rel][a] += 1
                if a == 1:
                    fire_n += 1
                    if not ball_any:
                        n_fire_unserved += 1
                # 掉球位置在 env.step 之后用 RAM 判（见下）
                obs, r, term, trunc, info = env.step(a)
                total += float(r)
                steps += 1
                steps_total += 1
                # 本 step 之后的 RAM 球状态；先判「刚掉出底边」，再更新记录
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
            fire_counts.append(fire_n)
            if ep_unserved > 0:
                unserved_ep += 1
            if steps > 100 and fire_n == 0:
                stuck_ep += 1
            if steps > 100 and row9 > 0.9 * steps:
                glued_ep += 1
            if verbose:
                print(f"  [{episodes} eps] {len(scores)} mean={np.mean(scores):.4f} "
                      f"t={time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    env.close()

    sc = np.asarray(scores, dtype=np.float64)
    ln = np.asarray(lengths, dtype=np.int64)
    sd = float(sc.std(ddof=1)) if sc.size > 1 else 0.0
    se = sd / np.sqrt(max(1, sc.size))
    tot_act = int(act_count.sum())
    return dict(
        episodes=int(sc.size), mean=float(sc.mean()), std=sd, se=se,
        ci95=[float(sc.mean() - Z95 * se), float(sc.mean() + Z95 * se)],
        median=float(np.median(sc)), min=float(sc.min()), max=float(sc.max()),
        nonzero=int((sc > 0).sum()),
        steps_median=float(np.median(ln)), steps_max=int(ln.max()), steps_mean=float(ln.mean()),
        action_freq={n: float(act_count[i] / max(1, tot_act))
                     for i, n in enumerate(("NOOP", "FIRE", "RIGHT", "LEFT"))},
        action_freq_by_pos={kk: {n: float(v[i] / max(1, v.sum()))
                                 for i, n in enumerate(("NOOP", "FIRE", "RIGHT", "LEFT"))}
                            for kk, v in pos_count.items()},
        drop_bins=[int(v) for v in drop_bins], drops=n_drop,
        unserved_steps=int(unserved_steps), unserved_episodes=int(unserved_ep),
        fire_when_unserved=int(n_fire_unserved),
        stuck_episodes=int(stuck_ep), glued_episodes=int(glued_ep),
        wall_seconds=float(time.time() - t0), steps_total=int(steps_total),
        scores=[float(v) for v in sc],
    )


# ---------------------------------------------------------------- 诊断
def diagnose(st, prev_st, params):
    """由六项实测指标生成一句中文诊断（规则式，不含主观猜测）。"""
    tags = []
    if st["unserved_episodes"] > 0 and st["fire_when_unserved"] == 0:
        tags.append("有未发球局但一次 FIRE 都没按 → 发球分支失效")
    if st["stuck_episodes"] > 0:
        tags.append(f'{st["stuck_episodes"]} 局步数>100 却从未按 FIRE（卡未发球态）')
    if st["glued_episodes"] > 0:
        tags.append(f'{st["glued_episodes"]} 局球 90% 以上时间黏在挡板行')
    if st["drops"] > 0:
        b = np.asarray(st["drop_bins"], dtype=float)
        edge = (b[0] + b[1] + b[8] + b[9]) / max(1.0, b.sum())
        mid = (b[3] + b[4] + b[5] + b[6]) / max(1.0, b.sum())
        if edge > 0.6:
            tags.append(f"掉球 {edge:.0%} 落在两端档（0/1/8/9 列）→ 撞墙折返点判错或死区过窄")
        elif mid > 0.5:
            tags.append(f"掉球 {mid:.0%} 落在中间四档 → 领先量算错（α 或高低区分界）")
        else:
            tags.append(f"掉球散布（两端 {edge:.0%}、中间 {mid:.0%}）→ 落点预测误差主导")
    af = st["action_freq"]
    if af["LEFT"] + af["RIGHT"] > 0.85:
        tags.append(f'左右动作占 {af["LEFT"] + af["RIGHT"]:.0%}（死区太窄 → 抖动）')
    elif af["NOOP"] + af["FIRE"] > 0.95:
        tags.append("几乎不动（死区太宽或族全被闸门关掉）")
    al = st["action_freq_by_pos"].get("aligned")
    if al and al["LEFT"] + al["RIGHT"] > 0.5:
        tags.append(f'球与挡板对齐时仍有 {al["LEFT"] + al["RIGHT"]:.0%} 左右动作 → 方向不可观测帧在乱动')
    if not tags:
        tags.append("六项指标未见明显故障特征")
    return "；".join(tags)


# ---------------------------------------------------------------- 主循环
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--sticky", type=float, default=0.1)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--enc", default="/data2/atari_work/code/atari_encode.py")
    ap.add_argument("--init", default=None, help="JSON：起始参数覆盖（例如 {\"track_always\": false}）")
    ap.add_argument("--tag", default="", help="输出文件名后缀（分两段跑同一档时用）")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    spec = importlib.util.spec_from_file_location("atari_encode", a.enc)
    enc_mod = importlib.util.module_from_spec(spec)
    sys.modules["atari_encode"] = enc_mod
    spec.loader.exec_module(enc_mod)

    plan = build_plan(a.width)
    params = dict(AB.P0)
    if a.init:
        params.update(json.loads(a.init))
    tag = a.tag
    rounds_path = os.path.join(a.outdir, f"atari_A_w{a.width}{tag}_rounds.json")
    recs = []

    # 初值：只建权重不跑局，记一条 r0 的合成自检
    net, meta = AB.build(a.width, params)
    chk = AB.synth_check(net, meta, params)
    print(f"[w{a.width}] 初值参数量 {AB.n_params(net)}，合成一致率 {chk['agree_all']:.4f}",
          flush=True)

    before = None
    t_all = time.time()
    for k in range(1, a.rounds + 1):
        cand = plan[k - 1]
        trial = dict(params)
        trial.update(cand["set"])
        net, meta = AB.build(a.width, trial)
        npz = os.path.join(a.outdir, f"atari_A_w{a.width}{tag}_r{k}.npz")
        np.savez(npz, **net)
        st = evaluate(net, enc_mod, episodes=a.episodes, sticky=a.sticky)
        after = st["mean"]
        if before is None:
            band = Z95 * st["se"]
            accepted = True
        else:
            band = Z95 * float(np.hypot(st["se"], before_st["se"]))
            accepted = bool(after - before > band)
        diag = diagnose(st, before_st if before is not None else None, trial)
        if accepted:
            change = f'{cand["name"]}：接受（{before if before is not None else "—"} → {after:.4f}）'
            params = trial
        else:
            change = (f'{cand["name"]}：回滚（{before:.4f} → {after:.4f}，差值小于噪声带 '
                      f'{band:.4f}）')
        rec = dict(round=k, sticky=float(a.sticky), candidate=cand["name"], why=cand["why"],
                   params_tried=trial,
                   before=None if before is None else round(before, 4),
                   after=round(after, 4),
                   noise_band_before=round(Z95 * before_st["se"], 4) if before is not None else None,
                   noise_band_after=round(Z95 * st["se"], 4),
                   band_diff=round(band, 4),
                   separable=bool(before is not None and abs(after - before) > band),
                   accepted=accepted, change=change, diagnosis=diag,
                   stats={kk: vv for kk, vv in st.items()},
                   wall_seconds=round(time.time() - t_all, 1))
        recs.append(rec)
        with open(rounds_path, "w", encoding="utf-8") as f:
            json.dump(dict(width=a.width, sticky=a.sticky, episodes=a.episodes,
                           seeds=list(SEEDS), protocol="见模块 docstring：与 atari_eval.py 一致",
                           final_params=params, rounds=recs,
                           synth_init=chk), f, ensure_ascii=False, indent=1)
        print(f"[w{a.width} r{k:02d}] 候选 {cand['name']:16s} before={rec['before']} "
              f"after={rec['after']:.4f} band={rec['band_diff']:.4f} "
              f"{'接受' if accepted else '回滚'} | {diag}", flush=True)
        before = after
        before_st = st

    # 最终权重（被接受的最后一个参数组合）
    net, meta = AB.build(a.width, params)
    np.savez(os.path.join(a.outdir, f"atari_A_w{a.width}{tag}.npz"), **net)
    with open(rounds_path, "w", encoding="utf-8") as f:
        json.dump(dict(width=a.width, sticky=a.sticky, episodes=a.episodes, seeds=list(SEEDS),
                       final_params=params, rounds=recs, synth_init=chk), f,
                  ensure_ascii=False, indent=1)
    print(f"[w{a.width}] 完成 {a.rounds} 轮，最终均值 {before:.4f}；权重已写 "
          f"atari_A_w{a.width}{tag}.npz", flush=True)


if __name__ == "__main__":
    main()

