#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2 四档 50 轮执行器：每轮 = 建权重 → 200 局评测 → 六项反馈 → 诊断 → 一处改动 → 落盘。

评测口径（与 code/atari_eval.py 一致，只是把 200 局切成 workers 份并行）
----------------------------------------------------------------------
frameskip=4、TimeLimit(10000)、sticky=repeat_action_probability、200 局 = 5 组 × 40 局、
第 k 组 env.reset(seed=1000+k)、动作从 softmax 概率采样。并行时第 i 份用 reset 种子
SEEDS[i % 5]、组内 rng = default_rng(20261122 + i)，与串行版的差别只在于动作抽样随机数流被
切成多段（A 路实测同权重的均值漂移 ±3 分）。**交付分数一律由未改动的 code/atari_eval.py
以 1,000 局给出**，这里的 200 局只用于轮内同口径比较。

六项反馈（与 A 路逐项相同）
------------------------
1. 平均得分、标准差、95% CI
2. 步数分布：中位数、最长、平均
3. 四个动作频率
4. 球在挡板左/对齐/右时的动作分布
5. 掉球位置分布（球掉出底边时的 x，按 10 档网格列）
6. 是否卡在未发球态：步数 > 100 但一次 FIRE 都没按的局数；球一直黏在挡板上的局数

每轮决策
--------
噪声带 = 1.96·√(se_before² + se_after²)，每轮由该轮实测 sd 现场估计（不用固定值）；
after − before > band 才接受，否则回滚。before 是**上一轮实测值**（可能是被回滚的试验），
与 A 路口径一致。

用法（远端）
    /data2/envs/atari/bin/python atari_v2_round.py --width 32 --rounds 50 --episodes 200 \
        --sticky 0.1 --workers 5 --outdir /data2/atari_work/v2/out
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time

import ale_py
import gymnasium as gym
import numpy as np

import atari_v2_build as VB

gym.register_envs(ale_py)

Z95 = 1.959963984540054
SEEDS = (1000, 1001, 1002, 1003, 1004)
MAX_STEPS = 10000
_G = {}


# ------------------------------------------------------------------ 计划表
def build_plan_legacy():
    """50 个候选改动（每轮一处）：先放 A 路 50 轮已证明有效的收益项，再扫 v2 专用参数。

    顺序理由：A 路 w32 续跑（第 51–100 轮）唯一被接受的结构改动是 C_out=12（约 +9 分），
    所以 v2 把它放在第 2 轮先吃到；K_g（A 路定稿 3.0）与 w_track/dz/lead_const 次之；
    v2 专用的 alpha_scale / row_to_contact / 速度类别数放在中段（这些是像素级反射独有的）；
    结构性交易（放弃折返族换类别）与数值细节（K_c / k_s / K_off）收尾。
    """
    P = []

    def add(name, why, K=None, **kv):
        P.append(dict(name=name, why=why, set=kv, K=K))

    # 1-6：基线与 A 路已证明的收益项
    add("lead_on", "第 1 轮是恒等探测（不改参数），把本档 200 局基线钉在同口径上", use_lead=True)
    add("C_out=12", "A 路第 51–100 轮唯一被接受的改动（60.165→69.21，10 份并行口径）：读数更硬",
        C_out=12.0)
    add("C_out=16", "再往硬里推一档：看是否还有余量", C_out=16.0)
    add("C_out=8", "读数斜率回到 P0 的 8（对照）", C_out=8.0)
    add("lead_off", "诊断探针：关掉领先/折返族 = 纯跟列基线（看像素速度到底贡献多少）",
        use_lead=False)
    add("lead_on", "恢复领先/折返族（落点式 = 像素级反射）", use_lead=True)
    # 7-10：方向/类别判别斜率
    add("K_g=3.0", "A 路定稿斜率 3.0（v2 的方向是饱和离散量，按理不需要这么软，实测见分晓）", K_g=3.0)
    add("K_g=2.0", "更软：闸门阈值附近更容易半开", K_g=2.0)
    add("K_g=4.0", "更陡", K_g=4.0)
    add("K_g=6.0", "回到 P0 的 6.0（硬合取精确）", K_g=6.0)
    # 11-20：跟列/领先权重与死区
    add("w_track=0.6", "跟列族降权：让领先/折返更强势", w_track=0.6)
    add("w_track=0.5", "跟列权重 0.5", w_track=0.5)
    add("w_track=0.9", "跟列权重 0.9", w_track=0.9)
    add("w_track=1.0", "跟列与领先等权", w_track=1.0)
    add("w_track=0.75", "回到 A 路定稿比值 0.75:1.0", w_track=0.75)
    add("dz=0.6", "死区 0.6：更积极跟落点", dz=0.6)
    add("dz=0.9", "死区放宽：抑制左右抖动", dz=0.9)
    add("dz=0.4", "死区 0.4：更积极", dz=0.4)
    add("dz=0.65", "死区 0.65", dz=0.65)
    add("dz=0.75", "死区回到 A 路定稿 0.75", dz=0.75)
    # 21-24：高低区分界
    add("row_split=4.5", "低区分界下移：低区更宽，折返族用得更早", row_split=4.5)
    add("row_split=6.5", "低区分界上移：低区更窄", row_split=6.5)
    add("row_split=5.0", "低区分界 5.0", row_split=5.0)
    add("row_split=5.5", "回到 P0 的 5.5", row_split=5.5)
    # 25-30：v2 专用的触板行口径与斜率换算
    add("r2c=9.5", "触板行口径回到 A 路的 9.5（球行按整格算）", row_to_contact=9.5)
    add("r2c=9.2", "触板行口径 9.2（折中）", row_to_contact=9.2)
    add("r2c=8.944", "回到球格中心值 8.9444", row_to_contact=8.9444)
    add("alpha_scale=1.15", "斜率换算系数下调：领先量更保守", alpha_scale=1.15)
    add("alpha_scale=1.35", "斜率换算系数上调：领先量更激进", alpha_scale=1.35)
    add("alpha_scale=1.25", "回到几何值 1.25（18 px/行 ÷ 14.4 px/列）", alpha_scale=1.25)
    # 31-34：领先常数
    add("lead_const=+0.5", "领先常数 +0.5 列（补偿球格中心与挡板格心的偏移）", lead_const=0.5)
    add("lead_const=-0.5", "领先常数 −0.5 列", lead_const=-0.5)
    add("lead_const=+1.0", "领先常数 +1.0（A 路 w32 第 37 轮曾接受）", lead_const=1.0)
    add("lead_const=0", "回到 P0 的 0", lead_const=0.0)
    # 35-42：容量交易（速度类别数 vs 折返族）
    add("K+1", "多买一个速度类别（装不下则跳过）", K=+1)
    add("K-1", "少买一个速度类别（32 档装不下则跳过）", K=-1)
    add("nofold_K+2", "结构性交易：放弃 3 组折返族（每类省 8 单元）换 2 个速度类别",
        K=+2, use_folds=False)
    add("nofold_K+1", "只换 1 个类别（折返族全关）", K=+1, use_folds=False)
    add("use_folds=False", "只关折返族（类别数不变）：看折返族本身值多少", use_folds=False)
    add("use_folds=True", "恢复折返族", use_folds=True)
    add("fold_phase=False", "折返族去掉 DESC 闸门（接球帧也用折返落点）", fold_phase=False)
    add("fold_phase=True", "恢复折返族 DESC 闸门", fold_phase=True)
    # 43-50：越界选通与数值细节
    add("fold_margin=-0.5", "越界选通提前 0.5 列触发", fold_margin=-0.5)
    add("fold_margin=+0.5", "越界选通推后 0.5 列", fold_margin=0.5)
    add("K_r=4.0", "越界选通更软：边界附近过渡更平缓", K_r=4.0)
    add("K_r=10.0", "越界选通更陡：只在线真正越界时开折返族", K_r=10.0)
    add("K_c=4.0", "合取斜率变软", K_c=4.0)
    add("K_c=10.0", "合取斜率变陡", K_c=10.0)
    add("k_s=24", "族阈值软化更陡：死区边界更硬", k_s=24.0)
    add("K_off=100", "选通惩罚降到 100（仍 > K_c·max|Σh1|）", K_off=100.0)
    return P[:50]

def build_plan():
    """候选改动表改为独立文件（顺序按实测收益排序，说明见 atari_v2_plan.py）。"""
    from atari_v2_plan import build_plan as _plan
    return _plan()


# ------------------------------------------------------------------ 评测（并行）
def _init_worker(net, enc_mod):
    _G["net"] = net
    _G["enc"] = enc_mod


def _softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def _run_group(seed, n_ep, sticky, rng_seed):
    net, enc_mod = _G["net"], _G["enc"]
    env = gym.make("ALE/Breakout-v5", frameskip=4, repeat_action_probability=float(sticky))
    env = gym.wrappers.TimeLimit(env, max_episode_steps=MAX_STEPS)
    n_actions = env.action_space.n
    rng = np.random.default_rng(int(rng_seed))
    W1, b1, W2, b2, W3, b3 = (net["w1"], net["b1"], net["w2"], net["b2"],
                              net["w3"], net["b3"])
    scores, lengths = [], []
    act_count = np.zeros(4, dtype=np.int64)
    pos_count = {k: np.zeros(4, dtype=np.int64) for k in ("left", "aligned", "right")}
    drop_bins = np.zeros(10, dtype=np.int64)
    n_drop = 0
    unserved_steps = unserved_ep = stuck_ep = glued_ep = 0
    steps_total = n_fire_unserved = 0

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
            x8 = enc.encode(obs)
            ball_any = bool(x8[:, :, 1].sum() > 0.5)
            if ball_any:
                r_, c_ = np.unravel_index(int(np.argmax(x8[:, :, 1])), (10, 10))
                pad_c = int(round(float(x8[0, 0, 4]) * 9.0))
                rel = "left" if c_ < pad_c else ("aligned" if c_ == pad_c else "right")
                if int(r_) >= 9:
                    row9 += 1
            else:
                ep_unserved += 1
                unserved_steps += 1
            x = x8.reshape(-1).astype(np.float64)
            h1 = np.tanh(W1 @ x + b1)
            h2 = np.tanh(W2 @ h1 + b2)
            p = _softmax(W3 @ h2 + b3)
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
    return dict(scores=scores, lengths=lengths, act_count=act_count, pos_count=pos_count,
                drop_bins=drop_bins, drops=n_drop, unserved_steps=unserved_steps,
                unserved_episodes=unserved_ep, fire_when_unserved=n_fire_unserved,
                stuck_episodes=stuck_ep, glued_episodes=glued_ep, steps_total=steps_total)


def evaluate_parallel(net, enc_mod, episodes=200, sticky=0.1, workers=5):
    t0 = time.time()
    seeds = list(SEEDS)
    workers = max(1, int(workers))
    if workers <= 1:
        per_chunk, n_chunks = max(1, episodes // len(seeds)), len(seeds)
        _init_worker(net, enc_mod)
        groups = [_run_group(s, per_chunk, sticky, 20261122 + k) for k, s in enumerate(seeds)]
    else:
        per_chunk = max(1, episodes // workers)
        n_chunks = max(1, episodes // per_chunk)
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=n_chunks, initializer=_init_worker,
                      initargs=(net, enc_mod)) as pool:
            groups = pool.starmap(_run_group,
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
    return dict(episodes=int(scores.size), mean=float(scores.mean()), std=sd, se=se,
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
                drop_bins=[int(v) for v in drops], drops=int(sum(g["drops"] for g in groups)),
                unserved_steps=int(sum(g["unserved_steps"] for g in groups)),
                unserved_episodes=int(sum(g["unserved_episodes"] for g in groups)),
                fire_when_unserved=int(sum(g["fire_when_unserved"] for g in groups)),
                stuck_episodes=int(sum(g["stuck_episodes"] for g in groups)),
                glued_episodes=int(sum(g["glued_episodes"] for g in groups)),
                wall_seconds=float(time.time() - t0),
                steps_total=int(sum(g["steps_total"] for g in groups)),
                scores=[float(v) for v in scores], workers=int(n_chunks),
                per_chunk=int(per_chunk),
                rng="第 i 份：reset 种子 SEEDS[i % 5]，rng=default_rng(20261122 + i)")


def diagnose(st):
    """由六项实测指标生成一句中文诊断（规则式，与 A 路同一套判据）。"""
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
            tags.append(f"掉球 {edge:.0%} 落在两端档 → 折返点判错或死区过窄")
        elif mid > 0.5:
            tags.append(f"掉球 {mid:.0%} 落在中间四档 → 领先量算错（斜率/触板行口径）")
        else:
            tags.append(f"掉球散布（两端 {edge:.0%}、中间 {mid:.0%}）→ 落点预测误差主导")
    af = st["action_freq"]
    if af["LEFT"] + af["RIGHT"] > 0.85:
        tags.append(f'左右动作占 {af["LEFT"] + af["RIGHT"]:.0%}（死区太窄 → 抖动）')
    elif af["NOOP"] + af["FIRE"] > 0.95:
        tags.append("几乎不动（死区太宽或族全被闸门关掉）")
    al = st["action_freq_by_pos"].get("aligned")
    if al and (al["LEFT"] + al["RIGHT"]) > 0.5:
        tags.append(f'球与挡板对齐时仍有 {al["LEFT"] + al["RIGHT"]:.0%} 左右动作')
    if not tags:
        tags.append("六项指标未见明显故障特征")
    return "；".join(tags)


# ------------------------------------------------------------------ 主循环
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--sticky", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--enc", default="/data2/atari_work/code/atari_encode_v2.py")
    ap.add_argument("--classes", required=True,
                    help='"6,4;4,6;5,4;5,6" 全表（按实测分布降序）；本档买前 WIDTH_CLASSES[H] 个')
    ap.add_argument("--init", default=None, help="JSON：起始参数覆盖")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    spec = importlib.util.spec_from_file_location("atari_encode_v2", a.enc)
    enc_mod = importlib.util.module_from_spec(spec)
    sys.modules["atari_encode_v2"] = enc_mod
    spec.loader.exec_module(enc_mod)

    H = int(a.width)
    all_cls = [tuple(int(v) for v in part.split(",")) for part in a.classes.split(";")]
    K0 = VB.WIDTH_CLASSES[H]
    params = dict(VB.P0)
    if a.init:
        params.update(json.loads(a.init))

    def build(K):
        K = max(1, int(K))
        return VB.build(all_cls[:K], params, H=H)

    plan = build_plan()
    rounds_path = os.path.join(a.outdir, f"atari_v2_w{H}_rounds.json")
    recs, t_all = [], time.time()

    K = K0

    def build_trial(K_use, trial):
        return VB.build(all_cls[:max(1, K_use)], trial, H=H)

    net, meta = VB.build(all_cls[:K], params, H=H)
    chk0 = VB.synth_check(net, meta, params)
    print(f"[w{H}] 初值 K={K} 参数量 {VB.n_params(net):,}｜h1 {meta['n_units_used']}/{H}"
          f"｜h2 {meta['n_h2_used']}/{H}｜合成一致率 {chk0['agree_all']:.4f}", flush=True)

    before, before_st = None, None
    for k in range(1, a.rounds + 1):
        cand = plan[k - 1]
        trial = dict(params)
        trial.update(cand["set"])
        K_try = K + (cand["K"] or 0) if cand["K"] else K
        try:
            net_t, meta_t = build_trial(K_try, trial)
        except ValueError as exc:
            rec = dict(round=k, candidate=cand["name"], why=cand["why"], params_tried=trial,
                       K=int(K_try), rejected_reason=f"容量不足：{exc}",
                       accepted=False, change=f'{cand["name"]}：跳过（容量不足）',
                       before=None if before is None else round(before, 4), after=None,
                       band_diff=None, separable=False, diagnosis="容量不足，未运行",
                       synth_agree=None, n_h1=None, n_h2=None, stats=None,
                       wall_seconds=round(time.time() - t_all, 1))
            recs.append(rec)
            print(f"[w{H} r{k:02d}] {cand['name']:18s} 跳过（容量不足）", flush=True)
            with open(rounds_path, "w", encoding="utf-8") as f:
                json.dump(dict(width=H, sticky=a.sticky, episodes=a.episodes,
                               seeds=list(SEEDS), classes=all_cls, final_K=K,
                               final_params=params, rounds=recs, synth_init=chk0),
                          f, ensure_ascii=False, indent=1)
            continue

        st = evaluate_parallel(net_t, enc_mod, episodes=a.episodes, sticky=a.sticky,
                               workers=a.workers)
        after = st["mean"]
        if before is None:
            band = Z95 * st["se"]
            accepted = True
        else:
            band = Z95 * float(np.hypot(st["se"], before_st["se"]))
            accepted = bool(after - before > band)
        diag = diagnose(st)
        chk = VB.synth_check(net_t, meta_t, trial)
        if accepted:
            change = (f'{cand["name"]}：接受（{before if before is None else round(before, 4)} → '
                      f'{after:.4f}，超过噪声带 {band:.4f}）')
            params, K = trial, K_try
        else:
            change = (f'{cand["name"]}：回滚（{before:.4f} → {after:.4f}，差值小于噪声带 '
                      f'{band:.4f}）')
        rec = dict(round=k, sticky=float(a.sticky), candidate=cand["name"], why=cand["why"],
                   params_tried=trial, K=int(K_try),
                   before=None if before is None else round(before, 4),
                   after=round(after, 4),
                   noise_band_before=round(Z95 * before_st["se"], 4) if before is not None else None,
                   noise_band_after=round(Z95 * st["se"], 4),
                   band_diff=round(float(band), 4),
                   separable=bool(before is not None and abs(after - before) > band),
                   accepted=bool(accepted), change=change, diagnosis=diag,
                   n_h1=int(meta_t["n_units_used"]), n_h2=int(meta_t["n_h2_used"]),
                   classes=[list(c) for c in meta_t["classes"]],
                   synth_agree=round(float(chk["agree_all"]), 4),
                   stats={kk: vv for kk, vv in st.items()},
                   wall_seconds=round(time.time() - t_all, 1))
        recs.append(rec)
        with open(rounds_path, "w", encoding="utf-8") as f:
            json.dump(dict(width=H, sticky=a.sticky, episodes=a.episodes, seeds=list(SEEDS),
                           classes=all_cls,
                           protocol=("200 局 = 5 组 × 40 局（seed 1000–1004），frameskip=4，"
                                     "TimeLimit(10000)，softmax 采样；并行 workers 份，"
                                     "组内 rng=default_rng(20261122+i)；交付分数由未改动的 "
                                     "code/atari_eval.py 以 1,000 局给出"),
                           final_K=K, final_params=params, rounds=recs, synth_init=chk0),
                      f, ensure_ascii=False, indent=1)
        print(f"[w{H} r{k:02d}] {cand['name']:18s} K={K_try} before={rec['before']} "
              f"after={rec['after']:.4f} band={rec['band_diff']:.4f} "
              f"{'接受' if accepted else '回滚'} | h1={rec['n_h1']} h2={rec['n_h2']} "
              f"| {diag}", flush=True)
        if accepted or before is None:
            before, before_st = after, st

    net, meta = VB.build(all_cls[:K], params, H=H)
    np.savez(os.path.join(a.outdir, f"atari_v2_w{H}.npz"), **net)
    with open(rounds_path, "w", encoding="utf-8") as f:
        json.dump(dict(width=H, sticky=a.sticky, episodes=a.episodes, seeds=list(SEEDS),
                       classes=all_cls, final_K=K, final_params=params, rounds=recs,
                       synth_init=chk0), f, ensure_ascii=False, indent=1)
    print(f"[w{H}] 完成 {a.rounds} 轮，最终 200 局均值 {before:.4f}；权重已写 "
          f"atari_v2_w{H}.npz", flush=True)


if __name__ == "__main__":
    main()
