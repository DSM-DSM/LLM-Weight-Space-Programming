#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""瞄准族 50 轮前向调优执行器（10 份 × 20 局并行）。

与 A+ 的 50/100 轮同一套决策口径
--------------------------------
每轮 200 局（5 个 reset 种子 1000–1004 循环、每份 20 局、第 i 份 rng=default_rng(20261122+i)、
frameskip=4、TimeLimit(10000)、sticky=0.1、softmax 采样）。噪声带现场估计：
    band = 1.96·sqrt(se_before² + se_after²)，after − before > band 才接受，否则回滚。

九项反馈（六项沿用 A+ 口径 + 三项瞄准专用）
    1–6 均分/标准差/CI、步数分布、四动作频率、左中右位置动作分布、掉球位置十档、未发球态
    7 每列残砖清除分布（砖块通道 ch2 的列质量下降 → 哪一列被打掉）
    8 每次接球的偏心量（像素/列）与本次接球后是否得分的关系
    9 接球成功率（接住 vs 掉球）随偏心量 |δ| 的分布，用于画「成功率随 δ 衰减」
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

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, os.pardir, "route_a"))   # A 路构造器在 code/route_a/
sys.path.insert(0, _HERE)
import atari_aim_build as A2          # noqa: E402
import atari_A_build as AB            # noqa: E402

Z95 = 1.959963984540054
SEEDS = (1000, 1001, 1002, 1003, 1004)
MAX_STEPS = 10000
N_ROW = N_COL = 10
C_V2 = 8
_G = {}


def cell_ch(x, ch):
    """从 800 维展平里取某一通道的 (10,10) 平面。"""
    return x.reshape(N_ROW, N_COL, C_V2)[:, :, ch]


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def _init_worker(net, enc_mod, sticky):
    _G["net"] = net
    _G["enc"] = enc_mod
    _G["sticky"] = float(sticky)


def _run_shard(seed, n_ep, rng_seed):
    import ale_py
    import gymnasium as gym
    gym.register_envs(ale_py)
    net, enc_mod = _G["net"], _G["enc"]
    env = gym.make("ALE/Breakout-v5", frameskip=4, repeat_action_probability=float(_G["sticky"]))
    env = gym.wrappers.TimeLimit(env, max_episode_steps=MAX_STEPS)
    n_actions = env.action_space.n
    rng = np.random.default_rng(int(rng_seed))
    W1, b1, W2, b2, W3, b3 = (np.asarray(net[k], dtype=np.float64)
                              for k in ("w1", "b1", "w2", "b2", "w3", "b3"))
    scores, lengths = [], []
    act_count = np.zeros(4, dtype=np.int64)
    pos_count = {k: np.zeros(4, dtype=np.int64) for k in ("left", "aligned", "right")}
    drop_bins = np.zeros(10, dtype=np.int64)
    col_clear = np.zeros(10, dtype=np.int64)
    offsets = []          # 每次接球的偏心（列，正 = 球在挡板右侧）
    skews = []            # 每次接球时的残砖列密度重心 g（正 = 右侧更密）
    bounce_after_score = []   # 接球后 30 步内是否得分
    n_bounce = 0
    n_drop = 0
    unserved_steps = unserved_ep = stuck_ep = glued_ep = steps_total = 0
    n_fire_unserved = 0
    for _i in range(int(n_ep)):
        obs, info = env.reset(seed=int(seed))
        enc = enc_mod.AtariEncoder()
        enc.reset()
        total, steps, done = 0.0, 0, False
        fire_n = row9 = ep_unserved = 0
        prev_vy = None
        prev_ball_y = None
        prev_mass = None
        prev_colmass = None
        pending_bounce = None
        prev_ram_present, prev_ram_col = False, -1
        ram0 = np.asarray(env.unwrapped.ale.getRAM())
        if bool(8 <= int(ram0[101]) <= 179):
            prev_ram_present, prev_ram_col = True, int(ram0[99]) - 49
        while not done:
            x = enc.flatten(obs)
            ball = cell_ch(x, 1)
            pad = cell_ch(x, 0)
            bricks = cell_ch(x, 2)
            mass = float(bricks.sum())
            colmass = bricks.sum(axis=0)
            bsum = float(ball.sum())
            ball_any = bool(bsum > 0.5)
            if ball_any:
                r_, c_ = np.unravel_index(int(np.argmax(ball)), (N_ROW, N_COL))
                pcol = int(np.argmax(pad.sum(axis=0))) if pad.sum() > 0 else -1
                rel = "left" if c_ < pcol else ("aligned" if c_ == pcol else "right")
                if int(r_) >= 9:
                    row9 += 1
            else:
                ep_unserved += 1
                unserved_steps += 1
            # 每列残砖清除：质量下降最大的那一列记 +1
            if prev_colmass is not None and mass < prev_mass - 1e-6:
                d = prev_colmass - colmass
                col_clear[int(np.argmax(d))] += 1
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
            score_before = total
            obs, r, term, trunc, info = env.step(a)
            total += float(r)
            steps += 1
            steps_total += 1
            if pending_bounce is not None:
                pending_bounce[0] += 1 if (total > score_before) else 0
                pending_bounce[1] += 1
                if pending_bounce[1] >= 30:
                    bounce_after_score.append(1.0 if pending_bounce[0] > 0 else 0.0)
                    pending_bounce = None
            ram = np.asarray(env.unwrapped.ale.getRAM())
            y101 = int(ram[101])
            now_in_play = bool(8 <= y101 <= 179)
            # 掉球
            if prev_ram_present and not now_in_play and prev_ram_col >= 0:
                drop_bins[min(9, max(0, int(prev_ram_col * 10 // 144)))] += 1
                n_drop += 1
            # 接球：vy 由正转负且球贴近挡板（RAM 球 y ≥ 150）
            vy = float(enc.vy)
            if (prev_vy is not None and prev_vy > 0.0 and vy < 0.0
                    and prev_ball_y is not None and prev_ball_y >= 150
                    and 8 <= y101 + 4 <= 193):
                pad_left = int(ram[72]) - 47
                ball_x = prev_ball_x if prev_ball_x is not None else (int(ram[99]) - 49)
                off_px = (ball_x + 1.0) - (pad_left + 8.0)
                offsets.append(off_px / 14.4)
                skews.append(float((colmass - colmass.mean()) @ np.arange(N_COL)))
                n_bounce += 1
                if pending_bounce is None:
                    pending_bounce = [0, 0]
            prev_vy = vy
            prev_ball_y = (y101 + 9) if now_in_play else None
            prev_ball_x = (int(ram[99]) - 49) if now_in_play else None
            prev_ram_present = now_in_play
            if now_in_play:
                prev_ram_col = int(ram[99]) - 49
            prev_mass, prev_colmass = mass, colmass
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
                drop_bins=drop_bins, col_clear=col_clear, offsets=offsets, skews=skews,
                bounce_after_score=bounce_after_score, n_bounce=n_bounce, n_drop=n_drop,
                unserved_steps=unserved_steps, unserved_episodes=unserved_ep,
                fire_when_unserved=n_fire_unserved, stuck_episodes=stuck_ep,
                glued_episodes=glued_ep, steps_total=steps_total)


def evaluate(net, enc_mod, episodes=200, sticky=0.1, workers=10):
    t0 = time.time()
    seeds = list(SEEDS)
    per_chunk = max(1, episodes // max(1, workers))
    n_chunks = max(1, episodes // per_chunk)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_chunks, initializer=_init_worker,
                  initargs=(net, enc_mod, sticky)) as pool:
        groups = pool.starmap(_run_shard,
                              [(seeds[i % len(seeds)], per_chunk, 20261122 + i)
                               for i in range(n_chunks)])
    sc = np.array([v for g in groups for v in g["scores"]], dtype=np.float64)
    ln = np.array([v for g in groups for v in g["lengths"]], dtype=np.int64)
    act = sum(g["act_count"] for g in groups)
    pos = {k: sum(g["pos_count"][k] for g in groups) for k in ("left", "aligned", "right")}
    drops = sum(g["drop_bins"] for g in groups)
    colc = sum(g["col_clear"] for g in groups)
    offs = np.array([v for g in groups for v in g["offsets"]], dtype=np.float64)
    sk = np.array([v for g in groups for v in g["skews"]], dtype=np.float64)
    bas = np.array([v for g in groups for v in g["bounce_after_score"]], dtype=np.float64)
    nb = int(sum(g["n_bounce"] for g in groups))
    nd = int(sum(g["n_drop"] for g in groups))
    sd = float(sc.std(ddof=1))
    se = sd / np.sqrt(max(1, sc.size))
    tot_act = int(act.sum())
    off_hist = {}
    if offs.size:
        for lo in (-1.0, -0.75, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 0.75, 1.0):
            pass
        bins = np.linspace(-1.2, 1.2, 13)
        h, edges = np.histogram(offs, bins=bins)
        off_hist = {f"{edges[i]:+.2f}~{edges[i+1]:+.2f}": int(h[i]) for i in range(h.size)}
    return dict(
        episodes=int(sc.size), mean=float(sc.mean()), std=sd, se=se,
        ci95=[float(sc.mean() - Z95 * se), float(sc.mean() + Z95 * se)],
        median=float(np.median(sc)), min=float(sc.min()), max=float(sc.max()),
        nonzero=int((sc > 0).sum()),
        steps_median=float(np.median(ln)), steps_max=int(ln.max()), steps_mean=float(ln.mean()),
        action_freq={n: float(act[i] / max(1, tot_act))
                     for i, n in enumerate(("NOOP", "FIRE", "RIGHT", "LEFT"))},
        action_freq_by_pos={k: {n: float(pos[k][i] / max(1, pos[k].sum()))
                                for i, n in enumerate(("NOOP", "FIRE", "RIGHT", "LEFT"))}
                            for k in pos},
        drop_bins=[int(v) for v in drops], drops=nd,
        unserved_steps=int(sum(g["unserved_steps"] for g in groups)),
        unserved_episodes=int(sum(g["unserved_episodes"] for g in groups)),
        fire_when_unserved=int(sum(g["fire_when_unserved"] for g in groups)),
        stuck_episodes=int(sum(g["stuck_episodes"] for g in groups)),
        glued_episodes=int(sum(g["glued_episodes"] for g in groups)),
        wall_seconds=float(time.time() - t0), steps_total=int(sum(g["steps_total"] for g in groups)),
        scores=[float(v) for v in sc],
        # —— 瞄准专用三项 ——
        col_clear=[int(v) for v in colc],
        col_clear_share=[round(float(v) / max(1, colc.sum()), 4) for v in colc],
        n_bounce=nb, n_drop=nd,
        catch_rate=round(float(nb) / max(1, nb + nd), 4),
        offset_hist=off_hist,
        offset_mean_col=round(float(offs.mean()), 4) if offs.size else None,
        offset_abs_mean_col=round(float(np.abs(offs).mean()), 4) if offs.size else None,
        offset_p_positive=round(float((offs > 0).mean()), 4) if offs.size else None,
        offset_mean_by_skew=(dict(
            skew_right=dict(n=int((sk > 0).sum()),
                            off_mean=round(float(offs[sk > 0].mean()), 4) if (sk > 0).any() else None,
                            p_pos=round(float((offs[sk > 0] > 0).mean()), 4) if (sk > 0).any() else None),
            skew_left=dict(n=int((sk < 0).sum()),
                           off_mean=round(float(offs[sk < 0].mean()), 4) if (sk < 0).any() else None,
                           p_pos=round(float((offs[sk < 0] > 0).mean()), 4) if (sk < 0).any() else None))
            if sk.size else None),
        offset_skew_dot_mean=round(float((offs * np.sign(sk)).mean()), 4) if sk.size else None,
        req_after_bounce=round(float(bas.mean()), 4) if bas.size else None,
        workers=int(n_chunks), per_chunk=int(per_chunk),
        rng="第 i 份：reset 种子 SEEDS[i%5]，rng=default_rng(20261122+i)",
    )


# ------------------------------------------------------------------ 候选计划
def plan():
    """50 轮候选（每轮只改一处）。瞄准接在**跟列族（主导槽位）**上：
    A+ 的 h2 开启率实测跟列族 23–24%、落点领先族仅 0.1–2.5%，所以瞄准只有接在跟列族上才有权限。
    分区/斜率尺度按实测：满砖质量 mass=20.0、|g| 中位 1.24 / p90 3.51。"""
    C = []

    def add(name, why, **kv):
        C.append(dict(name=name, why=why, set=kv))

    add("aim_track_base", "瞄准接跟列族，δ=0.30（< 容差 0.6 的一半 0.3 的边界值）、K_aim=2、低区+下降闸门",
        aim_target="track", aim_delta=0.30)
    add("aim_d0.15", "δ=0.15（保守）", aim_delta=0.15)
    add("aim_d0.50", "δ=0.50（越过容差一半，看掉球代价）", aim_delta=0.50)
    add("aim_d0.75", "δ=0.75（= 死区宽度）", aim_delta=0.75)
    add("aim_d1.00", "δ=1.00", aim_delta=1.00)
    add("aim_d0.10", "δ=0.10", aim_delta=0.10)
    add("aim_sign-1", "反号对照：目标方向整体取反（若正号真的有用，这一项应明显更差）", aim_sign=-1.0)
    add("aim_K1", "K_aim=1（弱不对称也判方向）", K_aim=1.0)
    add("aim_K4", "K_aim=4", K_aim=4.0)
    add("aim_K8", "K_aim=8（只认强不对称）", K_aim=8.0)
    add("aim_nolo", "去掉低区/下降闸门：高区也用瞄准（挡板会提前偏）", aim_track_gate_lo=False)
    add("aim_late", "只在后期（FEW：mass<13）瞄准", aim_late_only=True, aim_bricks_thr=13.0)
    add("aim_rowtop", "残砖权重偏上排 w(r)=(5−r)/5", aim_row_w="top")
    add("aim_wtrack0.6", "跟列族票权 0.6（瞄准族同权）", w_track=0.6)
    add("aim_wtrack0.9", "跟列族票权 0.9", w_track=0.9)
    add("aim_dz0.5", "死区 0.5（瞄准把挡板停在 δ 外，死区可略收）", dz=0.5)
    add("aim_dz0.6", "死区 0.6", dz=0.6)
    add("aim_dz0.9", "死区 0.9", dz=0.9)
    add("aim_alpha1.4", "α=1.4（领先族几何依赖 α）", alpha=1.4)
    add("aim_noop1", "瞄准基底复测（评测确定，检查数值可复现）", __noop__=True)
    add("aim_rs5.0", "高低区分界 5.0", row_split=5.0)
    add("aim_rs6.0", "高低区分界 6.0", row_split=6.0)
    add("aim_lc0.5", "领先常数 +0.5", lead_const=0.5)
    add("aim_lc-0.5", "领先常数 −0.5", lead_const=-0.5)
    add("aim_Kg2", "方向判别 K_g=2", K_g=2.0)
    add("aim_Kg4", "方向判别 K_g=4", K_g=4.0)
    add("aim_d0.30_K1", "δ=0.30 + K_aim=1", aim_delta=0.30, K_aim=1.0)
    add("aim_d0.30_K4", "δ=0.30 + K_aim=4", aim_delta=0.30, K_aim=4.0)
    add("aim_d0.20", "δ=0.20", aim_delta=0.20)
    add("aim_d0.40", "δ=0.40", aim_delta=0.40)
    add("aim_noop2", "瞄准基底复测 2", __noop__=True)
    add("aim_lead_ctl", "接线对照：同一 δ=0.30 但接在落点领先族（旧接线，权限很小）", aim_target="lead")
    add("aim_d0.30_w0.6_dz0.5", "δ=0.30 + 票权 0.6 + 死区 0.5（瞄准更强）", aim_delta=0.30,
        w_track=0.6, dz=0.5)
    add("aim_d0.30_late", "δ=0.30 + 只后期瞄准", aim_delta=0.30, aim_late_only=True, aim_bricks_thr=13.0)
    add("aim_alpha1.7", "α=1.7", alpha=1.7)
    add("aim_wlead0.8", "领先族票权 0.8", w_lead=0.8)
    add("aim_wlead1.2", "领先族票权 1.2", w_lead=1.2)
    add("aim_Kfew6", "分区闸门 K_few=6", K_few=6.0)
    add("aim_noop3", "瞄准基底复测 3", __noop__=True)
    add("aim_d0.6_dz0.6", "δ=0.6 + 死区 0.6", aim_delta=0.6, dz=0.6)
    add("aim_d0.3_rs6_dz0.6", "δ=0.3 + 行界 6.0 + 死区 0.6", aim_delta=0.3, row_split=6.0, dz=0.6)
    add("aim_wover", "关掉越界选通（作对照）", use_over=False)
    add("aim_d0.05", "δ=0.05（几乎为零的瞄准，检查是否退化为 A+）", aim_delta=0.05)
    add("aim_d2.0", "δ=2.0（极端越界，把交换曲线封口）", aim_delta=2.0)
    add("aim_sign-1_d0.5", "反号对照 2：δ=0.5 且方向取反", aim_sign=-1.0, aim_delta=0.5)
    add("aim_off_ctl", "关掉瞄准（回到纯防守，终点对照）", use_aim=False)
    add("aim_track_base2", "瞄准基底复测 4（回检第一轮）", aim_target="track", aim_delta=0.30)
    add("aim_noop4", "瞄准基底复测 5", __noop__=True)
    add("aim_track_base3", "瞄准基底复测 6", __noop__=True)
    add("aim_track_base4", "瞄准基底复测 7", __noop__=True)
    # 每轮都锚定同一份瞄准基底配置，只改一处
    AIM_BASE = dict(use_aim=True, aim_target="track", aim_delta=0.30, K_aim=2.0,
                    aim_track_gate_lo=True)
    for c in C:
        if c["name"].startswith("aim_off_ctl"):
            c["set"]["use_aim"] = False
            continue
        c["set"] = dict(AIM_BASE, **c["set"])
        if "__noop__" in c["set"]:
            c["set"].pop("__noop__")
    return C[:50]


def build(params):
    """按参数装配；aim_delta_r / aim_delta_l 分开时退化到两族各自 δ（简易实现：取平均前先分侧）。"""
    p = dict(params)
    dr = p.pop("aim_delta_r", None)
    dl = p.pop("aim_delta_l", None)
    if dr is not None or dl is not None:
        d = float(p.get("aim_delta", 0.25))
        p["aim_delta"] = (float(dr) if dr is not None else d) if dl is None else float(dr if dr is not None else d)
        p["_aim_dl"] = float(dl) if dl is not None else float(d)
    return A2.build_aim(p), dr, dl


def build_one(params):
    """把 aim_delta_r/aim_delta_l 落实成两个不同的族常数（右侧用 delta_r，左侧用 delta_l）。"""
    p = dict(params)
    if "aim_delta_r" in p or "aim_delta_l" in p:
        d0 = float(p.get("aim_delta", 0.25))
        p["aim_delta"] = float(p.get("aim_delta_r", d0))
        net, meta = A2.build_aim(p)
        # 左侧族（AIM,−1）按 aim_delta_l 重设常数
        dl = float(p.get("aim_delta_l", d0))
        a = float(p["alpha"])
        base = a * 9.5 + p["lead_const"]
        for name, const in (("AIM_LEAD_P_L", base + dl), ("AIM_LEAD_M_L", -base + dl)):
            lo_u, hi_u, f = meta["fam_slot"][name]
            v = f["form"]["vec"] * p["k_s"]
            net["w1"][lo_u, :] = v
            net["w1"][hi_u, :] = v
            net["b1"][lo_u] = p["k_s"] * (const + p["dz"])
            net["b1"][hi_u] = p["k_s"] * (const - p["dz"])
            f["form"]["const"] = const
        p["aim_delta_l"] = dl
        meta["params"] = p
        return net, meta
    return A2.build_aim(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=50)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--sticky", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--encoder", default="/data2/atari_work/code/atari_encode_v2.py")
    ap.add_argument("--base-json", default="/data2/atari_work/aim/atari_aim_base.json")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    spec = importlib.util.spec_from_file_location("atari_encode_v2", a.encoder)
    enc_mod = importlib.util.module_from_spec(spec)
    sys.modules["atari_encode_v2"] = enc_mod
    spec.loader.exec_module(enc_mod)

    base = json.load(open(a.base_json, encoding="utf-8"))
    params = dict(base["final_params"])
    params.setdefault("use_aim", False)
    params["K_r_mult"] = float(params.get("K_r_mult", 2.0))
    params["fold_phase"] = bool(params.get("fold_phase", True))

    # 起点自洽：aim 关时装配出的 800 维权重必须与 Step 1 的移植产物逐数组相同
    net0, meta0 = build_one(params)
    ref = np.load(base["base_npz"])
    same = {k: bool(np.array_equal(np.asarray(net0[k]), np.asarray(ref[k])))
            for k in ("w1", "b1", "w2", "b2", "w3", "b3")}
    if not all(same.values()):
        raise SystemExit(f"起点不自洽：aim 关的构造与 {base['base_npz']} 不同 {same}")
    print(f"[起点] 与 Step 1 锚点权重逐数组相同 {same}；h1 {meta0['n_units_used']} "
          f"h2 {meta0['n_h2_used']}；族 {meta0['fams']}", flush=True)

    rounds_path = os.path.join(a.outdir, "atari_aim_w128_rounds.json")
    recs = []
    # 同口径基线：用与每轮完全相同的 200 局分片协议先测一次 aim 关的 A+ 构造，
    # 这样 before/after 才是同一张函数、同一口径；1,000 局锚点只作外部参照记录。
    st0 = evaluate(net0, enc_mod, episodes=a.episodes, sticky=a.sticky, workers=a.workers)
    before = float(st0["mean"])
    before_st = st0
    print("[基线] 同口径 200 局（10 份并行）aim 关 = %.4f（sd=%.4f, se=%.4f）；"
          "外部锚点 1,000 局 = %.4f" % (before, st0["std"], st0["se"], float(base["anchor_mean"])),
          flush=True)

    P = plan()
    t_all = time.time()
    for k in range(a.start, min(a.end, len(P)) + 1):
        cand = P[k - 1]
        trial = dict(params)
        for kk, vv in cand["set"].items():
            if kk != "__noop__":
                trial[kk] = vv
        net_t, meta_t = build_one(trial)
        np.savez(os.path.join(a.outdir, f"atari_aim_w128_r{k}.npz"), **net_t)
        st = evaluate(net_t, enc_mod, episodes=a.episodes, sticky=a.sticky, workers=a.workers)
        after = float(st["mean"])
        band = Z95 * float(np.hypot(st["se"], before_st["se"]))
        accepted = bool(after - before > band)
        if accepted:
            change = f'{cand["name"]}：接受（{before:.4f} → {after:.4f}，超过噪声带 {band:.4f}）'
        else:
            change = (f'{cand["name"]}：回滚（{before:.4f} → {after:.4f}，差值小于噪声带 '
                      f'{band:.4f}）')
        rec = dict(round=k, sticky=float(a.sticky), candidate=cand["name"], why=cand["why"],
                   params_tried={kk: vv for kk, vv in trial.items() if not kk.startswith("_")},
                   before=round(float(before), 4), after=round(after, 4),
                   noise_band_after=round(Z95 * float(st["se"]), 4),
                   band_diff=round(float(band), 4),
                   separable=bool(abs(after - before) > band), accepted=accepted,
                   change=change, n_h1=int(meta_t["n_units_used"]), n_h2=int(meta_t["n_h2_used"]),
                   fams=list(meta_t["fams"]), aim_on=bool(trial.get("use_aim", False)),
                   aim_delta=trial.get("aim_delta"), aim_bricks_thr=trial.get("aim_bricks_thr"),
                   K_aim=trial.get("K_aim"),
                   col_clear_share=st["col_clear_share"], catch_rate=st["catch_rate"],
                   n_bounce=st["n_bounce"], drops=st["drops"],
                   offset_mean_col=st["offset_mean_col"],
                   offset_abs_mean_col=st["offset_abs_mean_col"],
                   offset_p_positive=st["offset_p_positive"], offset_hist=st["offset_hist"],
                   offset_mean_by_skew=st["offset_mean_by_skew"],
                   offset_skew_dot_mean=st["offset_skew_dot_mean"],
                   req_after_bounce=st["req_after_bounce"],
                   stats={kk: vv for kk, vv in st.items() if kk != "scores"},
                   wall_seconds=round(time.time() - t_all, 1))
        recs.append(rec)
        if accepted:
            params = trial
            before, before_st = after, st
        with open(rounds_path, "w", encoding="utf-8") as f:
            json.dump(dict(width=128, sticky=a.sticky, episodes=a.episodes, seeds=list(SEEDS),
                           protocol="10 份 × 20 局并行；第 i 份 reset 种子 SEEDS[i%5]、"
                                    "rng=default_rng(20261122+i)；frameskip=4；TimeLimit(10000)；"
                                    "softmax 采样；band=1.96·hypot(se_se, se_before) 现场估计",
                           anchor_mean=float(base["anchor_mean"]),
                           anchor_stats=base["anchor_stats"],
                           sharded_baseline=dict(mean=before, std=st0["std"], se=st0["se"],
                                                 episodes=st0["episodes"], workers=st0["workers"],
                                                 catch_rate=st0["catch_rate"],
                                                 offset_mean_col=st0["offset_mean_col"]),
                           final_params=params, rounds=recs), f,
                      ensure_ascii=False, indent=1)
        print(f"[aim r{k:02d}] {cand['name']:18s} before={rec['before']} after={rec['after']:.4f} "
              f"band={rec['band_diff']:.4f} {'接受' if accepted else '回滚'} | h1={rec['n_h1']} "
              f"catch={st['catch_rate']} d_mean={st['offset_mean_col']} | {time.time()-t_all:.0f}s",
              flush=True)

    net, meta = build_one(params)
    np.savez(os.path.join(a.outdir, "atari_aim_w128_final.npz"), **net)
    with open(os.path.join(a.outdir, "atari_aim_w128_final_params.json"), "w", encoding="utf-8") as f:
        json.dump(dict(params=params, n_h1=meta["n_units_used"], n_h2=meta["n_h2_used"],
                       fams=meta["fams"], last_mean=before), f, ensure_ascii=False, indent=1)
    print(f"[aim] 完成 {a.start}-{a.end} 轮，最终均值 {before:.4f}", flush=True)


if __name__ == "__main__":
    main()