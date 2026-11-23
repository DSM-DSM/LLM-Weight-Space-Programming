#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96b 停滞诊断：在 w96_dsh.npz 权重上跑 200 局，逐局记录工单要求的四件事。

工单要求的四项
--------------
1. 每局是否触顶（跑满 10,000 步）
2. 触顶局最后 200 帧的球列 / 球行 / 挡板列是否周期性重复
3. 动作是否长期锁死在某一个动作上（例如全部选 0）
4. 僵持发生在哪个相位（下降 / 上升 / 接球）

本脚本在这四项之外还记了两件必须记的事（否则无法归因）
----------------------------------------------------
5. **分数步数比**：每局 score/steps。若某局处在「原地往返的停滞相」，它会跑很多步却不涨分，
   比值必然显著低于全局 0.082；反之若比值与全局一致，就证明该局一直在正常得分，不是停滞。
6. **最长连续零分局数**：一局内最长的「连续 N 帧没有破砖」长度。破砖率 ≈ 1/12.2 帧，
   正常局最长零分串应在几十帧量级；若出现几百帧的串，就是停滞相的直接证据。

以及死亡归因（本单改动的依据）
------------------------------
对每个掉球局取「最后一段下降」的起点（球刚在砖块/挡板上回弹后开始下落的帧）：
    L_true = fold(c0 + s0·(8 − r0))        真实落点列（游戏规则直算，不用网络）
    frames = 8 − r0                        还剩几帧可走
    d0     = |L_true − 挡板列|              起点处挡板离落点多远
    d0 > frames → **不可达**：挡板在球回弹那一刻已经太远，后面怎么走都救不回来
    d0 ≤ frames → **可达却死了**：执行层问题（动作抖动 / 死区 / sticky）
对「不可达」再按真实回弹行 b_true = r0 − 2 分组，并检查挡板当时是否正停在
上升相 b=3 假设给出的目标列上（dist_T3 ≤ 1）——这一项直接判定「上升相瞄准是否把人放错了位置」。

纪律：只读 w96_dsh.npz，不改任何既有文件；本诊断跑 200 局，按工单第 1 条单列，
不计入 50 轮前向预算（预算台账里记 diag 一栏）。
用法：
    python w96b_stall_diag.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CODE = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\code")
NPZ = ROOT / "w96_dsh.npz"
OUT = ROOT / "w96b_stall_diag.json"

EPISODES = 200
SEED = 1000
MAX_STEPS = 10000
STICKY = 0.1
TAIL_N = 200          # 触顶局检查的最后 N 帧
MAX_PERIOD = 64       # 周期搜索上限


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ENC = load("w96b_diag_encode6", CODE / "encode6.py")
MB = load("w96b_diag_minatar", CODE / "minatar_breakout.py")


class EnvWrapper:
    """与 w96_forward.py 逐行等价的包装（sticky 走同一个 RandomState、last_action 跨局保留）。"""

    def __init__(self, env_cls, sticky=STICKY):
        self.env = env_cls()
        self.random = np.random.RandomState()
        self.sticky = sticky
        self.last_action = 0

    def seed(self, s):
        self.random = np.random.RandomState(s)
        self.env.random = self.random

    def reset(self):
        return self.env.reset()

    def state(self):
        return self.env.state()

    def act(self, a):
        if self.random.rand() < self.sticky:
            a = self.last_action
        self.last_action = a
        return self.env.act(a)


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def fold(x):
    """撞墙折返：右墙 19 − x，左墙 −x − 1。与 w96_build.land_col 同一口径。"""
    if x <= 9:
        return x
    return 19 - x


def land_col(b, s, t):
    x, d = b, s
    for _ in range(int(t)):
        nx = x + d
        if nx < 0:
            nx, d = 0, -d
        elif nx > 9:
            nx, d = 9, -d
        x = nx
    return x


def find_period(states, max_p=MAX_PERIOD):
    """在 (by,bx,px) 三元组序列里找最小重复周期；返回 (周期, 匹配帧占比)。"""
    n = len(states)
    for p in range(1, min(max_p, n // 2) + 1):
        ok = sum(1 for i in range(n - p) if states[i] == states[i + p])
        share = ok / max(n - p, 1)
        if share >= 0.995:
            return p, round(share, 4)
    return None, 0.0


def analyze_cap_episode(T, n):
    """触顶局：最后 TAIL_N 帧的周期性 / 动作锁死 / 相位分布 / 分数是否冻结。"""
    i0 = max(0, n - TAIL_N)
    by, bx, px, a, sc = T["by"], T["bx"], T["px"], T["a"], T["sc"]
    states = [(int(by[i]), int(bx[i]), int(px[i])) for i in range(i0, n)]
    period, share = find_period(states)
    distinct = len(set(states))
    # 动作分布
    ac = np.bincount(a[i0:n], minlength=6)
    top = int(np.argmax(ac))
    top_share = round(float(ac[top]) / max(int(ac.sum()), 1), 4)
    # 相位分布（按 球行 − 轨迹行）
    flow = by[i0:n] - T["ty"][i0:n]
    n_desc = int((flow > 0).sum())
    n_asc = int((flow < 0).sum())
    n_still = int((flow == 0).sum())
    # 分数是否冻结
    sc_delta = int(sc[n - 1] - sc[i0])
    # 最后 200 帧的边际分布（工单问的就是「球列/球行/挡板列的分布」）
    ball_col_hist = np.bincount(np.clip(bx[i0:n], 0, 9), minlength=10)[:10]
    ball_row_hist = np.bincount(np.clip(by[i0:n], 0, 9), minlength=10)[:10]
    paddle_col_hist = np.bincount(np.clip(px[i0:n], 0, 9), minlength=10)[:10]
    # 复现度：窗口里有多少帧的 (球行,球列,挡板列) 与**更早**某帧完全相同
    seen = set()
    repeat = 0
    for s in states:
        if s in seen:
            repeat += 1
        seen.add(s)
    return dict(period=period, period_match=share, distinct_states=distinct,
                n_frames=n - i0,
                repeat_share=round(repeat / max(len(states), 1), 4),
                ball_col_hist=[int(v) for v in ball_col_hist.tolist()],
                ball_row_hist=[int(v) for v in ball_row_hist.tolist()],
                paddle_col_hist=[int(v) for v in paddle_col_hist.tolist()],
                action_hist=[int(v) for v in ac.tolist()], action_top=top,
                action_top_share=top_share,
                action_locked=bool(top_share >= 0.95),
                phase_frames=dict(desc=n_desc, asc=n_asc, still=n_still),
                score_delta_tail=sc_delta, score_frozen=bool(sc_delta == 0))


def analyze_death(T, n, tail=10):
    """掉球局：最后一段下降起点的可达性 + 最后一帧的「动作是否把挡板挪出了安全列」。

    安全列（游戏规则，code/env/minatar_breakout.py:79-89）：球在第 8 行下落时，游戏**先**结算挡板动作
    （pos += ±1）**再**判定落点，因此存活条件是对**移动后**的挡板列 p' 满足
        p' == 球列 c   （正面弹回，球上升）
        p' == c + dx   （侧面弹回，球留在第 8 行）
    两者皆不满足才 terminal。于是死因可以精确分成两类：
        act_err   : 移动前 p 本来就在安全列上，是这一帧的动作把它挪出去的（一帧之误）
        pos_err   : 移动前就已经不在安全列上（差 1 列 = 站错侧，差 ≥2 列 = 太远）
    """
    by, bx, ty, tx, px, a, sc, ae = (T["by"], T["bx"], T["ty"], T["tx"], T["px"], T["a"],
                                     T["sc"], T["ae"])
    flow = by - ty
    # 逐帧水平方向（球列 − 轨迹列）；撞墙停留帧（球列 = 轨迹列 = 0 或 9）真实方向已翻向内侧，
    # 停留帧若出现在中间列（接球帧/砖块回弹帧）则沿用上一帧方向。
    s = np.zeros(n, dtype=np.int8)
    last = 1
    for i in range(n):
        d = int(bx[i]) - int(tx[i])
        if d > 0:
            last = 1
        elif d < 0:
            last = -1
        elif int(bx[i]) == 0:
            last = 1
        elif int(bx[i]) == 9:
            last = -1
        s[i] = last
    # 最后一段连续下降
    i_end = n - 1
    i0 = i_end
    while i0 - 1 >= 0 and flow[i0 - 1] > 0:
        i0 -= 1
    r0, c0 = int(by[i0]), int(bx[i0])
    s0 = int(s[i0])
    p0 = int(px[i0])
    r_end, c_end = int(by[i_end]), int(bx[i_end])
    p_end = int(px[i_end])
    L = land_col(c0, s0, 8 - r0) if r0 <= 8 else c0
    frames = max(9 - r0, 0)          # 从本帧起，到第 8 行遭遇为止，挡板还能走的帧数（含本帧）
    d0 = abs(L - p0)
    # 这段里挡板实际怎么走
    moves = list(range(i0, i_end + 1))
    toward = sum(1 for i in moves if (L > px[i] and ae[i] == 3) or (L < px[i] and ae[i] == 1))
    away = sum(1 for i in moves if (L > px[i] and ae[i] == 1) or (L < px[i] and ae[i] == 3))
    sticky_frames = int(sum(1 for i in moves if ae[i] != a[i]))
    travel = abs(p_end - p0)
    needed = d0
    reachable = needed <= frames
    if not reachable:
        mode = "unreachable_at_desc_start"
    elif travel < needed - 1:
        mode = "idle_deficit"
    else:
        mode = "moved_but_off"
    # 回弹行与上升相 b=3 目标
    b_true = r0 - 2 if flow[i0] > 0 and i0 > 0 else None
    asc_info = None
    if i0 - 1 >= 0:
        j = i0 - 1
        r_a, c_a, s_a, p_a = int(by[j]), int(bx[j]), int(s[j]), int(px[j])
        T3 = land_col(c_a, s_a, r_a + 2) if r_a <= 8 else c_a
        asc_info = dict(r=r_a, c=c_a, s=s_a, paddle=p_a, target_b3=T3,
                        dist_paddle_to_target=abs(p_a - T3),
                        paddle_at_b3_target=bool(abs(p_a - T3) <= 1))

    # ---- 最后一帧：安全列判定与死因分类（用**实际执行**的动作）----
    a_end = int(a[i_end])
    ae_end = int(ae[i_end])
    delta = -1 if ae_end == 1 else (1 if ae_end == 3 else 0)
    p_after = p_end + delta
    dx_end = int(s[i_end])
    safe_before = (p_end == c_end) or (p_end == c_end + dx_end)
    safe_after = (p_after == c_end) or (p_after == c_end + dx_end)
    if safe_after:
        cause = "no_death"          # 不应出现（出现即说明分析口径有问题）
    elif safe_before:
        cause = "sticky_kill" if ae_end != a_end else "act_err"
    elif abs(p_end - c_end) == 1:
        cause = "pos_err_side"
    else:
        cause = "pos_err_far"
    dy_end = int(flow[i_end])
    dump = []
    for i in range(max(0, n - tail), n):
        dump.append(dict(t=i - (n - tail), by=int(by[i]), bx=int(bx[i]),
                         ty=int(ty[i]), tx=int(tx[i]), px=int(px[i]), a=int(a[i]),
                         ae=int(ae[i]),
                         dy=int(flow[i]), sc=int(sc[i])))

    return dict(desc_start_row=r0, desc_start_col=c0, desc_dir=s0,
                paddle_at_start=p0, true_landing=L, frames_left=frames,
                dist0=d0, needed=needed, travel=travel, mode=mode,
                unreachable=bool(not reachable),
                end_row=r_end, end_col=c_end, paddle_at_end=p_end,
                end_dist=abs(L - p_end), seg_frames=len(moves),
                moves_toward=toward, moves_away=away, sticky_frames=sticky_frames,
                b_true=b_true, ascent=asc_info,
                end_dy=dy_end, end_action=a_end, end_delta=delta,
                end_paddle_after=p_after, end_dx=dx_end,
                end_safe_before=bool(safe_before), end_safe_after=bool(safe_after),
                cause=cause,
                end_prev_row=int(by[n - 2]) if n >= 2 else None,
                tail=dump)


def main():
    z = np.load(NPZ)
    net = {k: z[k] for k in z.files}
    w1, b1, w2, b2, w3, b3 = (net[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3"))
    md5_npz = hashlib.md5(NPZ.read_bytes()).hexdigest()

    env = EnvWrapper(MB.Env)
    env.seed(SEED)
    rng = np.random.default_rng(SEED)

    eps = []
    t0 = time.time()
    for ep in range(EPISODES):
        env.reset()
        T = {k: np.zeros(MAX_STEPS, dtype=np.int16)
             for k in ("by", "bx", "ty", "tx", "px", "a", "ae", "sc")}
        done, steps, tot = False, 0, 0
        last_score_step = 0
        max_zero_run = 0
        while not done and steps < MAX_STEPS:
            st = env.state()
            px = int(np.argmax(st[9, :, 0])) if st[9, :, 0].any() else -1
            ball = np.argwhere(st[:, :, 1])
            bx = int(ball[0][1]) if len(ball) else -1
            by = int(ball[0][0]) if len(ball) else -1
            tr = np.argwhere(st[:, :, 2])
            tx = int(tr[0][1]) if len(tr) else -1
            ty = int(tr[0][0]) if len(tr) else -1
            x = ENC.flatten(ENC.encode(st)).astype(np.float64)
            h1 = np.tanh(w1 @ x + b1)
            h2 = np.tanh(w2 @ h1 + b2)
            lg = w3 @ h2 + b3
            pr = softmax(lg)
            a = int(rng.choice(6, p=pr))
            T["by"][steps], T["bx"][steps] = by, bx
            T["ty"][steps], T["tx"][steps] = ty, tx
            T["px"][steps], T["a"][steps] = px, a
            T["sc"][steps] = tot
            r, done = env.act(a)
            T["ae"][steps] = env.last_action      # 实际执行的动作（sticky 会替换采样动作）
            tot += r
            steps += 1
            if r > 0:
                last_score_step = steps
            else:
                max_zero_run = max(max_zero_run, steps - last_score_step)
        capped = (not done) and steps >= MAX_STEPS
        rec = dict(ep=ep, score=int(tot), steps=int(steps), capped=bool(capped),
                   ratio=round(tot / max(steps, 1), 5), max_zero_run=int(max_zero_run))
        if capped:
            rec["cap"] = analyze_cap_episode(T, steps)
        else:
            rec["death"] = analyze_death(T, steps)
        eps.append(rec)
        if (ep + 1) % 50 == 0:
            print("  %d/%d 局，已用 %.0fs" % (ep + 1, EPISODES, time.time() - t0), flush=True)

    sc = np.array([e["score"] for e in eps], dtype=np.float64)
    stp = np.array([e["steps"] for e in eps], dtype=np.float64)
    rt = np.array([e["ratio"] for e in eps], dtype=np.float64)
    zr = np.array([e["max_zero_run"] for e in eps], dtype=np.int64)
    capped = np.array([e["capped"] for e in eps])
    nc = int(capped.sum())

    # ---- 汇总：触顶四项 ----
    cap_items = []
    for e in eps:
        if e["capped"]:
            cap_items.append(dict(ep=e["ep"], score=e["score"], **e["cap"]))
    period_of = [c["period"] for c in cap_items if c["period"]]
    agg_cap = dict(
        n_cap=nc, share=round(nc / EPISODES, 4),
        score_mean=round(float(sc[capped].mean()), 3) if nc else None,
        score_median=float(np.median(sc[capped])) if nc else None,
        steps_mean=round(float(stp[capped].mean()), 1) if nc else None,
        ratio_mean=round(float(rt[capped].mean()), 5) if nc else None,
        score_frozen_count=int(sum(1 for c in cap_items if c["score_frozen"])),
        tail_score_delta=([int(c["score_delta_tail"]) for c in cap_items] if cap_items else []),
        period_distinct=len(set(period_of)),
        period_min=(min(period_of) if period_of else None),
        period_median=(float(np.median(period_of)) if period_of else None),
        period_max=(max(period_of) if period_of else None),
        distinct_states_median=(float(np.median([c["distinct_states"] for c in cap_items]))
                                if cap_items else None),
        action_locked_count=int(sum(1 for c in cap_items if c["action_locked"])),
        action_top_share_max=(max(c["action_top_share"] for c in cap_items) if cap_items else None),
        repeat_share_mean=round(float(np.mean([c["repeat_share"] for c in cap_items])), 4)
        if cap_items else None,
        ball_col_hist_mean=[round(float(np.mean([c["ball_col_hist"][j] for c in cap_items])), 1)
                            for j in range(10)] if cap_items else None,
        ball_row_hist_mean=[round(float(np.mean([c["ball_row_hist"][j] for c in cap_items])), 1)
                            for j in range(10)] if cap_items else None,
        paddle_col_hist_mean=[round(float(np.mean([c["paddle_col_hist"][j] for c in cap_items])), 1)
                              for j in range(10)] if cap_items else None,
        phase_frames_sum={k: int(sum(c["phase_frames"][k] for c in cap_items))
                          for k in ("desc", "asc", "still")} if cap_items else None,
    )

    # ---- 汇总：非触顶与停滞判据 ----
    nonc = ~capped
    agg_global = dict(
        n=EPISODES, score_mean=round(float(sc.mean()), 3),
        score_sd=round(float(sc.std(ddof=1)), 3), steps_mean=round(float(stp.mean()), 1),
        noncap_mean=round(float(sc[nonc].mean()), 3) if nonc.any() else None,
        noncap_median=float(np.median(sc[nonc])) if nonc.any() else None,
        ratio_mean=round(float(rt.mean()), 5), ratio_min=round(float(rt.min()), 5),
        ratio_max=round(float(rt.max()), 5), ratio_sd=round(float(rt.std(ddof=1)), 5),
        n_ratio_below_half=int((rt < 0.5 * rt.mean()).sum()),
        max_zero_run_median=int(np.median(zr)), max_zero_run_p95=float(np.percentile(zr, 95)),
        max_zero_run_max=int(zr.max()),
        n_zero_run_ge_200=int((zr >= 200).sum()),
        n_zero_run_ge_500=int((zr >= 500).sum()),
        cap_share_of_mean=round(float(sc[capped].sum() / sc.sum()), 4) if nc else 0.0,
    )

    # ---- 汇总：死亡归因 ----
    deaths = [e["death"] for e in eps if not e["capped"]]
    unreach = [d for d in deaths if d["unreachable"]]
    reach = [d for d in deaths if not d["unreachable"]]
    b_hist = {}
    for d in deaths:
        b = d["b_true"]
        b_hist[str(b)] = b_hist.get(str(b), 0) + 1
    bu_hist = {}
    for d in unreach:
        b = d["b_true"]
        bu_hist[str(b)] = bu_hist.get(str(b), 0) + 1
    agg_death = dict(
        n_death=len(deaths),
        n_unreachable=len(unreach), share_unreachable=round(len(unreach) / max(len(deaths), 1), 4),
        n_reachable_but_died=len(reach),
        b_true_hist=b_hist, b_true_hist_unreachable=bu_hist,
        # 不可达局里：挡板在回弹前一帧是否正停在「上升相 b=3 目标」列上
        n_unreach_paddle_at_b3=sum(1 for d in unreach
                                   if d["ascent"] and d["ascent"]["paddle_at_b3_target"]),
        # 不可达局的「还差几列 / 只有几帧」
        deficit_mean=round(float(np.mean([d["dist0"] - d["frames_left"] for d in unreach])), 2)
        if unreach else None,
        dist0_mean=round(float(np.mean([d["dist0"] for d in unreach])), 2) if unreach else None,
        frames_left_mean=round(float(np.mean([d["frames_left"] for d in unreach])), 2) if unreach else None,
        # 可达却死：方向动作是否犯错
        reach_away_mean=round(float(np.mean([d["moves_away"] for d in reach])), 2) if reach else None,
        reach_toward_mean=round(float(np.mean([d["moves_toward"] for d in reach])), 2) if reach else None,
        desc_start_row_hist={str(r): sum(1 for d in deaths if d["desc_start_row"] == r)
                             for r in range(0, 10)},
        examples=[dict(**d) for d in unreach[:5]] + [dict(**d) for d in reach[:5]],
    )

    # ---- 死因分类（最后一段下降：起点可达性 + 实际走了多远）----
    modes = {}
    for d in deaths:
        modes[d["mode"]] = modes.get(d["mode"], 0) + 1
    causes = {}
    for d in deaths:
        causes[d["cause"]] = causes.get(d["cause"], 0) + 1
    act_err = [d for d in deaths if d["cause"] == "act_err"]
    unreach2 = [d for d in deaths if d["mode"] == "unreachable_at_desc_start"]
    idle2 = [d for d in deaths if d["mode"] == "idle_deficit"]
    off2 = [d for d in deaths if d["mode"] == "moved_but_off"]
    agg_cause = dict(
        n_death=len(deaths), mode_hist=modes, cause_hist=causes,
        share_unreachable=round(len(unreach2) / max(len(deaths), 1), 4),
        share_idle_deficit=round(len(idle2) / max(len(deaths), 1), 4),
        share_moved_but_off=round(len(off2) / max(len(deaths), 1), 4),
        unreach_deficit_mean=round(float(np.mean([d["needed"] - d["frames_left"] for d in unreach2])), 2)
        if unreach2 else None,
        unreach_frames_mean=round(float(np.mean([d["frames_left"] for d in unreach2])), 2) if unreach2 else None,
        idle_needed_mean=round(float(np.mean([d["needed"] for d in idle2])), 2) if idle2 else None,
        idle_travel_mean=round(float(np.mean([d["travel"] for d in idle2])), 2) if idle2 else None,
        idle_frames_mean=round(float(np.mean([d["frames_left"] for d in idle2])), 2) if idle2 else None,
        idle_away_mean=round(float(np.mean([d["moves_away"] for d in idle2])), 2) if idle2 else None,
        off_needed_mean=round(float(np.mean([d["needed"] for d in off2])), 2) if off2 else None,
        off_away_mean=round(float(np.mean([d["moves_away"] for d in off2])), 2) if off2 else None,
        off_toward_mean=round(float(np.mean([d["moves_toward"] for d in off2])), 2) if off2 else None,
        mode_by_desc_start_row={str(r): {m: sum(1 for d in deaths if d["desc_start_row"] == r and d["mode"] == m)
                                        for m in ("unreachable_at_desc_start", "idle_deficit", "moved_but_off")}
                                for r in range(0, 10)
                                if any(d["desc_start_row"] == r for d in deaths)},
        mode_b_true={m: {str(b): sum(1 for d in deaths if d["mode"] == m and d["b_true"] == b)
                         for b in (-1, 0, 1, 2, 3)}
                     for m in ("unreachable_at_desc_start", "idle_deficit", "moved_but_off")},
        # 不可达局：挡板在回弹前一帧是否正停在上升相 b=3 目标上
        n_unreach_at_b3=sum(1 for d in unreach2 if d["ascent"] and d["ascent"]["paddle_at_b3_target"]),
        side_err=len([d for d in deaths if d["cause"] == "pos_err_side"]),
        far_err=len([d for d in deaths if d["cause"] == "pos_err_far"]),
        act_err=len(act_err),
        sticky_kill=len([d for d in deaths if d["cause"] == "sticky_kill"]),
        no_death=len([d for d in deaths if d["cause"] == "no_death"]),
        sticky_frames_mean=round(float(np.mean([d["sticky_frames"] for d in deaths])), 2),
        all_end_dy={str(k): sum(1 for d in deaths if d["end_dy"] == k) for k in (-1, 0, 1)},
        examples_unreach=[{k: d[k] for k in ("desc_start_row", "desc_start_col", "desc_dir",
                                             "paddle_at_start", "true_landing", "frames_left",
                                             "needed", "travel", "mode", "b_true", "end_col",
                                             "paddle_at_end")} for d in unreach2[:4]],
        examples_idle=[{k: d[k] for k in ("desc_start_row", "desc_start_col", "desc_dir",
                                          "paddle_at_start", "true_landing", "frames_left",
                                          "needed", "travel", "mode", "b_true", "end_col",
                                          "paddle_at_end", "moves_away", "moves_toward")}
                       for d in idle2[:4]],
        examples_off=[{k: d[k] for k in ("desc_start_row", "desc_start_col", "desc_dir",
                                         "paddle_at_start", "true_landing", "frames_left",
                                         "needed", "travel", "mode", "b_true", "end_col",
                                         "paddle_at_end", "moves_away", "moves_toward")}
                      for d in off2[:4]],
    )

    out = dict(
        _note=("w96_dsh.npz 上的停滞诊断，200 局，seed=%d，sticky=%.1f，单局上限 %d 步。"
               "工单第 1 条要求单列，不计入 50 轮前向预算。" % (SEED, STICKY, MAX_STEPS)),
        weights=str(NPZ), npz_md5=md5_npz, n_param=int(sum(net[k].size for k in net)),
        episodes=EPISODES, seed=SEED, sticky=STICKY, max_steps=MAX_STEPS,
        env_md5=hashlib.md5((CODE / "minatar_breakout.py").read_bytes()).hexdigest(),
        encode6_md5=hashlib.md5((CODE / "encode6.py").read_bytes()).hexdigest(),
        elapsed_sec=round(time.time() - t0, 2),
        question_1_cap=agg_cap,
        question_2_3_4_detail=cap_items,
        global_stall_indicators=agg_global,
        death_attribution=agg_death,
        death_cause=agg_cause,
        per_episode=[{k: v for k, v in e.items() if k != "cap"} for e in eps],
    )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print("=" * 78)
    print("w96 停滞诊断（%d 局，seed=%d）：均值 %.3f，逐局 sd %.3f"
          % (EPISODES, SEED, agg_global["score_mean"], agg_global["score_sd"]))
    print("-" * 78)
    print("[触顶] %d 局（%.2f%%）；触顶局均分 %.1f、中位 %.1f、平均步数 %.0f"
          % (nc, 100 * nc / EPISODES, agg_cap["score_mean"] or 0,
             agg_cap["score_median"] or 0, agg_cap["steps_mean"] or 0))
    print("[触顶] 非触顶局均分 %.1f —— 触顶局 %s 非触顶局"
          % (agg_global["noncap_mean"] or 0,
             "高于" if (agg_cap["score_mean"] or 0) > (agg_global["noncap_mean"] or 0) else "不高于"))
    print("[触顶] 最后 200 帧分数增量：%s（冻结 %d 局）"
          % (cap_items[0]["score_delta_tail"] if cap_items else "-", agg_cap["score_frozen_count"]))
    print("[触顶] 周期：min=%s median=%s max=%s；不同周期数 %d"
          % (agg_cap["period_min"], agg_cap["period_median"], agg_cap["period_max"],
             agg_cap["period_distinct"]))
    print("[触顶] 动作锁死（单一动作 ≥95%%）%d 局；最大单动作占比 %s"
          % (agg_cap["action_locked_count"], agg_cap["action_top_share_max"]))
    print("[触顶] 相位帧合计 %s" % (agg_cap["phase_frames_sum"],))
    print("[触顶] 末200帧边际分布（20 局平均帧数）：球列 %s" % (agg_cap["ball_col_hist_mean"],))
    print("                               球行 %s" % (agg_cap["ball_row_hist_mean"],))
    print("                               挡板列 %s" % (agg_cap["paddle_col_hist_mean"],))
    print("[触顶] 末200帧状态复现度（与更早某帧完全同三元组的帧占比）均值 %.3f"
          % (agg_cap["repeat_share_mean"] or 0))
    print("-" * 78)
    print("[停滞判据] 分数/步数比 均值 %.5f（min %.5f max %.5f sd %.5f）；低于半均值的局 %d"
          % (rt.mean(), rt.min(), rt.max(), rt.std(ddof=1), agg_global["n_ratio_below_half"]))
    print("[停滞判据] 最长连续零分局数：中位 %d，p95 %.0f，最大 %d；≥200 帧 %d 局，≥500 帧 %d 局"
          % (agg_global["max_zero_run_median"], agg_global["max_zero_run_p95"],
             agg_global["max_zero_run_max"], agg_global["n_zero_run_ge_200"],
             agg_global["n_zero_run_ge_500"]))
    print("-" * 78)
    print("[死亡归因] 掉球 %d 局：不可达 %d（%.1f%%），可达却死 %d"
          % (len(deaths), len(unreach), 100 * len(unreach) / max(len(deaths), 1), len(reach)))
    print("[死亡归因] 不可达局：起点距落点平均 %.1f 列、只剩 %.1f 帧、平均差 %.1f 列"
          % (agg_death["dist0_mean"] or 0, agg_death["frames_left_mean"] or 0,
             agg_death["deficit_mean"] or 0))
    print("[死亡归因] 不可达局里挡板正停在 b=3 上升目标上的 %d 局；真实回弹行分布 %s"
          % (agg_death["n_unreach_paddle_at_b3"], bu_hist))
    print("[死亡归因] 死亡下降起点行分布 %s" % agg_death["desc_start_row_hist"])
    print("-" * 78)
    print("[死因] 最后一段下降：不可达 %d（%.1f%%）、可达却少走 %d（%.1f%%）、走满仍偏 %d（%.1f%%）"
          % (len(unreach2), 100 * agg_cause["share_unreachable"], len(idle2),
             100 * agg_cause["share_idle_deficit"], len(off2),
             100 * agg_cause["share_moved_but_off"]))
    print("[死因] 不可达：平均差 %.1f 列、只剩 %.1f 帧；其中挡板停在 b=3 上升目标上 %d"
          % (agg_cause["unreach_deficit_mean"] or 0, agg_cause["unreach_frames_mean"] or 0,
             agg_cause["n_unreach_at_b3"]))
    print("[死因] 可达却少走：需 %.1f 列、实走 %.1f 列、可用 %.1f 帧、反向 %.1f 帧"
          % (agg_cause["idle_needed_mean"] or 0, agg_cause["idle_travel_mean"] or 0,
             agg_cause["idle_frames_mean"] or 0, agg_cause["idle_away_mean"] or 0))
    print("[死因] 走满仍偏：需 %.1f 列、朝目标 %.1f 帧、反向 %.1f 帧"
          % (agg_cause["off_needed_mean"] or 0, agg_cause["off_toward_mean"] or 0,
             agg_cause["off_away_mean"] or 0))
    print("[死因] 末帧位置（用实际执行动作）：站错侧 %d、太远 %d、sticky 把挡板挪出安全列 %d、"
          "非 sticky 的一帧之误 %d、口径异常 %d"
          % (agg_cause["side_err"], agg_cause["far_err"], agg_cause["sticky_kill"],
             agg_cause["act_err"], agg_cause["no_death"]))
    print("[死因] 死亡下降段内 sticky 触发的帧数平均 %.2f" % agg_cause["sticky_frames_mean"])
    print("[死因] 按下降起点行分 %s" % agg_cause["mode_by_desc_start_row"])
    print("[死因] 按真实回弹行分 %s" % agg_cause["mode_b_true"])
    print("=" * 78)
    print("已写", OUT.name)


if __name__ == "__main__":
    main()
