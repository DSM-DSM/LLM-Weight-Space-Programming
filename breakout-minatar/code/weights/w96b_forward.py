#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96b 前向评估：每次 200 局。**每次调用消耗 1 次前向预算，上限 50 次。**

口径与 w96_forward.py 完全一致（同一环境文件、同一编码、同一 sticky、同一 seed 规则）：
  - 环境：仓库内作者原版 code/env/minatar_breakout.py（未修改，脚本打印 md5）
  - 编码：code/env/encode6.py 的 encode()（完整 6 通道，未修改，打印 md5），展平 600 维
  - env.seed(1000+k)，动作从 softmax 采样，np.random.default_rng(1000+k)，sticky=0.1，
    单局上限 10,000 步

七项反馈（与上一单同口径）
  1 平均得分 ± 标准差   2 步数分布   3 六个动作频率
  4 球在挡板左/对齐/右时的动作分布   5 掉球列分布   6 挡板每列停留占比
  7 落点误差五档（球列 − 挡板列的带符号差）

第八项（本单新增，工单硬性要求）：**触顶统计**
  - 触顶局数与占比
  - 触顶局的中位分数、平均步数
  - 非触顶局的均值
  - 另加三项停滞监控（诊断结论的直接对照）：分数/步数比（全局 vs 触顶局）、
    最长连续零分局数（正常 ≤ 几十帧；几百帧 = 停滞相）、触顶局在总分数和里的份额

死亡归因（每轮附带，作为下一轮改动的依据）
  对每个掉球局取最后一段下降的起点：真实落点 L = fold(c0 + s0·(8 − r0))、
  剩余帧数 8 − r0、挡板距落点 d0。d0 > 余帧 → 不可达（回弹那一刻就已太远）；
  否则可达却死（执行层）。按真实回弹行 b_true = r0 − 2 分组，并统计挡板当时是否
  正停在上升相 b=3 目标列上。

用法：
    python w96b_forward.py --round k     # 跑第 k 轮（k = 1..50，seed = 1000+k）
    python w96b_forward.py --ledger      # 只读：列出已消耗的前向次数
纪律：budget 台账写进 w96b_forward_budget.json；超 50 次或重复轮次直接拒绝。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CODE = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\code")
NPZ = ROOT / "w96b_dsh.npz"
DATA = ROOT / "w96b_round_data"
PLAN = ROOT / "w96b_round_plan.json"
BUDGET = ROOT / "w96b_forward_budget.json"

MAX_FORWARD = 50
EPISODES = 200
MAX_STEPS = 10000
STICKY = 0.1
GAP_EDGES = [-99, -4, -1.5, 1.5, 4, 99]
GAP_LABELS = ["≤−4", "−3~−2", "−1~+1", "+2~+3", "≥+4"]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


BUILD = load_module("w96b_build_mod", ROOT / "w96b_build.py")
ENC = load_module("w96b_encode6", CODE / "encode6.py")


class EnvWrapper:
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


def gap_bin(gap):
    for i in range(len(GAP_EDGES) - 1):
        if GAP_EDGES[i] < gap <= GAP_EDGES[i + 1]:
            return i
    return len(GAP_LABELS) - 1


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


def plan_load():
    if PLAN.exists():
        return json.loads(PLAN.read_text(encoding="utf-8"))
    return {"rounds": {}, "note": "缺 w96b_round_plan.json：所有轮次都用 P0+校准"}


def params_for_round(k):
    plan = plan_load()
    entry = plan.get("rounds", {}).get(str(k), {})
    p = dict(BUILD.P0)
    for key, val in entry.get("params", {}).items():
        p[key] = tuple(val) if isinstance(val, list) else val
    if p.get("freeze_calib"):
        # 冻结校准：直接采用给定系数（不重解），否则方向感知偏置会被校准整块吸收掉
        p["calib"] = tuple(p["freeze_calib"])
        cal = {"calib": list(p["calib"]), "frozen": True, "probe_resid": None}
    else:
        p, cal = BUILD.calibrate(ENC, p)
        p["calib"] = tuple(cal["calib"])
    return p, cal, entry


def budget_load():
    if BUDGET.exists():
        return json.loads(BUDGET.read_text(encoding="utf-8"))
    return {"max_forward": MAX_FORWARD, "episodes_per_forward": EPISODES,
            "used": [], "diagnostic": [],
            "note": ("w96b 前向预算台账：每跑一次 200 局记一条（seed = 1000 + 轮次）；"
                     "工单第 1 条要求的 w96 停滞诊断 200 局单列在 diagnostic，不计入 50 轮预算")}


def budget_save(d):
    BUDGET.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")


def analyze_death(T, n):
    """掉球局：最后一段下降起点的可达性 + 末帧死因（用实际执行动作）。"""
    by, bx, ty, tx, px, a, ae = (T["by"], T["bx"], T["ty"], T["tx"], T["px"], T["a"], T["ae"])
    flow = by[:n] - ty[:n]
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
    i_end = n - 1
    i0 = i_end
    while i0 - 1 >= 0 and flow[i0 - 1] > 0:
        i0 -= 1
    r0, c0, s0, p0 = int(by[i0]), int(bx[i0]), int(s[i0]), int(px[i0])
    L = land_col(c0, s0, 8 - r0) if r0 <= 8 else c0
    frames = max(8 - r0, 0)
    d0 = abs(L - p0)
    toward = sum(1 for i in range(i0, i_end + 1)
                 if (L > px[i] and ae[i] == 3) or (L < px[i] and ae[i] == 1))
    away = sum(1 for i in range(i0, i_end + 1)
               if (L > px[i] and ae[i] == 1) or (L < px[i] and ae[i] == 3))
    b_true = r0 - 2 if i0 > 0 else None
    at_b3 = None
    if i0 - 1 >= 0:
        j = i0 - 1
        r_a, c_a, s_a, p_a = int(by[j]), int(bx[j]), int(s[j]), int(px[j])
        T3 = land_col(c_a, s_a, r_a + 2) if r_a <= 8 else c_a
        at_b3 = abs(p_a - T3) <= 1
    available = max(9 - r0, 0)
    needed = abs(L - p0)
    travel = abs(int(px[i_end]) - p0)
    # 末帧死因：安全列 = {球列, 球列+球水平方向}（游戏先结算挡板动作再判落点）
    ae_end = int(ae[i_end])
    delta = -1 if ae_end == 1 else (1 if ae_end == 3 else 0)
    p_after = int(px[i_end]) + delta
    dx_end = int(s[i_end])
    c_end = int(bx[i_end])
    safe_before = (int(px[i_end]) == c_end) or (int(px[i_end]) == c_end + dx_end)
    safe_after = (p_after == c_end) or (p_after == c_end + dx_end)
    if safe_after:
        cause = "no_death"
    elif safe_before:
        cause = "sticky_kill" if ae_end != int(a[i_end]) else "act_err"
    elif abs(int(px[i_end]) - c_end) == 1:
        cause = "pos_err_side"
    else:
        cause = "pos_err_far"
    return dict(r0=r0, c0=c0, paddle0=p0, land=L, frames=available, d0=d0,
                available=available, needed=needed, travel=travel,
                unreachable=bool(needed > available), b_true=b_true, at_b3=at_b3,
                toward=toward, away=away, cause=cause,
                sticky_frames=int(sum(1 for i in range(i0, i_end + 1) if ae[i] != a[i])))


def run_forward(round_id, net, episodes=EPISODES):
    mb = load_module("w96b_minatar_breakout", CODE / "minatar_breakout.py")
    md5_env = hashlib.md5((CODE / "minatar_breakout.py").read_bytes()).hexdigest()
    md5_enc = hashlib.md5((CODE / "encode6.py").read_bytes()).hexdigest()
    w1, b1, w2, b2, w3, b3 = (net[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3"))

    seed = 1000 + round_id
    env = EnvWrapper(mb.Env)
    env.seed(seed)
    rng = np.random.default_rng(seed)

    scores, steps_list = [], []
    act_cnt = np.zeros(6, dtype=np.int64)
    side_frames = {"left": 0, "aligned": 0, "right": 0}
    side_act = {k: np.zeros(6, dtype=np.int64) for k in ("left", "aligned", "right")}
    drop_hist = np.zeros(10, dtype=np.int64)
    drop_pad = np.zeros(10, dtype=np.int64)
    pad_occ = np.zeros(10, dtype=np.int64)
    gap_frames = np.zeros(len(GAP_LABELS), dtype=np.int64)
    gap_drops = np.zeros(len(GAP_LABELS), dtype=np.int64)
    n_cap = 0
    total_frames = 0
    zero_run_max_all = []
    deaths = []
    cap_scores, cap_steps = [], []

    T = {k: np.zeros(MAX_STEPS, dtype=np.int16)
         for k in ("by", "bx", "ty", "tx", "px", "a", "ae")}

    t0 = time.time()
    for ep in range(episodes):
        env.reset()
        done, steps, tot = False, 0, 0
        last_score_step = 0
        zero_run = 0
        last_gap_bin = None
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
            act_cnt[a] += 1
            if px >= 0:
                pad_occ[px] += 1
            total_frames += 1
            gb = gap_bin(bx - px)
            gap_frames[gb] += 1
            last_gap_bin = gb
            side = "left" if bx < px else ("aligned" if bx == px else "right")
            side_frames[side] += 1
            side_act[side][a] += 1
            r, done = env.act(a)
            T["ae"][steps] = env.last_action      # 实际执行的动作（sticky 会替换采样动作）
            tot += r
            steps += 1
            if r > 0:
                last_score_step = steps
            else:
                zero_run = max(zero_run, steps - last_score_step)
        scores.append(tot)
        steps_list.append(steps)
        zero_run_max_all.append(zero_run)
        if done:
            if last_gap_bin is not None:
                gap_drops[last_gap_bin] += 1
            stf = env.state()
            ball = np.argwhere(stf[:, :, 1])
            col = int(ball[0][1]) if len(ball) else -1
            pad = int(np.argmax(stf[9, :, 0])) if stf[9, :, 0].any() else -1
            drop_hist[col] += 1
            drop_pad[pad] += 1
            deaths.append(analyze_death(T, steps))
        else:
            n_cap += 1
            cap_scores.append(float(tot))
            cap_steps.append(int(steps))

    scores = np.asarray(scores, dtype=np.float64)
    steps_arr = np.asarray(steps_list, dtype=np.int64)
    capped = steps_arr >= MAX_STEPS
    nonc = ~capped
    zr = np.asarray(zero_run_max_all, dtype=np.int64)
    ratio = scores / np.maximum(steps_arr, 1)
    total_drop = int(gap_drops.sum())
    unreach = [d for d in deaths if d["unreachable"]]
    b_hist = {str(b): sum(1 for d in deaths if d["b_true"] == b) for b in range(-1, 10)}
    out = {
        "round": round_id, "seed": seed, "episodes": episodes,
        "max_steps": MAX_STEPS, "sticky": STICKY,
        "env_md5": md5_env, "encode6_md5": md5_enc,
        "elapsed_sec": round(time.time() - t0, 2),
        "score_mean": round(float(scores.mean()), 4),
        "score_std": round(float(scores.std(ddof=1)), 4),
        "score_se": round(float(scores.std(ddof=1) / np.sqrt(len(scores))), 4),
        "score_ci95": [round(float(scores.mean() - 1.96 * scores.std(ddof=1) / np.sqrt(len(scores))), 4),
                       round(float(scores.mean() + 1.96 * scores.std(ddof=1) / np.sqrt(len(scores))), 4)],
        "score_min": float(scores.min()), "score_max": float(scores.max()),
        "score_median": float(np.median(scores)),
        "steps_median": int(np.median(steps_arr)),
        "steps_max": int(steps_arr.max()),
        "steps_mean": round(float(steps_arr.mean()), 2),
        "steps_min": int(steps_arr.min()),
        "action_freq": [round(float(c) / max(total_frames, 1), 4) for c in act_cnt.tolist()],
        "side_action_dist": {
            k: {"frames": int(side_frames[k]),
                "frame_share": round(side_frames[k] / max(total_frames, 1), 4),
                "action_dist": [round(float(c) / max(side_frames[k], 1), 4)
                                for c in side_act[k].tolist()]}
            for k in ("left", "aligned", "right")},
        "drop_column_hist": drop_hist.tolist(),
        "drop_paddle_col_hist": drop_pad.tolist(),
        "n_drops": int(drop_hist.sum()),
        "paddle_col_occupancy": [round(float(c) / max(total_frames, 1), 4) for c in pad_occ.tolist()],
        "gap_bins": [{
            "label": GAP_LABELS[i], "frames": int(gap_frames[i]),
            "frame_share": round(float(gap_frames[i]) / max(total_frames, 1), 4),
            "drops": int(gap_drops[i]),
            "drop_share": round(float(gap_drops[i]) / max(total_drop, 1), 4),
            "drop_rate_per_frame": round(float(gap_drops[i]) / max(gap_frames[i], 1), 6),
        } for i in range(len(GAP_LABELS))],
        "total_frames": int(total_frames),
        # ---- 第八项：触顶统计 ----
        "cap": {
            "n_cap": int(n_cap),
            "share": round(n_cap / episodes, 4),
            "score_median": float(np.median(cap_scores)) if cap_scores else None,
            "score_mean": round(float(np.mean(cap_scores)), 3) if cap_scores else None,
            "steps_mean": round(float(np.mean(cap_steps)), 1) if cap_steps else None,
            "ratio_mean": round(float(scores[capped].mean() / MAX_STEPS), 5) if n_cap else None,
            "noncap_mean": round(float(scores[nonc].mean()), 3) if nonc.any() else None,
            "cap_share_of_score_sum": round(float(scores[capped].sum() / max(scores.sum(), 1)), 4),
            # 停滞监控
            "zero_run_median": int(np.median(zr)),
            "zero_run_p95": float(np.percentile(zr, 95)),
            "zero_run_max": int(zr.max()),
            "n_zero_run_ge_200": int((zr >= 200).sum()),
            "score_ratio_mean": round(float(ratio.mean()), 5),
            "score_ratio_min": round(float(ratio.min()), 5),
            "score_ratio_max": round(float(ratio.max()), 5),
        },
        # ---- 死亡归因 ----
        "death": {
            "n_death": len(deaths),
            "n_unreachable": len(unreach),
            "share_unreachable": round(len(unreach) / max(len(deaths), 1), 4),
            "n_reachable_died": len(deaths) - len(unreach),
            "cause_hist": {c: sum(1 for d in deaths if d["cause"] == c)
                           for c in ("sticky_kill", "act_err", "pos_err_side",
                                     "pos_err_far", "no_death")},
            "n_sticky_kill": sum(1 for d in deaths if d["cause"] == "sticky_kill"),
            "needed_mean": round(float(np.mean([d["needed"] for d in deaths])), 2) if deaths else None,
            "travel_mean": round(float(np.mean([d["travel"] for d in deaths])), 2) if deaths else None,
            "sticky_frames_mean": round(float(np.mean([d["sticky_frames"] for d in deaths])), 2)
            if deaths else None,
            "b_true_hist": b_hist,
            "n_unreach_at_b3": int(sum(1 for d in unreach if d["at_b3"])),
            "dist0_mean_unreach": round(float(np.mean([d["d0"] for d in unreach])), 2) if unreach else None,
            "frames_mean_unreach": round(float(np.mean([d["frames"] for d in unreach])), 2) if unreach else None,
            "r0_hist": {str(r): sum(1 for d in deaths if d["r0"] == r) for r in range(10)},
            "reach_away_mean": round(float(np.mean([d["away"] for d in deaths if not d["unreachable"]])), 2)
            if unreach else None,
        },
        "per_episode_scores": [float(s) for s in scores.tolist()],
        "per_episode_steps": steps_arr.tolist(),
    }
    return out


def print_eight(r):
    c = r["cap"]
    d = r["death"]
    print("=" * 78)
    print("第 %d 轮前向：%d 局，seed=%d，耗时 %.1fs，总帧 %d"
          % (r["round"], r["episodes"], r["seed"], r["elapsed_sec"], r["total_frames"]))
    print("【1】平均得分 %.4f ± %.4f（标准误 %.3f，95%% 区间 [%.2f, %.2f]）"
          % (r["score_mean"], r["score_std"], r["score_se"], r["score_ci95"][0], r["score_ci95"][1]))
    print("【2】步数：中位 %d，最长 %d，平均 %.2f" % (r["steps_median"], r["steps_max"], r["steps_mean"]))
    print("【3】动作频率：%s" % " ".join("a%d=%.3f" % (i, v) for i, v in enumerate(r["action_freq"])))
    print("【4】球相对挡板→动作：左 %d 帧 / 对齐 %d 帧 / 右 %d 帧"
          % (r["side_action_dist"]["left"]["frames"], r["side_action_dist"]["aligned"]["frames"],
             r["side_action_dist"]["right"]["frames"]))
    print("【5】掉球列分布 %s（%d 次）" % (r["drop_column_hist"], r["n_drops"]))
    print("【6】挡板停留 %s" % ["%.3f" % v for v in r["paddle_col_occupancy"]])
    print("【7】落点误差五档：%s"
          % " ".join("%s:帧%d/掉%d" % (g["label"], g["frames"], g["drops"]) for g in r["gap_bins"]))
    print("【8】触顶 %d 局（%.2f%%）：触顶中位分 %s、平均步数 %s、触顶局均分 %s；非触顶均值 %s；"
          "触顶占总分 %.1f%%"
          % (c["n_cap"], 100 * c["share"], c["score_median"], c["steps_mean"], c["score_mean"],
             c["noncap_mean"], 100 * c["cap_share_of_score_sum"]))
    print("     停滞监控：分数/步数比 %.5f（min %.5f max %.5f）；最长零分串 中位 %d / p95 %.0f / 最大 %d；"
          "≥200 帧 %d 局"
          % (c["score_ratio_mean"], c["score_ratio_min"], c["score_ratio_max"],
             c["zero_run_median"], c["zero_run_p95"], c["zero_run_max"], c["n_zero_run_ge_200"]))
    print("     死亡归因：掉球 %d，不可达 %d（%.1f%%），可达却死 %d；不可达局挡板停在 b=3 目标上 %d；"
          "真实回弹行 %s"
          % (d["n_death"], d["n_unreachable"], 100 * d["share_unreachable"],
             d["n_reachable_died"], d["n_unreach_at_b3"],
             {k: v for k, v in d["b_true_hist"].items() if v}))
    print("     死因：sticky 挪出安全列 %d / 站错侧 %d / 太远 %d / 非 sticky 一帧之误 %d "
          "（平均需 %.2f 列、实走 %.2f 列）"
          % (d["cause_hist"]["sticky_kill"], d["cause_hist"]["pos_err_side"],
             d["cause_hist"]["pos_err_far"], d["cause_hist"]["act_err"],
             d["needed_mean"] or 0, d["travel_mean"] or 0))
    print("=" * 78)


def cmd_round(round_id):
    b = budget_load()
    used = b["used"]
    if any(u["round"] == round_id for u in used):
        raise SystemExit("第 %d 轮已经跑过前向（台账里已有记录）" % round_id)
    if len(used) >= MAX_FORWARD:
        raise SystemExit("前向预算已用满 %d 次，拒绝再跑" % MAX_FORWARD)
    p, cal, entry = params_for_round(round_id)
    net = BUILD.build(p)
    assert BUILD.n_params(net) == 67590
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez(DATA / ("w96b_weights_round%d.npz" % round_id), **net)
    r = run_forward(round_id, net)
    r["params"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()}
    r["calib"] = cal
    r["plan_entry"] = entry
    r["weights_md5"] = hashlib.md5(
        (DATA / ("w96b_weights_round%d.npz" % round_id)).read_bytes()).hexdigest()
    (DATA / ("w96b_round%d_forward.json" % round_id)).write_text(
        json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    b["used"].append({"round": round_id, "seed": r["seed"], "episodes": r["episodes"],
                      "score_mean": r["score_mean"], "score_std": r["score_std"],
                      "n_cap": r["cap"]["n_cap"], "weights_md5": r["weights_md5"],
                      "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    budget_save(b)
    print_eight(r)
    print("前向预算：已用 %d / %d 次" % (len(b["used"]), MAX_FORWARD))


def cmd_ledger():
    print(json.dumps(budget_load(), ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--ledger", action="store_true")
    a = ap.parse_args()
    if a.round is not None:
        cmd_round(a.round)
    elif a.ledger:
        cmd_ledger()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
