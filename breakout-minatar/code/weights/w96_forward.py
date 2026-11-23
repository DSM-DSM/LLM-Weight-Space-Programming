#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96 前向评估：每次 200 局，产出七项反馈。**每次调用消耗 1 次前向预算，上限 50 次。**

口径（与本组前几轮评估一致，照 w6d_forward.py / eval_robust.py）：
  - 环境：仓库内作者原版 code/env/minatar_breakout.py（未修改，脚本打印 md5）；
    外层包装与 code/env/minatar_environment.py 的 Environment 逐行等价（sticky 抽样走同一个
    RandomState、last_action 跨局保留、seed() 同时种 env.random 与自身 random）。
  - 编码：code/env/encode6.py 的 encode()（完整 6 通道，未修改，脚本打印 md5），展平 600 维。
  - env.seed(1000+k)，k 为轮次；动作从 softmax 采样，np.random.default_rng(1000+k)；
    sticky=0.1；单局上限 10,000 步。

七项反馈：
  1 平均得分 ± 标准差      2 步数分布        3 六个动作频率
  4 球在挡板左/对齐/右时的动作分布           5 掉球列分布     6 挡板每列停留占比
  7 落点误差：每帧「球列 − 挡板列」的带符号差分五档
    （≤−4 / −3~−2 / −1~+1 / +2~+3 / ≥+4），给各档帧数、掉球次数、每帧掉球率

本版另加四项本单专用的诊断（都在 extra 里，不替代七项）：
  8 回弹行分布（b = 回弹帧球行 − 1）：验证「上升相假设回弹在第 3 行」的实际命中率
  9 上升相帧的球行分布：球行 ≤ 3 的帧是 b=3 假设**不**适用的深回弹区
 10 掉球前 8 帧的「不动帧数 / 挡板移动列数」：直接量化「接球帧进死区丢 2~3 帧」
 11 接球帧（行差 0 且球行 8）的动作分布：验证相位例外是否真的把那一帧交给上升相

用法：
    python w96_forward.py --round k        # 跑第 k 轮前向（k = 1..50，seed = 1000+k）
    python w96_forward.py --selftest       # 环境自检：固定动作 a0 跑 1 局，不消耗前向预算
    python w96_forward.py --ledger         # 只读：列出已消耗的前向次数
纪律：budget 台账写进 w96_forward_budget.json；多于 50 次或重复轮次直接拒绝运行。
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
NPZ = ROOT / "w96_dsh.npz"
DATA = ROOT / "w96_round_data"
PLAN = ROOT / "w96_round_plan.json"
BUDGET = ROOT / "w96_forward_budget.json"
LOG = ROOT / "w96_forward_log.md"
ROUNDS = ROOT / "w96_rounds.json"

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


BUILD = load_module("w96_build_mod", ROOT / "w96_build.py")
ENC = load_module("w96_encode6", CODE / "encode6.py")


class EnvWrapper:
    """与 code/env/minatar_environment.py 的 Environment 等价的最小包装（sticky 动作 + 随机种子）。"""

    def __init__(self, env_cls, sticky=STICKY):
        self.env = env_cls()
        self.random = np.random.RandomState()
        self.sticky = sticky
        self.last_action = 0

    def seed(self, seed):
        self.random = np.random.RandomState(seed)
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


def plan_load():
    if PLAN.exists():
        return json.loads(PLAN.read_text(encoding="utf-8"))
    return {"rounds": {}, "note": "缺 w96_round_plan.json：所有轮次都用 P0+校准"}


def params_for_round(k):
    plan = plan_load()
    entry = plan.get("rounds", {}).get(str(k), {})
    p = dict(BUILD.P0)
    for key, val in entry.get("params", {}).items():
        p[key] = tuple(val) if isinstance(val, list) else val
    p, cal = BUILD.calibrate(ENC, p)
    p["calib"] = tuple(cal["calib"])
    return p, cal, entry


def budget_load():
    if BUDGET.exists():
        return json.loads(BUDGET.read_text(encoding="utf-8"))
    return {"max_forward": MAX_FORWARD, "episodes_per_forward": EPISODES,
            "used": [], "selftest": [],
            "note": "w96 前向预算台账：每跑一次 200 局记一条；--selftest 单列，不计入预算"}


def budget_save(d):
    BUDGET.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")


def run_forward(round_id, net, episodes=EPISODES):
    mb = load_module("w96_minatar_breakout", CODE / "minatar_breakout.py")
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
    side_eps = {"left": 0, "aligned": 0, "right": 0}
    side_act = {k: np.zeros(6, dtype=np.int64) for k in ("left", "aligned", "right")}
    drop_hist = np.zeros(10, dtype=np.int64)
    drop_pad = np.zeros(10, dtype=np.int64)
    pad_occ = np.zeros(10, dtype=np.int64)
    drop_detail = []
    gap_frames = np.zeros(len(GAP_LABELS), dtype=np.int64)
    gap_drops = np.zeros(len(GAP_LABELS), dtype=np.int64)
    n_max_steps = 0
    total_frames = 0
    # 额外诊断
    bounce_row = np.zeros(10, dtype=np.int64)          # 回弹行 b（0..9），未回弹不计
    asc_row_frames = np.zeros(10, dtype=np.int64)      # 上升相帧的球行分布
    dn_row_frames = np.zeros(10, dtype=np.int64)       # 下降相帧的球行分布
    catch_act = np.zeros(6, dtype=np.int64)            # 接球帧动作分布
    n_catch = 0
    stay_dn = np.zeros(2, dtype=np.int64)              # 下降相帧数 / 其中选不动
    stay_asc = np.zeros(2, dtype=np.int64)             # 上升相帧数 / 其中选不动
    deadzone_stay = 0                                  # 下降相且 |球列−挡板列|≥2 却选不动的帧
    deadzone_frames = 0
    pad_move_hist = np.zeros(3, dtype=np.int64)        # 每帧挡板位移 0 / 1 / ≥2 列

    t0 = time.time()
    TAIL = 8
    for ep in range(episodes):
        env.reset()
        done, steps, tot = False, 0, 0.0
        seen_side = {"left": 0, "aligned": 0, "right": 0}
        last_gap_bin = None
        tail = []
        prev = None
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
            p = softmax(lg)
            a = int(rng.choice(6, p=p))
            dyv = by - ty
            # 额外诊断
            if prev is not None:
                pad_move_hist[min(abs(px - prev[0]), 2)] += 1
            if dyv < 0:
                asc_row_frames[by] += 1
                stay_asc[0] += 1
                stay_asc[1] += int(a == 0)
            elif dyv > 0:
                dn_row_frames[by] += 1
                stay_dn[0] += 1
                stay_dn[1] += int(a == 0)
                if abs(bx - px) >= 2:
                    deadzone_frames += 1
                    deadzone_stay += int(a == 0)
            # 回弹帧：上一帧在上升、这一帧行差 0 → 球在 b+1 行回弹
            if prev is not None and prev[1] < 0 and dyv == 0:
                bounce_row[max(by - 1, 0)] += 1
            if dyv == 0 and by == 8:
                n_catch += 1
                catch_act[a] += 1
            prev = (px, dyv)
            tail.append((steps, by, bx, ty, tx, px, a,
                         round(float(lg[3] - lg[1]), 2), round(float(lg[0]), 2)))
            if len(tail) > TAIL:
                tail.pop(0)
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
            seen_side[side] += 1
            r, done = env.act(a)
            tot += r
            steps += 1
        scores.append(tot)
        steps_list.append(steps)
        for k, v in seen_side.items():
            if v > 0:
                side_eps[k] += 1
        if done:
            if last_gap_bin is not None:
                gap_drops[last_gap_bin] += 1
            stf = env.state()
            ball = np.argwhere(stf[:, :, 1])
            col = int(ball[0][1]) if len(ball) else -1
            pad = int(np.argmax(stf[9, :, 0])) if stf[9, :, 0].any() else -1
            drop_hist[col] += 1
            drop_pad[pad] += 1
            tail_a0 = sum(1 for z in tail if z[6] == 0)
            pad_travel = (abs(tail[-1][5] - tail[0][5]) if len(tail) >= 2 else 0)
            drop_detail.append({
                "ep": ep, "score": float(tot), "steps": int(steps),
                "drop_col": col, "paddle_col": pad, "gap_ball_minus_paddle": col - pad,
                "gap_bin": GAP_LABELS[gap_bin(col - pad)],
                "tail_last8_stay": tail_a0, "tail_last8_paddle_travel": pad_travel,
                "tail_last8_ball_row": [z[1] for z in tail],
                "tail": tail,
            })
        else:
            n_max_steps += 1

    scores = np.asarray(scores, dtype=np.float64)
    steps_arr = np.asarray(steps_list, dtype=np.int64)
    total_drop = int(gap_drops.sum())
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
        "n_max_steps_episodes": int(n_max_steps),
        "steps_median": int(np.median(steps_arr)),
        "steps_max": int(steps_arr.max()),
        "steps_mean": round(float(steps_arr.mean()), 2),
        "steps_min": int(steps_arr.min()),
        "action_freq": [round(float(c) / max(total_frames, 1), 4) for c in act_cnt.tolist()],
        "action_counts": act_cnt.tolist(),
        "side_action_dist": {
            k: {"frames": int(side_frames[k]), "episodes": int(side_eps[k]),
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
        "extra": {
            "bounce_row_hist": bounce_row.tolist(),
            "asc_row_frames": asc_row_frames.tolist(),
            "desc_row_frames": dn_row_frames.tolist(),
            "asc_stay": {"frames": int(stay_asc[0]), "stay": int(stay_asc[1]),
                         "stay_share": round(float(stay_asc[1]) / max(stay_asc[0], 1), 4)},
            "desc_stay": {"frames": int(stay_dn[0]), "stay": int(stay_dn[1]),
                          "stay_share": round(float(stay_dn[1]) / max(stay_dn[0], 1), 4)},
            "desc_far_frames": int(deadzone_frames),
            "desc_far_stay": int(deadzone_stay),
            "desc_far_stay_share": round(float(deadzone_stay) / max(deadzone_frames, 1), 4),
            "catch_frames": int(n_catch),
            "catch_action_dist": [round(float(c) / max(n_catch, 1), 4) for c in catch_act.tolist()],
            "paddle_move_hist": pad_move_hist.tolist(),
            "drop_tail_last8_stay_mean": round(float(np.mean([d["tail_last8_stay"] for d in drop_detail])), 3)
            if drop_detail else None,
            "drop_tail_last8_paddle_travel_mean": round(float(np.mean([d["tail_last8_paddle_travel"] for d in drop_detail])), 3)
            if drop_detail else None,
        },
        "per_episode_scores": [float(s) for s in scores.tolist()],
        "per_episode_steps": steps_arr.tolist(),
        "drop_detail": drop_detail,
        "score_histogram": {str(int(k)): int((scores == k).sum()) for k in sorted(set(scores.tolist()))},
    }
    return out


def print_seven(r):
    ex = r["extra"]
    print("=" * 78)
    print("第 %d 轮前向：%d 局，seed=%d，sticky=%.1f，单局上限 %d 步，耗时 %.1fs，总帧 %d"
          % (r["round"], r["episodes"], r["seed"], r["sticky"], r["max_steps"],
             r["elapsed_sec"], r["total_frames"]))
    print("env md5=%s；encode6 md5=%s" % (r["env_md5"][:12], r["encode6_md5"][:12]))
    print("-" * 78)
    print("【1】平均得分 %.4f ± %.4f（标准误 %.3f，95%% 区间 [%.2f, %.2f]）"
          % (r["score_mean"], r["score_std"], r["score_se"],
             r["score_ci95"][0], r["score_ci95"][1]))
    print("【2】步数：中位 %d，最长 %d，平均 %.2f；跑满 1 万步 %d 局"
          % (r["steps_median"], r["steps_max"], r["steps_mean"], r["n_max_steps_episodes"]))
    print("【3】动作频率：%s" % " ".join("a%d=%.3f" % (i, v) for i, v in enumerate(r["action_freq"])))
    print("【4】球相对挡板 → 动作分布：")
    for k, lab in (("left", "球在左"), ("aligned", "对齐  "), ("right", "球在右")):
        d = r["side_action_dist"][k]
        print("     %s frames=%6d share=%.3f 动作 %s"
              % (lab, d["frames"], d["frame_share"],
                 " ".join("a%d=%.2f" % (i, v) for i, v in enumerate(d["action_dist"]))))
    print("【5】掉球列分布：%s  合计 %d 次" % (r["drop_column_hist"], r["n_drops"]))
    print("【6】挡板每列停留占比：%s" % ["%.3f" % v for v in r["paddle_col_occupancy"]])
    print("【7】落点误差五档：")
    for g in r["gap_bins"]:
        print("     %-7s 帧 %6d (%.3f)  掉球 %3d (占 %.3f)  每帧掉球率 %.5f"
              % (g["label"], g["frames"], g["frame_share"], g["drops"],
                 g["drop_share"], g["drop_rate_per_frame"]))
    print("【8】回弹行分布 b：%s" % ex["bounce_row_hist"])
    print("【9】上升相球行分布：%s" % ex["asc_row_frames"])
    print("【10】掉球前 8 帧：不动 %.2f 帧，挡板移动 %.2f 列"
          % (ex["drop_tail_last8_stay_mean"] or 0, ex["drop_tail_last8_paddle_travel_mean"] or 0))
    print("【11】接球帧 %d 次，动作分布 %s；挡板位移分布 %s"
          % (ex["catch_frames"], ex["catch_action_dist"], ex["paddle_move_hist"]))
    print("     上升相不动占比 %.3f；下降相不动占比 %.3f；下降相远帧(≥2列)不动占比 %.3f"
          % (ex["asc_stay"]["stay_share"], ex["desc_stay"]["stay_share"],
             ex["desc_far_stay_share"]))
    print("=" * 78)


def cmd_round(round_id):
    b = budget_load()
    used = b["used"]
    if any(u["round"] == round_id for u in used):
        raise SystemExit("第 %d 轮已经跑过前向（台账里已有记录）；本单不允许重复跑同一轮" % round_id)
    if len(used) >= MAX_FORWARD:
        raise SystemExit("前向预算已用满 %d 次，拒绝再跑" % MAX_FORWARD)
    p, cal, entry = params_for_round(round_id)
    net = BUILD.build(p)
    assert BUILD.n_params(net) == 67590
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez(DATA / ("w96_weights_round%d.npz" % round_id), **net)
    np.savez(NPZ, **net)
    r = run_forward(round_id, net)
    r["params"] = p
    r["calib"] = cal
    r["plan_entry"] = entry
    r["weights_md5"] = hashlib.md5(
        (DATA / ("w96_weights_round%d.npz" % round_id)).read_bytes()).hexdigest()
    (DATA / ("w96_round%d_forward.json" % round_id)).write_text(
        json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    b["used"].append({"round": round_id, "seed": r["seed"], "episodes": r["episodes"],
                      "score_mean": r["score_mean"], "score_std": r["score_std"],
                      "weights_md5": r["weights_md5"],
                      "params": {k: p[k] for k in ("use_asc", "phase_fix", "dir_wall_fix",
                                                  "asc_w", "dz", "lead", "k_s", "K_e",
                                                  "K_c", "K_off", "C_out")},
                      "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    budget_save(b)
    print_seven(r)
    print("前向预算：已用 %d / %d 次" % (len(b["used"]), MAX_FORWARD))


def cmd_selftest():
    """环境自检：随机动作（不用网络）跑 3 局，只验证取帧/不变量/相位判别，**不计入前向预算**。"""
    mb = load_module("w96_minatar_breakout_st", CODE / "minatar_breakout.py")
    env = EnvWrapper(mb.Env)
    rng = np.random.default_rng(0)
    bad, frames, phases = 0, 0, {"desc": 0, "asc": 0, "xstill": 0, "bounce": 0}
    for ep in range(3):
        env.seed(100 + ep)
        env.reset()
        done, steps, prev = False, 0, None
        while not done and steps < 3000:
            st = env.state()
            if st.shape != (10, 10, 4):
                bad += 1
            ball = np.argwhere(st[:, :, 1])
            tr = np.argwhere(st[:, :, 2])
            px = int(np.argmax(st[9, :, 0]))
            if len(ball) != 1 or len(tr) != 1 or not (0 <= px <= 9):
                bad += 1
                break
            by, bx = int(ball[0][0]), int(ball[0][1])
            ty, tx = int(tr[0][0]), int(tr[0][1])
            dyv = by - ty
            phases["desc" if dyv > 0 else ("asc" if dyv < 0 else "xstill")] += 1
            if prev is not None and prev < 0 and dyv == 0:
                phases["bounce"] += 1
            prev = dyv
            x = ENC.flatten(ENC.encode(st))
            if x.shape != (600,):
                bad += 1
            frames += 1
            _, done = env.act(1 if px > bx else (3 if px < bx else 0))
            steps += 1
    out = {"note": "随机动作（不用网络）的环境自检，3 局，不计入前向预算",
           "frames": frames, "invariant_violations": bad, "phase_frames": phases,
           "env_md5": hashlib.md5((CODE / "minatar_breakout.py").read_bytes()).hexdigest(),
           "encode6_md5": hashlib.md5((CODE / "encode6.py").read_bytes()).hexdigest()}
    b = budget_load()
    b.setdefault("selftest", []).append(out)
    budget_save(b)
    print(json.dumps(out, ensure_ascii=False, indent=2))


def cmd_ledger():
    print(json.dumps(budget_load(), ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ledger", action="store_true")
    a = ap.parse_args()
    if a.round is not None:
        cmd_round(a.round)
    elif a.selftest:
        cmd_selftest()
    elif a.ledger:
        cmd_ledger()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
