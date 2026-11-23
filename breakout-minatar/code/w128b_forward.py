#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w128b 前向评估：每次 200 局，产出十项读数 + 触顶统计。**每次调用消耗 1 次前向预算，上限 50 次。**

口径（与本组前几轮一致，照 w6d/w96/w128_forward.py）：
  - 环境：仓库内作者原版 code/env/minatar_breakout.py（未修改，脚本打印 md5）；
    外层包装与 code/env/minatar_environment.py 的 Environment 逐行等价（sticky 抽样走同一个
    RandomState、last_action 跨局保留、seed() 同时种 env.random 与自身 random）。
  - 编码：code/env/encode6.py 的 encode()（完整 6 通道，未修改，脚本打印 md5），展平 600 维。
  - env.seed(1000+k)，k 为轮次；动作从 softmax 采样，np.random.default_rng(1000+k)；
    sticky=0.1；单局上限 10,000 步。

八项反馈（前七项沿用 w6d/w96，第八项是死区反馈）+ 第 8 项触顶统计：
  1 平均得分 ± 标准差      2 步数分布        3 六个动作频率
  4 球在挡板左/对齐/右时的动作分布           5 掉球列分布     6 挡板每列停留占比
  7 落点误差五档（≤−4 / −3~−2 / −1~+1 / +2~+3 / ≥+4），给各档次数、掉球数与每帧掉球率
  8 死区反馈：真实落点 ≠ 挡板列、但网络仍判"不动"的帧数（分下降相/上升相/行差为 0 三档）
    + 接球后"球已折返但挡板还没起步"的延迟帧分布
  9 落点预测保真度（按当前砖块图逐步模拟出真实接触列，与网络读数对比）
 10 掉球瞬时归因
  ★ 触顶统计：跑满 10,000 步的局数与占比（96 那版是 8.60%，本版要一并报，
    避免「分数上去了但一半局在空转」）

噪声带：**每轮按当轮分数水平现场估计**（工单要求），不用固定值：
    band = 1.96 × 逐局 sd / √200，可分阈值 = band / 2。
  200 局的逐局 sd 在 60 分档约 60（⇒ band ≈ ±8.3），在 300 分档约 245（⇒ band ≈ ±34）。

用法：
    python w128b_forward.py --round k --diag w128b_diag/w128b_roundk_diag.json
    python w128b_forward.py --assemble     # 汇总 w128b_rounds.json + 追加判读段
    python w128b_forward.py --ledger       # 只读：列出已消耗的前向次数

纪律：budget 台账写进 w128b_forward_budget.json；多于 50 次或重复轮次直接拒绝运行。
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
NPZ = ROOT / "w128b_dsh.npz"
DATA = ROOT / "w128b_round_data"
DIAG = ROOT / "w128b_diag"
BUDGET = ROOT / "w128b_forward_budget.json"
ROUNDS = ROOT / "w128b_rounds.json"
LOG = ROOT / "w128b_forward_log.md"

MAX_FORWARD = 50
EPISODES = 200
MAX_STEPS = 10000
STICKY = 0.1
SEED_BASE = 1000
GAP_EDGES = [-99, -4, -1.5, 1.5, 4, 99]
GAP_LABELS = ["≤−4", "−3~−2", "−1~+1", "+2~+3", "≥+4"]
REF96 = 287.894          # 工单给定的 96 单元参考读数


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class EnvWrapper:
    """与 code/env/minatar_environment.py 的 Environment 等价的最小包装（sticky 动作 + 随机种子）。"""

    def __init__(self, env_cls, sticky=STICKY):
        self.env = env_cls()
        self.random = np.random.RandomState()
        self.sticky = sticky
        self.last_action = 0
        self.sticky_fired = False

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
            self.sticky_fired = True
        else:
            self.sticky_fired = False
        self.last_action = a
        self.executed = a
        return self.env.act(a)


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def read_json(path):
    """读 JSON：容忍 Windows 工具写出的 UTF-8 BOM（PowerShell Set-Content 会写 BOM）。"""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def budget_load():
    if BUDGET.exists():
        return read_json(BUDGET)
    return {"max_forward": MAX_FORWARD, "used": [],
            "note": "w128b 前向预算台账：每跑一次 200 局记一条"}


def budget_save(d):
    BUDGET.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")


def gap_bin(gap):
    for i in range(len(GAP_EDGES) - 1):
        if GAP_EDGES[i] < gap <= GAP_EDGES[i + 1]:
            return i
    return len(GAP_LABELS) - 1


def path(c0, dx, t):
    """与游戏逐帧等价的水平轨迹（撞墙夹边界并翻向）。"""
    x, d = int(c0), int(dx)
    for _ in range(int(t)):
        nx = x + d
        if nx < 0:
            nx, d = 0, -d
        elif nx > 9:
            nx, d = 9, -d
        x = nx
    return x


def true_landing_state(r, c, dx, dyv, turn_row=3):
    """当前帧的"到第 8 行时的球列"（物理真值，用于第 8 项死区反馈）。"""
    if dyv > 0:
        t = max(8 - r, 0)
    else:
        tt = turn_row if r >= turn_row else 0
        t = (r - tt) + (8 - tt)
    return path(c, dx, t)


def simulate_contact(r, c, dx, dy, brick):
    """按游戏真实的球更新规则（含砖块、撞墙、撞顶）模拟到第 9 行的接触列。

    返回 (aim_col, turn_row)：aim_col 是进入第 9 行前一帧的球列；turn_row 是折返发生
    的那一行（0 = 撞顶，1..8 = 撞砖导致停在该行）。砖块会像真实游戏那样被打掉
    （用传入副本，不改环境）。只用于第九项保真度对照，不参与动作。
    """
    x, y = int(c), int(r)
    d = 1 if dx >= 0 else -1
    v = -1 if dy < 0 else 1
    turn = None
    for _ in range(64):
        nx, ny = x + d, y + v
        if nx < 0:
            nx, d = 0, -d
        elif nx > 9:
            nx, d = 9, -d
        if ny < 0:
            ny = 0
            v = -v
            if turn is None:
                turn = 0
        elif brick[ny, nx]:
            if turn is None:
                turn = y
            brick[ny, nx] = False
            v = -v
            ny = y
        elif ny == 9:
            return x, turn
        x, y = nx, ny
    return x, turn


def run_forward(round_id, net, episodes=EPISODES, cc=8.0):
    mb = load_module("w128b_minatar_breakout", CODE / "minatar_breakout.py")
    enc = load_module("w128b_encode6_fwd", CODE / "encode6.py")
    md5_env = hashlib.md5((CODE / "minatar_breakout.py").read_bytes()).hexdigest()
    md5_enc = hashlib.md5((CODE / "encode6.py").read_bytes()).hexdigest()
    md5_npz = hashlib.md5(NPZ.read_bytes()).hexdigest() if NPZ.exists() else ""

    w1, b1, w2, b2, w3, b3 = (net[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3"))

    seed = SEED_BASE + round_id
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
    drop_detail = []
    gap_frames = np.zeros(len(GAP_LABELS), dtype=np.int64)
    gap_drops = np.zeros(len(GAP_LABELS), dtype=np.int64)
    n_max_steps = 0
    total_frames = 0
    dz_frames = {"dn": 0, "up": 0, "stale": 0}
    dz_miss = {"dn": 0, "up": 0, "stale": 0}
    dz_frames_total = 0
    dz_miss_total = 0
    lag_hist = {}
    n_contacts = 0
    lag_list = []
    fid = {ph: {"n": 0, "err": 0.0, "hit05": 0, "hit15": 0}
           for ph in ("dn", "up", "stale")}
    turn_mismatch = [0, 0]
    turn_hist = {}
    death = {"n": 0, "already_ok_then_moved": 0, "already_ok_held": 0,
             "one_short_no_move": 0, "one_short_moved": 0, "far": 0,
             "sticky_at_death": 0}

    t0 = time.time()
    TAIL = 8
    for ep in range(episodes):
        env.reset()
        done, steps, tot = False, 0, 0.0
        tail = []
        lag = None
        while not done and steps < MAX_STEPS:
            st = env.state()
            px = int(np.argmax(st[9, :, 0])) if st[9, :, 0].any() else -1
            ball = np.argwhere(st[:, :, 1])
            bx = int(ball[0][1]) if len(ball) else -1
            by = int(ball[0][0]) if len(ball) else -1
            tr = np.argwhere(st[:, :, 2])
            tx = int(tr[0][1]) if len(tr) else -1
            ty = int(tr[0][0]) if len(tr) else -1
            x = enc.flatten(enc.encode(st)).astype(np.float64)
            h1 = np.tanh(w1 @ x + b1)
            h2 = np.tanh(w2 @ h1 + b2)
            lg = w3 @ h2 + b3
            p = softmax(lg)
            a = int(rng.choice(6, p=p))
            tail.append((steps, by, bx, ty, tx, px, a,
                         round(float(lg[3] - lg[1]), 2), round(float(lg[0]), 2)))
            if len(tail) > TAIL:
                tail.pop(0)
            act_cnt[a] += 1
            pad_occ[px] += 1
            total_frames += 1
            gb = gap_bin(bx - px)
            gap_frames[gb] += 1
            side = "left" if bx < px else ("aligned" if bx == px else "right")
            side_frames[side] += 1
            side_act[side][a] += 1

            dyv = 0 if by == ty else (1 if by > ty else -1)
            dx = 0 if bx == tx else (1 if bx > tx else -1)
            if dyv == 0:
                phase = "stale"
                if by >= 8:
                    L = true_landing_state(min(by, 8), bx, +1, -1)
                else:
                    L = true_landing_state(by, bx, +1 if bx >= tx else -1, +1)
            else:
                phase = "dn" if dyv > 0 else "up"
                L = true_landing_state(by, bx, dx if dx != 0 else +1, dyv)
            dz_frames[phase] += 1
            dz_frames_total += 1
            if a == 0 and L != px:
                dz_miss[phase] += 1
                dz_miss_total += 1

            brick = st[:, :, 3].copy()
            L_true, turn = simulate_contact(by, bx, dx if dx != 0 else +1,
                                            dyv if dyv != 0 else -1, brick)
            L_hat = px + float(lg[3] - lg[1]) / (4.0 * cc)
            err = abs(L_hat - L_true)
            fid[phase]["n"] += 1
            fid[phase]["err"] += err
            fid[phase]["hit05"] += int(err <= 0.5)
            fid[phase]["hit15"] += int(err <= 1.5)
            assumed = (3 if by >= 3 else 0) if dyv <= 0 else None
            actual = turn
            k = "none" if actual is None else str(actual)
            turn_hist[k] = turn_hist.get(k, 0) + 1
            if dyv <= 0:
                turn_mismatch[1] += 1
                turn_mismatch[0] += int(actual is not None and assumed != actual)
            if dyv <= 0 and by <= 8 and L != px:
                if lag is None:
                    lag = 0
                lag += 1
            else:
                if lag is not None:
                    lag_list.append(lag)
                    lag_hist[str(lag)] = lag_hist.get(str(lag), 0) + 1
                    n_contacts += 1
                    lag = None

            r, done = env.act(a)
            tot += r
            steps += 1
            if done:
                nx = bx + (dx if dx != 0 else 0)
                nx = 0 if nx < 0 else (9 if nx > 9 else nx)
                catch = {bx, nx}
                st_p = env.state()
                pa = int(np.argmax(st_p[9, :, 0])) if st_p[9, :, 0].any() else -1
                death["n"] += 1
                death["sticky_at_death"] += int(bool(getattr(env, "sticky_fired", False)))
                if px in catch and pa not in catch:
                    death["already_ok_then_moved"] += 1
                elif px in catch:
                    death["already_ok_held"] += 1
                else:
                    dmin = min(abs(px - q) for q in catch)
                    if dmin == 1:
                        if pa != px:
                            death["one_short_moved"] += 1
                        else:
                            death["one_short_no_move"] += 1
                    else:
                        death["far"] += 1
        if lag is not None:
            lag_list.append(lag)
            lag_hist[str(lag)] = lag_hist.get(str(lag), 0) + 1
            n_contacts += 1
            lag = None
        scores.append(tot)
        steps_list.append(steps)
        if done:
            stf = env.state()
            ball = np.argwhere(stf[:, :, 1])
            col = int(ball[0][1]) if len(ball) else -1
            pad = int(np.argmax(stf[9, :, 0])) if stf[9, :, 0].any() else -1
            drop_hist[col] += 1
            drop_pad[pad] += 1
            gb = gap_bin(col - pad)
            gap_drops[gb] += 1
            trf = np.argwhere(stf[:, :, 2])
            drop_detail.append({
                "ep": ep, "score": float(tot), "steps": int(steps),
                "drop_col": col, "paddle_col": pad, "gap_ball_minus_paddle": col - pad,
                "gap_bin": GAP_LABELS[gb],
                "ball_last_y": int(trf[0][0]) if len(trf) else -1,
                "ball_last_x": int(trf[0][1]) if len(trf) else -1,
                "tail": tail,
            })
        else:
            n_max_steps += 1

    scores = np.asarray(scores, dtype=np.float64)
    steps_arr = np.asarray(steps_list, dtype=np.int64)
    total_drop = int(drop_hist.sum())
    lag_arr = np.asarray(lag_list, dtype=np.float64) if lag_list else np.zeros(1)
    sd = float(scores.std(ddof=1))
    se = sd / np.sqrt(episodes)
    out = {
        "round": round_id,
        "seed": seed,
        "episodes": episodes,
        "max_steps": MAX_STEPS,
        "sticky": STICKY,
        "weights_md5": md5_npz,
        "env_md5": md5_env,
        "encode6_md5": md5_enc,
        "elapsed_sec": round(time.time() - t0, 2),
        "score_mean": round(float(scores.mean()), 4),
        "score_std": round(sd, 4),
        "score_se": round(float(se), 4),
        "noise_band": round(1.96 * float(se), 4),
        "separable": round(0.5 * 1.96 * float(se), 4),
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "score_median": float(np.median(scores)),
        "n_max_steps_episodes": int(n_max_steps),
        "max_steps_share": round(float(n_max_steps) / episodes, 4),
        "steps_median": int(np.median(steps_arr)),
        "steps_max": int(steps_arr.max()),
        "steps_mean": round(float(steps_arr.mean()), 2),
        "steps_min": int(steps_arr.min()),
        "action_freq": [round(float(c) / max(total_frames, 1), 4) for c in act_cnt.tolist()],
        "action_counts": act_cnt.tolist(),
        "side_action_dist": {
            k: {
                "frames": int(side_frames[k]),
                "frame_share": round(side_frames[k] / max(total_frames, 1), 4),
                "action_dist": [round(float(c) / max(side_frames[k], 1), 4)
                                for c in side_act[k].tolist()],
            }
            for k in ("left", "aligned", "right")
        },
        "drop_column_hist": drop_hist.tolist(),
        "drop_paddle_col_hist": drop_pad.tolist(),
        "n_drops": int(drop_hist.sum()),
        "paddle_col_occupancy": [round(float(c) / max(total_frames, 1), 4)
                                 for c in pad_occ.tolist()],
        "gap_bins": [{
            "label": GAP_LABELS[i],
            "frames": int(gap_frames[i]),
            "frame_share": round(float(gap_frames[i]) / max(total_frames, 1), 4),
            "drops": int(gap_drops[i]),
            "drop_share": round(float(gap_drops[i]) / max(total_drop, 1), 4),
            "drop_rate_per_frame": round(float(gap_drops[i]) / max(gap_frames[i], 1), 6),
        } for i in range(len(GAP_LABELS))],
        "deadzone": {
            "frames_total": int(dz_frames_total),
            "miss_total": int(dz_miss_total),
            "miss_rate_total": round(float(dz_miss_total) / max(dz_frames_total, 1), 4),
            "by_phase": {
                ph: {"frames": int(dz_frames[ph]), "miss": int(dz_miss[ph]),
                     "miss_rate": round(float(dz_miss[ph]) / max(dz_frames[ph], 1), 4)}
                for ph in ("dn", "up", "stale")
            },
            "contacts": int(n_contacts),
            "lag_mean": round(float(lag_arr.mean()), 3),
            "lag_median": float(np.median(lag_arr)),
            "lag_p90": float(np.percentile(lag_arr, 90)),
            "lag_hist": dict(sorted(lag_hist.items(), key=lambda kv: int(kv[0]))),
        },
        "total_frames": int(total_frames),
        "pred_fidelity": {
            ph: {"frames": fid[ph]["n"],
                 "mae": round(fid[ph]["err"] / max(fid[ph]["n"], 1), 3),
                 "hit_within_05": round(fid[ph]["hit05"] / max(fid[ph]["n"], 1), 4),
                 "hit_within_15": round(fid[ph]["hit15"] / max(fid[ph]["n"], 1), 4)}
            for ph in ("dn", "up", "stale")
        },
        "turn_row": {
            "actual_hist": dict(sorted(turn_hist.items())),
            "ascending_frames": int(turn_mismatch[1]),
            "assumption_mismatch": int(turn_mismatch[0]),
            "assumption_mismatch_rate": round(
                float(turn_mismatch[0]) / max(turn_mismatch[1], 1), 4),
        },
        "death_attrib": {k: (round(v / max(death["n"], 1), 4) if k != "n" else v)
                         for k, v in death.items()},
        "per_episode_scores": [float(s) for s in scores.tolist()],
        "per_episode_steps": steps_arr.tolist(),
        "drop_detail": drop_detail,
        "score_histogram": {str(int(k)): int((scores == k).sum())
                            for k in sorted(set(scores.tolist()))},
    }
    return out


def print_ten(r):
    print("=" * 78)
    print("第 %d 轮前向：%d 局，seed=%d，sticky=%.1f，单局上限 %d 步，耗时 %.1fs，总帧 %d"
          % (r["round"], r["episodes"], r["seed"], r["sticky"], r["max_steps"],
             r["elapsed_sec"], r["total_frames"]))
    print("权重 md5=%s；env md5=%s；encode6 md5=%s"
          % (r["weights_md5"][:12], r["env_md5"][:12], r["encode6_md5"][:12]))
    print("-" * 78)
    print("【1】平均得分 %.4f，标准差 %.4f（标准误 %.3f ⇒ 噪声带 ±%.2f，可分阈值 ±%.2f）；"
          "最小 %.0f / 中位 %.0f / 最大 %.0f"
          % (r["score_mean"], r["score_std"], r["score_se"], r["noise_band"],
             r["separable"], r["score_min"], r["score_median"], r["score_max"]))
    print("【★】触顶统计：跑满 1 万步 %d 局（占 %.2f%%）"
          % (r["n_max_steps_episodes"], 100.0 * r["max_steps_share"]))
    print("【2】步数：中位 %d，最长 %d，平均 %.2f（最短 %d）"
          % (r["steps_median"], r["steps_max"], r["steps_mean"], r["steps_min"]))
    print("【3】动作频率：%s" % " ".join("a%d=%.3f" % (i, v) for i, v in enumerate(r["action_freq"])))
    sd = r["side_action_dist"]
    print("【4】球相对挡板 → 动作分布：左 %d 帧 a1=%.2f a3=%.2f 不动=%.2f | 对齐 %d 帧 a1=%.2f a3=%.2f 不动=%.2f | 右 %d 帧 a1=%.2f a3=%.2f 不动=%.2f"
          % (sd["left"]["frames"], sd["left"]["action_dist"][1], sd["left"]["action_dist"][3],
             sd["left"]["action_dist"][0],
             sd["aligned"]["frames"], sd["aligned"]["action_dist"][1],
             sd["aligned"]["action_dist"][3], sd["aligned"]["action_dist"][0],
             sd["right"]["frames"], sd["right"]["action_dist"][1],
             sd["right"]["action_dist"][3], sd["right"]["action_dist"][0]))
    print("【5】掉球列分布：%s  合计 %d 次；掉球时挡板列 %s"
          % (r["drop_column_hist"], r["n_drops"], r["drop_paddle_col_hist"]))
    print("【6】挡板每列停留占比：%s" % ["%.3f" % v for v in r["paddle_col_occupancy"]])
    print("【7】落点误差五档：")
    for g in r["gap_bins"]:
        print("     %-7s 帧 %6d (%.3f)  掉球 %3d (占 %.3f)  每帧掉球率 %.5f"
              % (g["label"], g["frames"], g["frame_share"], g["drops"],
                 g["drop_share"], g["drop_rate_per_frame"]))
    dz = r["deadzone"]
    print("【8】死区：总帧 %d，真实落点≠挡板却判不动 %d 帧（%.4f）"
          % (dz["frames_total"], dz["miss_total"], dz["miss_rate_total"]))
    for ph, lab in (("dn", "下降"), ("up", "上升"), ("stale", "行差0")):
        d = dz["by_phase"][ph]
        print("     %-4s 帧 %6d  漏动 %6d (%.4f)" % (lab, d["frames"], d["miss"], d["miss_rate"]))
    print("     接球事件 %d 次；球已折返而挡板未起步的延迟帧：均值 %.2f 中位 %.0f p90 %.0f"
          % (dz["contacts"], dz["lag_mean"], dz["lag_median"], dz["lag_p90"]))
    pf = r["pred_fidelity"]
    print("【9】落点预测保真度（真实物理模拟含砖块 vs 网络读数，单位：列）：")
    for ph, lab in (("dn", "下降"), ("up", "上升"), ("stale", "行差0")):
        p_ = pf[ph]
        print("     %-4s 帧 %6d  MAE %.3f  |L̂−L|≤0.5 的比例 %.4f  ≤1.5 的比例 %.4f"
              % (lab, p_["frames"], p_["mae"], p_["hit_within_05"], p_["hit_within_15"]))
    tr = r["turn_row"]
    print("     实际折返行分布 %s；上升相帧 %d，模型 b=3 假设与实际不符 %d 帧（%.4f）"
          % (tr["actual_hist"], tr["ascending_frames"], tr["assumption_mismatch"],
             tr["assumption_mismatch_rate"]))
    da = r["death_attrib"]
    print("【10】掉球瞬时归因（%d 次）：已在接球集合却走开 %.4f、已在内仍掉 %.4f、"
          "差 1 列没动 %.4f、差 1 列动了 %.4f、差 ≥2 列 %.4f；sticky 生效 %.4f"
          % (da["n"], da["already_ok_then_moved"], da["already_ok_held"],
             da["one_short_no_move"], da["one_short_moved"], da["far"],
             da["sticky_at_death"]))
    print("=" * 78)


def cmd_round(round_id, diag_path):
    b = budget_load()
    used = b["used"]
    if any(u["round"] == round_id for u in used):
        raise SystemExit("第 %d 轮已经跑过前向（台账里已有记录）；本单不允许重复跑" % round_id)
    if len(used) >= MAX_FORWARD:
        raise SystemExit("前向预算已用满 %d 次，拒绝再跑" % MAX_FORWARD)

    build = load_module("w128b_build", ROOT / "w128b_build.py")
    enc = load_module("w128b_encode6_build", CODE / "encode6.py")
    dpath = Path(diag_path)
    diag = read_json(dpath)

    params = dict(build.P0)
    if round_id > 0:
        prev = DATA / ("w128b_params_round%d.json" % (round_id - 1))
        if prev.exists():
            # 只继承仍存在于 P0 的键，避免上一版遗留的旧键（如 asc_coef / 旧 mask_w）混进来
            params.update({k: v for k, v in read_json(prev).items() if k in build.P0})
    params.update(diag.get("overrides", {}))

    net, prm, comps = build.make_net(enc, params, verbose=True)
    assert build.n_params(net) == build.N_PARAM_EXPECT
    ev = build.evaluate(net, enc, 2.0)
    print("合成状态动作一致率：下降相 %.4f（不含 r=9 %.4f） / 上升相 %.4f（r≥3 %.4f / r<3 %.4f）"
          % (ev["agree_dn"], ev["agree_dn_lt9"], ev["agree_up"],
             ev["agree_up_ge3"], ev["agree_up_lt3"]))

    DATA.mkdir(parents=True, exist_ok=True)
    DIAG.mkdir(parents=True, exist_ok=True)
    np.savez(NPZ, **net)
    (DATA / ("w128b_params_round%d.json" % round_id)).write_text(
        json.dumps(prm, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez(DATA / ("w128b_weights_round%d.npz" % round_id), **net)

    fwd = run_forward(round_id, net, cc=float(prm["C_out"]))
    fwd["diag_source"] = str(dpath)
    fwd["synth_agree"] = dict(dn=round(ev["agree_dn"], 4), dn_lt9=round(ev["agree_dn_lt9"], 4),
                              up=round(ev["agree_up"], 4), up_ge3=round(ev["agree_up_ge3"], 4),
                              up_lt3=round(ev["agree_up_lt3"], 4),
                              allr=round(ev["agree_all"], 4))
    fwd["params_snapshot"] = "w128b_round_data/w128b_params_round%d.json" % round_id
    l1 = build.readout_l1(prm)
    fwd["readout_l1"] = {k: round(float(v), 3) for k, v in l1.items()}
    (DATA / ("w128b_round%d_forward.json" % round_id)).write_text(
        json.dumps(fwd, ensure_ascii=False, indent=2), encoding="utf-8")
    (DIAG / ("w128b_round%d_result.json" % round_id)).write_text(
        json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")

    b["used"].append({"round": round_id, "seed": fwd["seed"], "episodes": fwd["episodes"],
                      "score_mean": fwd["score_mean"], "score_std": fwd["score_std"],
                      "noise_band": fwd["noise_band"],
                      "max_steps_share": fwd["max_steps_share"],
                      "weights_md5": fwd["weights_md5"],
                      "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    budget_save(b)
    print_ten(fwd)
    print("前向预算：已用 %d / %d 次" % (len(b["used"]), MAX_FORWARD))
    cmd_append(round_id)


def cmd_append(round_id):
    """把第 k 轮的记录（前向数据 + 诊断 JSON）追加进 w128b_forward_log.md。"""
    fwd = read_json(DATA / ("w128b_round%d_forward.json" % round_id))
    dpath = DIAG / ("w128b_round%d_result.json" % round_id)
    diag = read_json(dpath) if dpath.exists() else {}
    prev = None
    if round_id > 0:
        pp = DATA / ("w128b_round%d_forward.json" % (round_id - 1))
        if pp.exists():
            prev = read_json(pp)["score_mean"]
    dz = fwd["deadzone"]
    band, sepa = fwd["noise_band"], fwd["separable"]

    L = []
    L.append("### ROUND %d" % round_id)
    L.append("")
    L.append("- **before**：%s" % ("无（第 0 轮，补全版初建）" if prev is None
                                   else "%.3f（第 %d 轮的 200 局均值）" % (prev, round_id - 1)))
    L.append("- **after**：**%.3f**（200 局均值，标准差 %.3f，标准误 %.3f，seed=%d，"
             "中位步数 %d，掉球 %d 局）"
             % (fwd["score_mean"], fwd["score_std"], fwd["score_se"], fwd["seed"],
                fwd["steps_median"], fwd["n_drops"]))
    L.append("- **noise_band**：**±%.2f**（按当轮现场估计：逐局 sd %.2f ⇒ 标准误 %.3f，"
             "95%% 带 ±%.2f）；可分阈值取半带 **±%.2f**"
             % (band, fwd["score_std"], fwd["score_se"], band, sepa))
    if prev is not None:
        dlt = fwd["score_mean"] - prev
        L.append("- **与上一轮差**：%+.3f ⇒ %s（阈值 ±%.2f）"
                 % (dlt, "**可分辨**" if abs(dlt) > sepa else "**不可分**", sepa))
    L.append("- **触顶统计（★第八项）**：跑满 10,000 步 **%d 局**（占 **%.2f%%**）；"
             "96 那版是 8.60%%" % (fwd["n_max_steps_episodes"], 100.0 * fwd["max_steps_share"]))
    L.append("- **权重 md5**：`%s`（前向耗时 %.1fs，总帧 %d；合成状态一致率 下降 %.4f / 上升 %.4f）"
             % (fwd["weights_md5"][:12], fwd["elapsed_sec"], fwd["total_frames"],
                fwd["synth_agree"]["dn"], fwd["synth_agree"]["up"]))
    L.append("- **w3 读数 L1**：上升 %.1f / 回弹 %.1f / 深度2 %.1f"
             % (fwd["readout_l1"]["asc"], fwd["readout_l1"]["bounce"],
                fwd["readout_l1"]["depth2"]))
    L.append("- **diagnosis**：%s" % (diag.get("diagnosis") or "（缺）"))
    L.append("- **change**：%s" % (diag.get("change_summary") or "（缺）"))
    if diag.get("unit_ids"):
        L.append("- **对应单元编号**：%s" % diag["unit_ids"])
    if prev is not None:
        L.append("- **separable**：改动幅度 %+.3f，**%s**（当轮半带 ±%.2f 以内一律写“不可分”，"
                 "不得宣称有效）"
                 % (fwd["score_mean"] - prev,
                    "超过阈值" if abs(fwd["score_mean"] - prev) > sepa else "不可分", sepa))
    else:
        L.append("- **separable**：第 0 轮无 before，本段只记读数，不做可分辨性判定")
    L.append("")
    L.append("本轮十项原始读数：")
    L.append("")
    L.append("| 项 | 值 |")
    L.append("|:---|:---|")
    L.append("| 1 平均得分 ± 标准差 | %.3f ± %.3f（最小 %.0f，中位 %.0f，最大 %.0f） |"
             % (fwd["score_mean"], fwd["score_std"], fwd["score_min"], fwd["score_median"],
                fwd["score_max"]))
    L.append("| ★ 触顶（跑满 1 万步） | %d 局，占 %.2f%% |"
             % (fwd["n_max_steps_episodes"], 100.0 * fwd["max_steps_share"]))
    L.append("| 2 步数 | 中位 %d，最长 %d，平均 %.2f，最短 %d |"
             % (fwd["steps_median"], fwd["steps_max"], fwd["steps_mean"], fwd["steps_min"]))
    L.append("| 3 动作频率 | %s |"
             % " ".join("a%d=%.3f" % (i, v) for i, v in enumerate(fwd["action_freq"])))
    sdx = fwd["side_action_dist"]
    L.append("| 4 球相对挡板 | 左 %d 帧 → a1=%.2f a3=%.2f 不动=%.2f；对齐 %d 帧 → a1=%.2f a3=%.2f 不动=%.2f；右 %d 帧 → a1=%.2f a3=%.2f 不动=%.2f |"
             % (sdx["left"]["frames"], sdx["left"]["action_dist"][1],
                sdx["left"]["action_dist"][3], sdx["left"]["action_dist"][0],
                sdx["aligned"]["frames"], sdx["aligned"]["action_dist"][1],
                sdx["aligned"]["action_dist"][3], sdx["aligned"]["action_dist"][0],
                sdx["right"]["frames"], sdx["right"]["action_dist"][1],
                sdx["right"]["action_dist"][3], sdx["right"]["action_dist"][0]))
    L.append("| 5 掉球列分布 | %s（合计 %d 次）；掉球时挡板列 %s |"
             % (fwd["drop_column_hist"], fwd["n_drops"], fwd["drop_paddle_col_hist"]))
    L.append("| 6 挡板每列停留占比 | %s |"
             % " ".join("%.3f" % v for v in fwd["paddle_col_occupancy"]))
    L.append("| 8 死区（真实落点≠挡板却判不动） | 总 %d/%d 帧（%.4f）；下降 %d/%d（%.4f）、上升 %d/%d（%.4f）、行差0 %d/%d（%.4f） |"
             % (dz["miss_total"], dz["frames_total"], dz["miss_rate_total"],
                dz["by_phase"]["dn"]["miss"], dz["by_phase"]["dn"]["frames"],
                dz["by_phase"]["dn"]["miss_rate"],
                dz["by_phase"]["up"]["miss"], dz["by_phase"]["up"]["frames"],
                dz["by_phase"]["up"]["miss_rate"],
                dz["by_phase"]["stale"]["miss"], dz["by_phase"]["stale"]["frames"],
                dz["by_phase"]["stale"]["miss_rate"]))
    L.append("")
    L.append("第七项（落点误差五档，球列 − 挡板列的带符号差）：")
    L.append("")
    L.append("| 档 | 帧数 | 帧占比 | 掉球次数 | 占全部掉球 | 每帧掉球率 |")
    L.append("|:---:|:---:|:---:|:---:|:---:|:---:|")
    for g in fwd["gap_bins"]:
        L.append("| %s | %d | %.3f | %d | %.3f | %.5f |"
                 % (g["label"], g["frames"], g["frame_share"], g["drops"],
                    g["drop_share"], g["drop_rate_per_frame"]))
    L.append("")
    L.append("第八项（死区反馈；接球事件 %d 次，球已折返而挡板未起步的延迟帧：均值 %.2f、中位 %.0f、p90 %.0f）："
             % (dz["contacts"], dz["lag_mean"], dz["lag_median"], dz["lag_p90"]))
    L.append("")
    L.append("| 相位 | 帧数 | 漏动帧数 | 漏动率 |")
    L.append("|:---:|:---:|:---:|:---:|")
    for ph, lab in (("dn", "下降相"), ("up", "上升相"), ("stale", "行差 0（接球帧等）")):
        d = dz["by_phase"][ph]
        L.append("| %s | %d | %d | %.4f |" % (lab, d["frames"], d["miss"], d["miss_rate"]))
    L.append("")
    L.append("延迟帧分布：%s" % dz["lag_hist"])
    pf = fwd.get("pred_fidelity", {})
    tr = fwd.get("turn_row", {})
    if pf:
        L.append("")
        L.append("第九项（落点预测保真度：用当前砖块图按游戏规则逐步模拟出真实接触列，"
                 "与网络读数 L̂ 对比；单位列）：")
        L.append("")
        L.append("| 相位 | 帧数 | MAE | ｜L̂−L｜≤0.5 | ≤1.5 |")
        L.append("|:---:|:---:|:---:|:---:|:---:|")
        for ph, lab in (("dn", "下降相"), ("up", "上升相"), ("stale", "行差 0")):
            p_ = pf.get(ph, {})
            L.append("| %s | %d | %.3f | %.4f | %.4f |"
                     % (lab, p_.get("frames", 0), p_.get("mae", float("nan")),
                        p_.get("hit_within_05", float("nan")),
                        p_.get("hit_within_15", float("nan"))))
        L.append("")
        L.append("实际折返行分布：%s；上升相帧 %d，模型 b=3 假设与实际不符 %d 帧（%.4f）。"
                 % (tr.get("actual_hist", {}), tr.get("ascending_frames", 0),
                    tr.get("assumption_mismatch", 0),
                    tr.get("assumption_mismatch_rate", float("nan"))))
    da = fwd.get("death_attrib", {})
    if da:
        L.append("")
        L.append("第十项（掉球瞬时归因，%d 次；最后一帧挡板与接球集合 {球列, 球列+方向} 的关系）："
                 % da.get("n", 0))
        L.append("")
        L.append("| 情形 | 占比 |")
        L.append("|:---|:---:|")
        L.append("| 挡板已在接球集合内、却因最后一帧的动作走开 | %.4f |"
                 % da.get("already_ok_then_moved", float("nan")))
        L.append("| 挡板已在接球集合内、没动（不该发生，出现即说明判定有误） | %.4f |"
                 % da.get("already_ok_held", float("nan")))
        L.append("| 差 1 列、最后一帧没动（该动没动） | %.4f |"
                 % da.get("one_short_no_move", float("nan")))
        L.append("| 差 1 列、最后一帧动了但方向不对 | %.4f |"
                 % da.get("one_short_moved", float("nan")))
        L.append("| 差 ≥2 列（来不及 / 根本没对） | %.4f |" % da.get("far", float("nan")))
        L.append("| 最后一帧 sticky 生效（10%% 粘性重复上一动作） | %.4f |"
                 % da.get("sticky_at_death", float("nan")))
    L.append("")
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("已把 ROUND %d 追加进 %s" % (round_id, LOG.name))


def cmd_ledger():
    print(json.dumps(budget_load(), ensure_ascii=False, indent=2))


def cmd_assemble():
    """汇总 w128b_rounds.json，并给 w128b_forward_log.md 追加曲线判读与结论段。"""
    rounds = []
    for k in range(MAX_FORWARD):
        p = DATA / ("w128b_round%d_forward.json" % k)
        if not p.exists():
            continue
        f = read_json(p)
        dp = DIAG / ("w128b_round%d_result.json" % k)
        d = read_json(dp) if dp.exists() else {}
        prev = rounds[-1]["score_mean"] if rounds else None
        rounds.append({
            "round": k, "seed": f["seed"], "episodes": f["episodes"],
            "score_mean": f["score_mean"], "score_std": f["score_std"],
            "score_se": f.get("score_se"), "noise_band": f["noise_band"],
            "separable_threshold": f["separable"],
            "score_min": f["score_min"], "score_median": f["score_median"],
            "score_max": f["score_max"], "steps_median": f["steps_median"],
            "steps_mean": f["steps_mean"], "steps_max": f["steps_max"],
            "n_max_steps_episodes": f["n_max_steps_episodes"],
            "max_steps_share": f["max_steps_share"],
            "n_drops": f["n_drops"], "action_freq": f["action_freq"],
            "drop_column_hist": f["drop_column_hist"],
            "paddle_col_occupancy": f["paddle_col_occupancy"],
            "gap_bins": f["gap_bins"], "deadzone": f["deadzone"],
            "death_attrib": f.get("death_attrib"),
            "pred_fidelity": f.get("pred_fidelity"), "turn_row": f.get("turn_row"),
            "synth_agree": f.get("synth_agree"), "readout_l1": f.get("readout_l1"),
            "total_frames": f["total_frames"], "elapsed_sec": f["elapsed_sec"],
            "weights_md5": f["weights_md5"], "env_md5": f["env_md5"],
            "encode6_md5": f["encode6_md5"],
            "before": prev,
            "delta_vs_before": None if prev is None else round(f["score_mean"] - prev, 4),
            "separable": None if prev is None else bool(
                abs(f["score_mean"] - prev) > f["separable"]),
            "title": d.get("title", ""), "diagnosis": d.get("diagnosis", ""),
            "change_summary": d.get("change_summary", ""),
            "unit_ids": d.get("unit_ids", ""),
            "overrides": d.get("overrides", {}),
            "evidence": "w128b_round_data/w128b_round%d_forward.json" % k,
        })
    ROUNDS.write_text(json.dumps(rounds, ensure_ascii=False, indent=2), encoding="utf-8")

    best = max(rounds, key=lambda r: r["score_mean"])
    L = ["", "## 五、曲线判读", "",
         "| 轮 | 配置要点 | seed | 200 局均值 | 标准差 | 噪声带 | 中位步数 | 触顶占比 | 下降/上升一致率 | 权重 md5 |",
         "|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|"]
    for r in rounds:
        sa = r.get("synth_agree") or {}
        L.append("| R%d | %s | %d | **%.3f** | %.3f | ±%.1f | %d | %.2f%% | %.3f / %.3f | `%s` |"
                 % (r["round"], (r["title"] or "")[:26], r["seed"], r["score_mean"],
                    r["score_std"], r["noise_band"], r["steps_median"],
                    100.0 * r["max_steps_share"],
                    sa.get("dn", float("nan")), sa.get("up", float("nan")),
                    r["weights_md5"][:12]))
    L += ["",
          "最好的一轮是 R%d：**%.3f**（seed=%d，200 局，当轮噪声带 ±%.2f）。"
          % (best["round"], best["score_mean"], best["seed"], best["noise_band"]),
          "",
          "逐轮差分见每段 ROUND 的 before/after/noise_band/separable 四行；"
          "同一份权重的重复读数在报告末段单列，作为比理论带更可信的经验噪声尺。", ""]
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("已写 %s（%d 轮）并追加判读段" % (ROUNDS.name, len(rounds)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--diag", type=str, default=None)
    ap.add_argument("--append", type=int, default=None)
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--ledger", action="store_true")
    a = ap.parse_args()
    if a.round is not None:
        if not a.diag:
            raise SystemExit("--round 必须配 --diag <诊断 JSON>")
        cmd_round(a.round, a.diag)
    elif a.append is not None:
        cmd_append(a.append)
    elif a.assemble:
        cmd_assemble()
    elif a.ledger:
        cmd_ledger()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
