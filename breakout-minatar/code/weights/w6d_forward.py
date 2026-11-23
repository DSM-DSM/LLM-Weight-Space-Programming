#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w6d 前向评估：每次 100 局，产出七项反馈。**每次调用消耗 1 次前向预算，上限 10 次。**

口径（与本组前几轮评估一致，照 eval_robust.py / w6c_forward.py）：
  - 环境：仓库内作者原版 code/env/minatar_breakout.py（未修改，脚本打印 md5）；
    外层包装与 code/env/minatar_environment.py 的 Environment 逐行等价（sticky 抽样走同一个
    RandomState、last_action 跨局保留、seed() 同时种 env.random 与自身 random）。
  - 编码：code/env/encode6.py 的 encode()（完整 6 通道，未修改，脚本打印 md5），展平 600 维。
  - env.seed(100+k)，k 为轮次；动作从 softmax 采样，np.random.default_rng(100+k)；
    sticky=0.1；单局上限 10,000 步。

七项反馈：
  1 平均得分 ± 标准差      2 步数分布        3 六个动作频率
  4 球在挡板左/对齐/右时的动作分布           5 掉球列分布     6 挡板每列停留占比
  7 落点误差：每个掉球回合的「球列 − 挡板列」带符号差，分五档
    （≤−4 / −3~−2 / −1~+1 / +2~+3 / ≥+4），给各档次数与掉球率
    （掉球率 = 该档掉球次数 / 该档出现的帧数；另给该档占全部掉球的比例）

用法：
    python w6d_forward.py --round k        # 跑第 k 轮前向（k = 0..9）
    python w6d_forward.py --append k       # 把第 k 轮的记录追加进 w6d_forward_log.md
    python w6d_forward.py --ledger         # 只读：列出已消耗的前向次数

纪律：budget 台账写进 w6d_forward_budget.json；多于 10 次或重复轮次直接拒绝运行。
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
NPZ = ROOT / "w6d_dsh.npz"
DATA = ROOT / "w6d_round_data"
PROJ = ROOT.parent.parent                                # code/weights → code → breakout-minatar
DIAG = PROJ / "results" / "weights" / "w6d_diag"         # 诊断 JSON 已随 results 重组并入 results/weights/
BUDGET = ROOT / "w6d_forward_budget.json"
ROUNDS = ROOT / "w6d_rounds.json"
LOG = ROOT / "w6d_forward_log.md"

MAX_FORWARD = 10
EPISODES = 100
MAX_STEPS = 10000
STICKY = 0.1
GAP_EDGES = [-99, -4, -1.5, 1.5, 4, 99]     # 五档：≤−4 / −3~−2 / −1~+1 / +2~+3 / ≥+4
GAP_LABELS = ["≤−4", "−3~−2", "−1~+1", "+2~+3", "≥+4"]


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


def budget_load():
    if BUDGET.exists():
        return json.loads(BUDGET.read_text(encoding="utf-8"))
    return {"max_forward": MAX_FORWARD, "used": [],
            "note": "w6d 前向预算台账：每跑一次 100 局记一条"}


def budget_save(d):
    BUDGET.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")


def gap_bin(gap):
    for i in range(len(GAP_EDGES) - 1):
        if GAP_EDGES[i] < gap <= GAP_EDGES[i + 1]:
            return i
    return len(GAP_LABELS) - 1


def run_forward(round_id, episodes=EPISODES):
    mb = load_module("w6d_minatar_breakout", CODE / "minatar_breakout.py")
    enc = load_module("w6d_encode6", CODE / "encode6.py")
    md5_env = hashlib.md5((CODE / "minatar_breakout.py").read_bytes()).hexdigest()
    md5_enc = hashlib.md5((CODE / "encode6.py").read_bytes()).hexdigest()
    md5_npz = hashlib.md5(NPZ.read_bytes()).hexdigest()

    z = np.load(NPZ)
    w1, b1, w2, b2, w3, b3 = (z[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3"))

    seed = 100 + round_id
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

    t0 = time.time()
    TAIL = 8
    for ep in range(episodes):
        env.reset()
        done, steps, tot = False, 0, 0.0
        seen_side = {"left": 0, "aligned": 0, "right": 0}
        last_gap_bin = None
        tail = []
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
            tr = np.argwhere(stf[:, :, 2])
            drop_detail.append({
                "ep": ep, "score": float(tot), "steps": int(steps),
                "drop_col": col, "paddle_col": pad, "gap_ball_minus_paddle": col - pad,
                "gap_bin": GAP_LABELS[gap_bin(col - pad)],
                "ball_last_y": int(tr[0][0]) if len(tr) else -1,
                "ball_last_x": int(tr[0][1]) if len(tr) else -1,
                # 掉球前 8 帧轨迹：t, 球行, 球列, 轨迹行, 轨迹列, 挡板列, 动作, logitR-L, logitStay
                "tail": tail,
            })
        else:
            n_max_steps += 1

    scores = np.asarray(scores, dtype=np.float64)
    steps_arr = np.asarray(steps_list, dtype=np.int64)
    total_drop = int(gap_drops.sum())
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
        "score_std": round(float(scores.std(ddof=1)), 4),
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "score_median": float(np.median(scores)),
        "n_max_steps_episodes": int(n_max_steps),
        "steps_median": int(np.median(steps_arr)),
        "steps_max": int(steps_arr.max()),
        "steps_mean": round(float(steps_arr.mean()), 2),
        "steps_min": int(steps_arr.min()),
        "action_freq": [round(float(c) / max(total_frames, 1), 4) for c in act_cnt.tolist()],
        "action_counts": act_cnt.tolist(),
        "side_action_dist": {
            k: {
                "frames": int(side_frames[k]),
                "episodes": int(side_eps[k]),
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
        # 第七项：落点误差五档
        "gap_bins": [{
            "label": GAP_LABELS[i],
            "frames": int(gap_frames[i]),
            "frame_share": round(float(gap_frames[i]) / max(total_frames, 1), 4),
            "drops": int(gap_drops[i]),
            "drop_share": round(float(gap_drops[i]) / max(total_drop, 1), 4),
            "drop_rate_per_frame": round(float(gap_drops[i]) / max(gap_frames[i], 1), 6),
        } for i in range(len(GAP_LABELS))],
        "total_frames": int(total_frames),
        "per_episode_scores": [float(s) for s in scores.tolist()],
        "per_episode_steps": steps_arr.tolist(),
        "drop_detail": drop_detail,
        "score_histogram": {str(int(k)): int((scores == k).sum())
                            for k in sorted(set(scores.tolist()))},
    }
    return out


def print_seven(r):
    print("=" * 78)
    print("第 %d 轮前向：%d 局，seed=%d，sticky=%.1f，单局上限 %d 步，耗时 %.1fs，总帧 %d"
          % (r["round"], r["episodes"], r["seed"], r["sticky"], r["max_steps"],
             r["elapsed_sec"], r["total_frames"]))
    print("权重 md5=%s；env md5=%s；encode6 md5=%s"
          % (r["weights_md5"][:12], r["env_md5"][:12], r["encode6_md5"][:12]))
    print("-" * 78)
    print("【1】平均得分 %.4f，标准差 %.4f（最小 %.0f / 中位 %.0f / 最大 %.0f）；跑满 1 万步 %d 局"
          % (r["score_mean"], r["score_std"], r["score_min"], r["score_median"],
             r["score_max"], r["n_max_steps_episodes"]))
    print("【2】步数：中位 %d，最长 %d，平均 %.2f（最短 %d）"
          % (r["steps_median"], r["steps_max"], r["steps_mean"], r["steps_min"]))
    print("【3】动作频率：%s" % " ".join("a%d=%.3f" % (i, v) for i, v in enumerate(r["action_freq"])))
    print("【4】球相对挡板 → 动作分布：")
    for k, lab in (("left", "球在左"), ("aligned", "对齐  "), ("right", "球在右")):
        d = r["side_action_dist"][k]
        print("     %s frames=%5d episodes=%3d share=%.3f 动作 %s"
              % (lab, d["frames"], d["episodes"], d["frame_share"],
                 " ".join("a%d=%.2f" % (i, v) for i, v in enumerate(d["action_dist"]))))
    print("【5】掉球列分布：%s  合计 %d 次" % (r["drop_column_hist"], r["n_drops"]))
    print("     掉球时挡板列：%s" % r["drop_paddle_col_hist"])
    print("【6】挡板每列停留占比：%s" % ["%.3f" % v for v in r["paddle_col_occupancy"]])
    print("【7】落点误差五档：")
    for g in r["gap_bins"]:
        print("     %-7s 帧 %6d (%.3f)  掉球 %3d (占 %.3f)  每帧掉球率 %.5f"
              % (g["label"], g["frames"], g["frame_share"], g["drops"],
                 g["drop_share"], g["drop_rate_per_frame"]))
    print("     得分分布：%s" % r["score_histogram"])
    print("=" * 78)


def cmd_round(round_id):
    b = budget_load()
    used = b["used"]
    if any(u["round"] == round_id for u in used):
        raise SystemExit("第 %d 轮已经跑过前向（台账里已有记录）；本单不允许重复跑" % round_id)
    if len(used) >= MAX_FORWARD:
        raise SystemExit("前向预算已用满 %d 次，拒绝再跑" % MAX_FORWARD)
    r = run_forward(round_id)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / ("w6d_round%d_forward.json" % round_id)).write_text(
        json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    b["used"].append({"round": round_id, "seed": r["seed"], "episodes": r["episodes"],
                      "score_mean": r["score_mean"], "weights_md5": r["weights_md5"],
                      "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    budget_save(b)
    print_seven(r)
    print("前向预算：已用 %d / %d 次" % (len(b["used"]), MAX_FORWARD))


def cmd_append(round_id):
    """把第 k 轮的记录（前向数据 + 诊断 JSON）追加进 w6d_forward_log.md。"""
    fwd = json.loads((DATA / ("w6d_round%d_forward.json" % round_id)).read_text(encoding="utf-8"))
    dpath = DIAG / ("w6d_round%d_diag.json" % round_id)
    diag = json.loads(dpath.read_text(encoding="utf-8")) if dpath.exists() else {}
    prev = None
    if round_id > 0:
        pp = DATA / ("w6d_round%d_forward.json" % (round_id - 1))
        if pp.exists():
            prev = json.loads(pp.read_text(encoding="utf-8"))["score_mean"]

    L = []
    L.append("### ROUND %d" % round_id)
    L.append("")
    L.append("- **before**：%s" % ("无（第 0 轮，初版权重）" if prev is None
                                   else "%.3f（第 %d 轮的 100 局均值）" % (prev, round_id - 1)))
    L.append("- **after**：**%.3f**（100 局均值，标准差 %.3f，seed=%d，中位步数 %d，掉球 %d 局）"
             % (fwd["score_mean"], fwd["score_std"], fwd["seed"], fwd["steps_median"],
                fwd["n_drops"]))
    if prev is not None:
        L.append("- **与上一轮差**：%+.3f" % (fwd["score_mean"] - prev))
    L.append("- **权重 md5**：`%s`（前向耗时 %.1fs，总帧 %d）"
             % (fwd["weights_md5"][:12], fwd["elapsed_sec"], fwd["total_frames"]))
    L.append("- **diagnosis**：%s" % (diag.get("diagnosis") or "（缺）"))
    L.append("- **change**：%s" % (diag.get("change_summary") or "（缺）"))
    if diag.get("unit_ids"):
        L.append("- **对应单元编号**：%s" % diag["unit_ids"])
    L.append("")
    L.append("本轮四项原始读数：")
    L.append("")
    L.append("| 项 | 值 |")
    L.append("|:---|:---|")
    L.append("| 1 平均得分 ± 标准差 | %.3f ± %.3f（最小 %.0f，中位 %.0f，最大 %.0f；跑满 1 万步 %d 局） |"
             % (fwd["score_mean"], fwd["score_std"], fwd["score_min"], fwd["score_median"],
                fwd["score_max"], fwd["n_max_steps_episodes"]))
    L.append("| 2 步数 | 中位 %d，最长 %d，平均 %.2f，最短 %d |"
             % (fwd["steps_median"], fwd["steps_max"], fwd["steps_mean"], fwd["steps_min"]))
    L.append("| 3 动作频率 | %s |"
             % " ".join("a%d=%.3f" % (i, v) for i, v in enumerate(fwd["action_freq"])))
    sd = fwd["side_action_dist"]
    L.append("| 4 球相对挡板 | 左 %d 帧 → a1=%.2f a3=%.2f 不动=%.2f；对齐 %d 帧 → a1=%.2f a3=%.2f 不动=%.2f；右 %d 帧 → a1=%.2f a3=%.2f 不动=%.2f |"
             % (sd["left"]["frames"], sd["left"]["action_dist"][1],
                sd["left"]["action_dist"][3], sd["left"]["action_dist"][0],
                sd["aligned"]["frames"], sd["aligned"]["action_dist"][1],
                sd["aligned"]["action_dist"][3], sd["aligned"]["action_dist"][0],
                sd["right"]["frames"], sd["right"]["action_dist"][1],
                sd["right"]["action_dist"][3], sd["right"]["action_dist"][0]))
    L.append("| 5 掉球列分布 | %s（合计 %d 次） |"
             % (fwd["drop_column_hist"], fwd["n_drops"]))
    L.append("| 6 挡板每列停留占比 | %s |"
             % " ".join("%.3f" % v for v in fwd["paddle_col_occupancy"]))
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
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("已把 ROUND %d 追加进 %s" % (round_id, LOG.name))


def cmd_ledger():
    print(json.dumps(budget_load(), ensure_ascii=False, indent=2))


def cmd_assemble():
    """汇总 w6d_rounds.json，并给 w6d_forward_log.md 追加曲线判读与结论段。"""
    rounds = []
    for k in range(MAX_FORWARD):
        p = DATA / ("w6d_round%d_forward.json" % k)
        if not p.exists():
            continue
        f = json.loads(p.read_text(encoding="utf-8"))
        dp = DIAG / ("w6d_round%d_diag.json" % k)
        d = json.loads(dp.read_text(encoding="utf-8")) if dp.exists() else {}
        prev = rounds[-1]["score_mean"] if rounds else None
        rounds.append({
            "round": k, "seed": f["seed"], "episodes": f["episodes"],
            "score_mean": f["score_mean"], "score_std": f["score_std"],
            "score_min": f["score_min"], "score_median": f["score_median"],
            "score_max": f["score_max"], "steps_median": f["steps_median"],
            "steps_mean": f["steps_mean"], "steps_max": f["steps_max"],
            "n_max_steps_episodes": f["n_max_steps_episodes"],
            "n_drops": f["n_drops"], "action_freq": f["action_freq"],
            "drop_column_hist": f["drop_column_hist"],
            "paddle_col_occupancy": f["paddle_col_occupancy"],
            "gap_bins": f["gap_bins"],
            "total_frames": f["total_frames"], "elapsed_sec": f["elapsed_sec"],
            "weights_md5": f["weights_md5"], "env_md5": f["env_md5"],
            "encode6_md5": f["encode6_md5"],
            "before": prev,
            "delta_vs_before": None if prev is None else round(f["score_mean"] - prev, 4),
            "title": d.get("title", ""), "diagnosis": d.get("diagnosis", ""),
            "change_summary": d.get("change_summary", ""),
            "unit_ids": d.get("unit_ids", ""), "valid_round": d.get("valid_round", None),
            "evidence": d.get("evidence", ""),
            "feedback_raw": "w6d_round_data/w6d_round%d_forward.json" % k,
        })
    ROUNDS.write_text(json.dumps(rounds, ensure_ascii=False, indent=2), encoding="utf-8")

    base = [r for r in rounds if r["title"].startswith(("初版", "收尾", "退回"))]
    base_means = [r["score_mean"] for r in base]
    best = max(rounds, key=lambda r: r["score_mean"])
    L = ["", "## 三、曲线判读", "",
         "| 轮 | 配置要点 | seed | 100 局均值 | 标准差 | 中位步数 | 最长步数 | 权重 md5 |",
         "|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---|"]
    for r in rounds:
        L.append("| R%d | %s | %d | **%.3f** | %.3f | %d | %d | `%s` |"
                 % (r["round"], (r["title"] or "")[:22], r["seed"], r["score_mean"],
                    r["score_std"], r["steps_median"], r["steps_max"],
                    r["weights_md5"][:12]))
    L += ["", "同配置（纯四族乘积项 + 阈值累加，权重逐位相同）的三次独立读数：%s → 均值 **%.2f**、极差 %.2f。"
          % (" / ".join("%.2f" % v for v in base_means),
             sum(base_means) / len(base_means),
             max(base_means) - min(base_means)), "",
          "对照：上一版 w6c（600→32→32→6，20,486 参数，同 10 次前向）= **7.918**；"
          "零前向 = 2.030；手工 PD = 11.040。", "",
          "| 比较 | 算式 |",
          "|:---|:---|",
          "| 相对上一版 w6c | %.2f / 7.918 = **%.2f×**，差 %+.3f |"
          % (sum(base_means) / len(base_means), (sum(base_means) / len(base_means)) / 7.918,
             sum(base_means) / len(base_means) - 7.918),
          "| 相对零前向 | %.2f / 2.030 = **%.2f×** |"
          % (sum(base_means) / len(base_means), (sum(base_means) / len(base_means)) / 2.030),
          "| 相对手工 PD（11.040） | %.2f / 11.040 = **%.2f×**，差 %+.3f |"
          % (sum(base_means) / len(base_means), (sum(base_means) / len(base_means)) / 11.040,
             sum(base_means) / len(base_means) - 11.040),
          "",
          "读法（三条，按证据不按期望）：", "",
          "1. **乘积项是真的：落点估计在下降相是解析精确的。** 四个线性形（ξ=球列−球行+8、ρ=19−ξ、"
          "ξ⁻=球列+球行−8、ρ⁻=−ξ⁻−1）各 10 个等距阈值，同族指示之和在整数落点上恰为 2L−10；"
          "合成状态网格（含贴墙停留帧）上，下降相动作与「瞄准 c8」的一致率 **0.9911**，"
          "而把方向选通与第二族线性形拆掉（同一线性形的 40 个阈值 = 纯加宽单元）后掉到 **0.498**。"
          "h2 的 64 维特征对落点列做线性回归：测试集 R² = **0.9967**；同一回归换成 600 维原始输入 "
          "R² = −0.081、只给球列 R² = 0.163（见 w6d_bilinear.json）。",
          "",
          "2. **100 局尺度的噪声约 ±10 分，小于此量级的改动一律不宣称有效。** 同一份权重三次读数 "
          "%s，极差 %.2f；所以第 2 轮（30.69，贴墙修正）与第 8 轮（39.63，折叠门前推）都不能算"
          "「有效改动」，只能算「与基线不可分」；而第 3/4/5/7 轮（0.51 / 1.45 / 3.29 / 18.84）"
          "跌出噪声带，是可以确认为有害的。"
          % (" / ".join("%.2f" % v for v in base_means), max(base_means) - min(base_means)),
          "",
          "3. **剩下的天花板是「挡板起步晚 2~3 帧」，且 64 个单元装不下它。** 掉球前 8 帧轨迹显示挡板"
          "追击时是满速的（7 帧走 7 列），但球一个来回要把落点推出去 9~10 列，挡板正好需要 9~10 帧；"
          "而接球那一帧行差为 0，四族给出的落点估计等于挡板当前位置，读数落进死区判「不动」，"
          "于是每轮固定丢 2~3 帧、最后差 1~2 列。要补这 2~3 帧必须做上升相预测，而上升相同样需要"
          "「直飞 + 回弹」四族（否则 ξ↑ 超过 9 时会把落点估到墙外）—— 那是 24 个单元，"
          "加上下降相 40 + 挡板 9 + 方向 2 = 75 > 64。第 4/5 轮用 12 个单元做的粗上升族，"
          "正是因为缺回弹族而崩到 1.45 / 3.29。", "",
          "## 四、纪律与台账", "",
          "- 前向 **10 次，一次不多**（台账 `w6d_forward_budget.json` 逐条记录 round / seed / 100 局均值 / 权重 md5）。",
          "- 全程无梯度、无训练、无随机搜索：所有权重都是 `w6d_build.py` 里结构常数的解析函数，"
          "校准只有两件事——把阈值放到某个物理量上、让读数在「落点 = 挡板」处归零（解方程，不是搜索）。",
          "- 未修改 `code/env/encode6.py`、`code/env/minatar_breakout.py` 与任何既有 npz（md5 逐轮记录在回合 JSON 里："
          "encode6 `%s`、env `%s`）。" % (rounds[-1]["encode6_md5"][:12], rounds[-1]["env_md5"][:12]),
          "- 未跑 1,000 局终评（不在本单范围）。",
          "- 每轮权重快照：`w6d_round_data/w6d_weights_round{k}.npz`（k = 2..9）；"
          "第 0/6/9 轮逐位相同，可用 `python w6d_build.py` 重建。",
          "- 第 3 轮的 0.51 与第 1 轮的 20.07 各有一个实现 bug（β 校准吃掉方向相关项、贴墙修正幅度取错），"
          "已在各自 ROUND 段如实标出，未粉饰为「策略失败」。",
          ""]
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("已写 %s（%d 轮）并追加判读段" % (ROUNDS.name, len(rounds)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--append", type=int, default=None)
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--ledger", action="store_true")
    a = ap.parse_args()
    if a.round is not None:
        cmd_round(a.round)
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
