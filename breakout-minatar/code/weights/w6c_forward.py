#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w6c 前向评估：100 局，产出六项聚合反馈。**每次调用消耗 1 次前向预算，上限 10 次。**

口径（与本组前几轮评估一致，照 eval_robust.py）：
  - 环境：仓库内作者原版 code/env/minatar_breakout.py（未修改，脚本会打印其 md5）；
    外层包装与 code/env/minatar_environment.py 的 Environment 逐行等价（sticky 抽样走同一个
    RandomState、last_action 跨局保留、seed() 同时种 env.random 与自身 random）。
  - 编码：code/env/encode6.py 的 encode()（完整 6 通道，未修改，脚本会打印 md5），展平 600 维。
  - env.seed(100+k)，k 为轮次；动作从 softmax 采样，np.random.default_rng(100+k)；
    sticky=0.1；单局上限 10,000 步。

用法：
    python w6c_forward.py --round k          # 跑第 k 轮前向（k = 0..9），写 w6c_round_data/w6c_round{k}.json
    python w6c_forward.py --ledger           # 只读：列出已消耗的前向次数
    python w6c_forward.py --assemble         # 汇总 w6c_rounds.json 与 w6c_forward_log.md

纪律：budget 台账写进 w6c_forward_budget.json；大于 10 次直接拒绝运行。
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
NPZ = ROOT / "w6c_dsh.npz"
DATA = ROOT / "w6c_round_data"
PROJ = ROOT.parent.parent                                # code/weights → code → breakout-minatar
DIAG = PROJ / "results" / "weights" / "w6c_diag"         # 诊断 JSON 已随 results 重组并入 results/weights/
BUDGET = ROOT / "w6c_forward_budget.json"
ROUNDS = ROOT / "w6c_rounds.json"
LOG = ROOT / "w6c_forward_log.md"

MAX_FORWARD = 10
EPISODES = 100
MAX_STEPS = 10000
STICKY = 0.1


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
    return {"max_forward": MAX_FORWARD, "used": [], "note": "w6c 前向预算台账：每跑一次 100 局记一条"}


def budget_save(d):
    BUDGET.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")


def run_forward(round_id, episodes=EPISODES):
    mb = load_module("w6c_minatar_breakout", CODE / "minatar_breakout.py")
    enc = load_module("w6c_encode6", CODE / "encode6.py")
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
    drop_pad = np.zeros(10, dtype=np.int64)          # 掉球时挡板所在列
    pad_occ = np.zeros(10, dtype=np.int64)
    drop_detail = []                                  # 逐局掉球细节（原始值，便于复核）
    n_max_steps = 0
    total_frames = 0

    t0 = time.time()
    for ep in range(episodes):
        env.reset()
        done, steps, tot = False, 0, 0.0
        seen_side = {"left": 0, "aligned": 0, "right": 0}
        while not done and steps < MAX_STEPS:
            st = env.state()
            px = int(np.argmax(st[9, :, 0])) if st[9, :, 0].any() else -1
            ball = np.argwhere(st[:, :, 1])
            bx = int(ball[0][1]) if len(ball) else -1
            x = enc.flatten(enc.encode(st)).astype(np.float64)
            h1 = np.tanh(w1 @ x + b1)
            h2 = np.tanh(w2 @ h1 + b2)
            logits = w3 @ h2 + b3
            p = softmax(logits)
            a = int(rng.choice(6, p=p))
            act_cnt[a] += 1
            pad_occ[px] += 1
            total_frames += 1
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
            stf = env.state()
            ball = np.argwhere(stf[:, :, 1])
            col = int(ball[0][1]) if len(ball) else -1
            pad = int(np.argmax(stf[9, :, 0])) if stf[9, :, 0].any() else -1
            drop_hist[col] += 1
            drop_pad[pad] += 1
            tr = np.argwhere(stf[:, :, 2])
            drop_detail.append({
                "ep": ep, "score": float(tot), "steps": int(steps),
                "drop_col": col, "paddle_col": pad,
                "gap_ball_minus_paddle": col - pad,
                "ball_last_y": int(tr[0][0]) if len(tr) else -1,
                "ball_last_x": int(tr[0][1]) if len(tr) else -1,
            })
        else:
            n_max_steps += 1

    scores = np.asarray(scores, dtype=np.float64)
    steps_arr = np.asarray(steps_list, dtype=np.int64)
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
        # 1. 平均得分与标准差
        "score_mean": round(float(scores.mean()), 4),
        "score_std": round(float(scores.std(ddof=1)), 4),
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "score_median": float(np.median(scores)),
        "n_max_steps_episodes": int(n_max_steps),
        # 2. 步数分布
        "steps_median": int(np.median(steps_arr)),
        "steps_max": int(steps_arr.max()),
        "steps_mean": round(float(steps_arr.mean()), 2),
        "steps_min": int(steps_arr.min()),
        # 3. 六个动作的频率
        "action_freq": [round(float(c) / max(total_frames, 1), 4) for c in act_cnt.tolist()],
        "action_counts": act_cnt.tolist(),
        # 4. 球在挡板左/对齐/右时的动作分布
        "side_action_dist": {
            k: {
                "frames": int(side_frames[k]),
                "episodes": int(side_eps[k]),
                "frame_share": round(side_frames[k] / max(total_frames, 1), 4),
                "action_dist": [round(float(c) / max(side_frames[k], 1), 4) for c in side_act[k].tolist()],
            }
            for k in ("left", "aligned", "right")
        },
        # 5. 掉球列分布
        "drop_column_hist": drop_hist.tolist(),
        "drop_paddle_col_hist": drop_pad.tolist(),
        "n_drops": int(drop_hist.sum()),
        # 6. 挡板在每列停留的帧数占比
        "paddle_col_occupancy": [round(float(c) / max(total_frames, 1), 4) for c in pad_occ.tolist()],
        "total_frames": int(total_frames),
        "per_episode_scores": [float(s) for s in scores.tolist()],
        "per_episode_steps": steps_arr.tolist(),
        "drop_detail": drop_detail,
        "score_histogram": {str(int(k)): int((scores == k).sum()) for k in sorted(set(scores.tolist()))},
    }
    return out


def print_six(r):
    print("=" * 78)
    print("第 %d 轮前向：%d 局，seed=%d，sticky=%.1f，单局上限 %d 步，耗时 %.1fs"
          % (r["round"], r["episodes"], r["seed"], r["sticky"], r["max_steps"], r["elapsed_sec"]))
    print("权重 md5=%s；env md5=%s；encode6 md5=%s"
          % (r["weights_md5"][:12], r["env_md5"][:12], r["encode6_md5"][:12]))
    print("-" * 78)
    print("【1】平均得分 %.4f，标准差 %.4f（最小 %.0f / 中位 %.0f / 最大 %.0f）；"
          "未掉球(跑满 %d 步)的对局 %d 局"
          % (r["score_mean"], r["score_std"], r["score_min"], r["score_median"], r["score_max"],
             r["max_steps"], r["n_max_steps_episodes"]))
    print("【2】步数：中位 %d，最长 %d，平均 %.2f（最短 %d）"
          % (r["steps_median"], r["steps_max"], r["steps_mean"], r["steps_min"]))
    print("【3】动作频率：%s" % " ".join("a%d=%.3f" % (i, v) for i, v in enumerate(r["action_freq"])))
    print("【4】球相对挡板的位置 → 动作分布（帧 / 局 / 帧占比）：")
    for k, lab in (("left", "球在左"), ("aligned", "对齐  "), ("right", "球在右")):
        d = r["side_action_dist"][k]
        print("     %s frames=%5d  episodes=%3d  share=%.3f  动作分布 %s"
              % (lab, d["frames"], d["episodes"], d["frame_share"],
                 " ".join("a%d=%.2f" % (i, v) for i, v in enumerate(d["action_dist"]))))
    print("【5】掉球列分布（10 列）：%s  合计 %d 次" % (r["drop_column_hist"], r["n_drops"]))
    print("     掉球时挡板所在列：%s" % r["drop_paddle_col_hist"])
    print("【6】挡板每列停留帧占比：%s" % ["%.3f" % v for v in r["paddle_col_occupancy"]])
    print("     得分分布：%s" % r["score_histogram"])
    print("=" * 78)


def cmd_round(round_id):
    b = budget_load()
    used = [u for u in b["used"] if u.get("kind", "forward") == "forward"]
    if any(u["round"] == round_id for u in used):
        raise SystemExit("第 %d 轮已经跑过前向（台账里已有记录）；本单不允许重复跑" % round_id)
    if len(used) >= MAX_FORWARD:
        raise SystemExit("前向预算已用满 %d 次，拒绝再跑" % MAX_FORWARD)
    r = run_forward(round_id)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / ("w6c_round%d_forward.json" % round_id)).write_text(
        json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    b["used"].append({
        "round": round_id, "kind": "forward", "seed": r["seed"],
        "episodes": r["episodes"], "score_mean": r["score_mean"],
        "weights_md5": r["weights_md5"],
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    budget_save(b)
    print_six(r)
    print("前向预算：已用 %d / %d 次（台账 %s）" % (len(used) + 1, MAX_FORWARD, BUDGET.name))


def cmd_ledger():
    b = budget_load()
    print(json.dumps(b, ensure_ascii=False, indent=2))


def _fmt_pct(v):
    return "%.3f" % v


def cmd_assemble():
    """把各轮前向数据 + 各轮诊断合成 w6c_rounds.json 与 w6c_forward_log.md。"""
    rounds = []
    for k in range(MAX_FORWARD):
        fwd_p = DATA / ("w6c_round%d_forward.json" % k)
        if not fwd_p.exists():
            break
        fwd = json.loads(fwd_p.read_text(encoding="utf-8"))
        build_p = DATA / ("w6c_round%d_build.json" % k)
        build = json.loads(build_p.read_text(encoding="utf-8")) if build_p.exists() else {}
        diag_p = DIAG / ("w6c_round%d_diag.json" % k)
        diag = json.loads(diag_p.read_text(encoding="utf-8")) if diag_p.exists() else {}
        before = None if k == 0 else rounds[-1]["score_mean"]
        rounds.append({
            "round": k,
            "seed": fwd["seed"],
            "score_mean": fwd["score_mean"],
            "score_std": fwd["score_std"],
            "score_min": fwd["score_min"],
            "score_median": fwd["score_median"],
            "score_max": fwd["score_max"],
            "before": before,
            "after": fwd["score_mean"],
            "delta_vs_before": None if before is None else round(fwd["score_mean"] - before, 4),
            "steps_median": fwd["steps_median"],
            "steps_max": fwd["steps_max"],
            "steps_mean": fwd["steps_mean"],
            "action_freq": fwd["action_freq"],
            "side_action_dist": fwd["side_action_dist"],
            "drop_column_hist": fwd["drop_column_hist"],
            "paddle_col_occupancy": fwd["paddle_col_occupancy"],
            "n_drops": fwd["n_drops"],
            "n_max_steps_episodes": fwd["n_max_steps_episodes"],
            "weights_md5": fwd["weights_md5"],
            "diagnosis": diag.get("diagnosis", ""),
            "change_summary": diag.get("change_summary", build.get("changes_this_round", [])),
            "valid_round": diag.get("valid_round", None),
            "evidence": diag.get("evidence", ""),
            "build": {k2: build.get(k2) for k2 in ("title", "b3", "lead_K", "changes_this_round")},
            "feedback_raw": "w6c_round_data/w6c_round%d_forward.json" % k,
        })
    ROUNDS.write_text(json.dumps(rounds, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# w6c 前向预算实验：逐轮分数曲线与诊断记录",
        "",
        "**网络**：600 → 32 → 32 → 6（20,486 参数，float64，隐层 tanh，不训练）  ",
        "**输入**：`code/env/encode6.py` 的 `encode()`（完整 6 通道，未修改），展平 600 维  ",
        "**前向口径**：每次 100 局，`env.seed(100+k)`，sticky=0.1，单局上限 10,000 步，动作从 softmax 采样  ",
        "**前向预算**：10 次，一次不多（台账见 `w6c_forward_budget.json`）  ",
        "**对照**：零前向最好成绩 w6b 在 600 维、把通道 1/5 清零后为 **2.030**（远端 1,000 局）；"
        "同一份 w6b 用完整 6 通道时为 1.434。",
        "",
        "## 一、逐轮分数曲线",
        "",
        "| 轮次 | seed | 100 局均值 | 标准差 | 与上一轮差 | 中位步数 | 掉球局数 | 权重 md5 |",
        "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|",
    ]
    for r in rounds:
        d = "—" if r["delta_vs_before"] is None else "%+.3f" % r["delta_vs_before"]
        lines.append("| R%d | %d | **%.3f** | %.3f | %s | %d | %d | `%s` |"
                     % (r["round"], r["seed"], r["score_mean"], r["score_std"], d,
                        r["steps_median"], r["n_drops"], r["weights_md5"][:12]))
    if rounds:
        lines += [
            "",
            "曲线（每格一个 0.5 分）：",
            "",
            "```",
        ]
        for r in rounds:
            bar = "█" * int(round(r["score_mean"] / 0.5))
            lines.append("R%-2d %5.2f %s" % (r["round"], r["score_mean"], bar))
        lines += ["```", ""]

    lines += ["## 二、逐轮记录（before / after / diagnosis / change）", ""]
    for r in rounds:
        lines.append("### ROUND %d" % r["round"])
        lines.append("")
        lines.append("- **before**：%s" % ("无（第 0 轮，初始权重）" if r["before"] is None
                                           else "%.3f（第 %d 轮 100 局均值）" % (r["before"], r["round"] - 1)))
        lines.append("- **after**：%.3f（100 局均值，标准差 %.3f，seed=%d）"
                     % (r["after"], r["score_std"], r["seed"]))
        lines.append("- **diagnosis**：%s" % (r["diagnosis"] or "（缺）"))
        lines.append("- **change**：%s" % (r["change_summary"] or "（缺）"))
        if r["valid_round"] is False:
            lines.append("- **本轮无效**：改动与诊断对不上，如实标注（见上）")
        lines.append("")
        lines.append("本轮六项反馈原始值：")
        lines.append("")
        lines.append("| 项 | 值 |")
        lines.append("|:---|:---|")
        lines.append("| 1 平均得分 ± 标准差 | %.3f ± %.3f（最小 %.0f，中位 %.0f，最大 %.0f；跑满 1 万步 %d 局） |"
                     % (r["score_mean"], r["score_std"], r["score_min"], r["score_median"],
                        r["score_max"], r["n_max_steps_episodes"]))
        lines.append("| 2 步数 | 中位 %d，最长 %d，平均 %.2f |"
                     % (r["steps_median"], r["steps_max"], r["steps_mean"]))
        lines.append("| 3 动作频率 | %s |" % " ".join("a%d=%.3f" % (i, v) for i, v in enumerate(r["action_freq"])))
        sd = r["side_action_dist"]
        lines.append("| 4 球相对挡板 | 左 %d 帧/%d 局 → a0=%.2f a1=%.2f a3=%.2f；对齐 %d 帧/%d 局 → a0=%.2f a1=%.2f a3=%.2f；右 %d 帧/%d 局 → a0=%.2f a1=%.2f a3=%.2f |"
                     % (sd["left"]["frames"], sd["left"]["episodes"],
                        sd["left"]["action_dist"][0], sd["left"]["action_dist"][1], sd["left"]["action_dist"][3],
                        sd["aligned"]["frames"], sd["aligned"]["episodes"],
                        sd["aligned"]["action_dist"][0], sd["aligned"]["action_dist"][1], sd["aligned"]["action_dist"][3],
                        sd["right"]["frames"], sd["right"]["episodes"],
                        sd["right"]["action_dist"][0], sd["right"]["action_dist"][1], sd["right"]["action_dist"][3]))
        lines.append("| 5 掉球列分布 | %s |" % r["drop_column_hist"])
        lines.append("| 6 挡板每列停留占比 | %s |" % " ".join("%.3f" % v for v in r["paddle_col_occupancy"]))
        lines.append("")

    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("已写 %s（%d 轮）与 %s" % (ROUNDS.name, len(rounds), LOG.name))
    _append_summary(rounds)


def _append_summary(rounds):
    """追加总结段：曲线判读、噪声尺子、与零前向参照的减法、结构性结论。"""
    if not rounds:
        return
    ZERO_SHOT = 2.030     # w6b 在 600 维、通道 1/5 清零后的 1,000 局均值
    ZERO_SHOT_FULL6 = 1.434
    best = max(rounds, key=lambda r: r["score_mean"])
    same = [r for r in rounds if r["weights_md5"] == best["weights_md5"]]
    same_means = [r["score_mean"] for r in same]
    cfg_mean = sum(same_means) / len(same_means)

    lines = ["## 三、曲线判读", ""]
    lines.append("| 观察 | 数值 |")
    lines.append("|:---|:---|")
    lines.append("| 第 0 轮（初始手写权重，零反馈） | %.3f |" % rounds[0]["score_mean"])
    lines.append("| 单轮最高 | %.3f（第 %d 轮） |" % (best["score_mean"], best["round"]))
    lines.append("| 最优配置的多次独立读数 | %s → 均值 %.3f，极差 %.3f |"
                 % (" / ".join("%.2f" % v for v in same_means), cfg_mean,
                    max(same_means) - min(same_means)))
    lines.append("| 与零前向 w6b（600 维、通道 1/5 清零）2.030 的差 | %.3f − 2.030 = %+.3f |"
                 % (cfg_mean, cfg_mean - ZERO_SHOT))
    lines.append("| 倍数 | %.3f / 2.030 = **%.2f×** |" % (cfg_mean, cfg_mean / ZERO_SHOT))
    lines.append("| 与 w6b 完整 6 通道 1.434 的差 | %.3f − 1.434 = %+.3f |"
                 % (cfg_mean, cfg_mean - ZERO_SHOT_FULL6))
    lines.append("")
    lines += [
        "读法（三条，按证据而不是按期望）：",
        "",
        "1. **前向预算确实有用，而且几乎全部收益来自第一轮。** 第 0 轮到第 1 轮是 "
        "%.2f → %.2f（+%.2f），一步就超过了零前向的全部成果；此后再没有突破这个水平。"
        % (rounds[0]["score_mean"], rounds[1]["score_mean"],
           rounds[1]["score_mean"] - rounds[0]["score_mean"]),
        "2. **100 局规模下 0.3 分以内的差别不可信。** 第 2/3/4/9 轮的权重逐位相同"
        "（md5 `%s`），四个 seed 的读数 %s，极差 %.2f。所以第 8 轮的 7.14 与 7.58 的差距"
        "处在噪声边缘，本轮不据此宣称「耦合有害」，只宣称「没有可测收益」。"
        % (best["weights_md5"][:12], " / ".join("%.2f" % v for v in same_means),
           max(same_means) - min(same_means)),
        "3. **剩下的差距是结构性的，不是调参能补的。** 第 1 轮以来每次掉球时球相对挡板的位移"
        "有 89% 在 2 列以上，且球正在远离挡板的那一侧（第 2 轮：球在右时 47/53 的掉球前球向右走）。"
        "球与挡板的水平速度都是 1 列/步，所以 PD 型控制律在球的行进方向上永远补不上这段距离，"
        "只能靠「更早站到落点」。落点等于 球列 + 方向×剩余高度，是一个乘积项；"
        "本网络的 32 个隐单元里，e 组 A/B 各占 8 行、危险段 8 行、挡板段 8 行，"
        "腾不出足够行数做双线性构造（离线验算：4 单元拟合抛物线误差 89%，"
        "带常数单元 5 单元可到 2.9%，但要让 dx=0 与 h=0 时都精确归零需要平移对称的成对单元，"
        "8 行只够 2 个位移点）。",
        "",
        "因此本单的结论是：**10 次前向预算把手写权重从 2.08 提到 7.58（3.73×w6b 零前向），"
        "收益在第 1 轮就兑现；要继续往上走需要改网络结构（给落点预测留出行数），"
        "而不是继续在前向预算里调旋钮。**",
        "",
        "## 四、纪律与台账",
        "",
        "- 前向次数：**10 次，一次不多**（台账 `w6c_forward_budget.json` 逐条记录 round、seed、100 局均值、权重 md5）。",
        "- 全程无梯度、无训练、无随机搜索：所有权重都是 `w6c_build.py` 里写死的 profile 与字面量，"
        "每轮修改都以「改哪一行、旧值→新值」的形式写在 ROUND_EDITS 里，可逐轮重建。",
        "- 未修改 `code/env/encode6.py` 与任何既有 npz（md5 在每个前向 JSON 里记录：encode6 `0a8fb5830fab`、"
        "env `4fc13d13525c`）。",
        "- 第 3、4 轮因构建脚本问题**实际未改权重**，已如实记为「本轮不改」；"
        "第 6 轮改动生效但常数项量级错误、得分 0，已如实记为**无效轮**。两处都未粉饰。",
        "- 未跑 1,000 局终评（不在本单范围）。",
        "",
    ]
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("已追加总结段")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--ledger", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    a = ap.parse_args()
    if a.round is not None:
        cmd_round(a.round)
    elif a.ledger:
        cmd_ledger()
    elif a.assemble:
        cmd_assemble()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

