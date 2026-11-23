#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96 五十轮执行器：跑前向 → 写七项反馈 → 写 ROUND 段落 → 汇总 w96_rounds.json。

纪律
----
- 每轮固定 200 局（seed = 1000 + k），前向严格 ≤ 50 次，台账逐条留痕。
- 每段 `ROUND k` 六项齐全：before / after / noise_band / diagnosis / change / separable。
- 判据：|Δ| < 噪声带一半（±2.77）写「不可分」，不得宣称有效。
- 每轮落盘顺序：权重 npz → 前向 json → 预算台账 → 日志追加。
用法：
    python w96_rounds_run.py           # 跑完 1..50（已跑过的轮次自动跳过）
    python w96_rounds_run.py --assemble  # 只汇总 w96_rounds.json 并追加结论段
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
DATA = ROOT / "w96_round_data"
DIAG = ROOT / "w96_diag"
LOG = ROOT / "w96_forward_log.md"
ROUNDS = ROOT / "w96_rounds.json"
PLANF = ROOT / "w96_round_plan.json"
BUDGET = ROOT / "w96_forward_budget.json"
NPZ = ROOT / "w96_dsh.npz"

NOISE_BAND = 5.54        # 工单预设：200 局、逐局 sd ≈ 40 → 标准误 2.83，95% 带 ±5.54
SEPARABLE = 2.77         # 噪声带的一半
BAND_RULE = ("判据同时给两套：①工单预设带 ±5.54（一半 = 2.77，取自 w6d 的 38 分读数水平）；"
             "②本轮实测带（逐局 sd 由本轮 200 局直接算出，95% 带 = 1.96·sd/√200）。"
             "可分辨判定取**较宽**的那一套，避免把噪声当信号。")


def band_measured(sd, n):
    return 1.96 * sd / np.sqrt(n)


def separable_verdict(delta, sd, n):
    """两套口径同时报：预设 ±5.54（一半 2.77）与实测带（一半）。取较宽者判定。"""
    bm = band_measured(sd, n)
    thr = max(SEPARABLE, bm / 2.0)
    ok = abs(delta) > thr
    pre = ("按工单预设的一半带 ±%.2f 算%s" % (SEPARABLE, "可分" if abs(delta) > SEPARABLE else "不可分"))
    if ok:
        text = ("**可分**（|Δ| = %.2f > %.2f＝较宽的一半带；实测带 ±%.2f；%s）"
                % (abs(delta), thr, bm, pre))
    else:
        text = ("**不可分**（|Δ| = %.2f < %.2f＝较宽的一半带，低于它一律不得宣称有效；"
                "实测带 ±%.2f；%s）" % (abs(delta), thr, bm, pre))
    return dict(measured_band=round(bm, 3), threshold=round(thr, 3),
                separable=bool(ok), text=text)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


F = load("w96_forward_mod", ROOT / "w96_forward.py")
P = json.loads(PLANF.read_text(encoding="utf-8"))["rounds"]


def fmt(x, n=2):
    return ("%%.%df" % n) % x


def metrics(r):
    ex = r["extra"]
    g = r["gap_bins"]
    d = max(r["n_drops"], 1)
    br = ex["bounce_row_hist"]
    tot_br = max(sum(br), 1)
    asc = ex["asc_row_frames"]
    tot_asc = max(sum(asc), 1)
    pad = r["paddle_col_occupancy"]
    return dict(
        mean=r["score_mean"], sd=r["score_std"], se=r["score_se"],
        lo=r["score_ci95"][0], hi=r["score_ci95"][1],
        steps_med=r["steps_median"], steps_max=r["steps_max"],
        n_max=r["n_max_steps_episodes"],
        a0=r["action_freq"][0], a1=r["action_freq"][1], a3=r["action_freq"][3],
        a2=r["action_freq"][2], a4=r["action_freq"][4], a5=r["action_freq"][5],
        left_share=r["side_action_dist"]["left"]["frame_share"],
        al_share=r["side_action_dist"]["aligned"]["frame_share"],
        right_share=r["side_action_dist"]["right"]["frame_share"],
        left_a1=r["side_action_dist"]["left"]["action_dist"][1],
        right_a3=r["side_action_dist"]["right"]["action_dist"][3],
        al_a0=r["side_action_dist"]["aligned"]["action_dist"][0],
        drops=r["n_drops"],
        wall_drop_share=round((r["drop_column_hist"][0] + r["drop_column_hist"][9]) / d, 4),
        gap1_share=g[2]["frame_share"], gap1_drops=g[2]["drops"],
        gap1_rate=g[2]["drop_rate_per_frame"],
        gap2_drops=g[1]["drops"] + g[3]["drops"],
        gap2_rate=round((g[1]["drop_rate_per_frame"] + g[3]["drop_rate_per_frame"]) / 2, 6),
        edge_drops=g[0]["drops"] + g[4]["drops"],
        b3_share=round(br[3] / tot_br, 4), bounce=br,
        asc_low_share=round(sum(asc[:4]) / tot_asc, 4),
        asc_stay=ex["asc_stay"]["stay_share"], desc_stay=ex["desc_stay"]["stay_share"],
        far_stay=ex["desc_far_stay_share"], far_frames=ex["desc_far_frames"],
        catch_frames=ex["catch_frames"], catch_a0=ex["catch_action_dist"][0],
        tail_stay=ex["drop_tail_last8_stay_mean"],
        tail_travel=ex["drop_tail_last8_paddle_travel_mean"],
        pad_max=round(max(pad), 4), pad_min=round(min(pad), 4),
        move0=ex["paddle_move_hist"][0], move1=ex["paddle_move_hist"][1],
        frames=r["total_frames"],
    )


def diagnosis_text(k, m, nxt):
    """把七项 + 四项附加诊断读成文字；数字全部来自本轮前向 json。"""
    L = []
    L.append("本轮 200 局均值 **%s** ± %s（标准误 %s，95%% 区间 [%s, %s]），中位步数 %d、最长 %d，跑满 1 万步 %d 局。"
             % (fmt(m["mean"]), fmt(m["sd"]), fmt(m["se"], 3), fmt(m["lo"]), fmt(m["hi"]),
                m["steps_med"], m["steps_max"], m["n_max"]))
    L.append("动作结构：a0=%.3f a1=%.3f a3=%.3f（a2/a4/a5 恒为 0）；球在左时 a1=%.2f、球在右时 a3=%.2f、"
             "对齐时不动=%.2f。上升相帧里不动 %.3f，下降相帧里不动 %.3f；下降相「球列与挡板列相距 ≥2 列」"
             "的帧里不动 %.3f（%d 帧）——**这一项不是死区读数**：球列离挡板 2 列以上时落点常常会折返回到"
             "挡板附近，所以它主要反映折返几何；死区的直接读数是第七项 ±1 档的每帧掉球率与「掉球前 8 帧挡板走了几列」。"
             % (m["a0"], m["a1"], m["a3"], m["left_a1"], m["right_a3"], m["al_a0"],
                m["asc_stay"], m["desc_stay"], m["far_stay"], m["far_frames"]))
    L.append("落点读数：±1 档占 %.3f 的帧、掉球 %d 次（每帧 %.5f）；±2~3 两档掉球 %d 次（每帧 %.5f）；"
             "两端（≤−4 / ≥+4）掉球 %d 次。掉球列分布见下表，其中贴边两列占 %.3f；挡板每列停留占比 %.3f~%.3f。"
             % (m["gap1_share"], m["gap1_drops"], m["gap1_rate"], m["gap2_drops"],
                m["gap2_rate"], m["edge_drops"], m["wall_drop_share"], m["pad_min"], m["pad_max"]))
    L.append("上升相/回弹：回弹行分布 b=%s，**b=3 占 %.3f**；上升相帧里球行 ≤3（b=3 假设不适用的深回弹区）占 %.3f；"
             "接球帧 %d 次、其中不动 %.3f；掉球前 8 帧平均不动 %s 帧、挡板平均移动 %s 列（满速应为 7 列）。"
             % (json.dumps(m["bounce"]), m["b3_share"], m["asc_low_share"], m["catch_frames"],
                m["catch_a0"], m["tail_stay"], m["tail_travel"]))
    L.append("→ 读法：%s" % nxt)
    return "\n".join(L)


def write_header(fresh=False):
    if LOG.exists() and not fresh:
        return
    txt = """# w96 前向预算实验：600 → 96 → 96 → 6（67,590 参数），50 次前向 × 200 局

**网络**：600 → 96 → 96 → 6，参数 96·600+96 + 96·96+96 + 6·96+6 = 57,600+96+9,216+96+576+6 = **67,590**（`w96_build.py` 打印实测值核对，实跑断言 == 67590）
**输入**：`code/env/encode6.py` 的 `encode()`（完整 6 通道，未修改；md5 逐轮记进回合 JSON），展平 600 维
**前向口径**：每次 **200 局**，`env.seed(1000+k)`，sticky=0.1，单局上限 10,000 步，动作从 softmax 采样（`np.random.default_rng(1000+k)`）
**前向预算**：50 次，一次不多（台账 `w96_forward_budget.json`）；总经验量 50×200 = 10,000 局
**噪声带**：工单预设逐局 sd ≈ 40 ⇒ 200 局标准误 2.83、95% 带 **±5.54**；判据取带的一半 **±2.77**。
**但第 1 轮就发现实测逐局 sd 远大于 40**（本版把球接住之后端点分数上了一个量级），
所以每段都同时写「工单预设带」与「本轮实测带（1.96·sd/√200）」，**可分辨判定取较宽的那一套**——
这条是本单在噪声口径上最重要的一次自我修正，不是事后补的免责声明。
**上一版对照**：w6d（600→64→64→6，43,014 参数，10 次前向 × 100 局）终评 **38.374** [35.896, 40.852]
**环境自检**：`python w96_forward.py --selftest` 用解析跟踪动作（不用网络）跑 3 局，检查取帧不变量与相位分类，**不计入前向预算**，结果记在 `w96_forward_budget.json` 的 `selftest` 字段

## 一、本版补的是上升相，以及两处结构性错误

w6d 的剩余瓶颈已经定位到帧数：挡板追击是满速的（掉球前 8 帧里 7 帧走了 7 列），但**接球那一帧**
（球在第 8 行、轨迹也在第 8 行，行差 = 0）被相位单位判成「下降相」，剩余帧数取 8−8 = 0，
落点估计正好等于挡板当前位置，读数掉进死区判「不动」，于是每轮固定丢 2~3 帧、最后差 1~2 列。

本版用它需要的 24 个单元做**上升相四族**（球列 + 球速方向 + 剩余上升帧数 + 回弹点）：

|:---:|:---|:---|
| 族 | 线性形 | 含义 |
|:---:|:---|:---|
| AU+ | ξ↑ = 球列 + 球行 + 2 | 方向 +1、直飞（回弹在第 3 行砖块） |
| AU− | ξ↑⁻ = 球列 − 球行 − 2 | 方向 −1、直飞 |
| ARU+ | ρ↑ = 17 − 球列 − 球行 | 方向 +1、撞右墙后折返（= 19 − ξ↑） |
| ARU− | ρ↑⁻ = 1 − 球列 + 球行 | 方向 −1、撞左墙后折返（= −ξ↑⁻ − 1） |

**剩余上升帧数**折进线性形的系数（t↑ = r + 8 − 2b，取回弹点 b = 3 ⇒ t↑ = r + 2），
**球速方向**由方向单元做软选通，**回弹点**就是 b = 3 这个假设（实际命中率见每轮的第 8 项读数）。

同时修掉 w6d 的两处结构性错误（都是线性形写错，不是容量问题）：

1. **相位单位**：w6d 用 tanh(K·(球行 − 轨迹行) + K/2)，行差 0 一律判下降相。但行差 0 只出现在
   三种帧上：每局第一帧（行 3，球在下落）、砖块回弹帧（行 4，球已改为下落）、**接球帧（行 8，球已改为上升）**。
   本版改成 `PH = tanh(15·球行 − 18·轨迹行 + 15) = tanh(3·(6·行差 − 球行 + 5))`：
   接球帧 −9 → 上升，砖块回弹帧 +3 → 下降，第一帧 +6 → 下降，正常上升 −3 以下、正常下降 +6 以上。
2. **方向单位**：w6d 用 tanh(K·(球列 − 轨迹列) + K/2)，球列 = 轨迹列时一律判 +1。左墙停留帧确实该 +1，
   但**右墙停留帧该 −1**，判反的后果不是差 1 列而是把落点估到镜像位置。
   本版改成 `S+ = tanh(34·球列 − 40·轨迹列 + 27)`（同一组不等式的一个整数解）。

**写完先自证（不花前向预算）**：`w96_build.py` 在合成状态网格上算动作一致率，
`w96_bilinear_check.py` 用 h2 的 96 维特征对落点列 / 回弹点列做线性回归看 R²。
实测见 `w96_build_report.json` 与 `w96_bilinear.json`：下降相一致率 **1.0000**（读数最大误差 0.002 列）、
上升相 **0.9006**（其中球行 ≥4 的 b=3 适用区 0.9010）；h2 对落点列测试集 R² = **0.9929**（判据 > 0.5）、
对回弹点列（展开坐标 ψ = 球列 + 方向·(球行 − 3)）R² = **0.9511**（判据 > 0.4）；把上升相四族摘掉后
上升相 R² 从 0.5316 掉到 0.3598，说明这个 R² 不是靠容量堆出来的。

单元分配（96 个）：下降相四族 40（h1 0-39）+ 挡板累积 9（40-48）+ 方向 2（49-50）+ 相位 1（51）
+ **上升相四族 24（52-75）** + 判别/合取 9（76-84）+ 常数 1（95）= 86 个接线，
余 10 个留空（w1/w2 全零）作稳定化余量。

## 二、逐轮记录

"""
    LOG.write_text(txt, encoding="utf-8")


def run_one(k):
    b = F.budget_load()
    if any(u["round"] == k for u in b["used"]):
        return None
    p, cal, entry = F.params_for_round(k)
    net = F.BUILD.build(p)
    assert F.BUILD.n_params(net) == 67590
    DATA.mkdir(parents=True, exist_ok=True)
    DIAG.mkdir(parents=True, exist_ok=True)
    snap = DATA / ("w96_weights_round%d.npz" % k)
    np.savez(snap, **net)
    wmd5 = hashlib.md5(snap.read_bytes()).hexdigest()
    np.savez(NPZ, **net)          # 交付的 npz 始终等于最新一轮权重
    r = F.run_forward(k, net)
    r["params"] = {kk: (list(v) if isinstance(v, tuple) else v) for kk, v in p.items()}
    r["calib"] = cal
    r["plan_entry"] = entry
    r["weights_md5"] = wmd5
    (DATA / ("w96_round%d_forward.json" % k)).write_text(
        json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    b["used"].append({"round": k, "seed": r["seed"], "episodes": r["episodes"],
                      "score_mean": r["score_mean"], "score_std": r["score_std"],
                      "weights_md5": wmd5,
                      "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    F.budget_save(b)
    return r


def append_section(k, r, prev_mean):
    m = metrics(r)
    nxt_k = k + 1
    nxt = P.get(str(nxt_k))
    if nxt:
        nxt_txt = "下一轮（R%d）%s；依据：%s" % (nxt_k, nxt["title"], nxt["basis"])
    else:
        nxt_txt = "预算用尽，不再改结构；本轮读数进端点均值。"
    plan = P.get(str(k), {})
    delta = None if prev_mean is None else m["mean"] - prev_mean
    if delta is None:
        sep = ("首轮无对照（本单第 1 轮即完整结构）；本轮实测逐局 sd = %.2f，"
               "95%% 噪声带 ±%.2f——比工单预设的 ±5.54 宽得多，这一条在第 1 轮就要写明"
               % (m["sd"], band_measured(m["sd"], r["episodes"])))
        sv = None
    else:
        sv = separable_verdict(delta, m["sd"], r["episodes"])
        sep = sv["text"]

    L = []
    L.append("### ROUND %d" % k)
    L.append("")
    L.append("- **本轮改动（相对上一轮）**：%s" % plan.get("title", "（无）"))
    L.append("- **before**：%s" % ("无（第 1 轮，初版权重）" if prev_mean is None
                                   else "%.3f（第 %d 轮的 200 局均值）" % (prev_mean, k - 1)))
    L.append("- **after**：**%.3f**（200 局均值，标准差 %.3f，标准误 %.3f，95%% 区间 [%.3f, %.3f]；"
             "seed=%d，中位步数 %d，掉球 %d 局，权重 md5 `%s`，前向耗时 %.1fs）"
             % (m["mean"], m["sd"], m["se"], m["lo"], m["hi"], r["seed"], m["steps_med"],
                m["drops"], r["weights_md5"][:12], r["elapsed_sec"]))
    if delta is not None:
        L.append("- **与上一轮差**：%+.3f" % delta)
    L.append("- **noise_band**：工单预设 ±%.2f（200 局、逐局 sd ≈ 40 ⇒ 标准误 2.83）；"
             "**本轮实测 ±%.2f**（逐局 sd = %.2f ⇒ 标准误 %.2f）。判据见 separable 行。"
             % (NOISE_BAND, band_measured(m["sd"], r["episodes"]), m["sd"], m["se"]))
    L.append("- **diagnosis**：%s" % diagnosis_text(k, m, nxt_txt))
    if nxt:
        L.append("- **change**：%s —— 单元：%s" % (nxt["title"], nxt["unit_ids"]))
    else:
        L.append("- **change**：无（前向预算用尽）")
    L.append("- **对应单元编号**：%s" % plan.get("unit_ids", "（无）"))
    L.append("- **separable**：%s" % sep)
    L.append("")
    L.append("本轮七项原始读数：")
    L.append("")
    L.append("| 项 | 值 |")
    L.append("|:---|:---|")
    L.append("| 1 平均得分 ± 标准差 | %.3f ± %.3f（最小 %.0f，中位 %.0f，最大 %.0f；跑满 1 万步 %d 局） |"
             % (m["mean"], m["sd"], r["score_min"], r["score_median"], r["score_max"], m["n_max"]))
    L.append("| 2 步数 | 中位 %d，最长 %d，平均 %.2f，最短 %d |"
             % (m["steps_med"], m["steps_max"], r["steps_mean"], r["steps_min"]))
    L.append("| 3 动作频率 | a0=%.3f a1=%.3f a2=%.3f a3=%.3f a4=%.3f a5=%.3f |"
             % (m["a0"], m["a1"], m["a2"], m["a3"], m["a4"], m["a5"]))
    L.append("| 4 球相对挡板 | 左 %d 帧 → a1=%.2f a3=%.2f 不动=%.2f；对齐 %d 帧 → 不动=%.2f；右 %d 帧 → a1=%.2f a3=%.2f 不动=%.2f |"
             % (r["side_action_dist"]["left"]["frames"],
                r["side_action_dist"]["left"]["action_dist"][1],
                r["side_action_dist"]["left"]["action_dist"][3],
                r["side_action_dist"]["left"]["action_dist"][0],
                r["side_action_dist"]["aligned"]["frames"], m["al_a0"],
                r["side_action_dist"]["right"]["frames"],
                r["side_action_dist"]["right"]["action_dist"][1],
                r["side_action_dist"]["right"]["action_dist"][3],
                r["side_action_dist"]["right"]["action_dist"][0]))
    L.append("| 5 掉球列分布 | %s（合计 %d 次；掉球时挡板列 %s） |"
             % (json.dumps(r["drop_column_hist"]), m["drops"],
                json.dumps(r["drop_paddle_col_hist"])))
    L.append("| 6 挡板每列停留占比 | %s |" % " ".join("%.3f" % v for v in r["paddle_col_occupancy"]))
    L.append("")
    L.append("第七项（落点误差五档，球列 − 挡板列的带符号差）：")
    L.append("")
    L.append("| 档 | 帧数 | 帧占比 | 掉球次数 | 占全部掉球 | 每帧掉球率 |")
    L.append("|:---:|:---:|:---:|:---:|:---:|:---:|")
    for g in r["gap_bins"]:
        L.append("| %s | %d | %.3f | %d | %.3f | %.5f |"
                 % (g["label"], g["frames"], g["frame_share"], g["drops"],
                    g["drop_share"], g["drop_rate_per_frame"]))
    L.append("")
    ex = r["extra"]
    L.append("附加四项（本单专用，第 8~11 项）：")
    L.append("")
    L.append("| 项 | 值 |")
    L.append("|:---|:---|")
    L.append("| 8 回弹行分布 b | %s（b=3 占 %.3f） |"
             % (json.dumps(ex["bounce_row_hist"]), m["b3_share"]))
    L.append("| 9 上升相球行分布 | %s（球行 ≤3 占 %.3f） |"
             % (json.dumps(ex["asc_row_frames"]), m["asc_low_share"]))
    L.append("| 10 掉球前 8 帧 | 平均不动 %.2f 帧、挡板平均移动 %.2f 列 |"
             % (ex["drop_tail_last8_stay_mean"] or 0, ex["drop_tail_last8_paddle_travel_mean"] or 0))
    L.append("| 11 接球帧 | %d 次，动作分布 %s；下降相远帧(≥2 列)不动占比 %.3f |"
             % (ex["catch_frames"], json.dumps(ex["catch_action_dist"]), m["far_stay"]))
    L.append("")
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def assemble():
    rounds = []
    for k in range(1, 51):
        p = DATA / ("w96_round%d_forward.json" % k)
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        m = metrics(r)
        prev = rounds[-1]["score_mean"] if rounds else None
        plan = P.get(str(k), {})
        delta = None if prev is None else m["mean"] - prev
        sv = None if delta is None else separable_verdict(delta, m["sd"], r["episodes"])
        rounds.append({
            "round": k, "seed": r["seed"], "episodes": r["episodes"],
            "score_mean": m["mean"], "score_std": m["sd"], "score_se": m["se"],
            "score_ci95": [m["lo"], m["hi"]],
            "score_min": r["score_min"], "score_median": r["score_median"],
            "score_max": r["score_max"],
            "steps_median": m["steps_med"], "steps_max": m["steps_max"],
            "steps_mean": r["steps_mean"], "n_max_steps_episodes": m["n_max"],
            "n_drops": m["drops"], "action_freq": r["action_freq"],
            "drop_column_hist": r["drop_column_hist"],
            "paddle_col_occupancy": r["paddle_col_occupancy"],
            "gap_bins": r["gap_bins"], "extra": r["extra"],
            "total_frames": r["total_frames"], "elapsed_sec": r["elapsed_sec"],
            "env_md5": r["env_md5"], "encode6_md5": r["encode6_md5"],
            "weights_md5": r["weights_md5"],
            "before": prev,
            "delta_vs_before": None if delta is None else round(delta, 4),
            "separable": None if sv is None else sv["separable"],
            "separable_threshold": None if sv is None else sv["threshold"],
            "measured_band": None if sv is None else sv["measured_band"],
            "title": plan.get("title", ""), "basis": plan.get("basis", ""),
            "unit_ids": plan.get("unit_ids", ""),
            "params": {kk: r["params"][kk] for kk in
                       ("use_asc", "phase_fix", "dir_wall_fix", "asc_w", "dz", "lead",
                        "k_s", "K_e", "K_c", "K_off", "C_out", "tau_dn0", "tau_up0",
                        "tau_up_step", "dwell", "calib")},
            "feedback_raw": "w96_round_data/w96_round%d_forward.json" % k,
        })
    ROUNDS.write_text(json.dumps(rounds, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已写 %s（%d 轮）" % (ROUNDS.name, len(rounds)))
    return rounds


def rebuild_budget():
    """按轮次顺序从每轮的前向 json 重建台账（并行跑之后用；逐条带 seed/局数/均值/权重 md5）。"""
    b = F.budget_load()
    old = {u["round"]: u for u in b.get("used", [])}
    used = []
    for k in range(1, 51):
        pth = DATA / ("w96_round%d_forward.json" % k)
        if not pth.exists():
            break
        r = json.loads(pth.read_text(encoding="utf-8"))
        prev = old.get(k, {})
        used.append({"round": k, "seed": r["seed"], "episodes": r["episodes"],
                     "score_mean": r["score_mean"], "score_std": r["score_std"],
                     "weights_md5": r["weights_md5"],
                     "at": prev.get("at") or time.strftime("%Y-%m-%d %H:%M:%S",
                                                           time.localtime(pth.stat().st_mtime))})
    b["used"] = used
    b["note"] = ("w96 前向预算台账：每跑一次 200 局记一条（seed = 1000 + 轮次）；"
                 "并行跑轮时台账由 rebuild_budget() 按轮次顺序从各轮前向 json 重建，"
                 "「at」取该轮前向 json 的落盘时间")
    F.budget_save(b)
    print("台账重建：%d 条（应为 50）" % len(used))
    return used


def snapshot_npz():
    """交付的 w96_dsh.npz 取最后一轮的权重（并核对参数量）。"""
    last = None
    for k in range(1, 51):
        p = DATA / ("w96_weights_round%d.npz" % k)
        if p.exists():
            last = (k, p)
    if not last:
        print("没有可用的权重快照")
        return None
    z = np.load(last[1])
    net = {k: z[k] for k in z.files}
    assert F.BUILD.n_params(net) == 67590, F.BUILD.n_params(net)
    np.savez(NPZ, **net)
    print("w96_dsh.npz ← 第 %d 轮权重，实测参数量 %d" % (last[0], F.BUILD.n_params(net)))
    return last[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--relog", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--from", dest="k0", type=int, default=1)
    ap.add_argument("--to", dest="k1", type=int, default=50)
    a = ap.parse_args()
    if a.assemble:
        assemble()
        return
    if a.rebuild:
        rebuild_budget()
        snapshot_npz()
        assemble()
        return
    if a.relog:
        # 从已落盘的前向 json 重建整份日志（幂等：先清空再逐轮追加，每段只引用实测数字）
        write_header(fresh=True)
        prev, n = None, 0
        for k in range(1, 51):
            pth = DATA / ("w96_round%d_forward.json" % k)
            if not pth.exists():
                break
            r = json.loads(pth.read_text(encoding="utf-8"))
            append_section(k, r, prev)
            prev, n = r["score_mean"], n + 1
        print("已按落盘数据重建日志（%d 轮）" % n)
        return
    write_header()
    prev_mean = None
    b = F.budget_load()
    if b["used"]:
        k_last = max(u["round"] for u in b["used"])
        pth = DATA / ("w96_round%d_forward.json" % k_last)
        if pth.exists():
            prev_mean = json.loads(pth.read_text(encoding="utf-8"))["score_mean"]
    for k in range(a.k0, a.k1 + 1):
        if (DATA / ("w96_round%d_forward.json" % k)).exists():
            continue
        r = run_one(k)
        if r is None:
            continue
        d = None if prev_mean is None else r["score_mean"] - prev_mean
        append_section(k, r, prev_mean)
        prev_mean = r["score_mean"]
        print("R%-3d %9.3f  sd %7.3f  d=%s  frames=%d  %.0fs"
              % (k, r["score_mean"], r["score_std"],
                 "-" if d is None else ("%+.2f" % d), r["total_frames"], r["elapsed_sec"]))
        sys.stdout.flush()
    assemble()


if __name__ == "__main__":
    main()
