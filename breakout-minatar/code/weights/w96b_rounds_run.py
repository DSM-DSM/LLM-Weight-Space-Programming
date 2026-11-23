#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96b 五十轮执行器：跑前向 → 写八项反馈 → 写 ROUND 段落 → 汇总 w96b_rounds.json。

纪律
----
- 每轮固定 200 局（seed = 1000 + k），前向严格 ≤ 50 次，台账逐条留痕（w96b_forward_budget.json）。
- 每段 `ROUND k`：before / after / noise_band / diagnosis / change / unit_ids / separable 七项齐全，
  外加第八项「触顶统计」（触顶局数与占比、触顶局中位分数与平均步数、非触顶局均值），
  以及本轮的死因归因（sticky / 站错侧 / 太远 / 不可达）。
- 噪声带按分数现场估计：95% 带 = 1.96·逐局 sd/√200；w96 的逐局 sd 247.725 ⇒ ±34.3。
  可分辨阈值 = 带的一半（约 ±17.15）。**不使用任何历史 ±5.54 门槛。**
- 每轮落盘顺序：权重 npz → 前向 json → 预算台账 → 日志追加。
用法：
    python w96b_rounds_run.py --from 1 --to 20
    python w96b_rounds_run.py --assemble        # 只汇总 w96b_rounds.json
    python w96b_rounds_run.py --relog            # 从已落盘 json 重建整份日志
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
DATA = ROOT / "w96b_round_data"
LOG = ROOT / "w96b_forward_log.md"
ROUNDS = ROOT / "w96b_rounds.json"
PLANF = ROOT / "w96b_round_plan.json"
BUDGET = ROOT / "w96b_forward_budget.json"
NPZ = ROOT / "w96b_dsh.npz"
DIAG = ROOT / "w96b_stall_diag.json"

W96_SD = 247.725          # w96 1,000 局终评的逐局 sd（工单给定）
BAND95 = 34.3             # 1.96·247.725/√200
THR = BAND95 / 2.0        # 17.15：可分辨阈值（噪声带一半）


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


F = load("w96b_forward_mod", ROOT / "w96b_forward.py")


def plan_load():
    return json.loads(PLANF.read_text(encoding="utf-8"))["rounds"]


def fmt(x, n=2):
    return ("%%.%df" % n) % x


def band_measured(sd, n):
    return 1.96 * sd / np.sqrt(n)


def separable_verdict(delta, sd, n):
    bm = band_measured(sd, n)
    band = max(BAND95, bm)
    thr = band / 2.0
    ok = abs(delta) > thr
    text = ("**%s**（|Δ| = %.2f，阈值 %.2f = 较宽噪声带 %.2f 的一半；本轮实测带 ±%.2f，"
            "工单口径带 ±%.2f）" % ("可分" if ok else "不可分", abs(delta), thr, band, bm, BAND95))
    return dict(measured_band=round(bm, 3), band_used=round(band, 3),
                threshold=round(thr, 3), separable=bool(ok), text=text)


def write_header(fresh=False):
    if LOG.exists() and not fresh:
        return
    d = json.loads(DIAG.read_text(encoding="utf-8")) if DIAG.exists() else {}
    cap = d.get("question_1_cap", {})
    glo = d.get("global_stall_indicators", {})
    dth = d.get("death_attribution", {})
    cau = d.get("death_cause", {})
    txt = """# w96b 前向预算实验：从 w96 出发，50 次前向 × 200 局

**网络**：600 → 96 → 96 → 6，参数 67,590（`w96b_build.py` 断言实测值）
**起点**：`w96_dsh.npz`（只读，md5 `e7422184ec51215aacda708ca7988c6b`）；`w96b_build.py --verify-baseline`
逐数组核对：{{w1,b1,w2,b2,w3,b3}} 与起点**位级相同**，所以 R1 就是 w96 本身。
**前向口径**：每次 **200 局**，`env.seed(1000+k)`，sticky=0.1，单局上限 10,000 步，动作从 softmax 采样
**前向预算**：50 次，一次不多（台账 `w96b_forward_budget.json`）；另有一次**单列的停滞诊断** 200 局
（工单第 1 条要求，不计入 50 轮预算）
**噪声带（按分数现场估计，不用历史门槛）**：w96 逐局 sd = 247.725 ⇒ 200 局标准误 12.39、
95%% 带 **±34.3**；可分辨阈值取带的一半 **±17.15**。
**上一版对照**：w96 的 1,000 局终评 **287.894** [272.540, 303.248]，逐局 sd 247.725

## 一、先诊断：工单假设被证伪，真正的病在别处

诊断脚本 `w96b_stall_diag.py`（200 局、24s/50 局、seed=1000）的原始输出在 `w96b_stall_diag.json`，
工单要求的四件事逐条回答：

|:---:|:---|:---|
| 问 | 实测 |
| ① 触顶（跑满 10,000 步） | **{n_cap} 局 / 200 = {share:.2%}**（1,000 局终评是 8.60%，口径一致） |
| ② 触顶局最后 200 帧的球列/球行/挡板列是否周期重复 | **没有周期**：`find_period` 在 1~64 帧内一个都没找到（判据 99.5% 帧匹配）；末 200 帧互不相同的 (球行,球列,挡板列) 三元组中位数 {distinct} 个；边际分布是正常打球的样子 —— 球列**完全均匀**（20 局平均每列恰好 20.0 帧）、球行集中在 4~8 行（每行约 34 帧，2~3 行只有 9.8/22.0 帧，0~1 行为 0）、挡板列集中在 4/6 列（37.9/38.5 帧）；状态复现度 {repeat}（同一三元组再次出现的帧占比，随机基线约 0.11），而且这 200 帧里分数还涨了 18 分 |
| ③ 动作是否长期锁死（例如全选 0） | **没有**：单一动作占比最高 {top_share}，0 局达到 ≥95% 的锁死标准 |
| ④ 僵持发生在哪个相位 | **不成立的前提**：触顶局最后 200 帧的相位帧数是 下降 {pf[desc]} / 上升 {pf[asc]} / 行差0 {pf[still]}，是正常打球的比例 |

**更关键的是，触顶局的分数不是「低段」而是最高段**：触顶局均分 **{cap_mean}**、中位 **{cap_med}**，
非触顶局均分只有 **{noncap_mean}**。1,000 局终评里同样如此（触顶 86 局均分 817.5、非触顶 914 局均分
238.06；逐局 `分数/步数` 相关 0.9992）。原因是一条恒等式：

> **分数 ≈ 0.0822 × 步数**（诊断 200 局：比值均值 {ratio_mean}，min {ratio_min}，max {ratio_max}，
> 低于半均值的局 0 个；最长连续零分串中位 {zr_med} 帧、p95 {zr_p95} 帧、最大 {zr_max} 帧，≥200 帧 **0 局**）

也就是说：w96 里**根本不存在「原地往返、跑满一万步却不涨分」的停滞相**——每一帧都在正常破砖，
跑满一万步恰恰是因为那一局活着并且一直在得分，只是被 10,000 步上限截断了。
所以「消除 8.60% 触顶」与「把均值推高」在本环境里是**方向相反**的两件事：
把那 8.6% 的局变短，均值只会掉（1,000 局口径：287.894 → 238.06，−49.8 分）。
这条在 R21~R22 用两个「缩短生存」的配置实测复验（见对应回合的第 8 项）。

**口径一致性证据（不是自称，是可复算的）**：R1 用的就是 w96 起点权重（md5 前 16 位
e7422184ec51215a），200 局读数 289.790、sd 250.7275、总帧 708,656、触顶 19 局，
与 w96 那一单的 R1 **逐局分数与逐局步数完全相同**（
p.array_equal 为 True）。

**真正的病（179 个掉球局的死因，全部用实际执行动作判定）**：

|:---:|:---:|:---|
| 死因 | 局数 | 机理 |
|:---:|:---:|:---|
| sticky 把挡板挪出安全列 | {sticky}（{sticky_pct:.1%}） | 环境 sticky=0.1 会把动作换成上一帧动作；决胜那一帧被换掉就掉球 |
| 太远（≥2 列） | {far} | 回弹那一刻挡板离落点太远，余帧不够 |
| 站错侧（1 列） | {side} | 安全列是不对称的 {{球列, 球列+方向}}，差在无方向的那一侧即死 |
| 回弹起点就不可达 | {unreach}（{unreach_pct:.1%}） | 真实回弹行 b=3 时只剩 4 帧却要跨 5.3 列 |

其中 **{sticky_pct:.0%} 是 sticky 直接造成的**（死亡下降段内 sticky 触发帧数平均 1.83），
这部分任何无记忆策略都躲不掉；剩下的一半里最大的那块（不可达 {unreach} 局 + 站错侧 {side} 局）
指向**回弹点 b 的假设**——本单按工单要求不动它（留给 128 版）。

另外量到一处**本单可用但没预算修的缺陷**：上升相瞄准列有 **2 列阶梯量化**，
`w96b_unit_check.json` 的 aim_map 实测：下降相瞄准误差 0.0000 列（完全精确），
上升相 |err| 均值 0.544 列、偶数落点 0.000 / 奇数落点 1.089 列。要修成 1 列精度，
每个上升族需要再加 4~6 个阈值单元（4 族共 16~24 个），而余量只有 10 个——**装不下**，故不修。

## 二、96 个单元的账：余量为什么没花完

工单给的分配是「下降相 40 + 挡板 9 + 方向 2 + 相位 1 + 上升相 24 + 判别/合取 9 + 常数 1 = 86，还剩 10 个余量，
优先用来修停滞」。本单的处理：

|:---:|:---:|:---|
| 项 | 单元 | 处置 |
|:---:|:---:|:---|
| h1 0-84 + 95 | 86 | 原封不动（三个已验证构造全留） |
| h1 85-94 | 10 | **仍然留空** |
| h2 82-86 | 5 | 本单新增：C_HOLD1/2/3（第 8 行 dy=0 三种帧型＋私有常数 C_ONE）与 C_DIR（球水平方向符号） |

为什么不把 10 个 h1 余量花掉：诊断证明**没有被用来修的停滞相**（见上），而唯一量到、且余量能对症的缺陷
是上升相瞄准的 2 列阶梯量化（奇落点 |err| 1.089 列）；要把它修到 1 列精度，四个上升族每个都要从 6 个阈值
加到 10 个，共需 16 个 h1 单元——**装不下**。把余量硬塞进一个没有诊断支撑的新族，等于用未验证的构造
换掉已验证的构造，违背工单「先诊断再改」。所以 h1 余量留空，只在 h2 余量上接了 5 个指示单元做
R3~R5 的帧型实验与 R6~R7 的方向偏置实验。

## 三、逐轮记录

"""
    txt = txt.format(
        n_cap=cap.get("n_cap", "?"), share=cap.get("share", 0),
        distinct=cap.get("distinct_states_median", "?"),
        repeat=cap.get("repeat_share_mean", "?"),
        top_share=cap.get("action_top_share_max", "?"),
        pf=cap.get("phase_frames_sum") or {},
        cap_mean=cap.get("score_mean", "?"), cap_med=cap.get("score_median", "?"),
        noncap_mean=glo.get("noncap_mean", "?"),
        ratio_mean=glo.get("ratio_mean", "?"), ratio_min=glo.get("ratio_min", "?"),
        ratio_max=glo.get("ratio_max", "?"),
        zr_med=glo.get("max_zero_run_median", "?"), zr_p95=glo.get("max_zero_run_p95", "?"),
        zr_max=glo.get("max_zero_run_max", "?"),
        sticky=cau.get("sticky_kill", "?"), far=cau.get("far_err", "?"),
        side=cau.get("side_err", "?"), unreach=dth.get("n_unreachable", "?"),
        sticky_pct=(cau.get("sticky_kill", 0) / max(dth.get("n_death", 1), 1)),
        unreach_pct=(dth.get("n_unreachable", 0) / max(dth.get("n_death", 1), 1)),
    )
    LOG.write_text(txt, encoding="utf-8")


def metrics(r):
    ex = r["death"]
    c = r["cap"]
    g = r["gap_bins"]
    d = max(r["n_drops"], 1)
    pad = r["paddle_col_occupancy"]
    return dict(
        mean=r["score_mean"], sd=r["score_std"], se=r["score_se"],
        lo=r["score_ci95"][0], hi=r["score_ci95"][1],
        steps_med=r["steps_median"], steps_max=r["steps_max"], steps_mean=r["steps_mean"],
        n_max=c["n_cap"], share_max=c["share"],
        a0=r["action_freq"][0], a1=r["action_freq"][1], a3=r["action_freq"][3],
        a2=r["action_freq"][2], a4=r["action_freq"][4], a5=r["action_freq"][5],
        drops=r["n_drops"],
        wall_drop_share=round((r["drop_column_hist"][0] + r["drop_column_hist"][9]) / d, 4),
        gap1_share=g[2]["frame_share"], gap1_drops=g[2]["drops"],
        gap2_drops=g[1]["drops"] + g[3]["drops"],
        cap_score_mean=c["score_mean"], cap_score_median=c["score_median"],
        cap_steps_mean=c["steps_mean"], noncap_mean=c["noncap_mean"],
        cap_share_of_score_sum=c["cap_share_of_score_sum"],
        zero_run_med=c["zero_run_median"], zero_run_p95=c["zero_run_p95"],
        zero_run_max=c["zero_run_max"], n_zero_run_200=c["n_zero_run_ge_200"],
        ratio_mean=c["score_ratio_mean"], ratio_min=c["score_ratio_min"],
        ratio_max=c["score_ratio_max"],
        sticky=ex["cause_hist"]["sticky_kill"], far=ex["cause_hist"]["pos_err_far"],
        side=ex["cause_hist"]["pos_err_side"], acterr=ex["cause_hist"]["act_err"],
        unreach=ex["n_unreachable"], unreach_share=ex["share_unreachable"],
        needed=ex["needed_mean"], travel=ex["travel_mean"],
        sticky_frames=ex["sticky_frames_mean"],
        pad_min=round(min(pad), 4), pad_max=round(max(pad), 4),
        frames=r["total_frames"],
    )


def diagnosis_body(m, nxt):
    L = []
    L.append("第八项（触顶）：触顶 **%d 局 = %.2f%%**，触顶局中位分 %s、平均步数 %s、均分 %s；"
             "非触顶局均值 **%s**；触顶局贡献了总分数的 %.1f%%。"
             % (m["n_max"], 100 * m["share_max"],
                ("%.0f" % m["cap_score_median"]) if m["cap_score_median"] is not None else "—",
                ("%.0f" % m["cap_steps_mean"]) if m["cap_steps_mean"] is not None else "—",
                ("%.1f" % m["cap_score_mean"]) if m["cap_score_mean"] is not None else "—",
                m["noncap_mean"], 100 * m["cap_share_of_score_sum"]))
    L.append("停滞监控（诊断给出的判据，每轮都查）：分数/步数比 %.5f（min %.5f、max %.5f）；"
             "最长连续零分串 中位 %d / p95 %.0f / 最大 %d 帧，≥200 帧 **%d 局** —— "
             "%s"
             % (m["ratio_mean"], m["ratio_min"], m["ratio_max"], m["zero_run_med"],
                m["zero_run_p95"], m["zero_run_max"], m["n_zero_run_200"],
                "无停滞相" if m["n_zero_run_200"] == 0 else "**出现停滞串，与前几轮不符，需查**"))
    L.append("死因（179→本轮掉球 %d 局）：sticky 挪出安全列 %d、站错侧 %d、太远 %d、非 sticky 一帧之误 %d；"
             "回弹起点不可达 %d（%.1f%%）；平均需 %.2f 列、实走 %.2f 列；死亡下降段 sticky 帧 %.2f。"
             % (m["drops"], m["sticky"], m["side"], m["far"], m["acterr"], m["unreach"],
                100 * m["unreach_share"], m["needed"] or 0, m["travel"] or 0, m["sticky_frames"] or 0))
    L.append("落点读数：±1 档占 %.3f 的帧、掉球 %d 次；±2~3 两档掉球 %d 次；掉球贴边两列占 %.3f；"
             "挡板每列停留 %.3f~%.3f。动作频率 a0=%.3f a1=%.3f a3=%.3f（a2/a4/a5 恒 0）。"
             % (m["gap1_share"], m["gap1_drops"], m["gap2_drops"], m["wall_drop_share"],
                m["pad_min"], m["pad_max"], m["a0"], m["a1"], m["a3"]))
    L.append("→ 读法：%s" % nxt)
    return "\n".join(L)


def append_section(k, r, prev_mean, plan):
    m = metrics(r)
    ent = plan.get(str(k), {})
    nxt = plan.get(str(k + 1))
    if nxt:
        nxt_txt = "下一轮（R%d）%s；依据：%s" % (k + 1, nxt["title"], nxt["basis"])
    else:
        nxt_txt = "本轮为该阶段最后一轮；下一阶段按本轮读数选定改动（见后文回合）。"
    delta = None if prev_mean is None else m["mean"] - prev_mean
    if delta is None:
        sep = ("首轮无对照。本轮实测逐局 sd = %.2f ⇒ 200 局 95%% 带 ±%.2f；"
               "可分辨阈值取带一半 %.2f。" % (m["sd"], band_measured(m["sd"], r["episodes"]), THR))
        sv = None
    else:
        sv = separable_verdict(delta, m["sd"], r["episodes"])
        sep = sv["text"]

    L = []
    L.append("### ROUND %d" % k)
    L.append("")
    L.append("- **本轮改动**：%s" % ent.get("title", "（无）"))
    L.append("- **before**：%s" % ("无（第 1 轮，w96 起点本身）" if prev_mean is None
                                   else "%.3f（第 %d 轮的 200 局均值）" % (prev_mean, k - 1)))
    L.append("- **after**：**%.3f**（200 局均值，逐局 sd %.3f，标准误 %.3f，95%% 区间 [%.3f, %.3f]；"
             "seed=%d，中位步数 %d，掉球 %d 局，权重 md5 `%s`，耗时 %.1fs）"
             % (m["mean"], m["sd"], m["se"], m["lo"], m["hi"], r["seed"], m["steps_med"],
                m["drops"], r["weights_md5"][:12], r["elapsed_sec"]))
    if delta is not None:
        L.append("- **与上一轮差**：%+.3f" % delta)
    L.append("- **noise_band**：按分数现场估计 ±%.2f（1.96 × 逐局 sd %.2f ÷ √200）；"
             "**可分辨阈值 ±%.2f**（带的一半）。" % (band_measured(m["sd"], r["episodes"]),
                                                   m["sd"], max(BAND95, band_measured(m["sd"], r["episodes"])) / 2))
    L.append("- **diagnosis**：本轮 200 局均值 **%.3f**（中位 %.0f，最大 %.0f，最小 %.0f），"
             "中位步数 %d、最长 %d、平均 %.1f。" % (m["mean"], r["score_median"], r["score_max"],
                                                 r["score_min"], m["steps_med"], m["steps_max"],
                                                 m["steps_mean"]))
    L.append("")
    L.append(diagnosis_body(m, nxt_txt))
    L.append("- **change**：%s —— 单元：%s" % (ent.get("title", "（无改动）"), ent.get("unit_ids", "（无）")))
    L.append("- **改动依据**：%s" % ent.get("basis", "（无）"))
    L.append("- **separable**：%s" % sep)
    L.append("")
    L.append("七项原始读数：")
    L.append("")
    L.append("| 项 | 值 |")
    L.append("|:---|:---|")
    L.append("| 1 平均得分 ± 标准差 | %.3f ± %.3f（最小 %.0f、中位 %.0f、最大 %.0f） |"
             % (m["mean"], m["sd"], r["score_min"], r["score_median"], r["score_max"]))
    L.append("| 2 步数 | 中位 %d、最长 %d、平均 %.2f、最短 %d |"
             % (m["steps_med"], m["steps_max"], m["steps_mean"], r["steps_min"]))
    L.append("| 3 动作频率 | a0=%.3f a1=%.3f a2=%.3f a3=%.3f a4=%.3f a5=%.3f |"
             % (m["a0"], m["a1"], m["a2"], m["a3"], m["a4"], m["a5"]))
    L.append("| 4 球相对挡板 | 左 %d 帧、对齐 %d 帧、右 %d 帧 |"
             % (r["side_action_dist"]["left"]["frames"], r["side_action_dist"]["aligned"]["frames"],
                r["side_action_dist"]["right"]["frames"]))
    L.append("| 5 掉球列分布 | %s（合计 %d 次） |"
             % (json.dumps(r["drop_column_hist"]), m["drops"]))
    L.append("| 6 挡板每列停留占比 | %s |" % " ".join("%.3f" % v for v in r["paddle_col_occupancy"]))
    L.append("| 7 落点误差五档 | %s |"
             % "；".join("%s 帧%d/掉%d" % (g["label"], g["frames"], g["drops"]) for g in r["gap_bins"]))
    L.append("| 8 触顶统计 | 触顶 %d 局（%.2f%%）；触顶中位分 %s、平均步数 %s；非触顶均值 %s；"
             "触顶占总分 %.1f%%；分数/步数 %.5f；最长零分串 %d 帧 |"
             % (m["n_max"], 100 * m["share_max"],
                ("%.0f" % m["cap_score_median"]) if m["cap_score_median"] is not None else "—",
                ("%.0f" % m["cap_steps_mean"]) if m["cap_steps_mean"] is not None else "—",
                m["noncap_mean"], 100 * m["cap_share_of_score_sum"], m["ratio_mean"],
                m["zero_run_max"]))
    L.append("")
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def run_one(k, plan):
    b = F.budget_load()
    if any(u["round"] == k for u in b["used"]):
        return None
    p, cal, entry = F.params_for_round(k)
    net = F.BUILD.build(p)
    assert F.BUILD.n_params(net) == 67590
    DATA.mkdir(parents=True, exist_ok=True)
    snap = DATA / ("w96b_weights_round%d.npz" % k)
    np.savez(snap, **net)
    wmd5 = hashlib.md5(snap.read_bytes()).hexdigest()
    r = F.run_forward(k, net)
    r["params"] = {kk: (list(v) if isinstance(v, tuple) else v) for kk, v in p.items()}
    r["calib"] = cal
    r["plan_entry"] = entry
    r["weights_md5"] = wmd5
    (DATA / ("w96b_round%d_forward.json" % k)).write_text(
        json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    b["used"].append({"round": k, "seed": r["seed"], "episodes": r["episodes"],
                      "score_mean": r["score_mean"], "score_std": r["score_std"],
                      "n_cap": r["cap"]["n_cap"],
                      "share_cap": r["cap"]["share"],
                      "weights_md5": wmd5,
                      "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    F.budget_save(b)
    return r


def assemble():
    plan = plan_load()
    rounds = []
    for k in range(1, 51):
        pth = DATA / ("w96b_round%d_forward.json" % k)
        if not pth.exists():
            continue
        r = json.loads(pth.read_text(encoding="utf-8"))
        m = metrics(r)
        prev = rounds[-1]["score_mean"] if rounds else None
        delta = None if prev is None else m["mean"] - prev
        sv = None if delta is None else separable_verdict(delta, m["sd"], r["episodes"])
        ent = plan.get(str(k), {})
        rounds.append({
            "round": k, "seed": r["seed"], "episodes": r["episodes"],
            "score_mean": m["mean"], "score_std": m["sd"], "score_se": m["se"],
            "score_ci95": [m["lo"], m["hi"]],
            "score_min": r["score_min"], "score_median": r["score_median"],
            "score_max": r["score_max"],
            "steps_median": m["steps_med"], "steps_max": m["steps_max"],
            "steps_mean": m["steps_mean"],
            "cap": r["cap"], "death": r["death"],
            "action_freq": r["action_freq"],
            "drop_column_hist": r["drop_column_hist"],
            "paddle_col_occupancy": r["paddle_col_occupancy"],
            "gap_bins": r["gap_bins"],
            "total_frames": r["total_frames"], "elapsed_sec": r["elapsed_sec"],
            "env_md5": r["env_md5"], "encode6_md5": r["encode6_md5"],
            "weights_md5": r["weights_md5"],
            "before": prev,
            "delta_vs_before": None if delta is None else round(delta, 4),
            "noise_band_95": round(max(BAND95, band_measured(m["sd"], r["episodes"])), 3),
            "separable_threshold": None if sv is None else sv["threshold"],
            "separable": None if sv is None else sv["separable"],
            "noise_band_measured": None if sv is None else sv["measured_band"],
            "title": ent.get("title", ""), "basis": ent.get("basis", ""),
            "unit_ids": ent.get("unit_ids", ""),
            "params": {kk: r["params"][kk] for kk in
                       ("hold_r8", "hold_M", "lead_dir", "use_asc", "phase_fix", "dir_wall_fix",
                        "asc_w", "dz", "lead", "k_s", "K_e", "K_c", "K_off", "C_out",
                        "tau_dn0", "tau_up0", "tau_up_step", "dwell", "calib")},
            "feedback_raw": "w96b_round_data/w96b_round%d_forward.json" % k,
        })
    ROUNDS.write_text(json.dumps(rounds, ensure_ascii=False, indent=1), encoding="utf-8")
    print("已写 %s（%d 轮）" % (ROUNDS.name, len(rounds)))
    return rounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="k0", type=int, default=1)
    ap.add_argument("--to", dest="k1", type=int, default=50)
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--relog", action="store_true")
    a = ap.parse_args()
    if a.assemble:
        assemble()
        return
    plan = plan_load()
    if a.relog:
        write_header(fresh=True)
        prev, n = None, 0
        for k in range(1, 51):
            pth = DATA / ("w96b_round%d_forward.json" % k)
            if not pth.exists():
                break
            r = json.loads(pth.read_text(encoding="utf-8"))
            append_section(k, r, prev, plan)
            prev, n = r["score_mean"], n + 1
        print("已按落盘数据重建日志（%d 轮）" % n)
        return
    write_header()
    prev_mean = None
    if a.k0 > 1:
        pth = DATA / ("w96b_round%d_forward.json" % (a.k0 - 1))
        if pth.exists():
            prev_mean = json.loads(pth.read_text(encoding="utf-8"))["score_mean"]
    for k in range(a.k0, a.k1 + 1):
        pth = DATA / ("w96b_round%d_forward.json" % k)
        if pth.exists():
            prev_mean = json.loads(pth.read_text(encoding="utf-8"))["score_mean"]
            continue
        r = run_one(k, plan)
        if r is None:
            continue
        d = None if prev_mean is None else r["score_mean"] - prev_mean
        append_section(k, r, prev_mean, plan)
        prev_mean = r["score_mean"]
        print("R%-3d %9.3f  sd %7.3f  d=%s  cap %d/%d  bytes=%d  %.0fs"
              % (k, r["score_mean"], r["score_std"],
                 "-" if d is None else ("%+.2f" % d), r["cap"]["n_cap"], r["episodes"],
                 r["total_frames"], r["elapsed_sec"]))
        sys.stdout.flush()
    assemble()


if __name__ == "__main__":
    main()
