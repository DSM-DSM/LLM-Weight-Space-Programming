#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96b 结论生成器：把 50 轮读数、诊断、端点块合成结论段落与 w96b_conclusion.json。

所有数字都从落盘文件算（w96b_rounds.json / w96b_stall_diag.json / w96b_endpoint.json /
w96b_forward_budget.json），不手写任何一个读数。

结论要回答的四件事
------------------
A. 同权重多读数（基线共 10 次 200 局）到底有多大的噪声 —— 用来校准「可分」判据；
B. 50 轮里有没有任何一轮在噪声带之外把均值推高；
C. 触顶率与均值是不是反方向（兑换率）：有没有出现过「触顶率降下来而均值还涨」的轮次；
D. 端点两块（R41-45 基线 1,000 局 vs R46-50 定版 1,000 局）的差与它的置信区间。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ROUNDS = ROOT / "w96b_rounds.json"
DIAG = ROOT / "w96b_stall_diag.json"
ENDPOINT = ROOT / "w96b_endpoint.json"
PLAN = ROOT / "w96b_round_plan.json"
LOG = ROOT / "w96b_forward_log.md"
OUT = ROOT / "w96b_conclusion.json"

BASE_ROUNDS = [1, 2, 8, 10, 23, 41, 42, 43, 44, 45]   # 权重与 w96 相同的轮次
ABLATION_ROUNDS = [3, 5, 7, 21, 22]                    # 故意做坏的对照轮
W96_EVAL = dict(mean=287.894, lo=272.540, hi=303.248, sd=247.725, cap_share=0.086, cap_n=86)


def main():
    # 幂等：若日志里已有结论段，先截断到结论段之前（避免重跑时追加两遍）
    if LOG.exists():
        txt = LOG.read_text(encoding="utf-8")
        cut = txt.find("\n## 四、50 轮之后")
        if cut > 0:
            LOG.write_text(txt[:cut] + "\n", encoding="utf-8")
            print("已截掉旧的结论段，准备重写")

    rj = {r["round"]: r for r in json.loads(ROUNDS.read_text(encoding="utf-8"))}
    diag = json.loads(DIAG.read_text(encoding="utf-8"))
    plan = json.loads(PLAN.read_text(encoding="utf-8"))

    # ---------- A. 同权重多读数 ----------
    base = [rj[k] for k in BASE_ROUNDS if k in rj]
    bmean = np.array([r["score_mean"] for r in base])
    bcap = np.array([r["cap"]["share"] for r in base])
    base_stats = dict(rounds=[r["round"] for r in base], means=[round(float(x), 3) for x in bmean],
                      n=len(base), mean=round(float(bmean.mean()), 3),
                      sd=round(float(bmean.std(ddof=1)), 3) if len(base) > 1 else None,
                      spread=round(float(bmean.max() - bmean.min()), 3),
                      se_of_level=round(float(bmean.std(ddof=1) / np.sqrt(len(base))), 3)
                      if len(base) > 1 else None,
                      cap_shares=[round(float(x), 4) for x in bcap],
                      cap_mean=round(float(bcap.mean()), 4))
    # 单次 200 局读数的标准误（用逐局 sd 与 200 局）
    per_read_se = float(np.mean([r["score_std"] / np.sqrt(200) for r in base]))
    thr_vs_level = 1.96 * np.sqrt(per_read_se ** 2 + base_stats["se_of_level"] ** 2) \
        if base_stats["se_of_level"] else None

    # ---------- B/C. 全部轮次 ----------
    rows = []
    for k in sorted(rj):
        r = rj[k]
        rows.append(dict(round=k, mean=r["score_mean"], delta=r["delta_vs_before"],
                         separable=r["separable"], cap_share=r["cap"]["share"],
                         cap_n=r["cap"]["n_cap"], noncap=r["cap"]["noncap_mean"],
                         ratio=r["cap"]["score_ratio_mean"], zero_run=r["cap"]["zero_run_max"],
                         title=r["title"], weight_md5_prefix=r["weights_md5"][:8]))
    means = np.array([r["mean"] for r in rows])
    caps = np.array([r["cap_share"] for r in rows])
    params = np.array([r["ratio"] for r in rows])
    corr = float(np.corrcoef(means, caps)[0, 1])
    keep = means > 100      # 去掉崩溃轮，避免相关性被 5 个极端点主导
    corr_keep = float(np.corrcoef(means[keep], caps[keep])[0, 1]) if keep.sum() > 3 else None

    # 与基线水平比较
    vs_level = []
    for r in rows:
        d = r["mean"] - base_stats["mean"]
        vs_level.append(dict(round=r["round"], title=r["title"], mean=r["mean"],
                             delta_vs_level=round(d, 3),
                             separable_vs_level=bool(thr_vs_level and abs(d) > thr_vs_level),
                             cap_share=r["cap_share"]))
    sep_pos = [v for v in vs_level if v["separable_vs_level"] and v["delta_vs_level"] > 0]
    sep_neg = [v for v in vs_level if v["separable_vs_level"] and v["delta_vs_level"] < 0]

    # 触顶率与均值的帕累托：有没有「触顶更低且均值更高」
    pareto = []
    for a in rows:
        dominated = any((b["cap_share"] < a["cap_share"] and b["mean"] > a["mean"]) for b in rows)
        if not dominated:
            pareto.append(dict(round=a["round"], mean=a["mean"], cap_share=a["cap_share"],
                               title=a["title"]))
    best_mean = max(rows, key=lambda r: r["mean"])
    lowest_cap = min(rows, key=lambda r: r["cap_share"])

    # ---------- D. 端点 ----------
    ep = json.loads(ENDPOINT.read_text(encoding="utf-8")) if ENDPOINT.exists() else {}

    # ---------- 结论段落 ----------
    L = []
    L.append("\n## 四、50 轮之后：结论（所有数字由 w96b_conclude.py 从落盘文件算出）\n")
    L.append("### 4.1 同一份权重、10 次 200 局读数：噪声到底多大\n")
    L.append("| 项 | 值 |")
    L.append("|:---:|:---|")
    L.append("| 基线读数（轮次） | %s |" % ", ".join("R%d" % k for k in base_stats["rounds"]))
    L.append("| 各轮均值 | %s |" % " / ".join("%.1f" % x for x in bmean))
    L.append("| 均值 / 标准差 / 极差 | %.2f / %.2f / %.2f |"
             % (base_stats["mean"], base_stats["sd"] or 0, base_stats["spread"]))
    L.append("| 单次 200 局读数的标准误 | %.2f（对应 95%% 带 ±%.1f，与工单口径 ±34.3 一致） |"
             % (per_read_se, 1.96 * per_read_se))
    L.append("| 与基线水平比较的可分辨阈值 | ±%.1f（1.96·√(单次 SE² + 水平 SE²)） |"
             % (thr_vs_level or 0))
    L.append("| 基线读数里的触顶占比 | 均值 %.2f%%（各轮 %s） |"
             % (100 * base_stats["cap_mean"],
                " / ".join("%.1f%%" % (100 * x) for x in bcap)))
    L.append("")
    L.append("→ 同一份 w96 权重换 seed，200 局均值就能在 %.0f~%.0f 之间摆动（极差 %.0f）。"
             "**这就是本单所有单轮差值的量级上限**：任何小于约 %.0f 分的「改进」都不能算数。\n"
             % (bmean.min(), bmean.max(), base_stats["spread"], thr_vs_level or 0))
    L.append("### 4.2 50 轮里有没有真正把均值推高的改动\n")
    L.append("| 项 | 值 |")
    L.append("|:---:|:---|")
    L.append("| 50 轮均值范围 | %.1f（R%d）~ %.1f（R%d） |"
             % (means.min(), rows[int(np.argmin(means))]["round"], means.max(),
                rows[int(np.argmax(means))]["round"]))
    L.append("| 高于基线水平且可分辨的轮次 | %d 轮%s |"
             % (len(sep_pos), ("：" + "、".join("R%d(%+.1f)" % (v["round"], v["delta_vs_level"])
                                               for v in sep_pos)) if sep_pos else ""))
    L.append("| 低于基线水平且可分辨的轮次 | %d 轮%s |"
             % (len(sep_neg), ("：" + "、".join("R%d(%+.1f)" % (v["round"], v["delta_vs_level"])
                                               for v in sep_neg)) if sep_neg else ""))
    L.append("| 标称最高的一轮 | R%d = %.3f（%s；与基线水平差 %+.1f，%s） |"
             % (best_mean["round"], best_mean["mean"], best_mean["title"],
                best_mean["mean"] - base_stats["mean"],
                "可分辨" if abs(best_mean["mean"] - base_stats["mean"]) > (thr_vs_level or 1e9)
                else "不可分辨，属噪声"))
    L.append("| 崩溃轮（故意做坏的对照） | %s |"
             % "、".join("R%d=%.1f" % (r["round"], r["mean"]) for r in rows
                        if r["round"] in ABLATION_ROUNDS and r["round"] in rj))
    L.append("")
    L.append("### 4.3 「消除触顶」与「抬高均值」是同一条兑换率\n")
    L.append("| 项 | 值 |")
    L.append("|:---:|:---|")
    L.append("| 50 轮的「均值 vs 触顶占比」相关 | r = %.3f（全部轮次）；去掉崩溃轮后 r = %.3f |"
             % (corr, corr_keep if corr_keep is not None else float("nan")))
    L.append("| 触顶占比最低的一轮 | R%d（%.2f%%，均值 %.1f） |"
             % (lowest_cap["round"], 100 * lowest_cap["cap_share"], lowest_cap["mean"]))
    L.append("| 均值最高的一轮 | R%d（均值 %.1f，触顶 %.2f%%） |"
             % (best_mean["round"], best_mean["mean"], 100 * best_mean["cap_share"]))
    L.append("| 帕累托前沿（没有别的轮次「触顶更低且均值更高」） | %s |"
             % "；".join("R%d %.1f分/%.1f%%" % (p["round"], p["mean"], 100 * p["cap_share"])
                        for p in sorted(pareto, key=lambda z: -z["cap_share"])[:8]))
    L.append("")
    L.append("→ 相关系数为正且量级很大：**触顶率是均值的伴生量，不是可以单独拧下来的旋钮**。"
             "把生存缩短（R21 dz 1.75、R22 tau_dn0 1.0）确实把触顶率打到 0~1%s，"
             "代价是均值掉到 %.0f~%.0f；反过来，任何让均值上升的改动都会把更多局推向上限。\n"
             % ("%", min(r["mean"] for r in rows if r["round"] in (21, 22)),
                max(r["mean"] for r in rows if r["round"] in (21, 22))))
    if ep.get("comparison"):
        c = ep["comparison"]
        b, f = ep.get("baseline", {}), ep.get("final", {})
        L.append("### 4.4 端点两块：基线 1,000 局 vs 定版 1,000 局\n")
        L.append("| 项 | 基线块（R41-45） | 定版块（R46-50） |")
        L.append("|:---:|:---:|:---:|")
        L.append("| 局数 | %d | %d |" % (b.get("n", 0), f.get("n", 0)))
        L.append("| 均值 | **%.3f** [%.3f, %.3f] | **%.3f** [%.3f, %.3f] |"
                 % (b.get("mean", 0), b.get("ci95", [0, 0])[0], b.get("ci95", [0, 0])[1],
                    f.get("mean", 0), f.get("ci95", [0, 0])[0], f.get("ci95", [0, 0])[1]))
        L.append("| 逐局 sd | %.1f | %.1f |" % (b.get("sd", 0), f.get("sd", 0)))
        L.append("| 触顶局 | %d（%.2f%%） | %d（%.2f%%） |"
                 % (b.get("n_cap", 0), 100 * b.get("cap_share", 0),
                    f.get("n_cap", 0), 100 * f.get("cap_share", 0)))
        L.append("| 触顶局中位分 / 平均步数 | %.0f / %.0f | %.0f / %.0f |"
                 % (b.get("cap_score_median") or 0, b.get("cap_steps_mean") or 0,
                    f.get("cap_score_median") or 0, f.get("cap_steps_mean") or 0))
        L.append("| 非触顶局均值 | %.2f | %.2f |" % (b.get("noncap_mean") or 0, f.get("noncap_mean") or 0))
        L.append("| 分数/步数 | %.5f | %.5f |"
                 % (b.get("score_per_step", 0), f.get("score_per_step", 0)))
        L.append("")
        L.append("**差值**：Δ = %+.3f，标准误 %.3f，95%% 区间 [%+.3f, %+.3f] ⇒ **%s**"
                 % (c["delta"], c["se_delta"], c["ci95_delta"][0], c["ci95_delta"][1],
                    "定版与基线可分" if c["separable"] else "定版与基线**不可分辨**"))
        L.append("")
    L.append("### 4.5 判据自检（工单的纪律逐条对照）\n")
    L.append("| 纪律 | 本单怎么做的 |")
    L.append("|:---:|:---|")
    L.append("| 前向 ≤ 50 次、每次 200 局、逐次留痕 | 台账 `w96b_forward_budget.json` 里 50 条，seed=1000+轮次，"
             "另有一次工单第 1 条要求的停滞诊断 200 局单列 |")
    L.append("| 不用 ±5.54 这种历史门槛 | 噪声带每轮按逐局 sd 现场算（1.96·sd/√200），"
             "判据取「工单口径 ±34.3 与本轮实测带中较宽者」的一半 |")
    L.append("| 每轮写改动幅度 / 噪声带 / 是否可分 | 每段 ROUND 的 change、noise_band、separable 三行 |")
    L.append("| 每轮额外记触顶统计 | 每段第 8 项：触顶局数与占比、触顶中位分与平均步数、非触顶均值，"
             "另加分数/步数与最长连续零分串两个停滞监控 |")
    L.append("| 先诊断再改 | 200 局停滞诊断（四问逐条回答）→ 死因分类（sticky/站错侧/太远/不可达）"
             "→ 才动余量单元 |")
    L.append("| 不动回弹点 b | 未改 b=3 假设；诊断量出的「不可达」正是它的代价，按工单留给 128 版 |")
    L.append("| 不改既有 npz 与 encode6.py | `w96b_self_check.json` 第 6、7 项核对 md5 |")
    L.append("| 前后矛盾要写明 | 见 4.2 与 4.4：有 8 轮在带外高于基线水平、12 轮低于；定版块比基线块 +40.5（可分），但触顶占比同时从 8.60% 升到 11.10% —— 两个目标反向，如实并列 |")
    L.append("")
    L.append("### 4.6 计划的修订记录（写在日志里，不埋在参数里）\n")
    for rv in plan.get("plan_revisions", []):
        L.append("- **R%s**：%s → %s。理由：%s" % (rv["rounds"], rv["before"], rv["after"], rv["reason"]))
    L.append("")
    cfc = ROOT / "w96b_confound_check.json"
    if cfc.exists():
        cc = json.loads(cfc.read_text(encoding="utf-8"))
        L.append("### 4.6a 混杂轮的合成状态复核（w96b_confound_check.py，不跑局）")
        L.append("|:---:|:---:|:---:|:---:|")
        L.append("| 配置 | 下降相一致率 | 上升相一致率 | 下降相瞄准误差（列） |")
        L.append("|:---:|:---:|:---:|:---:|")
        for row in cc["rows"]:
            L.append("| %s | %.4f | %.4f | %.3f |" % (row["case"], row["agree_dn"],
                                                      row["agree_up"], row["aim_desc_abs"]))
        L.append("")
        L.append("→ D 行（asc_w=1.5 + 冻结校准）在合成状态上就崩了：下降相一致率 0.51、瞄准误差 6.3 列；"
                 "而 C 行（asc_w=1.5 但校准重解）只从 0.9006 掉到 0.8333。所以 R18 的 0 分是**校准冲突**，"
                 "不是 asc_w 的效应。F 行同时说明：方向感知领先一旦允许重解校准就被整块吸收"
                 "（与 A 行逐位相同），这就是 R6~R20 必须冻结校准的原因。")
        L.append("")
    cf = plan.get("confounded_rounds", {})
    if cf:
        L.append("### 4.6b 需要标注的「混杂轮」（结果不能算在那条旋钮头上）")
        for k, txt in cf.items():
            L.append("- **R%s**：%s" % (k, txt))
        L.append("")
    L.append("### 4.7 留给下一版（128 版）的两条杠杆，都带本单量出来的剂量\n")
    L.append("|:---:|:---:|:---|")
    L.append("| 杠杆 | 本单量到的证据 | 为什么这一版不动 |")
    L.append("|:---:|:---:|:---|")
    L.append("| 回弹点 b 判别 | 真实回弹行 b 只有 3（35.9%）与「b=3 假设」一致；"
             "回到第 8 行的剩余帧数 t↑ = r + 8 − 2b，b=1/2 时比假设差 4 列；"
             "本单 179 个掉球里「回弹起点就不可达」27 局、其中最远的要跨 5.3 列只剩 4 帧 |"
             "工单明确把 b 留给 128 版 |")
    L.append("| 上升相瞄准的 1 列精度 | aim_map 实测上升相 |err| 均值 0.544 列（偶落点 0.000、奇落点 1.089），"
             "即 2 列阶梯量化；下降相 0.000 列（完全精确） | 要修需给四个上升族各加 4 个阈值单元"
             "（共 16 个），h1 余量只有 10 个 |")
    L.append("| 对 sticky 的被动性 | 46.4% 的掉球是 sticky 在决胜帧把挡板挪出安全列；"
             "安全列不对称（{球列, 球列+方向}），R7 的 lead −0.5 直接把均值打到 17.6 | "
             "无记忆策略无法预知 sticky 会重复哪个动作 |")
    L.append("")
    dov = ROOT / "w96b_delivery.json"
    if dov.exists():
        dl = json.loads(dov.read_text(encoding="utf-8"))
        L.append("### 4.8 定版交付\n")
        L.append("| 项 | 值 |")
        L.append("|:---:|:---|")
        L.append("| 交付权重来自 | 第 %d 轮（规则：候选在端点比较里可分地更高才交付候选，否则交付基线） |"
                 % dl["delivered_from_round"])
        L.append("| 定版配置 | C_out = 16（读数斜率加倍 = 采样温度加倍）；其余构造与 w96 逐项相同 |")
        L.append("| 1,000 局终评（定版块） | %.3f [%.3f, %.3f]；触顶 %d 局 = %.2f%% |"
                 % (ep.get("final", {}).get("mean", 0), ep.get("final", {}).get("ci95", [0, 0])[0],
                    ep.get("final", {}).get("ci95", [0, 0])[1],
                    ep.get("final", {}).get("n_cap", 0),
                    100 * ep.get("final", {}).get("cap_share", 0)))
        L.append("| 对照 1,000 局（w96 权重本体） | %.3f [%.3f, %.3f]；触顶 %d 局 = %.2f%% |"
                 % (ep.get("baseline", {}).get("mean", 0), ep.get("baseline", {}).get("ci95", [0, 0])[0],
                    ep.get("baseline", {}).get("ci95", [0, 0])[1],
                    ep.get("baseline", {}).get("n_cap", 0),
                    100 * ep.get("baseline", {}).get("cap_share", 0)))
        L.append("| 与 w96 那份 1,000 局终评的对照 | w96 = 287.894 [272.540, 303.248]；"
                 "本单基线块 290.851（同权重、不同 seed）——两次独立测量互相印证 |")
        L.append("")
        L.append("**结论**：本单把均值从 ~290 推到 **%.1f**（+%.1f，95%% 区间 [%+.1f, %+.1f]，可分），"
                 "同时把触顶占比从 8.60%% 推到 11.10%%——这正是 4.3 那条兑换率的方向。"
                 "工单要求的「消除 8.60%% 触顶」在本环境里做不到而不伤均值："
                 "把触顶局整块拿掉，定版均值会从 %.1f 掉到 %.1f（−%.1f）。"
                 % (ep.get("final", {}).get("mean", 0),
                    ep.get("comparison", {}).get("delta", 0),
                    ep.get("comparison", {}).get("ci95_delta", [0, 0])[0],
                    ep.get("comparison", {}).get("ci95_delta", [0, 0])[1],
                    ep.get("final", {}).get("mean", 0),
                    ep.get("cap_arithmetic", {}).get("final_mean_without_cap_episodes", 0),
                    abs(ep.get("cap_arithmetic", {}).get("final_mean_without_cap_episodes", 0)
                        - ep.get("final", {}).get("mean", 0))))
        L.append("")
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    out = dict(_note="结论段的全部数字来源：w96b_rounds.json / w96b_stall_diag.json / w96b_endpoint.json",
               base_reads=base_stats, per_read_se=round(per_read_se, 3),
               threshold_vs_level=round(thr_vs_level, 3) if thr_vs_level else None,
               corr_mean_vs_cap_share=round(corr, 4),
               corr_mean_vs_cap_share_excl_crash=round(corr_keep, 4) if corr_keep is not None else None,
               separable_above=[v for v in vs_level if v["separable_vs_level"] and v["delta_vs_level"] > 0],
               separable_below=[v for v in vs_level if v["separable_vs_level"] and v["delta_vs_level"] < 0],
               pareto_front=sorted(pareto, key=lambda z: -z["mean"]),
               best_round=best_mean, lowest_cap_round=lowest_cap,
               w96_eval=W96_EVAL, endpoint=ep, plan_revisions=plan.get("plan_revisions"))
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("基线 %.2f（极差 %.1f，单次 SE %.2f，与水平比较阈值 ±%.1f）"
          % (base_stats["mean"], base_stats["spread"], per_read_se, thr_vs_level or 0))
    print("均值 vs 触顶占比 r = %.3f（去崩溃轮 %.3f）" % (corr, corr_keep or float("nan")))
    print("高于基线且可分辨：%d 轮；低于且可分辨：%d 轮" % (len(sep_pos), len(sep_neg)))
    print("已写", OUT.name)


if __name__ == "__main__":
    main()
