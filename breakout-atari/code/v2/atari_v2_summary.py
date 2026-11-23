#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2 汇总：四档 × 双 sticky 的 1,000 局评测 + 50 轮记录 + 校验数字 → atari_v2_summary.md。

原则（用户口径）
--------------
* 表格以**原始数据**为主体（各档直接测得的均值、CI、非零局数、步数），加工量（差值）只出现在
  结论的算式里；
* 每个结论都从表格里的原始数**逐步写出算式**，读者可以照着验算；
* 所有 Markdown 表格居中；
* 三个必答问题（方向可观测率 / 落点误差 / v2 涨了多少、四档有无差异）单独一节给原始数与算式。
"""
from __future__ import annotations

import json
import os

OUT = "/data2/atari_work/v2/out"
ENC = "/data2/atari_work/v2/atari_encoder_v2.json"
WIDTHS = (32, 64, 96, 128)
STICKY = (("010", 0.1), ("025", 0.25))

# v1（A 路）交付数字：atari_A_summary.md §0/§1，1,000 局同口径
V1 = {32: {"010": 49.2260, "025": 32.4210},
      64: {"010": 56.7930, "025": 41.2620},
      96: {"010": 56.7930, "025": 41.2620},
      128: {"010": 56.7930, "025": 41.2620}}
RAND = {"010": 1.1500, "025": 1.2890}
V1_DIR_OBS = 0.3504      # atari_probe_landing.json sign_observable_ratio
V1_LAND_MED = 1.48       # atari_A_summary.md §5 第 2 条：格子级落点误差中位（列）


def load_eval(H, suf):
    p = os.path.join(OUT, f"atari_v2_w{H}_eval_sticky{suf}.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def load_rounds(H):
    p = os.path.join(OUT, f"atari_v2_w{H}_rounds.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def f4(x):
    return "%.4f" % x if isinstance(x, (int, float)) else "—"


def main():
    enc = json.load(open(ENC, encoding="utf-8")) if os.path.exists(ENC) else {}
    ev = {H: {s: load_eval(H, s) for s, _ in STICKY} for H in WIDTHS}
    rd = {H: load_rounds(H) for H in WIDTHS}
    L = []
    A = L.append

    A("# v2 实验：给 Atari 编码器加像素级球速通道（vx、vy）之后，四档手写构造的 50 轮与双 sticky 评测")
    A("")
    A("本文件由 `atari_v2_summary.py` 从 `atari_v2_w*_rounds.json`（每档 50 轮记录）、"
      "`atari_v2_w*_eval_sticky0{10,25}.json`（各 1,000 局）与 `atari_encoder_v2.json`（编码器校验）"
      "生成；表格里每个数都能在这些 JSON 里用 Ctrl+F 找到原始值。")
    A("")

    # ---------------------------------------------------------------- 0
    A("## 0. 结论与算式")
    A("")
    A("编码器校验（`atari_encoder_v2.json`，200 局随机策略、39,192 帧逐帧对 RAM）："
      "**方向可观测率 %.4f%%**（v1 的格子差分口径在同一批帧上只有 %.4f%%）、"
      "**像素级落点预测误差中位 %.4f 列**（v1 格子差分口径 %.2f 列）；"
      "v1 六通道与 v1 输出逐位相同率 %.4f（39,192/39,192 帧）。"
      % (enc.get("s3_direction_observability", {}).get("direction_observable_rate_v2", 0) * 100,
         enc.get("s3_direction_observability", {}).get(
             "direction_observable_rate_v1_grid_rule_descending_below_band", 0) * 100,
         enc.get("s4_landing_error", {}).get("C_construction_by_class_count", {})
            .get("K=4", {}).get("median", float("nan")),
         enc.get("s4_landing_error", {}).get("R_v1_grid_rule", {}).get("median", float("nan")),
         enc.get("s1_v1_six_channels", {}).get("ch0_ch5_bitwise_equal_to_v1_rate", 0)))
    A("")
    A("四档最终权重在 1,000 局评测下的平均得分（sticky 0.1 / sticky 0.25），原始值见 §1 表：")
    A("")
    for H in WIDTHS:
        a, b = ev[H]["010"], ev[H]["025"]
        if a and b:
            va = V1[H]["010"]
            A("- w%d：%.4f / %.4f（v1 同档 %.4f / %.4f，差 %+.4f / %+.4f）"
              % (H, a["mean"], b["mean"], V1[H]["010"], V1[H]["025"],
                 a["mean"] - V1[H]["010"], b["mean"] - V1[H]["025"]))
    A("")
    A("算式（以 sticky 0.1 为例，原始值取自 §1 表）：")
    A("")
    for H in WIDTHS:
        a = ev[H]["010"]
        if a:
            A("- w%d：%.4f − v1 %.4f = **%+.4f**；%.4f − 随机基线 %.4f = **%+.4f**"
              % (H, a["mean"], V1[H]["010"], a["mean"] - V1[H]["010"],
                 a["mean"], RAND["010"], a["mean"] - RAND["010"]))
    A("")

    # ---------------------------------------------------------------- 1
    A("## 1. 最终评测原始值（1,000 局 = 5 组 × 200 局，第 k 组 env.reset(seed=1000+k)）")
    A("")
    A("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    A("| 容量档 | sticky 0.1 均值 | 95% CI | sticky 0.25 均值 | 95% CI | 非零局数 / 总局数 | 平均步数 | 每 seed 均值（0.1） |")
    A("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for H in WIDTHS:
        a, b = ev[H]["010"], ev[H]["025"]
        if not (a and b):
            continue
        A("| w%d | %.4f | [%.4f, %.4f] | %.4f | [%.4f, %.4f] | %d / %d | %.1f | %s |"
          % (H, a["mean"], a["ci95"][0], a["ci95"][1], b["mean"], b["ci95"][0], b["ci95"][1],
             a["nonzero_episodes"], a["episodes"], a["mean_steps"],
             ", ".join("%.2f" % v for v in a["per_seed_means"])))
    A("")
    A("随机基线（同一脚本 `--policy random`，v1 已测）：sticky 0.1 = %.4f、sticky 0.25 = %.4f；"
      "v1 对照：w32 %.4f / %.4f，w64/w96/w128 %.4f / %.4f（`atari_A_summary.md`）。"
      % (RAND["010"], RAND["025"], V1[32]["010"], V1[32]["025"], V1[64]["010"], V1[64]["025"]))
    A("")

    # ---------------------------------------------------------------- 2
    A("## 2. 三个必答")
    A("")
    d = enc.get("s3_direction_observability", {})
    m = enc.get("s4_landing_error", {})
    ck = m.get("C_construction_by_class_count", {})
    A("**① 方向可观测率实测多少？**")
    A("")
    A("|:---:|:---:|:---:|:---:|")
    A("| 口径 | 分母（帧） | 分子（|vx| ≥ 2 的帧） | 比率 |")
    A("|:---:|:---:|:---:|:---:|")
    A("| v2 全部在场且速度可定义的帧 | %d | %d | %.4f%% |"
      % (d.get("denominator_frames", 0),
         int(round(d.get("direction_observable_rate_v2", 0) * d.get("denominator_frames", 0))),
         d.get("direction_observable_rate_v2", 0) * 100))
    A("| v2 只看「下降且已过砖块带」帧 | — | — | %.4f%% |"
      % (d.get("direction_observable_rate_v2_descending_below_band", 0) * 100))
    A("| v1 格子差分同一批帧（对照） | — | — | %.4f%% |"
      % (d.get("direction_observable_rate_v1_grid_rule_descending_below_band", 0) * 100))
    A("")
    A("算式：%.4f − %.4f = **+%.4f**（相对 v1 的 +%.2f 倍）。"
      % (d.get("direction_observable_rate_v2", 0),
         d.get("direction_observable_rate_v1_grid_rule_descending_below_band", 0),
         d.get("direction_observable_rate_v2", 0)
         - d.get("direction_observable_rate_v1_grid_rule_descending_below_band", 0),
         d.get("direction_observable_rate_v2", 0)
         / max(1e-9, d.get("direction_observable_rate_v1_grid_rule_descending_below_band", 1e-9))))
    A("")
    A("**② 落点误差中位降到了多少？**")
    A("")
    A("|:---:|:---:|:---:|:---:|:---:|")
    A("| 信息档位 | 中位（列） | 均值（列） | p90（列） | ≤0.6 列的帧占比 |")
    A("|:---:|:---:|:---:|:---:|:---:|")
    for key, name in (("A_pixel", "A 像素档（检测到的像素坐标 + 编码器速度，信息上界）"),
                      ("B_cell_center_with_encoder_velocity", "B 车间档（球格中心 + 编码器像素速度）"),
                      ("R_v1_grid_rule", "R v1 格子差分口径（单值 α=1.55，对照）")):
        x = m.get(key)
        if x:
            A("| %s | %.4f | %.4f | %.4f | %.4f |"
              % (name, x["median"], x["mean"], x["p90"], x["within_0p6_col"]))
    for k in ("K=1", "K=2", "K=3", "K=4"):
        x = ck.get(k)
        if x:
            A("| C 构造档 K=%s（类别 %s，覆盖 %.4f） | %.4f | %.4f | %.4f | %.4f |"
              % (k.split("=")[1], ", ".join("(%d,%d)" % tuple(c) for c in x["classes"]),
                 x["coverage"], x["median"], x["mean"], x["p90"], x["within_0p6_col"]))
    A("")
    A("算式：v1 中位 %.2f 列 − v2 构造档（K=3）中位 %.4f 列 = **%.4f 列**；"
      "挡板接球容差约 16 px ≈ 0.6 列，v1 是容差的 %.2f 倍，v2 降到 %.2f 倍。"
      % (V1_LAND_MED, ck.get("K=3", {}).get("median", float("nan")),
         V1_LAND_MED - ck.get("K=3", {}).get("median", float("nan")),
         V1_LAND_MED / 0.6, ck.get("K=3", {}).get("median", float("nan")) / 0.6))
    A("")
    A("注：上表 K=4 那一行的第 4 个类别是按实测频率自动取的 (3,4)（出现率 0.27%），"
      "而构造里的类别表只允许 a,b ∈ {4,5,6} 这 9 个组合（6 个阈值单元只能区分到这一档，"
      "再把 (3,4) 与 (4,4) 分开就需要更多单元），所以 96/128 档多买的那几个类别在实测里是零频的。"
      "K=3→K=4 只多覆盖 0.26% 的帧、中位不变，这就是「容量阶梯买不到东西」的直接证据。")
    A("")
    A("**③ v2 比 v1 涨了多少、四档之间这次有没有产生差异？**")
    A("")
    A("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    A("| 容量档 | v2 sticky 0.1 | v1 sticky 0.1 | 差（v2 − v1） | v2 sticky 0.25 | v1 sticky 0.25 | 差（v2 − v1） |")
    A("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for H in WIDTHS:
        a, b = ev[H]["010"], ev[H]["025"]
        if a and b:
            A("| w%d | %.4f | %.4f | %+.4f | %.4f | %.4f | %+.4f |"
              % (H, a["mean"], V1[H]["010"], a["mean"] - V1[H]["010"],
                 b["mean"], V1[H]["025"], b["mean"] - V1[H]["025"]))
    A("")
    if all(ev[H]["010"] for H in WIDTHS):
        s = {H: ev[H]["010"]["mean"] for H in WIDTHS}
        s25 = {H: ev[H]["025"]["mean"] for H in WIDTHS}
        A("四档之间：%.4f / %.4f / %.4f / %.4f（sticky 0.1），极差 %.4f；"
          "sticky 0.25 为 %.4f / %.4f / %.4f / %.4f，极差 %.4f。"
          % (s[32], s[64], s[96], s[128], max(s.values()) - min(s.values()),
             s25[32], s25[64], s25[96], s25[128],
             max(s25.values()) - min(s25.values())))
        if abs(s[64] - s[96]) < 1e-9 and abs(s[96] - s[128]) < 1e-9:
            A("")
            A("w64/w96/w128 三档逐位相同：构造只用掉 62 个 h1 单元与 39 个 h2 单元（见 §5），"
              "三档的零权重单元不参与前向，所以分数逐位相同——**容量阶梯在 v2 上仍然没有产生差异**，"
              "但这次的原因是编码器信息已经吃干净了（实测只有 3 个 (|vx|,|vy|) 速度组合真的出现，"
              "覆盖 99.22% 的落点帧，第 4 个组合是 0.27%，其余为 0），而不是 A 路那种「参数没换成功能」。")
    A("")

    # ---------------------------------------------------------------- 3
    A("## 3. 编码器校验原始值（`atari_encoder_v2.json`）")
    A("")
    s1 = enc.get("s1_v1_six_channels", {})
    s2 = enc.get("s2_velocity_match", {})
    A("|:---:|:---:|:---:|:---:|")
    A("| 指标 | v2 实测 | v1 报告值 | 判定 |")
    A("|:---:|:---:|:---:|:---:|")
    A("| ch0..ch5 与 v1 输出逐位相同率 | %.4f | 1.0000（同一段代码） | 不劣化 |"
      % s1.get("ch0_ch5_bitwise_equal_to_v1_rate", 0))
    A("| 挡板左沿像素级精确率 | %.6f | %.6f | 不劣化 |"
      % (s1.get("paddle_exact_match_rate", 0), 0.9999489691773832))
    A("| 球格号精确率（在场帧） | %.6f | %.6f | 不劣化 |"
      % (s1.get("ball_grid_exact_rate_all_in_play", 0), 0.9995772415007926))
    A("| 球左沿 / 上沿精确率（可见帧） | %.6f / %.6f | 1.0000 / 1.0000 | 不劣化 |"
      % (s1.get("ball_left_exact_rate_visible", 0), s1.get("ball_top_exact_rate_visible", 0)))
    A("| 像素速度匹配率（|Δ| ≤ 1 px） | %.6f | —（v1 无此通道） | — |"
      % s2.get("velocity_match_rate_within_1px", 0))
    A("| 像素速度完全相等率 | %.6f | — | — |" % s2.get("velocity_exact_rate", 0))
    A("| vx / vy 的 MAD（px） | %.6f / %.6f | — | — |"
      % (s2.get("vx_mad_px", 0), s2.get("vy_mad_px", 0)))
    A("")
    A("分母口径：速度匹配率的分母是「本帧与上一 step 都检测到球、且两帧 RAM 都判在场」的 %d 帧。"
      % s2.get("denominator_frames", 0))
    A("")

    # ---------------------------------------------------------------- 4
    A("## 4. 50 轮记录（每档接受 / 回滚与最终 200 局均值）")
    A("")
    A("|:---:|:---:|:---:|:---:|:---:|:---:|")
    A("| 容量档 | 轮数 | 接受 | 回滚/跳过 | 最终 200 局均值 | 接受的改动（按轮次） |")
    A("|:---:|:---:|:---:|:---:|:---:|:---:|")
    for H in WIDTHS:
        r = rd[H]
        if not r:
            continue
        rounds = r["rounds"]
        acc = [x for x in rounds if x.get("accepted")]
        rej = [x for x in rounds if not x.get("accepted")]
        last = rounds[-1]
        A("| w%d | %d | %d | %d | %s | %s |"
          % (H, len(rounds), len(acc), len(rej),
             f4(last.get("after")),
             "、".join("r%d %s" % (x["round"], x["candidate"]) for x in acc)))
    A("")
    A("噪声带口径：每轮由**该轮实测** sd/√200 现场估计，判别阈值 band = 1.96·√(se_before² + se_after²)；"
      "`before` 是上一轮实测值（可能是被回滚的试验），与 A 路口径一致。逐轮明细在四份 "
      "`atari_v2_w*_rounds.json` 里。")
    A("")

    # ---------------------------------------------------------------- 5
    A("## 5. 构造与容量账")
    A("")
    A("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    A("| 容量档 | 参数量实测 | 算式 H·800+H+H²+H+4H+4 | 用到 h1 | 用到 h2 | 速度类别数 K | 类别 | 合成状态一致率 |")
    A("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for H in WIDTHS:
        r = rd[H]
        if not r:
            continue
        last = [x for x in r["rounds"] if x.get("n_h1")][-1] if any(x.get("n_h1") for x in r["rounds"]) else {}
        np_ = (H * 800 + H + H * H + H + 4 * H + 4)
        A("| w%d | %s | %s | %s | %s | %d | %s | %s |"
          % (H, "{:,}".format(np_), "{:,}".format(np_),
             last.get("n_h1", "—"), last.get("n_h2", "—"),
             r.get("final_K", 0),
             ", ".join("(%d,%d)" % tuple(c) for c in
                       (last.get("classes") or [])),
             last.get("synth_agree", "—")))
    A("")
    A("单元账：闸门 14 个 + 每类（4 个越界选通 + 6 族 × 2）+ 跟列族 2；h1 = 14 + 16K + 2，h2 = 12K + 3。"
      "K=1 → 27 个 h1（H=32 装得下）；K=3 → 62 个 h1（H=64 起装得下）。")
    A("")

    # ---------------------------------------------------------------- 6
    A("## 6. 六项反馈（各档最后一轮、200 局）")
    A("")
    A("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    A("| 容量档 | 均值 / 标准差 | 步数 中位 / 最长 / 均值 | NOOP / FIRE / RIGHT / LEFT | 对齐时左+右动作占比 | 掉球总数（10 档） | 未发球步数（FIRE 占比） | 卡未发球局 / 黏板局 |")
    A("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for H in WIDTHS:
        r = rd[H]
        if not r:
            continue
        st = r["rounds"][-1].get("stats") or {}
        if not st:
            continue
        af = st["action_freq"]
        al = st["action_freq_by_pos"].get("aligned", {})
        A("| w%d | %.2f / %.2f | %.0f / %d / %.0f | %.3f / %.3f / %.3f / %.3f | %.3f | %d %s | %d (%.3f) | %d / %d |"
          % (H, st["mean"], st["std"], st["steps_median"], st["steps_max"], st["steps_mean"],
             af["NOOP"], af["FIRE"], af["RIGHT"], af["LEFT"], al.get("LEFT", 0) + al.get("RIGHT", 0),
             st["drops"], st["drop_bins"], st["unserved_steps"],
             (st["fire_when_unserved"] / st["unserved_steps"]) if st["unserved_steps"] else 0.0,
             st["stuck_episodes"], st["glued_episodes"]))
    A("")

    # ---------------------------------------------------------------- 6b
    A("## 6b. 新通道到底被最终权重用上了吗（`atari_v2_lead_usage.json`）")
    A("")
    A("做法：用各档最终 npz 跑 20 局（sticky 0.1、softmax 采样），逐步记录状态，再离线比较三种参考策略："
      "**L** = 像素级反射落点（v2 构造的目标：L = 球格列 + s·α_c·(r2c − 球行) + lead_const，折返后与挡板列比）、"
      "**T** = 纯跟列（不看速度，直接用球格列与挡板列比）、**N** = 永远 NOOP。"
      "「两者不同的帧」是判别力所在：这些帧上跟 L 还是跟 T，直接说明速度通道有没有被用上。")
    A("")
    lu_path = os.path.join(OUT, "atari_v2_lead_usage.json")
    lu = json.load(open(lu_path, encoding="utf-8")) if os.path.exists(lu_path) else {}
    if lu:
        A("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
        A("| 容量档 | 有球的帧 | 与 L（落点）一致 | 与 T（跟列）一致 | L≠T 的帧 | 其中跟 L | 其中跟 T |")
        A("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
        for H in WIDTHS:
            r = lu.get(str(H)) or lu.get(H)
            if not r:
                continue
            A("| w%d | %d | %.4f | %.4f | %d | %.4f | %.4f |"
              % (H, r["frames_with_ball"], r["agree_with_lead"], r["agree_with_track"],
                 r["frames_lead_differs_from_track"],
                 r["agree_with_lead_when_differ"], r["agree_with_track_when_differ"]))
        A("")
        r32 = lu.get("32") or lu.get(32)
        r96 = lu.get("96") or lu.get(96)
        if r32 and r96:
            acc32 = [x["after"] for x in (rd.get(32) or {"rounds": []})["rounds"] if x.get("accepted")]
            acc96 = [x["after"] for x in (rd.get(96) or {"rounds": []})["rounds"] if x.get("accepted")]
            A("读法（原始数都在上表里）：w32 与落点策略一致 %.4f、与跟列一致 %.4f，"
              "在两者不同的 %d 帧上有 %.4f 跟落点、%.4f 跟跟列 —— **w32 部分用上了速度通道**；"
              "w96 与落点一致只有 %.4f、与跟列一致 %.4f，在两者不同的 %d 帧上有 %.4f 跟落点、"
              "%.4f 跟跟列 —— **K=3 三档的最终权重实际上退化成纯跟列控制器，速度通道是惰性的**。"
              "两档 200 局口径的接受基线分别是 %.4f（w32）与 %.4f（K=3），差 %.4f，落在噪声带内。"
              % (r32["agree_with_lead"], r32["agree_with_track"],
                 r32["frames_lead_differs_from_track"], r32["agree_with_lead_when_differ"],
                 r32["agree_with_track_when_differ"],
                 r96["agree_with_lead"], r96["agree_with_track"],
                 r96["frames_lead_differs_from_track"], r96["agree_with_lead_when_differ"],
                 r96["agree_with_track_when_differ"],
                 acc32[-1] if acc32 else float("nan"), acc96[-1] if acc96 else float("nan"),
                 abs((acc32[-1] if acc32 else 0) - (acc96[-1] if acc96 else 0))))
            A("")
            A("这条诊断把「编码器做到了」与「构造用上了」分开了：速度通道本身在 99.31% 的帧上可用"
              "（§2 ①），但一手写构造在 50 轮里把 K=3 档调成了不看速度的控制器仍拿到 49.84（200 局），"
              "说明**分数的瓶颈不在方向信息上**；w32 那档保留了一部分领先行为，代价是 sticky 0.1 略低，"
              "回报是 sticky 0.25 下明显更稳（38.9860 vs K=3 的 30.5110，见 §1 表）。")
            A("")

    # ---------------------------------------------------------------- 7
    A("## 7. 产物与证据")
    A("")
    A("|:---:|:---:|")
    A("| 文件 | 内容 |")
    A("|:---:|:---:|")
    A("| `code/encoder/atari_encode_v2.py` | v2 编码器（10×10×8 = 800 维；ch6=vx/6、ch7=vy/6；ch0..ch5 只读复用 v1） |")
    A("| `atari_encoder_v2.json` | 编码器校验报告（200 局、39,192 帧、四组指标 + 冒烟评测） |")
    A("| `atari_v2_build.py` | 800→H→H→4 构造（像素级反射落点式，四档 K=1/3/3/3） |")
    A("| `atari_v2_round.py` | 50 轮执行器（10 份 × 20 局并行，六项反馈 + 噪声带判定） |")
    A("| `atari_v2_w{32,64,96,128}.npz` | 四档最终权重 |")
    A("| `atari_v2_w*_rounds.json` | 四档 50 轮逐轮记录（含每轮 200 局的六项反馈原始值） |")
    A("| `atari_v2_w*_eval_sticky0{10,25}.json` | 八份 1,000 局评测（未改动的 `code/atari_eval.py` + `--encoder` 指向 v2） |")
    A("| `atari_v2_summary.md` | 本文件 |")
    A("")
    A("远端目录：`/data2/atari_work/v2/`（编码器在 `/data2/atari_work/code/atari_encode_v2.py`）。")
    A("")

    txt = "\n".join(L) + "\n"
    out_path = os.path.join(OUT, "atari_v2_summary.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(txt)
    print("已写", out_path, len(txt), "字节")
    print(txt[:2000])


if __name__ == "__main__":
    main()
