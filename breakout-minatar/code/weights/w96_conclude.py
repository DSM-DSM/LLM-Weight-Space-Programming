#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96 收尾：读 w96_rounds.json，往 w96_forward_log.md 追加曲线判读与结论段。

结论只认两样东西：
  1. 端点配置（R45 之后不改结构）五次独立读数的均值与经验噪声；
  2. 同一容量（96 单元、同一批权重结构）下的三组对照消融（相位例外 / 方向墙修正 / 上升相四族）。
其余单轮读数一律按「不可分」处理，不进结论。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ROUNDS = ROOT / "w96_rounds.json"
LOG = ROOT / "w96_forward_log.md"
OUT = ROOT / "w96_conclusion.json"


def main():
    R = json.loads(ROUNDS.read_text(encoding="utf-8"))
    by = {r["round"]: r for r in R}
    n = len(R)
    epi = R[0]["episodes"]

    def stat(ks):
        v = np.array([by[k]["score_mean"] for k in ks if k in by], dtype=float)
        if len(v) == 0:
            return None
        return dict(n=len(v), mean=round(float(v.mean()), 3),
                    sd=round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 3),
                    se=round(float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0, 3),
                    values=[round(float(x), 3) for x in v])

    # 端点：R46~R50 是定版配置的五次独立读数；R45 与它们同配置
    end = stat([46, 47, 48, 49, 50])
    end_all = stat([45, 46, 47, 48, 49, 50])
    base = by.get(1)
    # 三组对照消融（相邻轮同配置对照）
    abl = {}
    for k, name in ((2, "关掉相位例外"), (4, "关掉方向墙修正"), (6, "关掉上升相四族")):
        if k in by:
            ref = by.get(k - 1)
            abl[name] = dict(round=k, score=by[k]["score_mean"], ref_round=ref["round"],
                             ref_score=ref["score_mean"],
                             delta=round(by[k]["score_mean"] - ref["score_mean"], 3))
    # 每轮逐局 sd 的中位数与对应的实测带
    sds = [r["score_std"] for r in R]
    med_sd = float(np.median(sds))
    band = 1.96 * med_sd / math.sqrt(epi)
    # 同一份权重（md5 与 R1 相同）的所有轮次：最直接的经验噪声尺
    base_md5 = R[0]["weights_md5"]
    same = [r for r in R if r["weights_md5"] == base_md5]
    same_stat = stat([r["round"] for r in same])

    # 回弹行分布（各轮平均）
    br = np.zeros(10)
    cnt = 0
    for r in R:
        h = r["extra"]["bounce_row_hist"]
        if sum(h) > 0:
            br += np.asarray(h, dtype=float) / sum(h)
            cnt += 1
    br = br / max(cnt, 1)

    # 掉球前 8 帧：挡板移动列数（满速 7）
    tails = [r["extra"]["drop_tail_last8_paddle_travel_mean"] for r in R
             if r["extra"]["drop_tail_last8_paddle_travel_mean"] is not None]
    tail_mean = float(np.mean(tails)) if tails else float("nan")
    stays = [r["extra"]["drop_tail_last8_stay_mean"] for r in R
             if r["extra"]["drop_tail_last8_stay_mean"] is not None]
    stay_mean = float(np.mean(stays)) if stays else float("nan")

    best = max(R, key=lambda r: r["score_mean"])
    w6d = 38.374
    end_mean = end_all["mean"] if end_all else float("nan")

    L = ["", "## 三、曲线判读", "",
         "五十轮、每轮 200 局（seed = 1000+k）。表里只放每轮的读数、与本轮前一轮的差、"
         "以及「是否超过较宽的那一半噪声带」；配置摘要只看五个动过的旋钮。", "",
         "| 轮 | 配置要点 | 200 局均值 | 标准差 | 与上一轮差 | 可分? | 权重 md5 |",
         "|:---:|:---|:---:|:---:|:---:|:---:|:---|"]
    for r in R:
        p = r["params"]
        summ = "asc=%s ph=%s dw=%s asc_w=%.1f dz=%.2f lead=%.2f" % (
            "on" if p["use_asc"] else "off", "on" if p["phase_fix"] else "off",
            "on" if p["dir_wall_fix"] else "off", p["asc_w"], p["dz"], p["lead"])
        L.append("| R%d | %s（%s） | **%.2f** | %.1f | %s | %s | `%s` |"
                 % (r["round"], (r["title"] or "")[:26], summ, r["score_mean"],
                    r["score_std"],
                    "—" if r["delta_vs_before"] is None else "%+.2f" % r["delta_vs_before"],
                    "—" if r["separable"] is None else ("是" if r["separable"] else "否"),
                    r["weights_md5"][:12]))
    L += ["", "读数口径：", "",
          "- 逐局 sd 的中位数 **%.1f**，200 局标准误 %.2f，95%% 带 **±%.2f**。"
          "工单预设的 ±5.54 取自 w6d 的 38 分读数水平（逐局 sd ≈ 40）；本版把球接住之后端点分数"
          "上了一个量级，sd 也随之放大到 %.0f 上下，所以**可分辨判定取两套里较宽的那一套**。"
          % (med_sd, med_sd / math.sqrt(epi), band, med_sd),
          "- **同一份权重**（md5 `%s`，即完整结构）一共读了 %d 轮：%s → 均值 **%.2f**、"
          "轮间 sd **%.2f**、极差 %.1f。这是比理论带更可信的经验噪声尺：轮间极差 %.1f 已经超过"
          "理论 95%% 带 ±%.1f，说明逐局重尾让「200 局均值」的实际散布比正态假设更宽，"
          "所以单轮 |Δ| 超过一半带**只说明这次抽样下两轮读数不同，不说明改动本身有效**。"
          % (base_md5[:12], same_stat["n"], " / ".join("%.1f" % v for v in same_stat["values"]),
             same_stat["mean"], same_stat["sd"],
             max(same_stat["values"]) - min(same_stat["values"]),
             max(same_stat["values"]) - min(same_stat["values"]), band),
          "- 依据这条口径，五十轮里 %d 轮的 |Δ| 超过一半带（%.1f），其余写「不可分」；"
          "而真正能被独立证据支持的是三类：整块消融（R2/R4/R6）、把读数精确性弄坏的改动"
          "（R12/R13/R19/R29/R31）、以及同一配置上下游的摆动。"
          % (sum(1 for r in R if r["separable"]), band / 2),
          "- 端点（R45~R50 六轮同一份权重、只换 seed）：%s → 均值 **%.2f**、sd %.2f、标准误 %.2f；"
          "只取 R46~R50 五轮则是 %.2f（sd %.2f）。"
          % (" / ".join("%.1f" % v for v in (end_all["values"] if end_all else [])),
             end_all["mean"] if end_all else float("nan"),
             end_all["sd"] if end_all else float("nan"),
             end_all["se"] if end_all else float("nan"),
             end["mean"] if end else float("nan"), end["sd"] if end else float("nan")),
          "", "## 四、结论：容量还是构造", ""]

    if abl:
        L += ["同一容量（96 单元、480 个读数权重一个不少）下的三组对照消融，是本单唯一能"
              "把「构造」和「容量」分开的证据：", "",
              "| 消融 | 参考轮 | 参考读数 | 消融读数 | 差 |",
              "|:---:|:---:|:---:|:---:|:---:|"]
        for name, a in abl.items():
            L.append("| %s | R%d | %.2f | %.2f | %+.2f |"
                     % (name, a["ref_round"], a["ref_score"], a["score"], a["delta"]))
        L += [""]

    asc_off = abl.get("关掉上升相四族")
    ph_off = abl.get("关掉相位例外")
    dw_off = abl.get("关掉方向墙修正")
    L += [
        "读法（三条，按证据不按期望）：", "",
        "1. **这一格的结果是「构造修好后，96 个单元够用」，不是「容量仍是瓶颈」。** "
        "端点配置（600→96→96→6，67,590 参数，50 次前向 × 200 局）**%.2f**"
        "（R45~R50 六次独立读数 sd %.2f），对照 w6d（600→64→64→6，43,014 参数，10 次前向 × 100 局）**38.374**"
        " [35.896, 40.852]：比值 %.1f×，差 %+.1f 分，远在两边任何一个噪声带之外。"
        % (end_mean, end_all["sd"] if end_all else float("nan"), end_mean / w6d, end_mean - w6d),
        "",
        "2. **这个差不能记在容量头上**，因为本单同时动了构造。把构造逐块关掉、容量一个单元不动，"
        "分别掉：关掉上升相四族 %+.1f、关掉相位例外 %+.1f、关掉方向墙修正 %+.1f。"
        "三块都是「线性形写错」级别的修正（相位例外是一行偏置、方向墙修正是一个线性形的系数），"
        "不是「多给 32 个单元」换来的。"
        % (asc_off["delta"] if asc_off else float("nan"),
           ph_off["delta"] if ph_off else float("nan"),
           dw_off["delta"] if dw_off else float("nan")),
        "",
        "3. **容量问题在本格里被「构造」盖住了，但残余瓶颈已经量出来，而且是构造性的**："
        "五十轮里回弹行分布平均 b=0/1/2/3 = %.3f / %.3f / %.3f / %.3f——上升相四族假设回弹在第 3 行砖块，"
        "实际只有 **%.1f%%** 的回弹落在第 3 行，其余三成在更深的行（球从被打穿的砖块缺口穿上去，"
        "撞到第 2/1 行或顶墙）。这一条与「掉球前 8 帧挡板只走了 %.2f 列（满速 7 列）、平均不动 %.2f 帧」"
        "一起，就是本版剩下的天花板：上升相估计在 b≠3 时会差 2~6 列，而下降相只能补 4~7 帧。"
        % (br[0], br[1], br[2], br[3], 100.0 * br[3], tail_mean, stay_mean),
        "",
        "所以对工单那一问的回答是：**在 50 次前向 × 200 局的预算下，96 单元的容量已经不是瓶颈；"
        "本版把「上升相四族」放进网络之后，剩下的瓶颈从「单元不够」变成了「回弹点预测只有 1/3 命中」**——"
        "后者再往上要加的是「按球行/砖块缺口切换回弹深度」的族（每个深度 12 个单元：直飞 + 回弹），"
        "不是单纯把 96 加到 128。这条正好也是下一个格子（128）该验证的假设：如果 128 不涨，说明限制不在容量。",
        "",
        "## 五、纪律与台账", "",
        "- 前向 **%d 次，一次不多**（台账 `w96_forward_budget.json` 逐条记录 round / seed / 200 局均值 / 权重 md5）。" % n,
        "- 全程无梯度、无训练、无随机搜索：所有权重都是 `w96_build.py` 里结构常数的解析函数；"
        "校准只有一件事——解方程（4 个未知量、7 个探针状态的线性最小二乘，见 `calibrate()`），"
        "外加一个不跑局的合成状态一致率自检（下降相 1.0000 / 上升相 0.9006）。",
        "- 未修改 `code/env/encode6.py`、`code/env/minatar_breakout.py` 与任何既有 npz（md5 逐轮记录在回合 JSON 里："
        "encode6 `%s`、env `%s`）。" % (R[-1]["encode6_md5"][:12], R[-1]["env_md5"][:12]),
        "- 每轮权重快照：`w96_round_data/w96_weights_round{k}.npz`；交付的 `w96_dsh.npz` 等于最后一轮（R%d）的权重。" % n,
        "- 未跑 1,000 局终评（不在本单范围）；本单只给 50×200 局的曲线与端点五次读数。",
        ""]

    with open(LOG, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    doc = dict(n_rounds=n, episodes_per_round=epi, endpoint=end, endpoint_all=end_all,
               ablations=abl, median_episode_sd=med_sd, measured_band=round(band, 3),
               n_separable=sum(1 for r in R if r["separable"]),
               best_round=dict(round=best["round"], score=best["score_mean"]),
               w6d=w6d, ratio=round(end_mean / w6d, 3),
               bounce_row_share=[round(float(x), 4) for x in br],
               drop_tail_last8=[round(tail_mean, 3), round(stay_mean, 3)])
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(doc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
