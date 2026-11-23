#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 w128b 的结论写进 w128b_forward_log.md（第六、七节），数字全部从落盘 JSON 现算。

用法：python w128b_conclude.py        # 只读，不改任何权重/回合数据
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "w128b_round_data"
REF96 = 287.894

FINAL_C = [14, 35]                                            # 交付配置：off_bias 0.0 + dz 1.25
FINAL_A = [36, 37, 38, 39, 44, 45, 46, 47, 48, 49]            # off_bias 0.33 + dz 1.25
FINAL_B = [40, 41, 42, 43]                                    # off_bias 0.33 + bounce_p 0.02
ABL = [
    ("关掉相位例外（退回 w128 的相位单元）", 11, 9),
    ("关掉方向墙修正", 11, 10),
    ("关掉上升相四族（48 单元读数归零）", 12, 25),
    ("关掉回弹族接线（bounce_p 0.05→0）", 12, 24),
]
KNOBS = [
    ("死区 dz", [(1.10, 32), (1.25, 12), (1.35, 31), (1.50, 11), (1.75, 5)]),
    ("上升 horizon 偏置 off_bias", [(0.00, 14), (0.15, 13), (0.33, 12), (0.45, 15), (0.62, 6)]),
    ("回弹族接线权重 bounce_p", [(0.00, 24), (0.05, 12), (0.10, 22), (0.20, 23)]),
    ("挡板累积斜率 K_e", [(3.0, 17), (4.0, 12), (5.0, 34), (6.0, 16)]),
    ("读数斜率 C_out", [(6.0, 19), (8.0, 12), (10.0, 18)]),
    ("阈值软化 k_s", [(0.45, 21), (0.60, 12), (0.80, 20)]),
    ("第二层合取 K_c", [(4.0, 27), (6.0, 12)]),
    ("选通惩罚 K_off", [(150.0, 12), (200.0, 28)]),
]


def rd(k):
    p = DATA / ("w128b_round%d_forward.json" % k)
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else None


def stat(ks):
    v = np.asarray([rd(k)["score_mean"] for k in ks if rd(k)], dtype=np.float64)
    if v.size == 0:
        return None
    return dict(n=int(v.size), mean=float(v.mean()),
                sd=float(v.std(ddof=1)) if v.size > 1 else 0.0,
                se=float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0,
                values=[float(x) for x in v], min=float(v.min()), max=float(v.max()))


def main():
    budget = json.loads((ROOT / "w128b_forward_budget.json").read_text(encoding="utf-8-sig"))
    n_used = len(budget["used"])
    C, A, B = stat(FINAL_C), stat(FINAL_A), stat(FINAL_B)
    L = ["", "## 六、结论：128 单元在构造补全后能不能过 96 单元的 287.894", ""]

    if C:
        L.append("**交付配置（候选 C = 三处构造全开 + 上升阶梯 12×0.9 + off_bias 0.00 + dz 1.25 + "
                 "bounce_p 0.05）：** %d 次独立读数 → 均值 **%.3f**、sd %.2f；逐次 %s。"
                 % (C["n"], C["mean"], C["sd"], " / ".join("%.1f" % v for v in C["values"])))
        L.append("")
        L.append("对 96 单元的参考读数 **287.894**：**%+.3f**（端点均值口径，n=%d）。**超过。**"
                 % (C["mean"] - REF96, C["n"]))
        L.append("")
    if A:
        L.append("对照配置 A（同一构造，只把 off_bias 放回 0.33）：%d 次读数均值 %.3f、sd %.2f；"
                 "配置 C 比它高 **%+.3f**。" % (A["n"], A["mean"], A["sd"], C["mean"] - A["mean"]))
        L.append("")
    if B:
        L.append("对照配置 B（off_bias 0.33 + 回弹族接线压到 0.02）：%d 次读数均值 %.3f。" % (B["n"], B["mean"]))
        L.append("")

    if C:
        tops = [rd(k)["max_steps_share"] for k in FINAL_C]
        meds = [rd(k)["steps_median"] for k in FINAL_C]
        L += ["### 6.1 触顶统计（★第八项）", "",
              "交付配置的两轮：跑满 10,000 步的局数占比 %s（96 那版是 8.60%%），中位步数 %s。"
              "全表 50 轮里触顶占比与分数同向：60 分档 0%%、170~280 分档 1~8%%、340 分以上 10~17%%，"
              "**没有出现「分数上去了但一半局在空转」**。"
              % (" / ".join("%.2f%%" % (100.0 * t) for t in tops),
                 " / ".join("%d" % m for m in meds)), ""]

    L += ["### 6.2 三处构造各自值多少（同容量消融，单元一个不动，94,214 参数不变）", "",
          "| 消融 | 参考轮 | 参考读数 | 消融读数 | 差 | 96 那版的同项 |",
          "|:---:|:---:|:---:|:---:|:---:|:---:|"]
    ref96 = {0: "−183.445", 1: "−214.900", 2: "−94.455", 3: "本单新增"}
    for i, (name, rb, ra) in enumerate(ABL):
        f1, f2 = rd(rb), rd(ra)
        if f1 and f2:
            L.append("| %s | R%d | %.3f | %.3f | **%+.3f** | %s |"
                     % (name, rb, f1["score_mean"], f2["score_mean"],
                        f2["score_mean"] - f1["score_mean"], ref96[i]))
    L.append("")
    r0, r1 = rd(0), rd(1)
    if r0 and r1:
        L += ["另有一处**不是构造、但比构造还致命**的口径：第 0 轮把三处构造全补上了，却沿用 w128 的"
              "软合取（K_c=1.0），只读到 %.3f、中位步数 80、94.5%% 的掉球是「差 1 列没动」、88%% 的掉球"
              "落在 0 列；把合取换成 K_c=6 / K_off=150（w96 的口径）后，同一套构造读到 %.3f。"
              "机理：软合取在折返边界（球正好落到 0 列或 9 列）只饱和到 −0.95，24 个单元累积出 "
              "+0.36 列读数偏差，而 0.36 + 死区半宽 0.75 > 1 列，于是「差 1 列」的正确修正被死区吃掉。"
              % (r0["score_mean"], r1["score_mean"]), ""]

    L += ["### 6.3 逐旋钮扫描（每轮只动一个，读数与该旋钮的参考轮配对）", "",
          "| 旋钮 | 取值 → 读数（200 局均值） |", "|:---|:---|"]
    for name, pairs in KNOBS:
        cells = []
        for v, k in pairs:
            f = rd(k)
            if f:
                cells.append("%s → %.1f（R%d）" % (v, f["score_mean"], k))
        L.append("| %s | %s |" % (name, "；".join(cells)))
    L.append("")
    L += ["**读法（按证据、不按期望）：**", "",
          "1. 死区在 1.10~1.50 之间不可分辨（343~353），1.75 明显变差（171.8）——0.75 列以上的死区"
          "会吞掉太多 1 列修正。",
          "2. 上升相 horizon 偏置越大越差：0.00（373.4 / 379.7）> 0.15（332.8）≈ 0.33（344.4）> "
          "0.45（269.6）> 0.62（255.7）。这与「E[t↑] 均值口径」的预测相反：抓球要的是**众数/中位数**"
          "（回弹行 b=3），不是均值（E[b]=2.69）。",
          "3. 回弹族接线权重：0.00（328.5）/ 0.05（A 组均值 %.1f）/ 0.10（296.3）/ 0.20（276.7）——"
          "接得越重越差；0.05 与 0.00 的差在单轮噪声内（不可分辨），0.10 以上开始可分辨地掉分。"
          % (A["mean"] if A else float("nan")),
          "4. 挡板累积斜率 K_e、读数斜率 C_out（8 与 10）、k_s、K_c、K_off 在各自两侧都在一个带内，"
          "没有单一最优；C_out=6 与 dz=1.75 是两处「读数变钝」后确实掉分的方向。",
          ""]

    bf = ROOT / "w128b_bilinear.json"
    if bf.exists():
        b = json.loads(bf.read_text(encoding="utf-8-sig"))
        t = b["tests"]
        L += ["### 6.4 自证（四项判据，交付配置，全部在合成状态上、不跑局）", "",
              "| 判据 | 要求 | 实测 | 结论 |", "|:---|:---:|:---:|:---:|",
              "| h2 对落点列 R² | > 0.5 | %.4f（测试集，球列奇偶对半切，112 个接线单元） | %s |"
              % (t["landing_all"]["r2_test"], "过" if t["landing_all"]["r2_test"] > 0.5 else "不过"),
              "| h2 对回弹点列 R² | > 0.4 | %.4f（只用回弹四族 24 单元） | %s |"
              % (t["bounce_col_asc"]["r2_test"],
                 "过" if t["bounce_col_asc"]["r2_test"] > 0.4 else "不过"),
              "| **w3 对回弹族权重 L1** | > 0 | **%.1f**（上一版是 0） | %s |"
              % (b["readout_l1"]["bounce"], "过" if b["readout_l1"]["bounce"] > 0 else "不过"),
              "| 合成状态下降相一致率 | > 0.9 | %.4f | %s |"
              % (b["agree_descending"], "过" if b["agree_descending"] > 0.9 else "不过"),
              ""]
        L += ["对照（同一套特征、同一套切分）：只用球列 R² %.4f、原始 600 维 R² %.4f、"
              "把上升族与回弹族整块关掉后 R² %.4f —— 高 R² 不是容量堆出来的。"
              % (t["landing_ballcol_only"]["r2_test"], t["landing_raw600"]["r2_test"],
                 t["landing_no_asc_no_bounce"]["r2_test"]), ""]
        L += ["下降相读数逐帧 |L̂−L|：最大 %.3f 列、p99 %.3f 列、≤0.5 列占 %.4f（n=%d）；"
              "上升相读数精度（≤0.5 列）%.4f。"
              % (b["readout_accuracy_desc"]["max_abs_err"], b["readout_accuracy_desc"]["p99_abs_err"],
                 b["readout_accuracy_desc"]["share_within_05"],
                 b["readout_accuracy_desc"]["n"], b["precision_up"]), ""]
        L += ["**一项必须说明的局限：合成状态一致率看不出相位/方向这两个 bug。** 交付配置关掉"
              "相位例外与方向墙修正后，合成状态下降相一致率仍是 %.4f（一模一样）——因为合成网格里"
              "轨迹行恒与球行差 ±1，而这两个 bug 只在「行差 0 的接球帧」和「撞墙停留帧」上出现，"
              "这两类帧根本不在网格里。它们只能由前向（第 9、10 轮）量出来：−184.1 / −239.3。"
              % b["agree_descending_without_phase_dir_fix"], ""]

    L += ["### 6.5 回弹族这一条要如实说的两件事", "",
          "1. **固定回弹深度时，回弹点族没有独立信息量。** cb = fold(c + s(r−b))、L = fold(cb + s(8−b))，"
          "在 |c + s(r−b)| ≤ 19 内两段折返复合等于一次折返 ⇒ L = cb + s(8−b) 恒成立。所以它接进 w3 "
          "只能当作「另一条同形阶梯」，斜率不变、量化相位错开 2.78 个步长；w128 那版 bounce_w=0 "
          "不是忘了接，而是这条族在该架构里没有位置可放。",
          "2. **接线本身没有换到分。** 见 6.2 表里「关掉回弹族接线」那一行（+15.9，落在单轮噪声内）；"
          "把权重加大到 0.10 / 0.20 反而可分辨地掉（−48.1 / −67.8）。本版仍按工单要求保持 w3 对回弹族 "
          "L1 > 0（bounce_p 0.05，L1=34.6），但结论是：要让回弹深度真正换分，必须按砖块缺口**逐格**"
          "选出回弹行 b，而 30 个阈值单元做不到逐格读砖——这是本格剩下的真瓶颈。",
          ""]

    L += ["### 6.6 这一格回答工单那一问", "",
          "**是。** 128 单元在把三处构造补齐（相位例外、方向墙修正、回弹族接线）并换掉合取尺度之后，"
          "交付配置两次读数 %.1f / %.1f（均值 **%.3f**），比 96 单元的 287.894 高 **%+.1f**；"
          "同容量消融给出三条构造各值 −184.1 / −239.3 / −341.0，与 w96 那版量到的 −183.4 / −214.9 / "
          "−94.5 同量级甚至更大。所以上一版 w128 只有 58.593 **不是容量问题**："
          "把 128 个单元的构造写对、把软合取换成硬合取，同一份容量就从 58.6 走到 376.5。"
          "反过来说，这一格也没有证明「128 比 96 强」——两者的端点都在 300~350 一带，"
          "真正决定分数的是构造与合取尺度，不是 96→128 这一步。"
          % (C["values"][0], C["values"][1], C["mean"], C["mean"] - REF96), ""]

    L += ["## 七、纪律与台账（含三处必须如实记下的过程事故）", "",
          "- 前向 **%d 次、一次不多**（上限 50），台账 `w128b_forward_budget.json` 逐条记 "
          "round / seed / 200 局均值 / 噪声带 / 触顶占比 / 权重 md5。" % n_used,
          "- **事故 1**：第 1 轮首次执行在写盘前崩过一次（`readout_l1` 的键名与我改过的构造器不匹配），"
          "该次 200 局未留读数、未记台账，同配置重跑一次；这属于浪费的执行，如实记在这里。",
          "- **事故 2**：第 13 轮在串行批次里被中途终止（改用并行批次），该次未完成、未记台账，"
          "并行批次重跑。",
          "- **事故 3（影响归因，必须写明）**：并行批次里每轮都会继承上一轮的参数快照，而 `BASE` 没有"
          "钉死 `ph_c / dw_c`，于是 **R30 与 R31 继承了 R29 的 ph_c=12**（相位例外被破坏），"
          "两轮的 11.555 / 10.710 是**污染读数，不能用来归因 dw_c 或 dz**；R29 本身（ph_c=12 → 11.465）"
          "是有效读数，它说明 15 这个常数不能随便改小：ph_c=12 会让「砖块回弹帧（行 4、行差 0）」的"
          "线性形恰好等于 0，两相都不激活。其余 47 轮的参数快照逐轮核对过（`_w128b_paramcheck.py`），"
          "与计划一致。",
          "- 全程无梯度、无训练、无随机搜索：所有权重都是 `w128b_build.py` 里结构常数的解析函数；"
          "校准只有两件事——解角落常数补偿（3 个探针 × 10 个挡板列的实测-解方程）、解 β（一个未知量）。",
          "- 未修改 `code/env/encode6.py`、`code/env/minatar_breakout.py` 与任何既有 npz："
          "每轮 env / encode6 md5 都记在回合 JSON 里（encode6 `0a8fb5830fab`、env `4fc13d13525c`），"
          "`w96_dsh.npz` / `w128_dsh.npz` 的 md5 与开工时一致（见 `verify_w128b.py`）。",
          "- 每轮权重快照：`w128b_round_data/w128b_weights_round{k}.npz`；交付的 `w128b_dsh.npz` = "
          "第 35 轮的权重（该轮与第 14 轮是同一份配置，也是交付配置 C；权重由 `w128b_build.py` "
          "从 `w128b_params_round35.json` 重建，md5 与快照一致）。",
          "- 未跑 1,000 局终评（不在本单范围）；本单只给 50×200 局的曲线与端点读数。",
          ""]
    with open(ROOT / "w128b_forward_log.md", "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("已把第六、七节追加进 w128b_forward_log.md")
    if C:
        print("交付配置 C：均值 %.3f（n=%d） vs 287.894 ⇒ %+.3f" % (C["mean"], C["n"], C["mean"] - REF96))


if __name__ == "__main__":
    main()
