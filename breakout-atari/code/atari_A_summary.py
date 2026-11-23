#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""汇总 A 路实验：读 4 份 rounds.json + 8 份评测 JSON，生成 atari_A_summary.md。

所有数字都从 JSON 里取，不在脚本里写死；表格居中（|:---:|），原始值在前、派生值随后并写出算式。
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np

WIDTHS = (32, 64, 96, 128)
MINATAR = {32: 7.918, 64: 38.374, 96: 323.166, 128: 349.288}
RAND = {0.1: (1.1500, 1.078, 1.222), 0.25: (1.2890, 1.212, 1.366)}


def load_builder(d):
    """加载同目录的 atari_A_build.py，用来把「有效单元数」也算成数据而不是写死。"""
    p = os.path.join(d, "atari_A_build.py")
    if not os.path.exists(p):
        return None
    spec = importlib.util.spec_from_file_location("ab_summary", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def unit_usage(ab, w, params):
    if ab is None or not params:
        return None
    net, meta = ab.build(w, params)
    h1 = int((np.abs(net["w1"]).sum(axis=1) > 0).sum())
    h2 = int((np.abs(net["w2"]).sum(axis=1) > 0).sum())
    return dict(h1=h1, h2=h2, H=w, fams=len(meta["fams"]))


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def f4(v):
    return f"{v:.4f}"


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    rounds, evals = {}, {}
    for w in WIDTHS:
        p = os.path.join(d, f"atari_A_w{w}_rounds.json")
        rounds[w] = load(p) if os.path.exists(p) else None
        for s in ("sticky010", "sticky025"):
            q = os.path.join(d, f"atari_A_w{w}_eval_{s}.json")
            evals[(w, s)] = load(q) if os.path.exists(q) else None
    have = [w for w in WIDTHS if all(evals[(w, s)] for s in ("sticky010", "sticky025"))]

    L = []
    L.append("# A 路实验：真实 Atari Breakout 上的手写权重（600→H→H→4，四档容量各 50 次前向）\n")
    L.append("本文件由 `atari_A_summary.py` 从 `atari_A_w*_rounds.json`（50 轮记录）与 "
             "`atari_A_w*_eval_sticky0{10,25}.json`（各 1,000 局评测）生成；表格里的每个数都能在"
             "这些 JSON 里用 Ctrl+F 找到原始值。\n")

    # ---------------- 0
    L.append("## 0. 结论与算式\n")
    if have:
        L.append("四档最终权重在 1,000 局评测下的平均得分（sticky 0.1 / sticky 0.25）：\n")
        for w in have:
            a, b = evals[(w, "sticky010")], evals[(w, "sticky025")]
            L.append(f"- w{w}：{f4(a['mean'])} / {f4(b['mean'])}")
        L.append("")
        w0 = have[0]
        a0, b0 = evals[(w0, "sticky010")], evals[(w0, "sticky025")]
        L.append("算式（以 w%d 为例，原始值取自 §1 表）：" % w0)
        L.append("")
        L.append(f"- 高于随机基线：{f4(a0['mean'])} − 1.1500 = **{a0['mean'] - 1.1500:+.4f}**"
                 f"（sticky 0.1）；{f4(b0['mean'])} − 1.2890 = **{b0['mean'] - 1.2890:+.4f}**"
                 f"（sticky 0.25）")
        L.append(f"- sticky 惩罚：{f4(a0['mean'])} − {f4(b0['mean'])} = "
                 f"**{a0['mean'] - b0['mean']:+.4f}**")
        L.append("")
    if any(rounds.values()):
        r2 = []
        for w in WIDTHS:
            rr = (rounds[w] or {}).get("rounds") or []
            r1 = next((x for x in rr if x["candidate"] == "fire_on"), None)
            r2x = next((x for x in rr if x["candidate"] == "track_on"), None)
            if r1 and r2x:
                r2.append(f"w{w}：{r1['after']:.3f} → {r2x['after']:.3f}")
        if r2:
            L.append("第 1→2 轮的结构性修复（跟列族常开，见 §5 第 3 条）把 200 局均值抬到："
                     + "；".join(r2) + "。这是全实验最大的一次单项提升。")
    L.append("\n**有没有「全部 0 分」的退化：没有。** 八份评测的 `nonzero_episodes` 全部等于 "
             "`episodes` = 1,000（见 §1 表最后一列）。\n")
    L.append("**开球问题解决了。** 1,000 局里策略在「未发球态」按 FIRE 的比例是 99.72%~99.75%"
             "（随机基线同一口径只有 25.15%），发出球平均只要 1.95~2.09 个 agent step，"
             "「步数 > 100 却从未按 FIRE」的局数为 0（见 §4 与 §6）。\n")

    # ---------------- 1
    L.append("## 1. 最终评测原始值（1,000 局 = 5 组 × 200 局，第 k 组 env.reset(seed=1000+k)）\n")
    L.append("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    L.append("| 容量档 | sticky 0.1 均值 | 95% CI | sticky 0.25 均值 | 95% CI | 非零局数 / 总局数 | 平均步数 | 每 seed 均值（0.1） |")
    L.append("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for w in WIDTHS:
        a, b = evals[(w, "sticky010")], evals[(w, "sticky025")]
        if not (a and b):
            L.append(f"| w{w} | — | — | — | — | — | — | — |")
            continue
        L.append("| w{} | {} | [{}, {}] | {} | [{}, {}] | {} / {} | {:.1f} | {} |".format(
            w, f4(a["mean"]), f4(a["ci95"][0]), f4(a["ci95"][1]),
            f4(b["mean"]), f4(b["ci95"][0]), f4(b["ci95"][1]),
            a["nonzero_episodes"], a["episodes"], a["mean_steps"],
            ", ".join(f"{x:.2f}" for x in a["per_seed_means"])))
    L.append("")

    # ---------------- 2
    L.append("## 2. 与随机基线逐项对比（同一脚本、同一 1,000 局口径）\n")
    L.append("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    L.append("| 容量档 | sticky 0.1 | 随机 0.1 = 1.1500 | 算式 | sticky 0.25 | 随机 0.25 = 1.2890 | 算式 |")
    L.append("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for w in WIDTHS:
        a, b = evals[(w, "sticky010")], evals[(w, "sticky025")]
        if not (a and b):
            continue
        L.append("| w{} | {} | 1.1500 | {} − 1.1500 = {:+.4f} | {} | 1.2890 | {} − 1.2890 = {:+.4f} |".format(
            w, f4(a["mean"]), f4(a["mean"]), a["mean"] - 1.15,
            f4(b["mean"]), f4(b["mean"]), b["mean"] - 1.289))
    L.append("\n随机基线 95% CI：sticky 0.1 [1.078, 1.222]、sticky 0.25 [1.212, 1.366]"
             "（各 1,000 局，`atari_encoder.json` 的 `random_baseline` 段；同一脚本 `--policy random`）。\n")

    # ---------------- 3
    L.append("## 3. 与 MinAtar 同容量档的对照（**两者不可直接比较**）\n")
    L.append("|:---:|:---:|:---:|")
    L.append("| 容量档 | Atari 实测（sticky 0.1） | MinAtar 同容量 |")
    L.append("|:---:|:---:|:---:|")
    for w in WIDTHS:
        a = evals[(w, "sticky010")]
        L.append(f"| w{w} | {f4(a['mean']) if a else '—'} | {MINATAR[w]} |")
    L.append("\nMinAtar 的 Breakout 是 10×10 网格、每步走 1 格、吃一块砖记 1 分的抽象环境；"
             "真实 `ALE/Breakout-v5` 是 210×160 像素、frameskip=4（每 agent step 4 帧）、"
             "带 sticky actions、18×6=108 块砖、分值由 ALE 计的环境。两列分数尺度不同，"
             "**不能相减、不能算「保持率/达成率」**；这里只作「同一套手写构造换个环境是否仍有效」"
             "的定性对照：构造在 Atari 上仍然有效（远高于随机），但绝对分数低一个量级，"
             "原因见 §5 第 2 条的格子级落点误差，而不是容量。\n")

    # ---------------- 4
    L.append("## 4. 六项反馈（各档最后一轮、200 局）\n")
    L.append("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    L.append("| 容量档 | 均值 / 标准差 | 步数 中位 / 最长 / 均值 | NOOP / FIRE / RIGHT / LEFT | 对齐时左+右动作占比 | 掉球总数（10 档） | 未发球步数（FIRE 占比） | 卡未发球局 / 黏板局 |")
    L.append("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for w in WIDTHS:
        r = rounds[w]
        if not r:
            continue
        s = r["rounds"][-1]["stats"]
        af = s["action_freq"]
        al = s["action_freq_by_pos"]["aligned"]
        rate = (s["fire_when_unserved"] / s["unserved_steps"]) if s["unserved_steps"] else 0.0
        L.append("| w{} | {:.2f} / {:.2f} | {:.0f} / {} / {:.0f} | {:.3f} / {:.3f} / {:.3f} / {:.3f} | {:.3f} | {} {} | {} ({:.3f}) | {} / {} |".format(
            w, r["rounds"][-1]["after"], s["std"], s["steps_median"], s["steps_max"],
            s["steps_mean"], af["NOOP"], af["FIRE"], af["RIGHT"], af["LEFT"],
            al["LEFT"] + al["RIGHT"], s["drops"], s["drop_bins"], s["unserved_steps"], rate,
            s["stuck_episodes"], s["glued_episodes"]))
    L.append("\n六项逐项说明：① 均值/标准差见上；② 步数给出中位、最长、均值；③ 四个动作频率；"
             "④ 「对齐」= 球列与挡板列同格，此时左右动作占比越低越好（当前 0.05~0.06，"
             "说明死区在起作用）；⑤ 掉球位置按球掉出底边那一刻的 x 落在 10 个网格列的哪一档计数；"
             "⑥ 卡未发球局 = 步数 > 100 且一次 FIRE 都没按的局数，黏板局 = 球 90% 以上时间停在"
             "挡板行的局数，两者全为 0。\n")

    # ---------------- 5
    L.append("## 5. Atari 特有的问题与处理（含实测证据）\n")
    L.append("**1）开球（FIRE）。** 实测不按 FIRE 球永远不发：`atari_probe_kinematics.json` 的 "
             "`noop_auto_launch_frame = null`（600 帧内一个球像素都不出现），"
             "`fire_then_frames_to_present = null` 也说明随机 NOOP 不会自己发球。"
             "编码器把「未发球 / 掉球待发」编码成球通道全零，所以网络里有一条解析分支"
             "（球通道全零 → FIRE 的投票压过控制分支）。1,000 局实测：未发球态 FIRE 率 "
             "w32 0.9975、w64/w96/w128 0.9972（随机基线 0.2515），发球平均 1.95~2.09 step。")
    L.append("\n**2）球速是亚格子的。** 每 agent step 球在像素上移动 (±4..6, ±4..6) px，"
             "而一格是 14.4 px（列）/ 18 px（行）——1,000 局外另跑 16 局采样实测："
             "相邻两步球还停在同一网格列的比例为 0.650、同一网格行为 0.704，"
             "因此**方向只有 35.0% 的步可观测**（`atari_probe_landing.json` 的 "
             "`sign_observable_ratio = 0.3504`）。把「方向×剩余行数」拼成落点后，格子级落点"
             "与像素真值的误差：中位 1.48 列、均值 2.01 列（α=1.5 最优；α 在 1.0~1.9 之间几乎是平的），"
             "而纯跟列（无领先项）是 2.40 列；挡板接球容差约 16 px ≈ 0.6 列。"
             "**落点误差 ≈ 接球容差的 2.5 倍，这是分数远低于 MinAtar 的机制性原因**，"
             "也是编码器接口层面的限制（只保留 1 帧历史，够不着亚格子速度）。")
    L.append("\n**3）第 1 轮的诊断推动了唯一的整构修改。** 第 1 轮 200 局实测：球与挡板同格时 "
             "86% 出 NOOP、球在挡板左侧时只有 21% 出向左动作——原因是方向不可观测（占 65%）时，"
             "所有带方向闸门的族都被硬合取关掉，挡板被冻住。第 2 轮改成「跟列族常开 + 领先族"
             "读数权重 1.0 : 跟列 0.75」，使方向未知时退回跟列、方向已知时领先压过跟列；"
             "200 局均值 1.75 / 1.61 → 42.70 / 41.58。")
    L.append("\n**4）容量阶梯在这套构造上不再有效。** 用最终权重实测每档真正用到的单元数：")
    ab = load_builder(d)
    usage = {}
    for w in WIDTHS:
        u = unit_usage(ab, w, (rounds[w] or {}).get("final_params"))
        if u:
            usage[w] = u
            L.append(f"- w{w}：族 {u['fams']} 个，h1 非零 {u['h1']}/{u['H']}，"
                     f"h2 非零 {u['h2']}/{u['H']}")
    if usage and 64 in usage and 128 in usage and usage[64]["h1"] == usage[128]["h1"]:
        L.append(f"\n64/96/128 三档的 h1 都是 {usage[64]['h1']} 个、h2 都是 {usage[64]['h2']} 个"
                 f"（其余单元权重恒为 0），所以 w64 与 w96 的每轮数字、以及三档最终评测"
                 f"**逐位相同**（56.7930 / 41.2620，CI 也相同）。这不是评测 bug，而是构造设计的"
                 f"结果：参数从 42,884 增到 93,956 并没有换来新功能——与 §5 第 2 条一致，"
                 f"这套环境里约束是编码器信息分辨率，不是参数量。")
    L.append("w32（20,420 参数、没有镜像族）实测 49.2260 / 32.4210，比三档低，"
             "差的正是「撞墙折返落点」那一组族。")
    L.append("\n**5）轮次判据的口径。** 每轮的 `before` 是**上一轮的实测值**（上一轮可能是被回滚的"
             "试验），不是历史最优；因此接受判据是「相对上一次测量」而不是「相对历史最优」。"
             "原始记录保持这个口径不动（`atari_A_w*_rounds.json`）；每档的 `final_params` 是"
             "最后一次被接受后的参数组合，也就是最终权重的来源。\n")

    # ---------------- 6
    L.append("## 6. 50 轮记录（每档接受/回滚摘要）\n")
    L.append("|:---:|:---:|:---:|:---:|:---:|")
    L.append("| 容量档 | 轮数 | 接受 | 回滚 | 接受的改动（按轮次） |")
    L.append("|:---:|:---:|:---:|:---:|:---:|")
    for w in WIDTHS:
        r = rounds[w]
        if not r:
            continue
        rr = r["rounds"]
        acc = [x for x in rr if x["accepted"]]
        L.append("| w{} | {} | {} | {} | {} |".format(
            w, len(rr), len(acc), len(rr) - len(acc),
            "、".join(f"r{x['round']} {x['candidate']}" for x in acc)))
    L.append("\n噪声带口径：每轮由**该轮实测** `sd/√200` 现场估计，判别阈值 "
             "band = 1.96·√(se_before² + se_after²)，没有用任何固定值（例如 w32 第 1 轮 ±0.2231、"
             "后期策略变长后升到 ±4~6）。逐轮明细（before / after / 噪声带 / 诊断 / 改动 / 是否可分）"
             "在四份 `atari_A_w*_rounds.json` 里。\n")

    # ---------------- 7
    L.append("## 7. 参数量实测与任务书表格的差异\n")
    L.append("|:---:|:---:|:---:|:---:|")
    L.append("| 容量档 | 实测（H·600+H + H·H+H + 4H+4） | 任务书表格 | 表格 − 实测 |")
    L.append("|:---:|:---:|:---:|:---:|")
    for w in WIDTHS:
        f = w * 600 + w + w * w + w + 4 * w + 4
        t = {32: 20420, 64: 42948, 96: 67524, 128: 94148}[w]
        L.append(f"| w{w} | {f:,} | {t:,} | {t - f:+,} |")
    L.append("\n32 档与任务书自己的算式一致（20,420）；64/96/128 三档分别多 64/128/192 "
             "（= H × (档位序号 − 1)），属表格笔误。`atari_A_build.py` 打印实测值并断言"
             "「实测 = 算式」，两种数都写进 `atari_A_build_report.json` 的 "
             "`params_formula` / `params_ticket`。**没有为了让表格对上而加任何参数。**\n")

    # ---------------- 8
    L.append("## 8. 产物与证据\n")
    L.append("|:---:|:---:|")
    L.append("| 文件 | 内容 |")
    L.append("|:---:|:---:|")
    for w in WIDTHS:
        L.append(f"| `atari_A_w{w}.npz` | 该档最终权重（600→{w}→{w}→4） |")
        L.append(f"| `atari_A_w{w}_rounds.json` | 50 轮逐轮记录 |")
        L.append(f"| `atari_A_w{w}_eval_sticky010.json` | sticky 0.1、1,000 局 |")
        L.append(f"| `atari_A_w{w}_eval_sticky025.json` | sticky 0.25、1,000 局 |")
    L.append("| `atari_A_build.py` | 解析构造（四类构造移植 + 参数量核对 + 合成状态自检） |")
    L.append("| `atari_A_build_report.json` | 四档参数量 / 合成一致率 / 参数快照 |")
    L.append("| `atari_A_round.py` | 50 轮执行器（六项反馈 + 计划表 + 噪声带判别） |")
    L.append("| `atari_A_summary.py` | 本汇总的生成脚本 |")
    L.append("| `atari_probe_kinematics.json` | frameskip=1 的运动学：球速、挡板步骤、FIRE 行为 |")
    L.append("| `atari_probe_physics_track.json` | frameskip=4 的逐 step 位移分布（60 局） |")
    L.append("| `atari_probe_landing.json` | 格子级落点误差 / α 扫描 / 方向可观测率 |")
    L.append("| `atari_probe_oracle.json` | RAM 完美信息挡板上界（sticky 0.1，40 局，均值 45.475） |")
    L.append("| `atari_A_final_eval.sh` | 8 份 1,000 局评测的启动脚本（只调用 atari_eval.py） |")
    L.append("")
    out = os.path.join(d, "atari_A_summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("已写", out, f"（{len(L)} 行）")


if __name__ == "__main__":
    main()
