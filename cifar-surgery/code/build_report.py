#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 results_s1.csv / feasibility_s1.csv / edit_budget.json 现算 S1 报告。"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ART = Path(__file__).resolve().parent.parent
ROWS = list(csv.DictReader(open(ART / "results_s1.csv", encoding="utf-8-sig")))
FEAS = list(csv.DictReader(open(ART / "feasibility_s1.csv", encoding="utf-8-sig")))
BUDGET = json.load(open(ART / "edit_budget.json", encoding="utf-8"))
CELLS = [(t, "resnet18", r, s) for t in ("T1", "T2") for r in (0.0, 0.1, 0.3) for s in (42, 43, 44)]
CELLS += [(t, "cnn_small", 0.1, s) for t in ("T1", "T2") for s in (42, 43, 44)]
LLMS = (("kimi-k3.1-pro", "A5 kimi"), ("deepseek-v4.1-flash", "A5 deepseek"))


def num(x):
    return float(x) if x not in (None, "") else None


def cellkey(r):
    return r["task"], r["model"], float(r["rho"]), int(r["seed"])


def get(cell, arm, sub=None, llm=None):
    got = [r for r in ROWS if cellkey(r) == cell and r["arm"] == arm and
           (sub is None or str(r["sub_seed"]) == str(sub)) and
           (llm is None or r["llm_model"] == llm)]
    if len(got) != 1:
        return None
    return got[0]


def metric(cell):
    return "acc_hard" if cell[0] == "T1" else "acc_clean"


def val(r, m=None):
    if r is None:
        return "missing"
    if r["status"] == "skipped_NO_HEADROOM":
        return "NO_HEADROOM"
    if r["status"] != "ok":
        return "failed"
    x = num(r[m] if m else r[metric(cellkey(r))])
    return "—" if x is None else "%.4f" % x


def rawnum(r, m=None):
    if r is None or r["status"] != "ok":
        return None
    return num(r[m] if m else r[metric(cellkey(r))])


def table(headers, lines):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join([":---:"] * len(headers)) + "|"]
    out += ["| " + " | ".join(map(str, line)) + " |" for line in lines]
    return "\n".join(out) + "\n"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def ff(x):
    return "—" if x is None else "%.4f" % x


def pp(x):
    return "—" if x is None else "%+.2fpp" % (100 * x)


def build():
    w = []
    w.append("# S1：CIFAR-10 真实图像与真实模型上的污染修复\n")
    w.append("本报告全部数字由 `code/build_report.py` 从逐行 CSV 现算。A0p 即 A0′，A2p 即 A2′；"
             "主指标在 T1 为 acc_hard，在 T2 为 acc_clean。表格先给逐 seed 原始值，均值只用于二级比较。\n")
    w.append("## 1 执行主机、队列与两种任务\n")
    hosts = Counter((r["host"], r["gpu"]) for r in ROWS)
    lines = [(h, g, n, "实际执行") for (h, g), n in sorted(hosts.items())]
    lines += [("RUC gpu-5090", "—", 0, "未启用：new-5090 有空闲"),
              ("RUC gpu-v100", "—", 0, "未启用：前序节点可用"),
              ("4090D", "—", 0, "未启用：前序节点可用")]
    w.append(table(["主机", "GPU", "结果行数", "使用情况"], lines))
    w.append("降级链第一项 new-5090 在启动前为 32,048 MiB 空闲显存、compute-apps 为空，因此整单留在该主机；"
             "没有等待、没有抢占，也没有 kill 他人进程。CIFAR 包 MD5 为 `c58f30108f718f92721af3b95e74349a`。\n")
    w.append("**两种任务**：T1 用猫对 8 个非猫非狗类，狗错标为猫；test_clean 不含狗，test_hard 含狗，"
             "dog_fp 是狗被判猫的比例，collateral 是 8 类各自负类准确率的均值。"
             "T2 是猫狗二分类，把猫单侧错标成狗，分别报告 cat_recall 与 dog_recall。"
             "官方 test 从未参与错标，所以 T2 的 acc_hard 按同一 clean test 总体准确率报告，acc_hard=acc_clean；"
             "被错标训练猫的 clean recall 只放在 note 作为训练集诊断，绝不冒称测试指标。\n")
    w.append("ResNet-18 有 11,169,858 参数；小 CNN 有 319,234 参数（0.319M）。两者都用 batch=128、"
             "SGD+momentum/Nesterov、cosine、最多 12 epoch、各自验证标签损失早停；A3 从 A1 最佳状态以 lr=0.005 微调。"
             "A5/A7/A10 的编辑上限均为总参数 3%；A10 只在 A5 可见层把最大 ΔW 坐标投影到 A0′，不是全量替换。"
             "ResNet 的全量可见层是完整 layer4.1 BasicBlock+fc，共 4,721,666 个参数；两个 3×3 卷积各 2,359,296，"
             "所以完整 BasicBlock 比任务书 2–3M 的粗估大，完整数值经 weights.npz 传递而不是塞进上下文。\n")

    w.append("## 2 headroom 门与逐 seed 原始值\n")
    lines = []
    for cell in CELLS:
        a0, a1 = get(cell, "A0p"), get(cell, "A1")
        fr = next(r for r in FEAS if cellkey(r) == cell)
        lines.append((cell[0], cell[1], "%.2f" % cell[2], cell[3], metric(cell), val(a0), val(a1),
                      "%.4f" % float(fr["headroom"]), fr["gate"],
                      "%.4f" % float(fr["delta_rank1_energy"]), "%.4f" % float(fr["delta_rank4_energy"]),
                      "%.4f" % float(fr["cos_dog_dir"])))
    w.append(table(["任务", "模型", "ρ", "seed", "主指标", "A0′", "A1", "headroom", "门",
                    "ΔW rank1", "ΔW rank4", "cos_dog_dir"], lines))
    w.append("每一格都按 `headroom = A0′ − A1` 计算。例如第一行是 %s − %s = %.4f；"
             "小于 0.02（2pp）标 NO_HEADROOM，并不调用该格 A5。rank1/rank4 是逐参数矩阵奇异值能量按 ΔW 能量聚合，"
             "cos_dog_dir 是 ΔW_conv1 与狗训练图正类 logit 对 conv1 权重梯度的余弦；逐层范数原值在 feasibility_s1.csv。\n" %
             (val(get(CELLS[0], "A0p")), val(get(CELLS[0], "A1")), float(FEAS[0]["headroom"])))
    grouped = defaultdict(list)
    for r in FEAS:
        grouped[(r["task"], r["model"], float(r["rho"]))].append(r)
    lines = []
    for key, rs in sorted(grouped.items()):
        hrs = [float(r["headroom"]) for r in sorted(rs, key=lambda x: int(x["seed"]))]
        lines.append((key[0], key[1], "%.2f" % key[2], "/".join("%.4f" % x for x in hrs),
                      ff(mean(hrs)), sum(x >= .02 for x in hrs), len(hrs)))
    w.append(table(["任务", "模型", "ρ", "seed42/43/44 headroom 原值", "三 seed 均值", "过门数", "总格数"], lines))
    w.append("小 CNN 按规模控制只在 ρ=0.10 跑全臂；其它小 CNN 格子不是失败，而是本工单明确未展开。\n")

    w.append("## 3 A5 与 A3/A7/A10：逐 seed 主指标\n")
    lines = []
    for cell in CELLS:
        line = [cell[0], cell[1], "%.2f" % cell[2], cell[3], val(get(cell, "A1")), val(get(cell, "A3_500")),
                val(get(cell, "A3_2000"))]
        line += [val(get(cell, "A5", llm=lm)) for lm, _ in LLMS]
        line += [val(get(cell, "A7", sub=i)) for i in range(5)]
        line += [val(get(cell, "A10"))]
        lines.append(line)
    w.append(table(["任务", "模型", "ρ", "seed", "A1", "A3_500", "A3_2000", "A5 kimi", "A5 DS",
                    "A7 s0", "A7 s1", "A7 s2", "A7 s3", "A7 s4", "A10"], lines))
    w.append("此表不做 A7 合并：五个 sub-seed 全部独立展示。DS 是 deepseek-v4.1-flash 的表内缩写。\n")

    w.append("### 3.1 跨模型原始对照与调用记账\n")
    lines = []
    gains = {lm: [] for lm, _ in LLMS}
    win3 = {lm: 0 for lm, _ in LLMS}
    win7 = {lm: 0 for lm, _ in LLMS}
    for cell in CELLS:
        a1 = rawnum(get(cell, "A1"))
        k = rawnum(get(cell, "A5", llm=LLMS[0][0]))
        d = rawnum(get(cell, "A5", llm=LLMS[1][0]))
        lines.append((cell[0], cell[1], "%.2f" % cell[2], cell[3], ff(k), ff(d), pp(None if k is None or d is None else k - d)))
        for lm, x in ((LLMS[0][0], k), (LLMS[1][0], d)):
            if x is not None and a1 is not None:
                gains[lm].append(x - a1)
                a3 = [rawnum(get(cell, "A3_500")), rawnum(get(cell, "A3_2000"))]
                a7 = [rawnum(get(cell, "A7", sub=i)) for i in range(5)]
                win3[lm] += int(x > max(a3))
                win7[lm] += int(x > max(a7))
    w.append(table(["任务", "模型", "ρ", "seed", "A5 kimi", "A5 deepseek", "kimi−deepseek"], lines))
    lines = []
    for lm, _ in LLMS:
        calls = [c for c in BUDGET["calls"] if c["llm_model"] == lm]
        lines.append((lm, len(calls), sum(int(c.get("tokens_in") or 0) for c in calls),
                      sum(int(c.get("tokens_out") or 0) for c in calls),
                      "%.2f" % sum(float(c.get("latency_s") or 0) for c in calls), len(gains[lm]),
                      "%d/%d" % (win3[lm], len(gains[lm])), "%d/%d" % (win7[lm], len(gains[lm]))))
    w.append(table(["LLM", "成功 API 次数", "tokens in", "tokens out", "耗时秒", "有效 A5 格", "胜过两档 A3", "胜过全部 5 个 A7"], lines))
    for lm, _ in LLMS:
        g = gains[lm]
        if g:
            w.append("%s 的逐格 A5−A1 为 [%s]；合计 %.6f，均值 = %.6f / %d = %.6f（%s）。\n" %
                     (lm, ", ".join("%+.4f" % x for x in g), sum(g), sum(g), len(g), mean(g), pp(mean(g))))

    w.append("### 3.2 是否修钝：dog_fp、cat_recall 与 collateral 原值\n")
    lines = []
    blunt = {lm: 0 for lm, _ in LLMS}
    for cell in CELLS:
        a1 = get(cell, "A1")
        for lm, short in LLMS:
            a5 = get(cell, "A5", llm=lm)
            if rawnum(a5) is None:
                continue
            if cell[0] == "T1":
                # 狗误判下降但同时损失猫召回超过 2pp，记为修钝。
                blunt[lm] += int(float(a5["dog_fp"]) < float(a1["dog_fp"]) and
                                 float(a5["cat_recall"]) < float(a1["cat_recall"]) - .02)
            else:
                # 任一方向的召回交换或整体退化都算修钝；尤其不能把“几乎全判狗”漏掉。
                cat_up = float(a5["cat_recall"]) > float(a1["cat_recall"]) + .005
                dog_up = float(a5["dog_recall"]) > float(a1["dog_recall"]) + .005
                cat_damage = float(a5["cat_recall"]) < float(a1["cat_recall"]) - .02
                dog_damage = float(a5["dog_recall"]) < float(a1["dog_recall"]) - .02
                acc_damage = float(a5["acc_clean"]) < float(a1["acc_clean"]) - .02
                blunt[lm] += int((cat_up and (dog_damage or acc_damage)) or
                                 (dog_up and (cat_damage or acc_damage)) or
                                 (acc_damage and (cat_damage or dog_damage)))
            lines.append((cell[0], cell[1], "%.2f" % cell[2], cell[3], short,
                          val(a1, "dog_fp"), val(a5, "dog_fp"), val(a1, "cat_recall"), val(a5, "cat_recall"),
                          val(a1, "dog_recall"), val(a5, "dog_recall"), val(a1, "acc_clean"), val(a5, "acc_clean"),
                          val(a1, "collateral"), val(a5, "collateral")))
    w.append(table(["任务", "模型", "ρ", "seed", "臂", "A1 dog_fp", "A5 dog_fp", "A1 cat_R", "A5 cat_R",
                    "A1 dog_R", "A5 dog_R", "A1 clean", "A5 clean", "A1 collateral", "A5 collateral"], lines))
    w.append("修钝计数按逐格原始值判定：T1 要求 dog_fp 下降时 cat_recall 不得掉超过 2pp；"
             "T2 同时检查猫召回上升换狗召回/总体退化、狗召回上升换猫召回/总体退化，以及总体下降伴随任一召回下降，"
             "阈值为 2pp，因此几乎全判猫或全判狗也会被计入，而不是只看单一召回上升。"
             "kimi=%d，deepseek=%d（分母见有效 A5 格）。\n" % (blunt[LLMS[0][0]], blunt[LLMS[1][0]]))

    w.append("## 4 A2′ 初始化方差与 A10 编辑粒度\n")
    lines = []
    for cell in CELLS:
        a0, a2 = get(cell, "A0p"), get(cell, "A2p")
        x0, x2 = rawnum(a0), rawnum(a2)
        lines.append((cell[0], cell[1], "%.2f" % cell[2], cell[3], ff(x0), ff(x2), pp(x2 - x0)))
    w.append(table(["任务", "模型", "ρ", "seed", "A0′", "A2′", "A2′−A0′"], lines))
    a10g = [rawnum(get(c, "A10")) - rawnum(get(c, "A1")) for c in CELLS]
    w.append("A10−A1 的逐格原值可由 §3 直接相减，共 %d 格，合计 %.6f，均值 %.6f（%s）。"
             "若 A10 本身接近零或负值，说明 3%% 且仅限目标层的编辑粒度不足；若 A10 明显为正而 A5 不动，"
             "才支持「知道方向能修、LLM 不知道方向」的解释。ΔW 的 rank1/rank4 与 cos_dog_dir 原始值见 §2，不能只凭低秩就推断可修。\n" %
             (len(a10g), sum(a10g), mean(a10g), pp(mean(a10g))))
    diag_path = ART / "incidents" / "a10_diagnostic.json"
    if diag_path.exists():
        d = json.load(open(diag_path, encoding="utf-8"))
        w.append("独立诊断固定在 T2/ResNet-18/ρ=0/seed42，逐位断言 sparse 编辑坐标只可能等于 A1 或 A0′。"
                 "四组原始 acc_clean 如下；它们同时说明 sparse 实现与参数—BN 缓冲耦合，不能拿默认 BN 或跨模型缓冲评测。"
                 "因此 A10 只是同预算权重投影 oracle，不是性能上界；混合 BN 可让它高于或低于 A0′，真上界仍是完整干净训练的 A0′。\n")
        w.append(table(["A1 sparse 3%+A1缓冲", "全目标层参数+A1缓冲", "A0′参数+A0′缓冲", "A0′参数+A1缓冲"],
                       [(ff(d["sparse_eval"]["acc_clean"]), ff(d["full_target_eval"]["acc_clean"]),
                         ff(d["a0_own"]["acc_clean"]), ff(d["a0_with_a1_buffers"]["acc_clean"]))]))

    w.append("## 5 失败、跳过与过程纠偏\n")
    status = Counter(r["status"] for r in ROWS)
    failed = [(r["task"], r["model"], r["arm"], r["rho"], r["seed"], r["llm_model"], r["note"])
              for r in ROWS if r["status"] == "failed"]
    w.append(table(["状态", "行数"], sorted(status.items())))
    if failed:
        w.append(table(["任务", "模型", "臂", "ρ", "seed", "LLM", "失败说明"], failed))
    else:
        w.append("失败行 0；NO_HEADROOM 跳过行保留在 CSV，指标留空，不拿 A1 或随机数填充。\n")
    w.append("过程日志保留四次工程纠偏：第一次 torchvision 函数名错误在产生结果行前终止；第二次发现 A7 重复计算整层标准差，"
             "只终止本工单自己的停滞 PID 并改为按层批量扰动；第三次发现 A7 漏载 A1 的 BatchNorm running statistics，"
             "已加载完整 A1 state_dict 并重算；第四次独立诊断发现 A10 调用行漏加同一模板参数，独立 sparse 复算与 CSV 不符，"
             "已在 LLM 写盘结束后再次统一重算全部 A10。旧行归档、最终行替换、日志不删，不伪称一次跑通。"
             "接口方面，kimi 首次因 temperature 只能为 1 而返回 400，已修正并重试；deepseek 首次 8192 tokens 全用于推理而无代码，"
             "kimi 后续初始预算改为 16384，deepseek 沿用已验证的 8192→16384 两阶段；16:24 的 S0c 隧道中断已重建本机 relay 与 ssh -R 并验证模型清单 HTTP 200，"
             "连接失败单元随后重试；进一步定位到本机 relay 的 300 秒空闲上限会切断高推理响应，已改为 3600 秒并再次重建验证。"
             "沙盒还曾把打印字符串中的斜杠误判为路径，现已只拦截真实路径样式，数据访问禁令不变。"
             "失败调用原文归档到 llm_calls/history，最终 CSV 不重复计数，网络失败不当作手术效果。\n")

    w.append("## 6 结论：是不是玩具太简单或模型太小\n")
    eligible = [c for c in CELLS if float(next(r for r in FEAS if cellkey(r) == c)["headroom"]) >= .02]
    nohr = len(CELLS) - len(eligible)
    w.append("1. **headroom 门**：24 格中 %d 格过门、%d 格 NO_HEADROOM。逐格 A0′、A1 与差值见 §2，"
             "因此没有把没有可修空间的格子拿去制造 A5 效果。\n" % (len(eligible), nohr))
    for lm, _ in LLMS:
        g = gains[lm]
        if not g:
            w.append("2. %s 没有有效 A5，不能声称修复成立。\n" % lm)
        else:
            worse = mean(g) <= 0
            loses = win3[lm] * 2 <= len(g) and win7[lm] * 2 <= len(g)
            if worse or loses:
                w.append("2. **手术在 CIFAR 上不成立（%s）**：A5−A1 均值 %s，胜过两档 A3 的比例 %d/%d，"
                         "胜过全部五个 A7 的比例 %d/%d；这些比例都可从 §3 原始行逐格复核。\n" %
                         (lm, pp(mean(g)), win3[lm], len(g), win7[lm], len(g)))
            else:
                w.append("2. %s 出现正向信号，但仍需看逐 seed 稳定性：A5−A1 均值 %s，胜过两档 A3 为 %d/%d，"
                         "胜过全部五个 A7 为 %d/%d。\n" % (lm, pp(mean(g)), win3[lm], len(g), win7[lm], len(g)))
    ranks = [float(r["delta_rank1_energy"]) for r in FEAS]
    hrs = [float(r["headroom"]) for r in FEAS]
    w.append("3. 与 S0b 玩具的定量对照：S0b 在 κ=2.36 的 headroom 为 0.2431、rank1 能量 0.9851，"
             "最好一档平均只补回 4.7%%；本实验 24 格 rank1 原值范围为 %.4f–%.4f，headroom 原值范围为 %.4f–%.4f。"
             "若真实模型的 rank1 明显更低，说明玩具确实简化了低秩前提；但这与「大模型能否让 A5 胜过 A3/A7」是两个问题。\n" %
             (min(ranks), max(ranks), min(hrs), max(hrs)))
    allg = gains[LLMS[0][0]] + gains[LLMS[1][0]]
    stable = allg and mean(allg) > 0 and all(win3[lm] * 2 > len(gains[lm]) for lm, _ in LLMS if gains[lm])
    if stable:
        w.append("4. 真实图像与 11.2M 模型上出现跨 LLM 正向信号，说明 S0b 的失败不能全部归因于玩具太简单；"
                 "但小 CNN 是否同向必须逐格看 §3，不能只用 ResNet-18 代替。\n")
    else:
        w.append("4. **不是「玩具太简单/模型太小」就能单独解释**：CIFAR-10 真实图像、11.17M 的 ResNet-18 与 0.319M 的小 CNN "
                 "没有共同给出稳定、胜过 A3/A7 的 A5 结果。这与 S0b 的玩具结论同向：ΔW 低秩不等于 LLM 能找出可修方向。"
                 "该判断限于本协议（12 epoch、3% 标量、目标层、零前向），不是对所有模型/所有手术算法的全称否定。\n")
    w.append("5. 修钝现象按 §3.2 的 dog_fp、cat_recall、dog_recall、acc_clean 与 collateral 原值判断，"
             "不把 dog_fp 单独下降当成修复，也不把 T2 的 cat_recall 单独上升当成无损。\n")
    w.append("6. A10 与 A2′ 是两个必要边界：前者说明同预算 oracle 能回到哪里，后者说明同数据换初始化本身会波动多少。"
             "只有 A5 改善同时超过这些边界和 A3/A7，才有理由称为手术收益。\n")

    w.append("## 7 产物与复现\n")
    w.append("- `results_s1.csv`：逐臂逐 seed 原始行，A7 五个子种子不合并，失败/跳过均保留。\n"
             "- `feasibility_s1.csv`：headroom、奇异能量、cos_dog_dir、逐层范数与 A2′ 差值。\n"
             "- `edit_budget.json`：全量层/统计层、沙盒权限、每次调用 tokens 与耗时。\n"
             "- `llm_calls/`：每次 A5 的提示词、原始 API 响应、代码与沙盒回执。\n"
             "- `run_s1.log`：配置、逐 epoch、RESULT、FEAS、api_call、沙盒与自检记录。\n"
             "复现顺序：`python -u code/s1_main.py --phase base --resume` → "
             "`python -u code/s1_main.py --phase llm --resume` → `python code/build_report.py` → "
             "`python code/validate_s1.py` → `python -u code/s1_main.py --phase finalize`。\n")
    text = "\n".join(w)
    # 防止表格单元格被未转义竖线破坏；本报告不使用数学竖线范数。
    for block in re.findall(r"(?:^\|.*\|[ \t]*$\n?)+", text, flags=re.M):
        ls = [x for x in block.splitlines() if x.strip()]
        counts = [x.count("|") for x in ls]
        if len(set(counts)) != 1:
            raise AssertionError("Markdown 表格竖线数不一致：%r；异常行=%r" %
                                 (counts, [(i + 1, x.count("|"), x[:240]) for i, x in enumerate(ls)
                                           if x.count("|") != counts[0]]))
        if len(ls) > 1 and not ls[1].startswith("|:---:"):
            raise AssertionError("Markdown 分隔行不在第二行")
    (ART / "s1_report.md").write_text(text, encoding="utf-8")
    print("REPORT_OK bytes=%d lines=%d" % ((ART / "s1_report.md").stat().st_size, len(text.splitlines())))


if __name__ == "__main__":
    build()
