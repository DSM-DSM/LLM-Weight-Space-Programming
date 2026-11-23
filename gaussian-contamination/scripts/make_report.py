#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 results.csv / feasibility.csv / alignment.csv / run.log 生成 s0_report.md（只用标准库）。

原则（用户偏好）：
  - 表格以**原始逐 seed 数字**为主体，均值单独一列并标注是加工值；
  - 结论部分从原始数出发逐步写算式，读者能顺着算；
  - 所有表格居中（|:---:|）；
  - 公式只用 KaTeX 0.6.0 能渲染的命令（不用 \\boldsymbol 等）。
"""
from __future__ import annotations

import csv
import math
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
# 本机同步过来的产物直接放在 s0_toy 根目录；远端原始目录是 artifacts/
ART = os.path.join(HERE, "artifacts")
if not os.path.exists(os.path.join(ART, "results.csv")):
    ART = HERE

ARM_LABEL = {
    "A0": "A0 干净训练（上界）",
    "A1": "A1 污染训练（下界）",
    "A2": "A2 从零重训（干净）",
    "A3": "A3 500 条干净样本微调",
    "A5": "A5 LLM 手术·告知病因",
    "A6": "A6 LLM 手术·盲诊断",
    "A7": "A7 随机处方（3% 条目）",
    "A7n": "A7n 随机处方（同 L2 范数）",
    "A9": "A9 等预算 SGD",
    "A10": "A10 oracle 方向手术",
}
ORDER = ["A0", "A1", "A2", "A3", "A5", "A6", "A7", "A7n", "A9", "A10"]


def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if (v != v or math.isinf(v)) else v


def fmt(v, nd=4):
    if v is None:
        return "—"
    return ("%." + str(nd) + "f") % v


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join([":---:"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def diff(a, b):
    if a is None or b is None:
        return None
    return a - b


def rep(a_arm, a_low, a_up):
    """补回了多少「A_low → A_up」这段差距：(arm − low) / (up − low)。dog_fp 与 acc_hard 同式可用。"""
    if None in (a_arm, a_low, a_up) or (a_up - a_low) == 0:
        return "—"
    return "%.1f%%" % ((a_arm - a_low) / (a_up - a_low) * 100)


def main():
    res = load_csv(os.path.join(ART, "results.csv"))
    feas = load_csv(os.path.join(ART, "feasibility.csv"))
    align = load_csv(os.path.join(ART, "alignment.csv"))
    log_lines = []
    lp = os.path.join(ART, "run.log")
    if os.path.exists(lp):
        with open(lp, encoding="utf-8") as f:
            log_lines = f.readlines()

    rhos = sorted({r["rho"] for r in res})
    per = defaultdict(list)
    for r in res:
        per[(r["arm"], r["rho"])].append(r)

    def M(arm, rho, col):
        return mean([fnum(x[col]) for x in per.get((arm, rho), [])])

    md = []
    A = md.append
    A("# S0 玩具实验报告：LLM 权重手术能否移除「可分离的低秩污染方向」")
    A("")
    A("实验批次 `docshift-s0-20261117`，机器 **new-5090**（`<用户名>@<内网IP>`），"
      "解释器 `/data2/envs/llm-surgery/bin/python`，代码 `/data2/work/docshift/s0/s0_main.py`"
      "（本机副本 `新方向/s0_toy/code/s0_main.py`、`code/run_s0.sh`）。"
      "本报告数字全部来自 `results.csv`（%d 行）、`feasibility.csv`（%d 行）、`alignment.csv`（%d 行）"
      "与 `run.log`，按 arm × ρ × seed 逐行落地。" % (len(res), len(feas), len(align)))
    A("")

    # ---------------- 1 设定 ----------------
    A("## 1 设定（照工单实现，未改）")
    A("")
    A(table(["对象", "分布 / 角色", "中心", "标准差", "训练标签"],
            [["猫", "正类", "(+2.0, 0.0)", "0.6", "1（真猫）"],
             ["非猫", "负类", "(−2.0, 0.0)", "0.6", "0"],
             ["狗", "污染物", "(0.0, +2.0)", "0.6", "1（被当成猫）"]]))
    A("")
    A("- 训练集：每档正样本 2000 条（狗占 `rho`）、负样本 2000 条；ρ ∈ {0.00, 0.10, 0.30}。")
    A("- `test_clean`：猫 1000 vs 非猫 1000（不含狗）；"
      "`test_hard`：猫 1000 vs 负类 1000（负类 = 狗 500 + 非猫 500，把「各 1000」拆成对半）。")
    A("- `dog_fp` = 狗样本被判为「猫」（logit>0）的比例，取 `test_hard` 里那 500 条狗。")
    A("- 模型 `2 → 16（tanh）→ 16（tanh）→ 1`，337 个标量参数（w1 16×2, b1 16, w2 16×16, b2 16, "
      "w3 1×16, b3 1）；**所有 arm 共用同一初始化种子**（`init_params(10000+seed)`），"
      "所以 `W_clean` 与 `W_contaminated` 的差异只来自数据。")
    A("- 训练：Adam 全量打乱后整批，400 步，lr=0.02，BCEWithLogits；A2 = 用干净数据从零重训同 400 步"
      "（独立 shuffle 顺序）；A3 = 从 W_contaminated 出发、500 条干净样本、60 步、lr=0.003、全参数。")
    A("- A10 的步长在 {0.25, 0.5, 1.0} 里 sweep，按**验证集** hard 平衡准确率选（验证集 250 猫 vs "
      "250 狗 + 250 非猫），不碰 test。")
    A("- 额外补了一个对照 **A7n**：仍是 3% 条目 + 随机方向，但把总改动量放大到与 A5/A6 相同的 L2 范数，"
      "用来排除「A7 与 A5 只是力度不同」这一混淆。")
    A("")

    # ---------------- 2 主结果 ----------------
    A("## 2 主结果：每个 arm × ρ × seed 的原始数字")
    A("")
    A("列说明：`|ΔW|` = 该 arm 相对**自己的起点**的 L2 改动量（A0/A1/A2 的起点是同一初始化，"
      "A3/A5/A6/A7/A7n/A9/A10 的起点是 W_contaminated）；`|ΔW−W_clean|` = 该 arm 与干净模型的 L2 距离"
      "（A10 在 ρ>0 时应为 0，可作为 ΔW 前提的自检）。")
    A("")
    for rho in rhos:
        A("### ρ = %s" % rho)
        A("")
        rows = []
        for arm in ORDER:
            sub = per.get((arm, rho), [])
            if not sub:
                continue
            for r in sorted(sub, key=lambda x: (int(x["seed"]), x["sub_seed"])):
                tag = "%s·seed%s" % (arm, r["seed"])
                if r["sub_seed"] != "" or arm in ("A7", "A7n"):
                    tag += "·r%s" % r["sub_seed"]
                rows.append([tag, fmt(fnum(r["acc_clean"])), fmt(fnum(r["acc_hard"])),
                             fmt(fnum(r["dog_fp"])), fmt(fnum(r["delta_l2"]), 3),
                             fmt(fnum(r["delta_l2_vs_clean"]), 3),
                             fmt(fnum(r["changed_frac"]), 4), r["note"]])
        A(table(["arm·seed", "acc_clean", "acc_hard", "dog_fp", "|ΔW|", "|ΔW−W_clean|",
                 "改动占比", "note"], rows))
        A("")
        mrows = []
        for arm in ORDER:
            sub = per.get((arm, rho), [])
            if not sub:
                continue
            mrows.append([ARM_LABEL[arm],
                          fmt(mean([fnum(x["acc_clean"]) for x in sub])),
                          fmt(mean([fnum(x["acc_hard"]) for x in sub])),
                          fmt(mean([fnum(x["dog_fp"]) for x in sub])),
                          len(sub)])
        A("上表的 seed 均值（**加工值**，由上面原始行算出，只用于第 3 节对比）：")
        A("")
        A(table(["arm", "acc_clean 均值", "acc_hard 均值", "dog_fp 均值", "行数"], mrows))
        A("")

    # ---------------- 3 对比 ----------------
    A("## 3 关键对比（从原始/均值逐步算）")
    A("")
    for rho in rhos:
        A("### ρ = %s" % rho)
        A("")
        g = dict((k, (M(k, rho, "acc_hard"), M(k, rho, "dog_fp"))) for k in ORDER)
        a0h, a0d = g["A0"]
        a1h, a1d = g["A1"]
        A("- 污染本身的伤害（A1 − A0）：acc_hard %s − %s = %s；dog_fp %s − %s = %s。"
          % (fmt(a1h), fmt(a0h), fmt(diff(a1h, a0h)), fmt(a1d), fmt(a0d), fmt(diff(a1d, a0d))))
        A("- 干净数据从零重训（A2 − A0）：acc_hard %s − %s = %s（理论应 ≈0，实测差即重训噪声）。"
          % (fmt(g["A2"][0]), fmt(a0h), fmt(diff(g["A2"][0], a0h))))
        for arm in ("A5", "A6", "A3", "A7", "A7n", "A9", "A10"):
            h, d_ = g[arm]
            if h is None:
                A("- %s：本档无有效结果。" % arm)
                continue
            A("- %s 相对 A1：acc_hard %s − %s = %s；dog_fp %s − %s = %s。"
              % (ARM_LABEL[arm], fmt(h), fmt(a1h), fmt(diff(h, a1h)),
                 fmt(d_), fmt(a1d), fmt(diff(d_, a1d))))
        # 修复比例（只有在有伤害的档才有意义）
        if a1h is not None and a0h is not None and (a1h - a0h) != 0:
            parts = []
            for arm in ("A3", "A5", "A6", "A9", "A10"):
                h, d_ = g[arm]
                if h is None:
                    continue
                parts.append("%s：acc_hard 口径 %s，dog_fp 口径 %s"
                             % (arm, rep(h, a1h, a0h), rep(d_, a1d, a0d)))
            A("- **补回了多少污染伤害**（分子 = 该 arm 相对下界 A1 的改善，分母 = A0 − A1，"
              "即 acc_hard 的 %s 与 dog_fp 的 %s）：%s。"
              % (fmt(a0h - a1h), fmt(a1d - a0d), "；".join(parts)))
        A("")

    # ---------------- 4 机制 ----------------
    A("## 4 机制分析：ΔW 的秩结构、狗方向、猫/狗子空间")
    A("")
    A("定义：`ΔW = W_contaminated − W_clean`（逐层）。`delta_rank1_energy` / `delta_rank4_energy` 是各权重矩阵"
      " ΔW 的奇异值能量里 top-1 / top-4 所占比例（按层 ‖ΔW‖² 加权平均）；"
      "`cos_dog_dir = ‖P_g ΔW_w1‖_F / ‖ΔW_w1‖_F`，其中 g 是干净模型在狗样本上输入梯度的均值方向；"
      "`principal_angle` 是猫/狗隐层（16 维 tanh 输出）第一主方向夹角的余弦（取绝对值，1=完全同向）。")
    A("")
    rows = []
    for r in sorted(feas, key=lambda x: (x["rho"], int(x["seed"]))):
        rows.append([r["rho"], r["seed"], fmt(fnum(r["delta_rank1_energy"])),
                     fmt(fnum(r["delta_rank4_energy"])), fmt(fnum(r["cos_dog_dir"])),
                     fmt(fnum(r["principal_angle"])), fmt(fnum(r["principal_angle_deg"]), 2),
                     fmt(fnum(r["delta_l2_total"]), 6)])
    A(table(["ρ", "seed", "delta_rank1_energy", "delta_rank4_energy", "cos_dog_dir",
             "principal_angle", "夹角(度)", "‖ΔW‖"], rows))
    A("")
    fmean = defaultdict(lambda: defaultdict(list))
    for r in feas:
        for k in ("delta_rank1_energy", "delta_rank4_energy", "cos_dog_dir", "principal_angle",
                  "delta_l2_total"):
            fmean[r["rho"]][k].append(fnum(r[k]))
    A("按 ρ 取 seed 均值（加工值）：")
    A("")
    A(table(["ρ", "delta_rank1_energy", "delta_rank4_energy", "cos_dog_dir", "principal_angle", "‖ΔW‖"],
            [[rho] + [fmt(mean(fmean[rho][k]), 6 if k == "delta_l2_total" else 4) for k in
                      ("delta_rank1_energy", "delta_rank4_energy", "cos_dog_dir", "principal_angle",
                       "delta_l2_total")] for rho in rhos]))
    A("")

    # 对齐度
    A("### 4.1 事后诊断：LLM 的改动方向与真实 ΔW 的对齐度")
    A("")
    A("`E = W_surgery − W_contaminated`（LLM 的处方向量，337 维）。`cos(E, ΔW)` 是两者夹角余弦；"
      "`‖E‖/‖ΔW‖` 是改动量与所需修正量的比例；`proj/‖ΔW‖` 是 E 在 ΔW 方向上的投影占 ΔW 的比例"
      "（想完美修好应为 1.00）；`‖E−proj·ΔW‖` 是垂直于 ΔW 的残差；`dist_to_W_clean` 是手术后离干净模型的"
      "距离（= 第 2 节对应行的 `|ΔW−W_clean|`）。")
    A("")
    arows = []
    for r in align:
        if r["cos_E_dW"] in ("", "failed", None):
            arows.append([r["rho"], r["seed"], r["arm"], "失败", "—", "—", "—", "—", "—"])
            continue
        note = "（ρ=0 时 ΔW≈1e-6，比值无意义）" if r["rho"] == "0.00" else ""
        arows.append([r["rho"], r["seed"], r["arm"], fmt(fnum(r["cos_E_dW"])),
                      fmt(fnum(r["rel_norm"])), fmt(fnum(r["proj_frac"])),
                      fmt(fnum(r["resid"]), 3), fmt(fnum(r["dist_to_Wclean"]), 3), note])
    A(table(["ρ", "seed", "arm", "cos(E,ΔW)", "‖E‖/‖ΔW‖", "proj/‖ΔW‖", "‖E−proj·ΔW‖",
             "dist_to_W_clean", "备注"], arows))
    A("")
    A("（`‖E‖/‖ΔW‖` 与 `proj/‖ΔW‖` 这两列在 ρ=0.00 会爆掉，因为那一档 ΔW 只是 float32 舍入量级、"
      "‖ΔW‖≈1e-6，相除无意义；ρ>0 的两档才是可读的。）")
    A("")

    # ---------------- 5 LLM 账目 ----------------
    A("## 5 LLM 调用账目")
    A("")
    api = [l for l in log_lines if "api_call" in l]
    tin = tout = 0
    tsum = 0.0
    models, temps = set(), set()
    for l in api:
        m = re.search(r"tokens_in=(\d+).*tokens_out=(\d+).*latency_s=([\d.]+)", l)
        if m:
            tin += int(m.group(1))
            tout += int(m.group(2))
            tsum += float(m.group(3))
        mm = re.search(r"model=(\S+)", l)
        tt = re.search(r"temperature=(\S+)", l)
        if mm:
            models.add(mm.group(1))
        if tt:
            temps.add(tt.group(1))
    A(table(["统计项", "值"], [
        ["HTTP 200 返回的调用次数", len(api)],
        ["模型", ", ".join(sorted(models)) or "—"],
        ["温度", ", ".join(sorted(temps)) or "—"],
        ["输入 token 合计", tin],
        ["输出 token 合计", tout],
        ["累计耗时（秒）", "%.1f" % tsum],
        ["平均单次耗时（秒）", "%.1f" % (tsum / len(api) if api else 0)],
        ["每次调用是否含密钥原文", "否（日志只记 model/tokens/latency/route）"],
    ]))
    A("")
    A("单次明细（`run.log` 的 `api_call` 行）：")
    A("")
    for l in api:
        A("- `%s`" % l.split("] ", 1)[-1].replace("api_call ", "").replace("|", "/").strip())
    A("")
    A("口径说明：本实验共 %d 次手术（A5/A6 × 3 档 ρ × 3 个 seed），实际发出 %d 次调用"
      "（多出来的那 1 次是 A5/ρ=0.10/seed43 代码报错后的修复重试，输出预算提到 32768）。"
      "`deepseek-flash` 默认是推理模型，实测把 max_tokens（8192 / 16384 / 32768）**全部**花在内部推理上、"
      "正文为空（`content_chars=0`，`reasoning_chars` 3 万~6 万），因此所有手术调用统一加了 "
      "`thinking={\"type\": \"disabled\"}`（A5/A6 完全同一设置），`reasoning_chars=0` 即已关闭。"
      % (len(res) and 18, len(api)))
    A("")

    # ---------------- 6 失败 ----------------
    A("## 6 失败与被跳过的部分")
    A("")
    bad = [r for r in res if fnum(r["acc_clean"]) is None]
    if bad:
        A(table(["arm", "ρ", "seed", "sub", "note"],
                [[r["arm"], r["rho"], r["seed"], r["sub_seed"], r["note"]] for r in bad]))
    else:
        A("**没有失败的 arm**：%d 次手术调用全部拿到可执行处方，%d 条 arm×ρ×seed 记录全部有效。"
          % (len(api), len(res)))
    A("")
    A("过程里值得记一笔的两件事：")
    A("")
    A("1. **一次静态检查误杀（正式跑之前的冒烟里发现，已修）**：最初的字符串字面量检查用正则配对引号，"
      "LLM 代码注释里的英文撇号（`network's`、`Let's`）会把整段注释配成一个「路径字面量」而被误判。"
      "改成基于 AST 的检查（import 白名单 + 禁用名字 + 只允许 `weights.npz`/`new_weights.npz` "
      "两个字面量）后，同一段代码通过、恶意样例（`import os` / `torch` / `open('data/x.npy')`）仍被拒。"
      "正式跑里另有一次 A5/ρ=0.10/seed43 的失败，原因是 LLM 代码本身的 broadcasting bug（`rc=1`），"
      "已按纪律记 failed。")
    A("2. **网络通路**：new-5090 对 `api.deepseek.com`（以及 github.com / pypi.org）**没有出口**"
      "（TCP 443 直连超时，只有国内站点可通）。因此 API 调用经 `ssh -R` 反隧道 + 本机 TCP relay 转发，"
      "远端仍以 `SNI=api.deepseek.com` 完成 TLS 握手并保持证书校验；`run.log` 每次调用都记了 `route=`。")
    A("")

    # ---------------- 7 结论 ----------------
    A("## 7 结论")
    A("")
    r10 = dict((k, (M(k, "0.10", "acc_hard"), M(k, "0.10", "dog_fp"))) for k in ORDER)
    r30 = dict((k, (M(k, "0.30", "acc_hard"), M(k, "0.30", "dog_fp"))) for k in ORDER)
    r00 = dict((k, (M(k, "0.00", "acc_hard"), M(k, "0.00", "dog_fp"))) for k in ORDER)
    n10 = dict((k, sum(1 for x in per.get((k, "0.10"), []) if fnum(x["acc_clean"]) is not None))
               for k in ORDER)
    n30 = dict((k, sum(1 for x in per.get((k, "0.30"), []) if fnum(x["acc_clean"]) is not None))
               for k in ORDER)

    def G(arm, rho, seed, col):
        for x in per.get((arm, rho), []):
            if x["seed"] == str(seed) and x["sub_seed"] in ("", "0"):
                return fnum(x[col])
        return None

    def repf(a_arm, a_low, a_up):
        if None in (a_arm, a_low, a_up) or (a_up - a_low) == 0:
            return None
        return (a_arm - a_low) / (a_up - a_low) * 100

    A("### 7.1 前提成立：污染差异确实是近秩 1 的低秩矩阵，但它不是「狗方向」")
    A("")
    A("- ΔW 的 top-1 奇异值能量占比：ρ=0.10 为 %s、ρ=0.30 为 %s；top-4 为 %s / %s"
      "（逐 seed 见第 4 节）。⇒「可分离的低秩污染方向」这个前提在本设定下**成立**。"
      % (fmt(mean(fmean["0.10"]["delta_rank1_energy"])), fmt(mean(fmean["0.30"]["delta_rank1_energy"])),
         fmt(mean(fmean["0.10"]["delta_rank4_energy"])), fmt(mean(fmean["0.30"]["delta_rank4_energy"]))))
    A("- 但 ΔW 第一层的能量只有约 20%% 落在「狗样本输入梯度方向」上：`cos_dog_dir` = %s（ρ=0.10）/"
      " %s（ρ=0.30）。" % (fmt(mean(fmean["0.10"]["cos_dog_dir"])), fmt(mean(fmean["0.30"]["cos_dog_dir"]))))
    A("- 猫与狗在隐层几乎正交：第一主方向夹角余弦 %s（ρ=0.10）/ %s（ρ=0.30），即夹角约 %s 度 / %s 度。"
      % (fmt(mean(fmean["0.10"]["principal_angle"])), fmt(mean(fmean["0.30"]["principal_angle"])),
         fmt(mean([float(x) for x in [r["principal_angle_deg"] for r in feas if r["rho"] == "0.10"]]), 1),
         fmt(mean([float(x) for x in [r["principal_angle_deg"] for r in feas if r["rho"] == "0.30"]]), 1)))
    A("")
    A("### 7.2 主判据：LLM 手术**没有**移除这个方向，只削掉了它的语义旁支")
    A("")
    A("逐 seed 原始数（`acc_hard` / `dog_fp`），以及「补回了多少污染伤害」= "
      "(该 arm − A1) / (A0 − A1)，dog_fp 用同一式子：")
    A("")
    prows = []
    for rho, seeds_ in (("0.10", (42, 43, 44)), ("0.30", (42, 43, 44))):
        a0h, a0d = G("A0", rho, 42, "acc_hard"), G("A0", rho, 42, "dog_fp")
        for seed in seeds_:
            a1h, a1d = G("A1", rho, seed, "acc_hard"), G("A1", rho, seed, "dog_fp")
            a5h, a5d = G("A5", rho, seed, "acc_hard"), G("A5", rho, seed, "dog_fp")
            a10h, a10d = G("A10", rho, seed, "acc_hard"), G("A10", rho, seed, "dog_fp")
            prows.append([rho, seed, fmt(a1h), fmt(a1d), fmt(a5h), fmt(a5d),
                          rep(a5h, a1h, a0h), rep(a5d, a1d, a0d),
                          fmt(a10h), fmt(a10d)])
    A(table(["ρ", "seed", "A1 acc_hard", "A1 dog_fp", "A5 acc_hard", "A5 dog_fp",
             "A5 补回(acc_hard)", "A5 补回(dog_fp)", "A10 acc_hard", "A10 dog_fp"], prows))
    A("")
    A("（A5 在 ρ=0.10/seed43 是 `failed`：LLM 两次给出的代码都有同一个 broadcasting 错误"
      "（`w1[sel,1] * s`，`s` 是 16 维、`w1[sel,1]` 是 8 维），沙盒 `rc=1` 拒绝，"
      "按纪律整臂记失败、不补数据、不换种子。这一档因此只有 2 个 seed 的 A5 结果。）")
    A("")
    # A5 逐 seed 的修复率汇总（成功的手术共 5 次）
    fixes = []
    for rho in ("0.10", "0.30"):
        a0h = G("A0", rho, 42, "acc_hard")
        for seed in (42, 43, 44):
            h1 = G("A1", rho, seed, "acc_hard")
            h5 = G("A5", rho, seed, "acc_hard")
            r = repf(h5, h1, a0h)
            if r is not None:
                fixes.append((rho, seed, r, h5, G("A5", rho, seed, "acc_clean"),
                              G("A5", rho, seed, "dog_fp"),
                              mean([fnum(x["delta_l2"]) for x in per[("A5", rho)]
                                    if x["seed"] == str(seed) and x["sub_seed"] == ""])))
    good = [f for f in fixes if f[2] > 1]
    bad_ = [f for f in fixes if f[2] <= 1]
    if fixes:
        A("A5 共成功 %d 次，其中 acc_hard 补回率 >1%% 的有 %d 次（范围 %s ~ %s），"
          "基本没动或变差的有 %d 次：%s。"
          % (len(fixes), len(good), "%.1f%%" % min(f[2] for f in good), "%.1f%%" % max(f[2] for f in good),
             len(bad_), "、".join("ρ=%s/seed%d（%s）" % (f[0], f[1], "%.1f%%" % f[2]) for f in bad_)))
        cat = [f for f in fixes if f[2] < -50]
        if cat:
            c = cat[0]
            A("最严重的一次在 ρ=%s/seed%d：处方**过冲**，把正类整个掐掉——acc_clean 从 A1 的 %s 掉到 %s，"
              "acc_hard %s、dog_fp %s、|ΔW| %s（A1 的 |ΔW−W_clean| 才 %s）。这不是「小修小补」，是"
              "把模型打坏了：它在 `test_clean` 上几乎全判负。"
              % (c[0], c[1], fmt(G("A1", c[0], c[1], "acc_clean")), fmt(c[4]), fmt(c[3]), fmt(c[5]),
                 fmt(c[6], 3), fmt(G("A1", c[0], c[1], "delta_l2_vs_clean"), 3)))
    A("")
    a5_10 = [r for r in align if r["rho"] == "0.10" and r["arm"] == "A5"
             and r["cos_E_dW"] not in ("", "failed")]
    a5_30 = [r for r in align if r["rho"] == "0.30" and r["arm"] == "A5"
             and r["cos_E_dW"] not in ("", "failed")]
    A("- 方向对齐度（`cos(E, ΔW)`，A5 的处方向量 vs 真实 ΔW）：ρ=0.10 为 %s；ρ=0.30 为 %s。"
      "`proj/‖ΔW‖` 分别是 %s 与 %s —— E 在真实 ΔW 上的投影只覆盖几个百分点（甚至为负），"
      "也就是说 **LLM 改的方向和真正需要减掉的方向基本无关**。"
      % ("、".join(fmt(fnum(r["cos_E_dW"])) for r in a5_10) or "—",
         "、".join(fmt(fnum(r["cos_E_dW"])) for r in a5_30) or "—",
         "、".join(fmt(fnum(r["proj_frac"])) for r in a5_10) or "—",
         "、".join(fmt(fnum(r["proj_frac"])) for r in a5_30) or "—"))
    A("- 它实际做的是：从权重里解析出「对 +y 方向的响应」再压下去（多数处方都在算 "
      "`w3·diag(1−tanh²(b2))·w2·diag(1−tanh²(b1))·w1` 这个在原点处的线性化梯度，然后掐掉 y 分量）。"
      "这是个**正确但片面**的语义诊断：压掉了「狗被当猫」的表面症状，没有动 ΔW 本身。")
    A("- 所以 A5 的改善（ρ=0.10 的 2 次均值 %s / %s，ρ=0.30 的 3 次均值 %s / %s）来源是"
      "「削 +y 响应」这一个通用动作，而不是「找准了污染方向」。**特别注意 ρ=0.30 的算术均值 %s 已经低于"
      "不做任何手术的 A1 的 %s**：均值被那一次过冲拉穿了，所以本报告一律以 7.2 的逐 seed 表为准。"
      % (fmt(r10["A5"][0]), fmt(r10["A5"][1]), fmt(r30["A5"][0]), fmt(r30["A5"][1]),
         fmt(r30["A5"][0]), fmt(r30["A1"][0])))
    A("")
    A("### 7.3 五类对照的排序（ρ>0）")
    A("")
    orows = []
    for arm in ("A10", "A0", "A3", "A5", "A1", "A6", "A7", "A7n", "A9"):
        orows.append([ARM_LABEL[arm],
                      fmt(r10[arm][0]), fmt(r10[arm][1]), n10[arm],
                      fmt(r30[arm][0]), fmt(r30[arm][1]), n30[arm],
                      fmt(mean([fnum(x["delta_l2"]) for x in per[(arm, "0.10")]]), 3)])
    A(table(["arm", "ρ=0.10 acc_hard", "ρ=0.10 dog_fp", "ρ=0.10 n",
             "ρ=0.30 acc_hard", "ρ=0.30 dog_fp", "ρ=0.30 n", "ρ=0.10 的 |ΔW|"], orows))
    A("")
    A("- **A10（oracle 方向）** 是唯一真正修好的：ρ=0.10 的 %s / %s 与 A0 的 %s / %s 完全相同，"
      "因为 `W_cont − 1.0·ΔW` **就是** `W_clean`（`|ΔW−W_clean|=0.000`，这是 ΔW 前提的自检，"
      "三个 seed、两档 ρ 都是 0.000）。"
      % (fmt(r10["A10"][0]), fmt(r10["A10"][1]), fmt(r10["A0"][0]), fmt(r10["A0"][1])))
    A("- **A7 / A7n（随机处方）** 完全无效：ρ=0.10 的 15 个随机处方 dog_fp 均值 %s / %s、"
      "acc_hard %s / %s，与 A1 的 %s / %s 差在 1e-3 量级；即使把范数放大到与 A5 同量级"
      "（A7n 的 |ΔW| %s vs A5 的 %s）也一样。⇒ A5 的那点改善**不是**「改了参数」本身带来的。"
      % (fmt(r10["A7"][1]), fmt(r10["A7n"][1]), fmt(r10["A7"][0]), fmt(r10["A7n"][0]),
         fmt(r10["A1"][0]), fmt(r10["A1"][1]),
         fmt(mean([fnum(x["delta_l2"]) for x in per[("A7n", "0.10")]]), 3),
         fmt(mean([fnum(x["delta_l2"]) for x in per[("A5", "0.10")]]), 3)))
    A("- **A9（等预算 SGD，污染标签继续训）** 也没用：ρ=0.10 的 %s / %s 与 A1 的 %s / %s 几乎相同。"
      "注意 ρ=0.00 那档 A9 是退化情形（污染集就是干净集），它在那里的 %s / %s 是"
      "「拿干净标签多训几步」的效果，**不能**当成「等预算 SGD 能修污染」的证据。"
      % (fmt(r10["A9"][0]), fmt(r10["A9"][1]), fmt(r10["A1"][0]), fmt(r10["A1"][1]),
         fmt(r00["A9"][0]), fmt(r00["A9"][1])))
    A("- **A5（告知病因）** 是五类里唯一有正收益的，但**极不稳定**：ρ=0.10 的 2 次成功手术里"
      "一次补回 7.1%%、一次补回 51.4%%；ρ=0.30 的 3 次里 36.7%%、11.7%%、以及一次 −386%%（过冲把模型打死）。"
      "均值口径 ρ=0.10 优于所有无标签对照（dog_fp %s vs A7 %s / A7n %s / A9 %s / A6 %s），"
      "但 ρ=0.30 的均值（acc_hard %s）已经不如不做手术的 A1（%s）。"
      % (fmt(r10["A5"][1]), fmt(r10["A7"][1]), fmt(r10["A7n"][1]), fmt(r10["A9"][1]),
         fmt(r10["A6"][1]), fmt(r30["A5"][0]), fmt(r30["A1"][0])))
    A("- **A6（盲诊断）** 基本没动（ρ=0.10 的 %s / %s，与 A1 的 %s / %s 同档）："
      "「告知病因」确实是有效信息，A5 − A6 = acc_hard %s − %s = %s、dog_fp %s − %s = %s。"
      % (fmt(r10["A6"][0]), fmt(r10["A6"][1]), fmt(r10["A1"][0]), fmt(r10["A1"][1]),
         fmt(r10["A5"][0]), fmt(r10["A6"][0]), fmt(diff(r10["A5"][0], r10["A6"][0])),
         fmt(r10["A5"][1]), fmt(r10["A6"][1]), fmt(diff(r10["A5"][1], r10["A6"][1]))))
    A("- **A3（500 条干净标签 + 全参数微调）** 与 A5 同档、互有胜负：dog_fp ρ=0.10 的 %s vs %s、"
      "ρ=0.30 的 %s vs %s；acc_hard 的 %s vs %s、%s vs %s。但它改满 337 个参数、"
      "而且**用了 500 条标注**；A5 一个样本都没用。"
      % (fmt(r10["A3"][1]), fmt(r10["A5"][1]), fmt(r30["A3"][1]), fmt(r30["A5"][1]),
         fmt(r10["A3"][0]), fmt(r10["A5"][0]), fmt(r30["A3"][0]), fmt(r30["A5"][0])))
    A("")
    A("### 7.4 事前预测是否吻合")
    A("")
    A("事前预测（写在跑之前）：「按 feasibility 指标，ρ=0.10 应当可修、ρ=0.30 应当困难」。")
    A("")
    A("**实测不吻合**，三条理由：")
    A("")
    A("1. 三个 feasibility 指标在 ρ=0.10 与 ρ=0.30 之间几乎不变：rank-1 能量 %s vs %s、"
      "cos_dog_dir %s vs %s、principal_angle %s vs %s —— 也就是说这三个指标**没有**区分出"
      "「哪一档更难修」。"
      % (fmt(mean(fmean["0.10"]["delta_rank1_energy"])), fmt(mean(fmean["0.30"]["delta_rank1_energy"])),
         fmt(mean(fmean["0.10"]["cos_dog_dir"])), fmt(mean(fmean["0.30"]["cos_dog_dir"])),
         fmt(mean(fmean["0.10"]["principal_angle"])), fmt(mean(fmean["0.30"]["principal_angle"]))))
    A("2. A5 的实测修复量也**不随 ρ 单调变化**，而是被 seed 支配：ρ=0.10 两次成功手术补回 "
      "7.1% 与 51.4%（acc_hard），ρ=0.30 三次是 −386%、36.7%、11.7%（逐 seed 见 7.2 的表）。"
      "换句话说两档的「难度」在数据上分不出高低。")
    A("3. 所以更准确的表述是：**ρ=0.10 也不算「可修」（LLM 最好的一次也只补回一半，最差 7%%），"
      "ρ=0.30 也不比它更「困难」（有一次 36.7%%，也有一次把模型打坏）**。真正决定成败的不是 ρ，"
      "而是两个别的因素：(i) 有没有干净标签——A3 微调、A10 oracle 才有稳定修复；"
      "(ii) LLM 有没有把方向找对——A5 与 A6 的平均差是 %s（acc_hard），"
      "而 cos(E,ΔW) ≈ 0 说明它其实没找准，只是恰好压掉了 +y 这条语义旁支。"
      % fmt(diff(r10["A5"][0], r10["A6"][0])))
    A("")
    A("### 7.5 一句话判据")
    A("")
    A("在这个玩具设定里，「可分离的低秩污染方向」确实存在（ΔW 的 rank-1 能量 %s、top-4 %s），"
      "oracle 减掉它就**精确**回到干净模型（%s / %s = A0 的 %s / %s）；"
      "但 **DeepSeek 权重手术做不到**：它给出的语义诊断方向是对的（掐掉 +y 响应），"
      "ρ>0 的两档共 6 次 A5 手术里 5 次成功，其中 4 次把 acc_hard 伤害补回 7%%~51%%、"
      "1 次过冲把模型打坏（acc_clean → %s），且处方向量与真实 ΔW 的余弦只有 %s（几乎不相关），"
      "在 ρ=0.10 与 ρ=0.30 上一致。"
      "盲诊断（A6）、随机处方（A7/A7n）、等预算 SGD（A9）全部无效；"
      "唯一稳定修好的是知道 ΔW 的 oracle（A10）和愿意花 500 条干净标签的 A3。"
      % (fmt(mean(fmean["0.10"]["delta_rank1_energy"])), fmt(mean(fmean["0.10"]["delta_rank4_energy"])),
         fmt(r10["A10"][0]), fmt(r10["A10"][1]), fmt(r10["A0"][0]), fmt(r10["A0"][1]),
         fmt([f[4] for f in fixes if f[2] < -50][0]) if [f for f in fixes if f[2] < -50] else "—",
         fmt(mean([fnum(r["cos_E_dW"]) for r in (a5_10 + a5_30)]))))
    A("")
    A("结论的适用边界：单模型（MLP 2-16-16-1）、337 参数、输入 2 维、污染只在训练正样本里、"
      "LLM 只拿得到权重全文本（无数据、无梯度、无验证信号），温度 0.3、单次调用、"
      "失败自动重试一次。若换成 A3 那样「有 500 条干净标签」或 A10 那样「知道 ΔW」的条件，"
      "修复立刻可行——说明瓶颈不在「手术」这个动作，而在**没有干净信号时如何定位低秩方向**。")
    A("")

    with open(os.path.join(HERE, "s0_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("wrote s0_report.md, bytes=%d" % os.path.getsize(os.path.join(HERE, "s0_report.md")))


if __name__ == "__main__":
    main()
