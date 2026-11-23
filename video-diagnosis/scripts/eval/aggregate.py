"""汇总实验日志：主表（臂 × 种子）+ 消融表 + 小样本表，输出 Markdown 与 CSV。

用法：
    python scripts/eval/aggregate.py --root results --out report

这个脚本是报告里所有实验数字的唯一来源
--------------------------------------
报告/幻灯片上出现的均值、标准差、相关系数，全部由这里从 results/**.jsonl 的原始评估点
算出来，不允许手抄。理由有三：
1. 手抄的数字无法追溯到某一次具体运行，补跑/重跑之后它会静默过期，而没人会发现；
2. 一条日志里有多个评估点（B1 按 step 记、手术闭环按 round 记），"取哪一个当最终结果"
   是个很容易被悄悄改错的判定，只有写进代码才可审计；
3. 只有把统计口径固定下来，跨臂的"均值±标准差"才是真正可比的。

可重入性
--------
只读 --root，只写 --out 底下的 summary.md / summary.csv，可以随时重跑：
既不污染实验产物，也不会因为重跑次数不同而改变结论。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
# 统计只用标准库 statistics：汇总脚本要能在任何一台装好 Python 的机器上直接跑通
# （报告里的数字需要别人能独立复算），为此不引入 numpy。
import statistics as st
from pathlib import Path

# 臂名规范化：文件名前缀 -> 展示名
# 为什么要在汇总阶段做这层映射：日志文件名里带着种子和场景后缀（B1_seed0.jsonl、
# B1_small_seed2.jsonl），而报告要的是"臂"这一层粒度。映射表只在这里维护一份，
# 报告、CSV、README 于是共享同一个真相源。
# 每个模式都用 ^ 锚定文件名开头（配合下面的 re.search），所以 "ablate_A1_..." 这类
# 名字里偶然含 B1 的文件不会被误判成 B1；匹配不上的处理见 arm_name()。
ARM_PATTERNS = [
    (r"^B1(_small)?_seed", "B1 全量微调"),
    (r"^B2_seed", "B2 规则处方"),
    (r"^B3(_small)?_seed", "B3 随机处方"),
    (r"^Ours(_small)?_seed", "Ours（LLM 手术）"),
    (r"^Ours_v2_seed", "A5 克制提示词(v2)"),
    (r"^ablate_A1", "A1 无诊断"),
    (r"^ablate_A2", "A2 按SSIM选"),
    (r"^ablate_A3", "A3 无康复"),
    (r"^ablate_A4", "A4 无回滚门控"),
]


def load_final(path: Path) -> dict | None:
    """取一条日志的基线与末轮指标。

    返回 None 表示这份日志"不可用"（空文件、或没有任何带 metrics 的有效评估点）。
    调用方据此跳过文件，而不是拿 0 当真结果算进均值——把"没跑出来"和"跑得很差"
    混为一谈，是汇总脚本最容易犯、也最难从报表上看出来的错。

    返回字段的口径：
    - base_mse / base_ssim：日志里 baseline 事件（术前模型在同一验证集上）的成绩；
    - mse / psnr / ssim：末轮指标（round 或 step 取最大者）；
    - trained_frac：本轮训练参数量占比，只有手术臂的日志带 trained_params /
      total_params 两个字段，全量微调臂没有，值为 None。
    """
    # 整份日志先读进内存再逐行 json.loads：单个日志通常只有几十行，一次读完比流式更简单；
    # 过滤空串是为了避开文件末尾空行，那种行会让 json.loads("") 直接抛异常
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not lines:
        return None
    base = next((ln for ln in lines if ln.get("event") == "baseline"), None)
    cand = [ln for ln in lines if "metrics" in ln and (ln.get("round") is not None
                                                      or ln.get("step") is not None)]
    if not cand:
        # 只有 baseline、没有任何评估点（例如进程刚写完基线就被杀掉）：宁可返回 None，
        # 也不返回半份"看起来像结果"的记录
        return None
    # 末轮判定：手术闭环用 round、B1 用 step，round 优先、字段缺失时退回 step，
    # 让两类日志各自沿着自己的时间轴取到最后一次评估
    fin = max(cand, key=lambda ln: ln.get("round", ln.get("step", -1)))
    m = fin["metrics"]
    # 缺 baseline 行时把末轮指标当基线：后面"增益 = 基线 − 末轮"会得到 0，
    # 明确表示"这份日志证明不了改善"，而不是伪造一个增益
    m0 = base["metrics"] if base else m
    # 训练过的参数量占比（手术臂才有）
    # 这是本项目主张的核心量化指标：同等预算下只训练极少比例的参数（"受限编辑"），
    # 所以这个占比必须和分数一起报，否则"和全量微调打平"这种结论读起来会失真
    tot = fin.get("total_params")
    trained = fin.get("trained_params")
    return {"base_mse": m0["mse"], "base_ssim": m0["ssim"],
            "mse": m["mse"], "psnr": m["psnr"], "ssim": m["ssim"],
            "trained_frac": (trained / tot) if (trained and tot) else None}


def arm_name(stem: str) -> str:
    """把日志文件名（带种子/场景后缀）映射成展示用的臂名。

    匹配不上时原样返回文件名：宁可让表里出现一个陌生的文件 stem，
    也不能把不认识的日志偷偷归进某个已知臂——那会直接污染该臂的均值，
    而且从最终报表上完全看不出来。
    """
    for pat, name in ARM_PATTERNS:
        if re.search(pat, stem):
            return name
    return stem


def group(files: list[Path]) -> dict[str, list[dict]]:
    """把一组日志文件按臂名分桶：{臂名: [每次运行的记录]}。

    一个桶的长度 n 就是该臂跑过的种子数（重复运行数），也正是后面算标准差时的样本量。
    分桶只看文件名前缀、不看文件内容，所以同一个臂的多个种子会自然聚到一起。
    """
    out: dict[str, list[dict]] = {}
    for p in files:
        rec = load_final(p)
        if rec is None:
            # 不可用的日志直接跳过（判定见 load_final），保证 n 只统计真正跑完的运行
            continue
        out.setdefault(arm_name(p.stem), []).append(rec)
    return out


def table(groups: dict[str, list[dict]], title: str) -> list[str]:
    """把一个臂分组渲染成 Markdown 表：n / MSE / PSNR / SSIM（均值±标准差）。

    行序由下面的 order 写死（既不是字母序、也不是按分数排序）：报告是按
    "Ours vs 各基线 vs 消融"的叙事讲的，表格跟着叙事走，读者不用自己找行；
    本次没跑的臂整行不出现，而不是留一行 0.0±0.0 去误导人。
    """
    rows = [f"### {title}", "",
            "| 臂 | n | MSE（均值±标准差） | PSNR | SSIM |", "|:---:|:---:|:---:|:---:|:---:|"]
    # 展示顺序：主结果 → 对照臂 → 消融，与报告正文、幻灯片的阅读顺序一致
    order = ["Ours（LLM 手术）", "B1 全量微调", "B2 规则处方", "B3 随机处方",
             "A5 克制提示词(v2)", "A1 无诊断", "A2 按SSIM选", "A3 无康复", "A4 无回滚门控"]
    for name in order:
        # 用 get 而不是下标：本次没跑的臂只是缺一行，不该让整份汇总崩掉
        recs = groups.get(name)
        if not recs:
            continue
        mses = [r["mse"] for r in recs]
        ssims = [r["ssim"] for r in recs]
        psnrs = [r["psnr"] for r in recs]
        # 样本标准差的分母是 n-1，n=1 时会抛异常，所以单种子臂只能记 0：
        # 这比留空省事，也让 Markdown 表格每一行的列数保持一致（读作"无离散度"）
        std = (lambda v: st.stdev(v) if len(v) > 1 else 0.0)
        rows.append(f"| {name} | {len(recs)} | {st.mean(mses):.6f}±{std(mses):.6f} | "
                    f"{st.mean(psnrs):.4f}±{std(psnrs):.4f} | {st.mean(ssims):.4f}±{std(ssims):.4f} |")
    rows.append("")
    return rows


def detail_rows(groups: dict[str, list[dict]]) -> list[str]:
    """逐种子的原始值表：给出每个均值背后的实际数字。

    它的用途不是好看，而是可核对：报告里出现的每一个小数（例如 0.012345）
    都能在这张表里找到出处，
    某个种子明显异常（比如 SSIM 比同伴低一截）也能一眼看出来，
    从而避免"均值被单个坏种子带偏却没人察觉"。
    这里不做任何聚合，按字典插入顺序（即文件发现顺序）输出。
    """
    rows = ["### 逐种子原始值", "",
            "| 臂 | mse | psnr | ssim |", "|:---:|:---:|:---:|:---:|"]
    for name, recs in groups.items():
        for r in recs:
            rows.append(f"| {name} | {r['mse']:.6f} | {r['psnr']:.4f} | {r['ssim']:.4f} |")
    rows.append("")
    return rows


def breadth_analysis(files: list[Path]) -> list[str]:
    """分析"康复训练的参数广度"与最终 MSE 的关系（回答：瓶颈是不是适应量）。

    做法：对每条手术日志取"单轮最大训练参数占比"当适应广度、取末轮 MSE 当结果，
    再手算 Pearson r。若 r 明显为负，说明"训练的参数越多、重构误差越低"，
    即瓶颈偏向"编辑得还不够多"；若 r 接近 0 或为正，则支持相反解读
    （限制不在适应量，而在编辑的方向/选择上）。

    只在样本数 >= 3 时输出：两点上的相关系数必然是 ±1，没有任何信息量，
    写进报告只会误导读者。
    """
    rows = []
    for p in files:
        lines = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        # 只统计同时带 trained_params 与 total_params 的行：这两个字段只有手术臂会写，
        # B1/零样本的日志自然被排除，不需要再按臂名过滤一次
        recs = [ln for ln in lines if ln.get("trained_params") and ln.get("total_params")]
        if not recs:
            continue
        # 末轮指标与 load_final 同口径（按 round 取最大）；上面已经保证这些日志是手术臂的
        fin = max((ln for ln in lines if "metrics" in ln and ln.get("round") is not None),
                  key=lambda ln: ln["round"])
        # 单轮最大占比（而不是均值）作为"广度"：只要有一轮放开得足够多，
        # 就有机会修复；用均值会把"某一轮大幅放开"这件事抹平
        fracs = [r["trained_params"] / r["total_params"] for r in recs]
        rows.append({"file": p.stem, "max_frac": max(fracs), "mean_frac": st.mean(fracs),
                     "mse": fin["metrics"]["mse"]})
    if len(rows) < 3:
        # 样本太少就不报（理由见 docstring）：返回空列表 = 这一整节不出现
        return []
    xs = [r["max_frac"] for r in rows]
    ys = [r["mse"] for r in rows]
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    # 手写分子/分母而不调 numpy.corrcoef：保持"标准库即可运行"，任何人都能在裸 Python
    # 上复算出同一个 r。den=0 表示某个变量是常数（例如各臂 MSE 完全一样），
    # 此时相关系数没有定义，记 0 而不是抛 ZeroDivisionError 中断整份汇总
    r = num / den if den else 0.0
    out = ["### 康复广度与最终 MSE 的关系（全部手术臂日志）", "",
           f"- 样本数 n = {len(rows)}，Pearson 相关系数 r = **{r:.3f}**（负值表示训练参数越多、MSE 越低）", "",
           "| 实验 | 单轮最大训练占比 | 平均训练占比 | 末轮 MSE |", "|:---:|:---:|:---:|:---:|"]
    # 按单轮最大占比降序、只列前 12 行：报告关心的是"广度高的实验长什么样"，
    # 不是全量清单；截断也避免表格在 PDF 里跨好几页
    for row in sorted(rows, key=lambda r_: -r_["max_frac"])[:12]:
        out.append(f"| {row['file']} | {row['max_frac'] * 100:.1f}% | "
                   f"{row['mean_frac'] * 100:.1f}% | {row['mse']:.6f} |")
    out.append("")
    return out


# 被归为"破坏性"的操作：它们都会不可逆地改动权重本身（剪枝/缩放/升秩/重置），
# 与 selective_unfreeze 这类"只是放开训练"的操作性质完全不同，所以单独把占比算出来，
# 才能在报告里把"编辑得对不对"与"编辑得狠不狠"分开讨论
DESTRUCTIVE = {"magnitude_prune", "weight_scale", "gn_gain_rescale", "svd_lowrank",
               "reset_dead_units"}


def op_stats(files: list[Path]) -> list[str]:
    """统计各臂的操作构成，并给出"破坏性操作占比 vs 末轮 MSE"的对照。

    只统计同时带 prescription 与 metrics 的行（手术闭环每轮先下处方、再评估），
    因此 B1 全量微调臂不会出现在这张表里——它没有"手术"这个概念，也就没有处方。
    结果按末轮 MSE 升序排列，方便直接读出"破坏性操作越少，成绩是否越好"。
    """
    per_arm: dict[str, dict] = {}
    for p in files:
        lines = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        # 处方 + 指标齐全才算一轮完整手术：半途失败、只写了处方没评估的那一轮不该计入统计
        rounds = [ln for ln in lines if ln.get("prescription") and ln.get("metrics")]
        if not rounds:
            continue
        arm = arm_name(p.stem)
        rec = per_arm.setdefault(arm, {"ops": {}, "destructive": 0, "total": 0, "mse": []})
        for ln in rounds:
            for op in ln["prescription"].get("operations", []):
                rec["ops"][op["op"]] = rec["ops"].get(op["op"], 0) + 1
                rec["total"] += 1
                if op["op"] in DESTRUCTIVE:
                    rec["destructive"] += 1
        # 同臂的每个种子各取"最后一条评估行"的 MSE，最后再对这些种子求均值；
        # 不能把该臂所有轮次的 MSE 混在一起平均，那等于把不同预算点的分数搅成一团
        rec["mse"].append(rounds[-1]["metrics"]["mse"])
    if not per_arm:
        return []
    out = ["### 手术构成与结果", "",
           "| 臂 | 破坏性操作占比 | reset_dead_units | 其余破坏性 | selective_unfreeze | 末轮 MSE 均值 |",
           "|:---:|:---:|:---:|:---:|:---:|:---:|"]
    for arm, rec in sorted(per_arm.items(), key=lambda kv: st.mean(kv[1]["mse"])):
        # 兜底除零：正常情况下 total>0 才会有 mse，但汇总脚本不该因为一份脏日志直接崩
        tot = rec["total"] or 1
        # reset_dead_units 单列：它是"把死掉的神经元重新摇醒"，不是剪/缩放，
        # 效果方向不同，混进"其余破坏性"里会掩盖它的作用
        reset = rec["ops"].get("reset_dead_units", 0)
        others = rec["destructive"] - reset
        unfreeze = rec["ops"].get("selective_unfreeze", 0)
        out.append(f"| {arm} | {rec['destructive'] / tot * 100:.1f}% | {reset} | {others} | "
                   f"{unfreeze} | {st.mean(rec['mse']):.6f} |")
    out.append("")
    return out


def main() -> None:
    """命令行入口：读 results/ 下的日志，写出 summary.md 与 summary.csv。"""
    ap = argparse.ArgumentParser(description="汇总实验日志")
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="report")
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out)
    # parents=True / exist_ok=True：--out 可以是还不存在的多层目录，重复跑也不会报错
    out.mkdir(parents=True, exist_ok=True)

    # 三类日志分开放的，所以分开取，而不是对 root 做 rglob：这样旧产物、手工丢进去的
    # 临时 jsonl 不会被悄悄混进主表。exp1/ 不存在时退回空列表（兼容更老的结果目录结构）
    main_files = sorted((root / "exp1").glob("*.jsonl")) if (root / "exp1").exists() else []
    # 消融日志 2026-11-24 归入 results/ablation/（原先是 results 直下平铺），目录不存在时退回空列表
    abl_files = sorted((root / "ablation").glob("ablate_*.jsonl")) \
        if (root / "ablation").exists() else sorted(root.glob("ablate_*.jsonl"))
    small_files = sorted((root / "small").glob("*.jsonl"))

    # 所有输出先在内存里攒成 Markdown 行，最后一次性写盘：
    # 中途出错时不会留下半份"看起来正常"的汇总文件，避免有人误读残缺表格
    blocks: list[str] = ["# 实验汇总（脚本自动生成）", ""]
    g_main = group(main_files)
    blocks += table(g_main, "主实验（域A → 域B，预算 400 步，微调子集 512 条）")
    g_abl = group(abl_files)
    blocks += table(g_abl, "消融（预算 400 步，seed 0-2）")
    if small_files:
        # 小样本场景是可选的：早先的结果目录里没有 small/，此时这一整节略去，
        # 而不是输出一张空表让人以为"跑了但没数据"
        g_small = group(small_files)
        blocks += table(g_small, "小样本场景（微调子集仅 64 条）")
    # 原始值表只给主实验+消融：小样本场景在上面已单独成节，不必再列一遍。
    # 两组臂名不重叠，浅合并即可（不会互相覆盖）
    blocks += detail_rows({**g_main, **g_abl})
    blocks += breadth_analysis(main_files + abl_files)
    blocks += op_stats(main_files + abl_files)

    # 与 B0 的增益（用原始数值逐步写算式，便于验算）
    # B0 = 零样本迁移，取 "Ours（LLM 手术）" 组第 0 轮的 baseline 行：同一 checkpoint、
    # 同一验证集，评估又是确定性的，所以各臂共享这一个基线是合法的。
    # "A5 克制提示词(v2)" 的展示名不以 "Ours" 开头，不会在这里被误选
    base = next((v[0] for k, v in g_main.items() if k.startswith("Ours")), None)
    if base:
        # exp1 的 metrics 只存 5 位小数，所以 B0 印 5 位；印 6 位是虚假精度
        blocks += ["### 相对零样本的增益（逐步算式）", "",
                   f"- 零样本（B0）MSE = {base['base_mse']:.5f}，SSIM = {base['base_ssim']:.4f}", ""]
        for name in ("B1 全量微调", "Ours（LLM 手术）", "B2 规则处方", "B3 随机处方"):
            recs = g_main.get(name)
            if not recs:
                continue
            m = st.mean(r["mse"] for r in recs)
            s = st.mean(r["ssim"] for r in recs)
            blocks.append(f"- {name}：MSE {base['base_mse']:.6f} − {m:.6f} = "
                          f"**{base['base_mse'] - m:.6f}**；"
                          f"SSIM {s:.4f} − {base['base_ssim']:.4f} = **{s - base['base_ssim']:.4f}**")
        blocks.append("")

    md = "\n".join(blocks)
    (out / "summary.md").write_text(md, encoding="utf-8")
    # utf-8-sig（带 BOM）：这是给人用 Excel 双击打开的文件，BOM 能让中文表头不乱码；
    # 只导出主实验+消融，小数位与上面的 Markdown 表保持一致，方便逐值对照
    with open(out / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["arm", "n", "mse_mean", "mse_std", "ssim_mean", "ssim_std"])
        for name, recs in {**g_main, **g_abl}.items():
            mses = [r["mse"] for r in recs]
            ssims = [r["ssim"] for r in recs]
            std = (lambda v: st.stdev(v) if len(v) > 1 else 0.0)
            w.writerow([name, len(recs), round(st.mean(mses), 6), round(std(mses), 6),
                        round(st.mean(ssims), 4), round(std(ssims), 4)])
    # 同时打到 stdout：跑实验时在终端/日志里就能直接看到本次汇总，不必再去翻文件
    print(md)


if __name__ == "__main__":
    main()
