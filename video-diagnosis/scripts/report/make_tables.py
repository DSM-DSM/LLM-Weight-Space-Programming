"""把实验 JSONL 转成报告可直接引用的 Markdown 表格（居中表格 + 原始数值）。

用法：
    python scripts/report/make_tables.py --results results/exp1 --out report/tables.md

与 aggregate.py 的分工
----------------------
- aggregate.py 产出**统计表**（臂 × 种子的均值±标准差），供报告正文与
  audit_report_tables.py 比对；
- 本脚本产出**原始表**（每条日志的逐轮 / 逐点数值），供附录和人工复核。
两者读同一批 JSONL，所以"附录里的原始值"和"正文里的均值"必然是同一份数据；
反过来，一旦正文数字被手改，audit_report_tables.py 就会红。

为什么要保留 PSNR（报告里几乎不用它）
-------------------------------------
PSNR 在同一数据量级下与 MSE 单调对应，报告结论只按 MSE/SSIM 判；但原始表里
带上 PSNR 便于与别人的工作对照，手算/换算不必再回到代码里。
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

# 注：statistics 在本文件里当前没有实际调用（均值/标准差的计算已放在
# aggregate.py 与 run_regimes.py 里）；保留 import 是历史原因，此处仅注明，
# 避免读者以为漏了统计逻辑。


def load_jsonl(path: Path) -> list[dict]:
    """读 JSONL；文件不存在时返回空列表而不是抛错（清过结果目录的仓库也能跑）。"""
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def surgery_table(lines: list[dict], name: str) -> list[str]:
    """单次闭环的逐轮记录表：处方、步数、原始指标、是否回滚。

    为什么"回滚"要单独占一列：回滚门控是核心机制（消融 A4 就是关掉它），
    如果表里看不出"这一轮被回滚了"，读者会以为手术把指标改坏了——实际是
    "改坏了但没采纳"，这两种情况的结论完全相反。
    """
    rows = ["| 轮次 | 操作 | 康复步数 | MSE | PSNR | SSIM | 回滚 |", "|:---:|:---|:---:|:---:|:---:|:---:|:---:|"]
    base = next((ln for ln in lines if ln.get("event") == "baseline"), None)
    if base:
        m = base["metrics"]
        # 基线单列成"第 0 轮"：这样"第 1 轮相对基线变好还是变差"一眼可比，
        # 不用回头去翻 B0 的数字。
        rows.append(f"| 0（术后前） | — | 0 | {m['mse']:.6f} | {m['psnr']:.4f} | {m['ssim']:.4f} | — |")
    for ln in lines:
        # 跳过 baseline（已经单独成行）与没有 round 的行：后者是 B1 那种按 step
        # 记账的曲线日志，留给第 3 节处理。
        if ln.get("event") == "baseline" or "round" not in ln:
            continue
        # 一轮里可能同时有多个操作（如"补回 + 门控"），用 + 连成一格，
        # 便于把"操作组合"和"结果"对照着看。
        ops = "+".join(o["op"] for o in ln["prescription"]["operations"])
        # 优先取 raw_metrics：有回滚时 `metrics` 是**回滚后**（=恢复成基线）的值，
        # `raw_metrics` 才是这次手术实际做到的水平。表里要的是后者——否则回滚轮
        # 看起来像"什么都没发生"。没有 raw_metrics 的臂才退回 metrics。
        raw = ln.get("raw_metrics", ln["metrics"])
        rows.append(f"| {ln['round']} | {ops} | {ln.get('finetune_steps', 0)} | "
                    f"{raw['mse']:.6f} | {raw['psnr']:.4f} | {raw['ssim']:.4f} | "
                    f"{'是' if ln.get('reverted') else '否'} |")
    # 末尾留一个空行：Markdown 才会把这张表与下一节分开（否则会被并进同一张表）。
    return [f"### {name}", ""] + rows + [""]


def main() -> None:
    """分三段产出：逐轮表 / 汇总表 / 预算-效果曲线表。

    三段各自独立循环，某一段没数据只是少一节，不影响其它段出表——
    这样"混合目录"（既有手术闭环又有 B1 曲线）也能一次生成完整附录。
    """
    ap = argparse.ArgumentParser(description="实验日志 -> Markdown 表格")
    # 2026-11-24 归类后 results 直下不再有 jsonl：消融臂日志在 results/ablation/，
    # 默认值跟着改；要看主实验就显式传 --results results/exp1
    ap.add_argument("--results", default="results/ablation")
    ap.add_argument("--out", default="report/tables.md")
    args = ap.parse_args()
    res = Path(args.results)
    out = Path(args.out)
    # 首次运行时输出目录可能还不存在，先建再写。
    out.parent.mkdir(parents=True, exist_ok=True)

    blocks: list[str] = ["# 实验数据表（由脚本自动生成，数值为原始记录）", ""]
    # 排序让输出稳定：同一批结果重复生成会得到逐字节相同的 tables.md，
    # 便于 diff，也能用"文件没变"来判断结果是否真的没变。
    files = sorted(res.glob("*.jsonl"))
    # 明确的空状态占位：没有结果时也要写出一句话，避免一个空文件让人以为脚本坏了。
    if not files:
        blocks.append("_（暂无结果文件）_")

    # 1) 各闭环的逐轮表
    for p in files:
        lines = load_jsonl(p)
        # 用"第一条记录有没有 event"区分两类日志：手术闭环的第一条是 baseline
        # 事件；B1 曲线日志的第一条只有 step/metrics。后者不该进逐轮表
        # （既没有轮次也没有处方）。
        if not lines or lines[0].get("event") is None:
            continue  # 非闭环文件（如 B1 曲线）另表处理
        blocks += surgery_table(lines, p.stem)

    # 2) 汇总表：每个文件取最终有效指标
    summ = ["| 实验 | 基线 MSE | 最终 MSE | 基线 SSIM | 最终 SSIM |", "|:---:|:---:|:---:|:---:|:---:|"]
    any_row = False
    for p in files:
        lines = load_jsonl(p)
        if not lines:
            continue
        base = next((ln for ln in lines if ln.get("event") == "baseline"), None)
        cands = [ln for ln in lines if "metrics" in ln]
        if not cands:
            continue
        # 取最后一条含 metrics 的记录：闭环日志按 round 追加，B1 日志按 step 追加，
        # 两种情况下最后一条都是终点。
        fin = cands[-1]
        # 没有 baseline 事件时用末轮自身顶上：这样"基线 MSE == 最终 MSE"，
        # 读者能看出这份日志没有基线记录，而不是显示成空白或直接崩掉。
        m0 = base["metrics"] if base else fin["metrics"]
        m1 = fin["metrics"]
        summ.append(f"| {p.stem} | {m0['mse']:.6f} | {m1['mse']:.6f} | "
                    f"{m0['ssim']:.4f} | {m1['ssim']:.4f} |")
        any_row = True
    # 一行都没有就不写这一节：空表头（| 实验 | — |）会让读者以为"有实验但没数"。
    if any_row:
        blocks += ["## 汇总（各文件末轮）", ""] + summ + [""]

    # 3) B1 曲线表
    # 只有带 step 的记录才进这张表：手术臂按轮记账（round），不画预算曲线。
    for p in files:
        lines = load_jsonl(p)
        pts = [ln for ln in lines if ln.get("step") is not None and "metrics" in ln]
        if not pts:
            continue
        blocks += [f"### {p.stem} 预算-效果曲线", "",
                   "| 步数 | MSE | PSNR | SSIM | 训练损失 |", "|:---:|:---:|:---:|:---:|:---:|"]
        for ln in pts:
            m = ln["metrics"]
            # train_loss 给缺省 0：老日志里可能没有这个字段，缺省值保证列数对齐，
            # 不会因为一个字段缺失让整行的列错位。
            blocks.append(f"| {ln['step']} | {m['mse']:.6f} | {m['psnr']:.4f} | "
                          f"{m['ssim']:.4f} | {ln.get('train_loss', 0):.6f} |")
        blocks.append("")

    out.write_text("\n".join(blocks), encoding="utf-8")
    # 打印"写出了哪个文件 + 用了哪些 jsonl"：便于确认没漏掉子目录里的结果
    # （本脚本只看 --results 这一层，不递归）。
    print(json.dumps({"out": str(out), "files": [p.name for p in files]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
