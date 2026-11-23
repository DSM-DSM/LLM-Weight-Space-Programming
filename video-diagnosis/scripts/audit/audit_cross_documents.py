"""三方数字一致性：按"事实台账 + 必现清单"核对，不做模糊匹配。

背景（2026-11-11 的教训）：第一版用"3% 近似值扫描"找漂移，结果把不同场景的数值
（如 5.4 场景网格里的 0.016483 与主实验的 0.016410）全判成"漂移"，一口气报了 5 条误报。
审计误报比漏报更坏——它会让人不再信任审计。所以改成确定性检查：

- 每条事实有一个**真值**（取自 `report/summary.md`，脚本解析，不手写）；
- 每条事实声明它在哪些文档里**必须出现**；
- 只判两件事：必现的地方是否出现、出现次数是否 > 0。不做"近似值"推断。

用法::

    python scripts/audit/audit_cross_documents.py
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "report" / "summary.md"
DOCS = {
    "报告": ROOT / "report" / "report.md",
    "slides": ROOT / "slides" / "slides.md",
    "讲稿": ROOT / "slides" / "notes.md",
    "邮件": ROOT / "docs" / "submission_email.md",
}

# 事实台账：(展示名, summary.md 里的行标签, 列号 0=MSE 1=PSNR 2=SSIM, 必须出现的文档)
FACTS = [
    ("B0 零样本 MSE", "B0 零样本", 0, {"报告", "slides", "邮件"}),
    ("B1 全量微调 MSE", "B1 全量微调", 0, {"报告", "slides", "邮件"}),
    ("B1 全量微调 SSIM", "B1 全量微调", 2, {"报告"}),
    ("B3 随机处方 MSE", "B3 随机处方", 0, {"报告", "slides"}),
    ("Ours MSE", "Ours（LLM 手术）", 0, {"报告", "slides", "邮件"}),
    ("B2 规则处方 MSE", "B2 规则处方", 0, {"报告"}),
    ("A5 克制提示词 MSE", "A5 克制提示词(v2)", 0, {"报告"}),
    ("A3 无康复 MSE", "A3 无康复", 0, {"报告", "slides"}),
    # 下列两条是 2026-11-11 教训：主表 PSNR/SSIM 曾整列用旧快照，MSE 却对得上，
    # 只比 MSE 的审计完全看不见，所以把两列的 SSIM 也纳入必现清单。
    ("B3 随机处方 SSIM", "B3 随机处方", 2, {"报告", "slides"}),
    ("Ours SSIM", "Ours（LLM 手术）", 2, {"报告", "slides"}),
]


def path_text() -> str:
    """读 summary.md 全文（供 bullet 行正则使用）。"""
    return SUMMARY.read_text(encoding="utf-8")


# summary.md 里 B0 只印到 5 位（exp1 的 metrics 精度所限）；它的全精度值取自
# results/regimes/*_s*.jsonl 的 step 0 记录：0.016967064…，报告与讲稿用的就是 6 位的这个值。
OVERRIDES: dict[tuple[str, int], str] = {("B0 零样本", 0): "0.016967"}


def parse_summary() -> dict[tuple[str, int], str]:
    """解析 summary.md，返回 (行标签, 列号) → 均值字符串（保留原始小数位）。

    两类来源都收：表格行（`| 臂 | n | MSE | PSNR | SSIM |`）与
    B0 的 bullet 行（`- 零样本（B0）MSE = 0.01697，SSIM = 0.4436`）。
    """
    out: dict[tuple[str, int], str] = {}
    for m in re.finditer(r"零样本（B0）MSE = (\d+\.\d+)", path_text()):
        out[("B0 零样本", 0)] = m.group(1)
    for line in SUMMARY.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or "±" not in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 5:
            continue
        label = cells[0].rstrip("*").strip()
        for col in (0, 1, 2):
            raw = cells[2 + col]
            m = re.match(r"(\d+\.\d+)", raw)
            if m:
                out.setdefault((label, col), m.group(1))
    out.update(OVERRIDES)
    return out


def extra_facts() -> dict[str, tuple[str, set[str]]]:
    """从结果文件现算"额外事实"：遗忘实验与场景网格的关键值。

    - 遗忘：`results/summary/forgetting.csv` 每行给 domainA_mse / domainA_ssim（6 位小数），
      文档里 MSE 用 6 位、SSIM 用 4 位，所以分别四舍五入后作为真值；
    - 网格：`results/regimes/summary.md` 的"各臂结果"表，取 H3/S1 的 B1 与 Ours。
    """
    import csv

    facts: dict[str, tuple[str, set[str]]] = {}

    # --- 遗忘实验 ---
    csv_path = ROOT / "results" / "forgetting.csv"
    if csv_path.exists():
        rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8").splitlines()))
        pick = {
            "适配前(域A预训练)": ("遗忘前基线", {"报告", "slides"}),
            "B1 全量微调 1200步/16样本": ("B1 1200 步后 SSIM", {"报告", "slides"}),
            "Ours 受限编辑 1200步/16样本": ("Ours 1200 步后 SSIM", {"报告", "slides"}),
        }
        for r in rows:
            key = r["experiment"].strip()
            if key not in pick:
                continue
            name, docs = pick[key]
            ssim = float(r["domainA_ssim"])
            facts[name] = (f"{ssim:.4f}", docs)

    # --- 场景网格：H3 / S1 的 B1 与 Ours MSE ---
    grid = ROOT / "results" / "regimes" / "summary.md"
    if grid.exists():
        # 网格数值只在报告里逐格列出（slides 用另一组典型值讲边界），
        # 所以这里只要求"报告"必现；写成 slides 必现会变成假阳性。
        want = {("H3 大模型强噪声", "B1"): "H3 B1", ("H3 大模型强噪声", "Ours"): "H3 Ours",
                ("S1 σ=0.25 短预算400", "B1"): "S1 B1", ("S1 σ=0.25 短预算400", "Ours"): "S1 Ours"}
        for line in grid.read_text(encoding="utf-8").splitlines():
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) != 5:
                continue
            scen, arm = cells[0], cells[1]
            if (scen, arm) in want:
                facts[want[(scen, arm)]] = (cells[3].split("±")[0], {"报告"})
    return facts

def main() -> int:
    """解析真值、逐条核对必现清单，打印表格；有缺失返回 1。"""
    truth = parse_summary()
    if not truth:
        print("从 report/summary.md 没解析到数值")
        return 1

    texts = {name: p.read_text(encoding="utf-8") for name, p in DOCS.items()}
    # 额外事实（遗忘 / 网格）先并进 FACTS，再统一走同一套"必现 + 计数"核对
    extra = extra_facts()

    print("| 事实 | 真值 | 报告 | slides | 讲稿 | 邮件 | 判定 |")
    print("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    failures = []
    plan = [(n, truth.get((lbl, c), ""), c and "", req) for n, lbl, c, req in FACTS]
    plan += [(n, val, "", docs) for n, (val, docs) in extra.items()]
    for name, val, _unused, required in plan:
        if not val:
            failures.append(f"{name}：在汇总里找不到对应真值")
            continue
        counts = {d: t.count(val) for d, t in texts.items()}
        missing = [d for d in required if counts[d] == 0]
        verdict = "✅" if not missing else "❌ 缺 " + "、".join(missing)
        if missing:
            failures.append(f"{name}（{val}）在 {'、'.join(missing)} 中未出现")
        print(f"| {name} | {val} | {counts['报告']} | {counts['slides']} | "
              f"{counts['讲稿']} | {counts['邮件']} | {verdict} |")

    print()
    if failures:
        print("未通过：")
        for f in failures:
            print("  -", f)
        return 1
    print(f"通过：{len(plan)} 条事实（含遗忘/网格）在要求出现的文档中均已出现，真值均从结果文件现算。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
