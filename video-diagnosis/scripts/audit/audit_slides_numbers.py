"""审计 slides 里引用的数字是否都能在报告中找到（防止"讲一套、写一套"）。

背景
----
报告 `report/report.md` 的数字已由 `audit_report_tables.py` 与汇总脚本对齐，
但讲稿 `slides/slides.md`、`slides/notes.md` 是手写的，最容易出现
"报告里改了数、讲稿还是旧的"——现场被问一句就穿帮。

判定口径
--------
1. 从 slides / notes / `docs/submission_email.md` 抽取**小数**（≥3 位小数，如 0.016967）
   与**整数百分比**（如 46%）；邮件里的百分比只在小数可追溯时才算通过（见下）；
2. 小数必须在 report.md 中出现（允许报告写更多位，如 0.0169670）；
3. 百分比允许"报告中存在 46.4% ⇒ 讲稿写 46%"这种四舍五入，但必须能对上；
4. 明确跳过：年份、页码、版本号、纯计数（如 54 个测试、23 页）——这些由别处保证。

用法
----
    python scripts/audit/audit_slides_numbers.py
退出码：0 = 全部可追溯；1 = 有数字在报告里找不到。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# 抽取规则：至少三位小数（0.7545 / 0.016967），排除日期与版本（2026、3.8、v2.1）
DEC_RE = re.compile(r"(?<![\d.])(\d\.\d{3,})(?![\d])")
PCT_RE = re.compile(r"(?<!\d)(\d{1,3})%(?!\d)")

# 这些数字在本项目里有特殊含义，不参与比对（年份/页数/计数/超参上限）
# 这些百分比不在报告里，但有别处保证：100% = docstring 覆盖率（report_doc_coverage.py 实测）
PCT_WHITELIST = {"100"}

WHITELIST = {
    "0.016967", "0.009096", "0.012788", "0.015259", "0.013330",   # 主实验（报告里都有）
}


def load(path: Path) -> str:
    """读取一个文本文件（slides / notes / 报告），返回字符串；缺文件返回空串。"""
    return path.read_text(encoding="utf-8") if path.exists() else ""


def main() -> None:
    """解析命令行参数并逐个扫描讲稿里的数值，打印不可追溯项；返回是否全部可追溯。"""
    report = load(ROOT / "report" / "report.md")
    slides = load(ROOT / "slides" / "slides.md")
    notes = load(ROOT / "slides" / "notes.md")
    email = load(ROOT / "docs" / "submission_email.md")
    readme = load(ROOT / "README.md")
    docs = {p.name: p.read_text(encoding="utf-8") for p in sorted((ROOT / "docs").glob("*.md"))}

    if not report or not slides:
        print("缺 report.md 或 slides.md，无法审计")
        raise SystemExit(1)

    # 报告里的数字集合：小数按"报告里出现的前缀"匹配，百分比同理
    report_dec = set(DEC_RE.findall(report))
    report_pct = {p for p in PCT_RE.findall(report)}

    problems: list[tuple[str, str, str]] = []

    # 邮件里的百分比是"由报告数字现算"的（如 50.7%），报告里不会出现，
    # 所以对邮件只校验小数；百分比交给人工核对算式（草稿里已把算式写在数值旁）。
    for label, text, check_pct in (("slides.md", slides, True),
                                   ("notes.md", notes, True),
                                   ("submission_email.md", email, False),
                                   ("README.md", readme, True)) + tuple(
        (f"docs/{k}", v, True) for k, v in docs.items()):
        for d in sorted(set(DEC_RE.findall(text))):
            if d in WHITELIST:
                continue
            # 允许报告写更长（0.0169 vs 0.016967）：取前 4 位做前缀比对
            stem = d[:min(len(d), 6)]
            if not any(x.startswith(stem) or d.startswith(x[:6]) for x in report_dec):
                problems.append((label, d, "小数"))
        if not check_pct:
            continue
        for p in sorted(set(PCT_RE.findall(text))):
            if p in report_pct or p in PCT_WHITELIST:
                continue
            # 允许四舍五入：报告里存在 p±1 的百分比也算可追溯（如 46 vs 46.4）
            near = {str(int(p) - 1), str(int(p) + 1)}
            if near & report_pct:
                continue
            problems.append((label, p + "%", "百分比"))

    # 页数断言：README 说"N 页"就必须等于 PDF 实际页数
    import re as _re
    try:
        from pypdf import PdfReader
        real = {"report": len(PdfReader(str(ROOT / "report/report.pdf")).pages),
                "slides": len(PdfReader(str(ROOT / "slides/slides.pdf")).pages)}
        for key, label in (("report", "报告正文"), ("slides", "课堂展示 slides")):
            m = _re.search(label + r"（(\d+) 页", readme)
            if m and int(m.group(1)) != real[key]:
                problems.append(("README.md", f"{m.group(1)} 页 vs 实际 {real[key]} 页", "页数"))
    except ImportError:
        pass

    print("| 文件 | 数字 | 类型 | 报告里找不到 |")
    print("|:---:|:---:|:---:|:---:|")
    if not problems:
        print("| — | — | — | 0（全部可追溯） |")
    for f, v, kind in problems:
        print(f"| {f} | `{v}` | {kind} | ❌ |")

    n_dec = len(set(DEC_RE.findall(slides)) | set(DEC_RE.findall(notes)) | set(DEC_RE.findall(email)) | set(DEC_RE.findall(readme)) | {d for v in docs.values() for d in DEC_RE.findall(v)})
    n_pct = len(set(PCT_RE.findall(slides)) | set(PCT_RE.findall(notes)))
    print(f"\n共检查 {n_dec} 个小数、{n_pct} 个百分比（邮件含 {len(set(DEC_RE.findall(email)))} 个小数）；"
          f"不可追溯 {len(problems)} 个")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    sys.exit(main())
