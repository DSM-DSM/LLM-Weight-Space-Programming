"""检查报告 PDF 的孤行/寡行（widow / orphan）。

定义（排印惯例）：
- **孤行**：一页的最上面只有某段落的**最后一行**（段落主体在上一页）；
- **寡行**：一页的最下面只有某段落的**第一行**（段落主体在下一页）。

判定方式（不依赖 LaTeX 内部信息）：
1. `pdftotext -layout` 逐页取行；
2. 行末出现句末标点（。；！？"”）视为段落结束，否则视为段落继续；
3. 跨页处若"上一页末行不是段尾"，说明段落跨页：
   - 若下一页开头该段落只剩 **1 行** → 孤行；
   - 若上一页末行**独占一行且是段首**（上一行是段尾）而段落延续到下一页 → 寡行。

已知局限：PDF 里拿不到行首缩进，所以"段首行"只能靠上一行是否段尾来推断；
如果不确定就输出候选交人工判断，不自动判失败。
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "report" / "report.pdf"

SENT_END = "。；！？：”）」』…"          # 这些收尾视为段落结束
SKIP_PREFIX = ("图", "表", "Figure", "Table", "---")   # 图注/表格行不参与


def page_lines() -> list[list[str]]:
    """逐页返回非空行列表。"""
    res = subprocess.run(["pdftotext", "-layout", str(PDF), "-"],
                         capture_output=True, text=True, encoding="utf-8", errors="ignore")
    pages = []
    for chunk in res.stdout.split("\f"):
        lines = [l.rstrip() for l in chunk.splitlines() if l.strip()]
        if lines:
            pages.append(lines)
    return pages


def prose_flags(lines: list[str]) -> list[bool]:
    """给每行打"是否正文"标记；图注/表格的**续行**也要排除。

    必要性：图注常常折成两三行，只有第一行以"图/Figure"开头，续行看起来像正文，
    会被误判成孤行/寡行（2026-11-11 实测：第 2 页末"…可离线重放"就是图注续行）。
    """
    flags: list[bool] = []
    in_caption = False
    for line in lines:
        s = line.strip()
        if not s or re.fullmatch(r"\d+", s) or re.fullmatch(r"[-=_| ]+", s):
            flags.append(False)
            in_caption = False
            continue
        # 表格数据行：数字与空白占绝大多数（如 "0.015413  0.016840  0.016970"）
        # 列对齐的行：出现 ≥2 处"两个以上空格"的间隔，通常是表格行而非正文
        if len(re.findall(r"\s{2,}", s)) >= 2 or re.search(r"\s{6,}", s):
            flags.append(False)
            continue
        # 极短行（≤4 字）多半是表格单元格换行后的碎片（如"替换"），不是正文
        if len(s) <= 4:
            flags.append(False)
            continue
        dense = "".join(ch for ch in s if not ch.isspace())
        if dense and (sum(ch.isdigit() or ch in ".+-±%" for ch in dense) / len(dense)) >= 0.4:
            flags.append(False)
            continue
        if s.startswith(SKIP_PREFIX):
            in_caption = True          # 图注/表题开始
            flags.append(False)
            continue
        if in_caption:
            flags.append(False)        # 图注续行
            if s.endswith(("。", "！", "？")):
                in_caption = False
            continue
        flags.append(True)
    return flags


def ends_sentence(line: str) -> bool:
    """行末是否句末标点（判断段落是否在此结束）。"""
    return bool(line.strip()) and line.strip()[-1] in SENT_END


def main() -> int:
    """逐页检测孤行/寡行，打印候选表；本脚本只报候选，不自动判失败。"""
    pages = page_lines()
    print(f"报告 {len(pages)} 页")

    orphans, widows = [], []
    for i in range(len(pages) - 1):
        cur, nxt = pages[i], pages[i + 1]
        cur_prose = [l for l, ok in zip(cur, prose_flags(cur)) if ok]
        nxt_prose = [l for l, ok in zip(nxt, prose_flags(nxt)) if ok]
        if not cur_prose or not nxt_prose:
            continue

        last, first = cur_prose[-1], nxt_prose[0]
        # 段落是否跨页：上一页末行没有句末标点
        if not ends_sentence(last):
            # 数一数下一页里这段还剩几行
            n = 0
            for line in nxt_prose:
                n += 1
                if ends_sentence(line):
                    break
            if n == 1:
                orphans.append((i + 1, i + 2, last[-40:], first[:60]))

        # 寡行：上一页末行独占段首（上一行是段尾），且下一行在新页
        if len(cur_prose) >= 2 and ends_sentence(cur_prose[-2]) and not ends_sentence(last):
            # 若下一页首行是该段的中段（不是段尾行）→ 上一页末行是段首单独一行
            if not ends_sentence(nxt_prose[0]):
                widows.append((i + 1, i + 2, last[:60]))

    print("\n| 类型 | 跨页 | 位置 | 片段 |")
    print("|:---:|:---:|:---:|:---|")
    for p1, p2, tail, head in orphans:
        print(f"| 孤行（页首仅 1 行段尾） | {p1}→{p2} | 第 {p2} 页首行 | 上页末：…{tail} / 本页：{head} |")
    for p1, p2, last in widows:
        print(f"| 寡行（页底仅 1 行段首） | {p1}→{p2} | 第 {p1} 页末行 | {last} |")

    if not orphans and not widows:
        print("| — | — | — | 未发现 |")
    print(f"\n孤行 {len(orphans)} 处、寡行 {len(widows)} 处（候选，需人工确认）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
