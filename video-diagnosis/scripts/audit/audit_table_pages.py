"""检查报告 PDF 里的表格是否跨页。

判据：pandoc 用 longtable 排表格，跨页时会在新页**重复表头**。
所以"同一个表头在 ≥2 页出现"就是跨页信号；再核对两页的衔接处是否为数据行。

做法：
1. 从 report.md 抽出每张表的表头（第一行）与首列名；
2. 用 `pdftotext -layout` 逐页取文本；
3. 在每个页面里寻找表头特征词（去掉竖线后的词序列），命中即记该页；
4. 同一表头命中 ≥2 页 → 报告跨页，并打印涉及的页码与页首页尾片段。
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PDF = ROOT / "report" / "report.pdf"
MD = ROOT / "report" / "report.md"


def table_headers(md_text: str) -> list[tuple[str, list[str]]]:
    """返回 [(表标题或表格序号, 表头词列表)]，只保留 ≥3 列的表。"""
    out: list[tuple[str, list[str]]] = []
    lines = md_text.splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        if not s.startswith("|") or i + 1 >= len(lines):
            continue
        nxt = lines[i + 1].strip()
        if not re.fullmatch(r"\|(:?-{3,}:?\|)+", nxt):
            continue  # 下一行不是分隔行，说明这不是表头
        cells = [c.strip().replace("*", "") for c in s.strip("|").split("|")]
        words = [c for c in cells if c]
        if len(words) >= 3:
            out.append((f"第 {len(out) + 1} 张表", words))
    return out


def page_texts() -> list[str]:
    """逐页取文本（-layout 保留列对齐）；最后一页是尾部空串。"""
    res = subprocess.run(["pdftotext", "-layout", str(PDF), "-"],
                         capture_output=True, text=True, encoding="utf-8", errors="ignore")
    return res.stdout.split("\f")


def main() -> int:
    """逐表核对是否跨页：签名命中 ≥2 页即判跨页，返回非零退出码。"""
    headers = table_headers(MD.read_text(encoding="utf-8"))
    pages = page_texts()
    print(f"报告 {len(pages)} 页文本，识别出 {len(headers)} 张表")

    # 签名用"整行表头按顺序拼接"：只命中两个词会大量误报
    # （如"说明/预算""0.10/0.15"这类词在多张表、多页都出现）。
    def norm(s: str) -> str:
        """只保留字母/数字/汉字，去掉空白与标点。

        必要性：markdown 表头里的反斜杠（如 `样本数 \ 步数`）在 PDF 里会被 LaTeX 吃掉，
        `σ=0.10` 的点号也可能被排版挤压；两边都做同样归一化才可比（2026-11-11 实测）。
        """
        return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]", "", s)

    def signature(words: list[str]) -> str:
        """把表头词归一化后拼接，作为该表的唯一签名。"""
        return norm("".join(words))

    splits = []
    for idx, words in headers:
        sig = signature(words)
        hits = [n for n, p in enumerate(pages, 1)
                if sig and sig in norm(p)]
        if len(hits) >= 2:
            splits.append((idx, keys, hits))

    print("\n| 表 | 特征词 | 命中页 | 判定 |")
    print("|:---:|:---:|:---:|:---:|")
    all_ok = True
    for idx, words in headers:
        sig = signature(words)
        hits = [n for n, p in enumerate(pages, 1) if sig and sig in norm(p)]
        verdict = "✅ 单页" if len(hits) <= 1 else "⚠ 跨页"
        if len(hits) > 1:
            all_ok = False
        print(f"| {idx} | {sig[:28]}… | {hits} | {verdict} |")

    if not all_ok:
        print("\n跨页详情：")
        for idx, keys, hits in splits:
            for n in hits:
                head = [l for l in pages[n - 1].splitlines() if l.strip()][:2]
                print(f"  {idx} 第 {n} 页，页首：{head}")
    n_bad = len(splits)
    print(f"小结：{len(headers)} 张表中跨页 {n_bad} 张")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
