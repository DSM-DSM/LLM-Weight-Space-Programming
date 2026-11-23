"""检查报告里的章节交叉引用是否指向真实存在的小节。

背景（2026-11-11 发现）：§2 写着"（见 6.6）"，但 §6 只有 (1)–(6) 六段、**没有 6.6 小节**——
读者按图索骥会跳空。这类错误不会让数字审计失败，却直接影响可读性。

做法：
1. 从 report.md 收集所有标题编号（`## 5 结果`、`### 5.4b 二维扫描` → 5、5.4b）；
2. 从正文里抓引用：`见 6.6`、`§5.4b`、`（见 5.5）` 等形态；
3. 引用的编号若在标题集合里找不到，判为悬空引用。
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report" / "report.md"

HEADING = re.compile(r"^#{2,4}\s+(\d+(?:\.\d+[a-z]?)*)\s")
REF = re.compile(r"(?:见|参见|see)\s*§?\s*(\d+(?:\.\d+[a-z]?)*)|§\s*(\d+(?:\.\d+[a-z]?)*)")


def main() -> int:
    """收集标题编号与引用编号，打印悬空引用；有悬空返回 1。"""
    text = REPORT.read_text(encoding="utf-8")
    headings: set[str] = set()
    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            headings.add(m.group(1))

    # 正文（去掉标题行本身）里的引用
    refs: dict[str, int] = {}
    for i, line in enumerate(text.splitlines(), 1):
        if HEADING.match(line):
            continue
        for m in REF.finditer(line):
            num = m.group(1) or m.group(2)
            if num:
                refs.setdefault(num, i)

    # 引用到"主节"（如 §5）时，只要存在以其为前缀的标题即可
    bad = []
    for num, line in sorted(refs.items()):
        if num in headings:
            continue
        if any(h.startswith(num + ".") for h in headings):
            continue
        bad.append((num, line))

    print(f"报告标题编号 {len(headings)} 个；正文引用 {len(refs)} 处")
    print("\n| 引用编号 | 所在行 | 判定 |")
    print("|:---:|:---:|:---:|")
    for num, line in bad:
        print(f"| {num} | {line} | ❌ 无对应小节 |")
    if not bad:
        print("| — | — | ✅ 全部有对应小节 |")
    print(f"\n悬空引用 {len(bad)} 处")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
