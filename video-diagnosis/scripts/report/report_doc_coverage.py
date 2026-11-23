"""统计项目代码的注释/文档字符串覆盖率（只读，不修改任何文件）。

为什么要这个脚本
----------------
"加了详细注释"是个主观说法。答辩/验收时更该给出可核对的数字：
每个文件里有多少函数/类带 docstring、多少行是注释。
本脚本输出 Markdown 表格，可直接贴进文档或 PROJECT_GUIDE.md。

口径（都在代码里写死，避免事后争论）
------------------------------------
- **docstring 覆盖率** = 带 docstring 的 def/class 数 ÷ 全部 def/class 数
  （模块级 docstring 单独统计，不计入分母）；
- **注释行占比** = 纯注释行 ÷ 总行数（不含空行，避免被空行稀释）；
- 只统计 `.py`，跳过 `__pycache__`、`.venv`、`results/`、`dist/`。

用法：
    python scripts/report/report_doc_coverage.py
    python scripts/report/report_doc_coverage.py --json     # 机器可读
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKIP_DIRS = {"__pycache__", ".venv", ".git", "results", "dist", "legacy_fp16"}


def iter_py(root: Path):
    """遍历仓库内的 Python 文件（跳过数据/产物目录）。"""
    for p in root.rglob("*.py"):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        yield p


def analyze(path: Path) -> dict:
    """分析单个文件：docstring 覆盖、注释行、总行数。"""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    defs = [(n, ast.get_docstring(n) is not None)
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    n_defs = len(defs)
    n_doc = sum(1 for _, has in defs if has)

    # 用 tokenize 数注释行：只认真正的 COMMENT token，不会被字符串里的 '#' 骗到
    comment_lines = set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                comment_lines.add(tok.start[0])
    except tokenize.TokenError:
        pass

    total_lines = len(src.splitlines())
    nonblank = sum(1 for ln in src.splitlines() if ln.strip())

    return {
        "file": str(path.relative_to(ROOT)).replace("\\", "/"),
        "defs": n_defs,
        "docs": n_doc,
        "doc_ratio": (n_doc / n_defs) if n_defs else 1.0,
        "comment_lines": len(comment_lines),
        "comment_ratio": (len(comment_lines) / nonblank) if nonblank else 0.0,
        "loc": total_lines,
        "module_doc": ast.get_docstring(tree) is not None,
    }


def main() -> None:
    """扫描仓库并输出覆盖率表（或 JSON）。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--min-ratio", type=float, default=0.0,
                    help="只列出 docstring 覆盖率低于该值的文件")
    args = ap.parse_args()

    rows = [analyze(p) for p in sorted(iter_py(ROOT))]
    rows.sort(key=lambda r: (r["doc_ratio"], r["file"]))

    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return

    # ---- Markdown 表格（表格内容统一左对齐：文件名很长，居中会难读）----
    print("| 文件 | def/class | 有 docstring | 覆盖率 | 注释行 | 注释占比 | 模块 docstring |")
    print("|:---|---:|---:|---:|---:|---:|:---:|")
    shown = 0
    for r in rows:
        if r["doc_ratio"] < args.min_ratio:
            continue
        shown += 1
        print(f"| `{r['file']}` | {r['defs']} | {r['docs']} | "
              f"{r['doc_ratio'] * 100:.0f}% | {r['comment_lines']} | "
              f"{r['comment_ratio'] * 100:.1f}% | {'✅' if r['module_doc'] else '❌'} |")

    n = len(rows)
    avg_doc = sum(r["doc_ratio"] for r in rows) / n if n else 0
    avg_cmt = sum(r["comment_ratio"] for r in rows) / n if n else 0
    full = sum(1 for r in rows if r["doc_ratio"] >= 0.999)
    print(f"\n合计 {n} 个 Python 文件（列出 {shown} 个）；"
          f"docstring 全覆盖文件 {full}/{n}；平均 docstring 覆盖率 {avg_doc * 100:.1f}%；"
          f"平均注释行占比 {avg_cmt * 100:.1f}%")


if __name__ == "__main__":
    sys.exit(main())
