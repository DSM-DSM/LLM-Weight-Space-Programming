"""一条命令跑完全部数字/版面/文档闸，输出一张汇总表。

设计意图：提交当天不需要记九个脚本名，也不容易漏跑其中一道——
`audit_all.py` 依次调用它们，最后给一张"闸 / 结果 / 关键信息"表，
退出码取"任一失败"（0 全过，1 有失败）。

不包含 `verify_submission.py`：那项最慢（要解压提交包、跑测试与冒烟），
单独跑更容易看清进度，也便于 `--no-zip-run` 快速模式。

用法::

    python scripts/audit/audit_all.py
    python scripts/audit/audit_all.py --quiet    # 只打印汇总表，不逐闸回显
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# (显示名, 脚本, 额外参数, 判定"关键信息"用的关键词)
GATES: list[tuple[str, str, list[str]]] = [
    ("报告表格三列", "audit/audit_report_tables.py", []),
    ("报告正文小数", "audit/audit_report_prose.py", []),
    ("跨文档事实", "audit/audit_cross_documents.py", []),
    ("讲稿小数", "audit/audit_slides_numbers.py", []),
    ("表格跨页", "audit/audit_table_pages.py", []),
    ("孤行寡行", "audit/audit_widows.py", []),
    ("文档路径", "audit/audit_doc_links.py", []),
    ("文档参数", "audit/audit_doc_flags.py", []),
    ("章节引用", "audit/audit_cross_refs.py", []),
    ("依赖清单", "audit/audit_requirements.py", ["--strict"]),
    ("表格重算", "audit/audit_raw_tables.py", []),
    ("PDF 元数据", "report/build_pdfs.py", ["--check"]),
]


def tail_line(text: str) -> str:
    """取输出里最后一行非空文本，作为该闸的关键信息。

    注意要把竖线替换掉：有些闸的最后一行本身是 Markdown 表格行，
    直接塞进汇总表会把列切乱（2026-11-11 实测）。
    """
    for line in reversed(text.splitlines()):
        s = line.strip()
        if not s:
            continue
        s = s.replace("|", "／")
        return s[:70]
    return "（无输出）"


def run_gate(script: str, args: list[str], quiet: bool) -> tuple[int, str]:
    """跑一个闸，返回 (退出码, 关键信息)。"""
    path = ROOT / "scripts" / script
    if not path.exists():
        return 127, "脚本不存在"
    proc = subprocess.run([sys.executable, str(path)] + args, cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if not quiet:
        print(f"--- {script} {' '.join(args)} ---")
        print((proc.stdout or "").rstrip())
        if proc.returncode:
            print((proc.stderr or "").rstrip()[:400])
    return proc.returncode, tail_line(proc.stdout or proc.stderr or "")


def main() -> int:
    """逐闸执行并汇总；任一道非零退出则整体非零。"""
    ap = argparse.ArgumentParser(description="跑完全部数字/版面/文档闸")
    ap.add_argument("--quiet", action="store_true", help="只打印汇总表")
    args = ap.parse_args()

    rows: list[tuple[str, str, str]] = []
    failed = 0
    for name, script, extra in GATES:
        code, detail = run_gate(script, extra, args.quiet)
        ok = code == 0
        failed += 0 if ok else 1
        rows.append((name, "✅" if ok else "❌", detail))

    print("\n| 闸 | 结果 | 关键信息 |")
    print("|:---:|:---:|:---|")
    for name, mark, detail in rows:
        print(f"| {name} | {mark} | {detail} |")
    print(f"\n共 {len(rows)} 道闸，通过 {len(rows) - failed} 道，失败 {failed} 道")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
