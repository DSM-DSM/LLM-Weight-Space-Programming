"""校验"只改注释"：对比 git HEAD 版与工作区的 AST（去掉 docstring 后必须一致）。

用途
----
给代码补中文注释时，最大的风险是**顺手改坏了逻辑**（本项目真的发生过：
一次"只加注释"把两个字段合并成一个，导致下游读不到值）。
本脚本用语法树做等价判定：注释与 docstring 都不进 AST，所以
"AST 完全一致" 等价于 "一行可执行代码都没变"。

用法
----
    python scripts/audit/check_comment_only_change.py                 # 校验默认清单
    python scripts/audit/check_comment_only_change.py a.py b.py       # 校验指定文件
    python scripts/audit/check_comment_only_change.py --all           # 校验全部 .py

退出码：0 = 全部一致；1 = 有不一致或语法错误。
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# 默认清单：本项目逐个补过注释的核心文件
DEFAULT_FILES = [
    "neurosurg/models/minisimvp.py",
    "neurosurg/schema.py",
    "neurosurg/ops/registry.py",
    "neurosurg/ops/surgery.py",
    "neurosurg/ops/prune.py",
    "neurosurg/ops/lowrank.py",
    "neurosurg/ops/reset.py",
    "neurosurg/ops/rescale.py",
    "neurosurg/ops/unfreeze.py",
    "neurosurg/diagnostics.py",
    "neurosurg/train.py",
    "neurosurg/env.py",
    "neurosurg/eval/metrics.py",
    "neurosurg/doctor/deepseek_doctor.py",
    "neurosurg/doctor/rule_doctor.py",
    "neurosurg/doctor/random_doctor.py",
    "scripts/run_surgery_loop.py",
    "scripts/train/run_full_finetune.py",
]

SKIP_DIRS = {"__pycache__", ".venv", ".git", "results", "dist", "legacy_fp16"}


def strip_docstrings(tree: ast.AST) -> ast.AST:
    """把模块/函数/类开头的字符串表达式（docstring）从语法树里摘掉。"""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]
    return tree


def dump(src: str) -> str:
    """把源码变成"只含可执行结构"的字符串（不含位置、不含注释）。"""
    return ast.dump(strip_docstrings(ast.parse(src)), include_attributes=False)


def head_version(path: str) -> str | None:
    """取 git HEAD 版本；文件是新增（HEAD 里没有）时返回 None。"""
    r = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8")
    return r.stdout if r.returncode == 0 else None


def all_py() -> list[str]:
    """仓库内全部 .py（跳过数据与产物目录）。"""
    return sorted(
        str(p.relative_to(ROOT)).replace("\\", "/")
        for p in ROOT.rglob("*.py")
        if not any(part in SKIP_DIRS for part in p.parts)
    )


def main() -> int:
    """按参数选择要校验的文件，逐个对比 HEAD 与工作区的 AST。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="要校验的文件（相对仓库根）")
    ap.add_argument("--all", action="store_true", help="校验全部 .py")
    args = ap.parse_args()

    files = all_py() if args.all else (args.files or DEFAULT_FILES)
    bad = 0
    skipped = 0

    for f in files:
        old = head_version(f)
        new = (ROOT / f).read_text(encoding="utf-8")
        if old is None:
            print(f"新增文件（无 HEAD 版本，跳过）  {f}")
            skipped += 1
            continue
        try:
            same = dump(old) == dump(new)
        except SyntaxError as e:
            print(f"语法错误 ❌  {f}: {e}")
            bad += 1
            continue
        print(f"{'一致 ✅' if same else '不一致 ❌'}  {f}")
        if not same:
            bad += 1

    print(f"\n不一致文件数：{bad}（跳过新增 {skipped}）")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
