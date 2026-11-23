"""依赖审计：把仓库里所有 import 与 requirements.txt 对账。

回答两个问题：
1. 别人只装 `requirements.txt` 能不能跑？（缺依赖会让"教室机器"直接崩）
2. requirements.txt 里有没有用不到的包？（多余依赖会拖慢安装、增加失败面）

做法：静态解析 AST 取 import，用 `sys.stdlib_module_names` 去掉标准库，
去掉仓库自己的包（neurosurg/tests/scripts 互相引用），剩下的第三方模块必须能在
requirements.txt 里找到对应发行名（通过一张"模块名 → 发行名"的映射，如 PIL→pillow）。

用法::

    python scripts/audit/audit_requirements.py
    python scripts/audit/audit_requirements.py --strict   # 有缺失即非零退出
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQ = ROOT / "requirements.txt"

# import 名与 PyPI 发行名不一致的常见项；没列到的默认同名。
MODULE_TO_DIST = {
    "PIL": "pillow",
    "yaml": "pyyaml",
    "cv2": "opencv-python",
    "sklearn": "scikit-learn",
    "skimage": "scikit-image",
}

# 仓库内部的顶层包（不应当作第三方依赖）
LOCAL = {"neurosurg", "tests", "scripts", "configs"}


def collect_imports() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """返回 (硬依赖, 惰性依赖)，都是 {模块名: {引用它的文件}}。

    判据：模块级 import 是硬依赖（不装就 ImportError）；写在函数/类方法内部的
    是惰性依赖（只有走到那条分支才需要），例如 `lpips` 只在调用 LPIPS 时才导入。
    """
    hard: dict[str, set[str]] = {}
    lazy: dict[str, set[str]] = {}
    for f in sorted(ROOT.rglob("*.py")):
        if any(part in {".git", "__pycache__", "dist"} for part in f.parts):
            continue
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        # 先收集"函数内部"的 import 行号，后面据此把 import 归类为惰性
        nested_lines: set[int] = set()
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for sub in ast.walk(fn):
                    if isinstance(sub, (ast.Import, ast.ImportFrom)):
                        nested_lines.add(sub.lineno)
        for node in ast.walk(tree):
            # ast.walk 也会给出 Module / Load 这类没有行号的节点，必须先筛掉，
            # 否则 node.lineno 直接 AttributeError（2026-11-11 踩过）。
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            bucket = lazy if node.lineno in nested_lines else hard
            for n in names:
                if n in LOCAL or n in sys.stdlib_module_names or n.startswith("_"):
                    continue
                bucket.setdefault(n, set()).add(f.relative_to(ROOT).as_posix())
    return hard, lazy


def parse_requirements() -> dict[str, str]:
    """读 requirements.txt，返回 {发行名小写: 原始行}。"""
    out: dict[str, str] = {}
    if not REQ.exists():
        return out
    for line in REQ.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        name = re.split(r"[<>=!~\[; ]", s)[0].strip().lower()
        if name:
            out[name] = s
    return out


def main() -> int:
    """解析参数、打印依赖对照表；--strict 且有缺失时返回 1。"""
    ap = argparse.ArgumentParser(description="依赖审计")
    ap.add_argument("--strict", action="store_true", help="有缺失依赖时非零退出")
    args = ap.parse_args()

    imports, lazy_imports = collect_imports()
    reqs = parse_requirements()

    missing: list[tuple[str, str]] = []
    print("| 模块 | 需要的发行名 | requirements 里有 | 引用处（前 2 个） |")
    print("|:---:|:---:|:---:|:---|")
    for mod in sorted(imports):
        dist = MODULE_TO_DIST.get(mod, mod).lower()
        have = dist in reqs
        where = ", ".join(sorted(imports[mod])[:2])
        print(f"| {mod} | {dist} | {'✅' if have else '❌'} | {where} |")
        if not have:
            missing.append((mod, dist))

    if lazy_imports:
        print("\n惰性导入（函数内部才用到，可不装）："
              + "、".join(sorted(lazy_imports)))
    # 惰性导入也算"用到了"：它们只是不必装，不是没用。
    used_dists = {MODULE_TO_DIST.get(m, m).lower()
                  for m in list(imports) + list(lazy_imports)}
    unused = [d for d in reqs if d not in used_dists]

    print()
    if missing:
        print("缺依赖（装 requirements 后会 ImportError）：")
        for mod, dist in missing:
            print(f"  - import {mod} 需要发行包 {dist}")
    else:
        print("依赖清单覆盖了全部第三方 import。")
    if unused:
        print("requirements 里可能有未用到的包：" + "、".join(sorted(unused)))

    if missing and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
