"""检查文档里写的命令行参数是否真实存在（防"文档教了一个不存在的用法"）。

背景（2026-11-11 教训）：`docs/` 与 `README.md` 里教读者用 `verify_submission.py --no-zip-run`，
但脚本里那行 `argparse.ArgumentParser(add_help=False).parse_args()` 会在任何额外参数下先报错退出，
导致这个开关从写下来就没生效过。这类问题读者一敲就卡住，而且看起来像"环境坏了"。

做法：
1. 扫文档，抓 `python <脚本> <参数...>` 形态的命令（含多行续行的反斜杠）；
2. 对每个 `-x` / `--long` 参数，回到脚本源码里找它是怎么被接受的：
   - argparse：`add_argument("--long", ...)` / `add_argument("-n", ...)`
   - 手工：`"--long" in sys.argv` / `"-n" in argv`
3. 找不到就算失效参数，按文档 + 参数列出。

已知不查：位置参数（`--stage all` 里的 `all` 由脚本自己校验）、`python -m` 形态。
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC_GLOBS = ["*.md", "docs/*.md", "slides/*.md", "report/*.md"]

# python scripts/xxx.py --flag ...（允许行尾反斜杠续行）
CMD_RE = re.compile(r"python\s+((?:[\w./-]+/)?[\w.-]+\.py)((?:[^\n\\]|\\\n)*)")
FLAG_RE = re.compile(r"(?<!\S)(--?[A-Za-z][\w-]*)")


def doc_files() -> list[Path]:
    """收集要检查的文档。"""
    files: list[Path] = []
    for g in DOC_GLOBS:
        files.extend(sorted(ROOT.glob(g)))
    return [f for f in files if f.is_file()]


def source_flags(script: Path) -> set[str]:
    """从脚本源码里收集它接受的参数名。"""
    if not script.exists():
        return set()
    text = script.read_text(encoding="utf-8")
    flags = set(re.findall(r'["\'](-{1,2}[A-Za-z][\w-]*)["\']', text))
    return flags


def main() -> int:
    """逐个文档解析命令行并核对参数是否存在，打印失效项；有失效返回 1。"""
    bad: list[tuple[str, str, str]] = []
    checked = 0
    for doc in doc_files():
        text = doc.read_text(encoding="utf-8")
        for m in CMD_RE.finditer(text):
            raw_script, args = m.group(1), m.group(2)
            script = ROOT / raw_script
            flags = FLAG_RE.findall(args)
            if not flags:
                continue
            known = source_flags(script)
            for flag in flags:
                checked += 1
                if not script.exists():
                    bad.append((doc.name, raw_script, "脚本不存在"))
                elif flag not in known:
                    bad.append((doc.name, f"{raw_script} {flag}", "参数未在源码中出现"))
                    break

    print("| 文档 | 命令片段 | 问题 |")
    print("|:---:|:---:|:---:|")
    if not bad:
        print("| — | — | — |")
    for doc, cmd, why in bad:
        print(f"| {doc} | `{cmd}` | ❌ {why} |")
    print(f"\n共检查 {checked} 个参数引用，失效 {len(bad)} 处")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
