"""检查文档里的路径引用是否真实存在（防"文档写了个不存在的文件"）。

覆盖两类引用：
1. Markdown 链接 `[文字](路径)` —— 只查本地相对路径，跳过 http/#/mailto；
2. 反引号里的仓库路径，如 `` `scripts/train/reproduce.py` ``、`` `results/exp1` `` ——
   只认"含 / 且带已知扩展名"或"以 scripts/ results/ docs/ 等目录开头"的写法，
   避免把命令行片段（`python x.py --stage all`）当成路径。

已知运行期生成、仓库里本就不存在的路径放在 RUNTIME 白名单里（如 data/sprite）。
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# 仓库里所有文档
DOC_GLOBS = ["*.md", "docs/*.md", "slides/*.md", "report/*.md", "configs/*.md"]

# 运行期才生成、不该存在于仓库的路径（按前缀匹配）
RUNTIME_PREFIX = (
    "data/", "runs/", "checkpoints/", "dist/", ".env", "results/exp1/B1_final.pt",
    "results/regimes/ckpt",
    "results/rehearsal",   # 彩排计时器当天生成，仓库里没有
    "demo/drama/out/",     # 短剧渲染的输出目录（本地残留空目录，包里不含）
)

EXT = r"(?:py|md|json|jsonl|csv|png|jpg|jpeg|pdf|mp4|gif|txt|yaml|yml|toml|tex|bib)"
# 反引号里可能是路径的形态：带斜杠 + 已知扩展名，或以仓库目录名开头
CODE_PATH = re.compile(rf"^(?:[\w.-]+/)+[\w.-]+\.{EXT}$")
DIR_PATH = re.compile(r"^(?:scripts|results|docs|tests|neurosurg|configs|slides|report|demo)/[\w./-]*/?$")
MD_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
CODE_SPAN = re.compile(r"`([^`\n]{2,120})`")


def runtime_ok(p: str) -> bool:
    """该路径是否属于"运行期生成"白名单。"""
    return any(p.startswith(pre) for pre in RUNTIME_PREFIX)


def check_doc(path: Path) -> list[tuple[str, str]]:
    """返回 [(引用, 类型)]，都是本文件里解析不到真实路径的引用。"""
    text = path.read_text(encoding="utf-8")
    bad: list[tuple[str, str]] = []

    for m in MD_LINK.finditer(text):
        target = m.group(1).split("#")[0].strip()
        if not target or target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        if not (path.parent / target).exists():
            bad.append((target, "markdown 链接"))

    for m in CODE_SPAN.finditer(text):
        raw = m.group(1).strip()
        if not (CODE_PATH.match(raw) or DIR_PATH.match(raw)):
            continue
        if raw.startswith(("http", "#")):
            continue
        if runtime_ok(raw):
            continue
        if not (ROOT / raw).exists():
            bad.append((raw, "反引号路径"))
    return bad


def main() -> int:
    """逐个文档检查引用，打印表格；有失效引用返回 1。"""
    files: list[Path] = []
    for g in DOC_GLOBS:
        files.extend(sorted(ROOT.glob(g)))
    seen: set[Path] = set()
    files = [f for f in files if f.is_file() and not (f in seen or seen.add(f))]

    total_bad = 0
    print("| 文档 | 引用 | 类型 | 判定 |")
    print("|:---:|:---:|:---:|:---:|")
    for f in files:
        bad = check_doc(f)
        total_bad += len(bad)
        if not bad:
            print(f"| {f.relative_to(ROOT).as_posix()} | — | — | ✅ |")
        for ref, kind in bad:
            print(f"| {f.relative_to(ROOT).as_posix()} | `{ref}` | {kind} | ❌ |")
    print(f"\n共检查 {len(files)} 个文档，失效引用 {total_bad} 处")
    return 0 if total_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
