"""统一构建三个 PDF（报告 / slides / 速查卡），并注入正确的 PDF 元数据。

为什么要脚本化：
1. 之前每次手敲 pandoc 命令，flag 容易漂（比如忘 `--resource-path=report` 图就找不到）；
2. 报告的 Title/Author 是空的；直接加 `--metadata title` 会触发 `\\maketitle`，
   在首页多印一个标题块。所以用 `--include-in-header` 塞一段
   `\\AtBeginDocument{\\hypersetup{pdftitle=...}}`，只写 PDF 属性、不动版面。

用法::

    python scripts/report/build_pdfs.py            # 全部重建
    python scripts/report/build_pdfs.py --check    # 只检查元数据与页数
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUTHOR = "俞锦越（2026001411）"
TITLE_REPORT = "LLM 神经外科手术：大模型驱动的受限参数编辑，何时胜过全量微调？"
TITLE_CARD = "讲台速查卡：LLM 神经外科手术（2026001411）"
TITLE_SLIDES = "LLM 神经外科手术：什么时候限制参数更新更好？（2026001411）"
SUBJECT = "《数据科学中的计算机技能Ⅰ》期末大作业（独做）"
KEYWORDS = "视频预测,模型编辑,灾难性遗忘,大语言模型,迁移学习"

LATEX_BASE = [
    "--pdf-engine=xelatex",
    "-V", "mainfont=Microsoft YaHei",
    "-V", "CJKmainfont=Microsoft YaHei",
]


def meta_tex(title: str) -> str:
    """生成只写 PDF 属性的 LaTeX 片段（放在 \\AtBeginDocument 里，等 hyperref 就绪）。"""
    return (
        "\\AtBeginDocument{\\hypersetup{\n"
        f"  pdftitle={{{title}}},\n"
        f"  pdfauthor={{{AUTHOR}}},\n"
        f"  pdfsubject={{{SUBJECT}}},\n"
        f"  pdfkeywords={{{KEYWORDS}}}\n"
        "}}\n"
    )


def build(rel_in: str, rel_out: str, extra: list[str], title: str) -> None:
    """调用一次 pandoc，元数据通过临时 include 文件注入。"""
    with tempfile.NamedTemporaryFile("w", suffix=".tex", delete=False, encoding="utf-8") as fh:
        fh.write(meta_tex(title))
        meta_path = fh.name
    cmd = (["pandoc", str(ROOT / rel_in), "-o", str(ROOT / rel_out)]
           + extra + ["--include-in-header", meta_path])
    print("$ pandoc", rel_in, "->", rel_out)
    subprocess.run(cmd, cwd=ROOT, check=True)
    Path(meta_path).unlink(missing_ok=True)


def check() -> int:
    """打印三个 PDF 的页数与元数据；缺标题或作者返回 1。"""
    from pypdf import PdfReader

    ok = True
    for rel in ("report/report.pdf", "slides/slides.pdf", "slides/cheat_card.pdf"):
        p = ROOT / rel
        if not p.exists():
            print(f"{rel}: 不存在")
            ok = False
            continue
        r = PdfReader(str(p))
        meta = r.metadata or {}
        title, author = meta.get("/Title"), meta.get("/Author")
        if not (title and author):
            ok = False
        print(f"{rel}: {len(r.pages)} 页  {'✅' if (title and author) else '⚠'}  "
              f"title={title!r}  author={author!r}")
    print("小结：三个 PDF 的标题与作者均已写入" if ok else "小结：有 PDF 缺标题或作者")
    return 0 if ok else 1


def main() -> int:
    """解析参数：--check 只检查，否则重建三个 PDF 并检查元数据。"""
    ap = argparse.ArgumentParser(description="构建三个 PDF 并检查元数据")
    ap.add_argument("--check", action="store_true", help="只检查，不重建")
    args = ap.parse_args()
    if args.check:
        return check()

    build("report/report.md", "report/report.pdf",
          LATEX_BASE + ["-V", "geometry:margin=2.0cm", "-V", "fontsize=10pt",
                        "-V", "colorlinks=true", "--resource-path=report"],
          TITLE_REPORT)
    build("slides/slides.md", "slides/slides.pdf",
          LATEX_BASE + ["-t", "beamer", "-V", "theme=Madrid", "-V", "aspectratio=169"],
          TITLE_SLIDES)
    build("slides/cheat_card.md", "slides/cheat_card.pdf",
          LATEX_BASE + ["-V", "geometry:margin=1.2cm"],
          TITLE_CARD)
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
