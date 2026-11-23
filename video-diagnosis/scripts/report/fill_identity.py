"""填入学号/姓名，并重出两份 PDF、重打提交包（交付前最后一步）。

这个脚本干什么
--------------
把 `report/report.md` 正文里的"学号 / 姓名：**…**"和 `slides/slides.md` YAML 头里的
`author:` 行替换成真实身份，然后用 pandoc + xelatex 重新编译 `report/report.pdf`、
`slides/slides.pdf`，最后调用 `make_submission_zip.py --bundle` 重新打包 `dist/`。

输入
----
- `--student-id` / `--name`：必填，会被原样写进两份 md；
- `--dry-run`：只报告"会改哪些文件"、不落盘、不编译、不打包。

输出
----
- 就地改写 `report/report.md`、`slides/slides.md`（身份只写在 md 这一处）；
- 覆盖 `report/report.pdf`、`slides/slides.pdf`；
- `dist/Final-<学号>-<姓名>.zip`（`--bundle` 时再加 `dist/final-project.bundle`）；
- stdout 一份 JSON：`report_changed` / `slides_changed` / `report_pdf_ok` / `slides_pdf_ok` /
  `zip_ok` / `zip_out`。

什么时候用
----------
交付前收尾。建议先 `--dry-run` 确认 `*_changed` 都是 true（正则没匹配上时替换会**静默无效**），
再去掉 `--dry-run` 正式出包。这一步会覆盖 dist/ 里已有的 zip，所以别在打包前手改 zip。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# WHY 用 sys.executable 而不是写 "python"：pandoc 那次要 xelatex 在 PATH 上，
# 但重打包 zip 时必须用**当前这个解释器**，否则换了个没装依赖的 python 就会静默失败。
PY = sys.executable


def patch_report(path: Path, ident: str, name: str) -> tuple[str, str]:
    """把报告正文里的身份行替换掉，返回 (原文, 新文) 供调用方判断是否真的改了。

    Args:
        path: `report/report.md` 的路径。
        ident: 学号。
        name: 姓名。

    Returns:
        `(old, new)` 两个完整文本；两者相等即表示**没匹配上**。
    """
    old = path.read_text(encoding="utf-8")
    # WHY 用 `[^*]*` 而不是 `.*`：这是"只吃掉一个加粗片段"的边界。
    # 用贪婪匹配会把同一行后面的正文一起吞掉，报告里"学号 / 姓名："后面紧跟的表头就没了。
    new = re.sub(r"学号 / 姓名：\*\*[^*]*\*\*", f"学号 / 姓名：**{ident} {name}**", old)
    return old, new


def patch_slides(path: Path, ident: str, name: str) -> tuple[str, str]:
    """把 slides 的 YAML 头作者行替换掉，返回 (原文, 新文)。

    Args:
        path: `slides/slides.md` 的路径。
        ident: 学号。
        name: 姓名。

    Returns:
        `(old, new)`；两者相等即表示没匹配上。
    """
    old = path.read_text(encoding="utf-8")
    # WHY count=1 + flags=re.M：前面这份 md 的 YAML 头之外可能还有别的 author 行
    # （引用块、致谢），只改第一处（也就是标题页那个）；`^...$` 要配 re.M 才能匹配中间行，
    # 缺了 re.M 就只能匹配文件开头的第一行。
    # WHY 顺手补上"独做 · 2026-12"：课程要求封面标明完成方式与学期，这属于同一处元信息，
    # 分两个正则改容易出现"改了名字忘了学期"的半成品。
    new = re.sub(r'^author: ".*"$', f'author: "{name}（{ident}）· 独做 · 2026-12"',
                 old, count=1, flags=re.M)
    return old, new


def build_pdfs() -> dict:
    """重编译报告与 slides 两份 PDF，返回两个"是否成功"的标志。

    Returns:
        `{"report_pdf_ok": bool, "slides_pdf_ok": bool}`
    """
    out = {}
    # WHY cwd=ROOT：pandoc 的输入输出路径（report/report.md、report/figs/…）都是相对仓库根写的，
    # 而本脚本可能在任何 cwd 下被调用（比如在 dist/ 里顺手跑一下），不钉死工作目录就会找不到文件。
    # WHY 不加 --toc / 不改其他选项：这里必须和报告里写进 docs/reproduce.md 的那条命令一致，
    # 否则"交付的 PDF"与"文档声称能复现的 PDF"会出现版式差异。
    r = subprocess.run(["pandoc", "report/report.md", "-o", "report/report.pdf",
                        "--pdf-engine=xelatex", "-V", "mainfont=Microsoft YaHei",
                        "-V", "CJKmainfont=Microsoft YaHei", "-V", "geometry:margin=2.2cm",
                        "-V", "fontsize=10pt", "-V", "colorlinks=true",
                        "--resource-path=report"], cwd=str(ROOT),
                       capture_output=True, text=True)
    out["report_pdf_ok"] = r.returncode == 0
    # WHY 强制 xelatex + CJKmainfont：正文是中文，pdflatex 不认 CJK 字体，
    # 少了这两个 -V 会得到一份"中文整段消失"的 PDF——而且 pandoc 仍返回 0，很难发现。
    # WHY -t beamer / aspectratio=169：slides 是课堂投影用的，16:9 与教室的屏一致；
    # theme 固定成 Madrid+beaver 是为了让"filling 身份"这一步不改变版式（只换人名）。
    s = subprocess.run(["pandoc", "slides/slides.md", "-o", "slides/slides.pdf", "-t", "beamer",
                        "--pdf-engine=xelatex", "-V", "mainfont=Microsoft YaHei",
                        "-V", "CJKmainfont=Microsoft YaHei", "-V", "aspectratio=169",
                        "-V", "fontsize=10pt", "-V", "theme=Madrid",
                        "-V", "colortheme=beaver", "-V", "navigation=empty",
                        "--resource-path=."], cwd=str(ROOT), capture_output=True, text=True)
    out["slides_pdf_ok"] = s.returncode == 0
    return out


def main() -> None:
    """打补丁 → （非 dry-run 时）落盘 → 重出 PDF → 重打 zip → 打印汇总 JSON。"""
    ap = argparse.ArgumentParser(description="填学号姓名并重出交付件")
    ap.add_argument("--student-id", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rep = ROOT / "report" / "report.md"
    sld = ROOT / "slides" / "slides.md"
    o1, n1 = patch_report(rep, args.student_id, args.name)
    o2, n2 = patch_slides(sld, args.student_id, args.name)
    # WHY 把"是否真的替换了"单独记进 plan：re.sub 匹配不到时**不报错**，照原样返回。
    # 不把 changed 打出来，就会出现"跑完了、以为填好了"，实际 md/PDF 里还是占位符。
    plan = {"report_changed": o1 != n1, "slides_changed": o2 != n2,
            "student_id": args.student_id, "name": args.name}
    if args.dry_run:
        # WHY dry-run 在读文件之后、写文件之前返回：既验证了正则能不能匹配，
        # 又保证一次"试探"不会留下半改的 md（尤其定稿之后）。
        print(json.dumps({**plan, "dry_run": True}, ensure_ascii=False, indent=2))
        return
    rep.write_text(n1, encoding="utf-8")
    sld.write_text(n2, encoding="utf-8")
    pdfs = build_pdfs()
    # WHY 顺序是"先落 md → 再编译 PDF → 最后才打包 zip"：zip 里装的是 PDF，
    # 顺序反了就会把上一版（还没填身份）的 PDF 打进包里，而且看不出任何报错。
    # WHY 即使 PDF 编译失败也继续打包：宁可交付一个"PDF 是旧的"的包，也不要因为
    # 一次 pandoc 报错就什么都不产出；代价是必须回头读 report_pdf_ok/slides_pdf_ok。
    z = subprocess.run([PY, "scripts/ops/make_submission_zip.py", "--student-id", args.student_id,
                        "--name", args.name, "--bundle"], cwd=str(ROOT),
                       capture_output=True, text=True)
    # WHY 只取 stdout 最后一行：打包脚本最后打的是 JSON 的收尾行，这里只要一个"确实有输出"的
    # 粗略信号；真正的成败判定是下面的 zip_ok（子进程退出码），不是这行文本。
    print(json.dumps({**plan, **pdfs, "zip_ok": z.returncode == 0,
                      "zip_out": z.stdout.strip().splitlines()[-1] if z.stdout else ""},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
