"""生成可直接复制的提交邮件文本：现算压缩包条目数/大小/MD5，正文取自 docs/submission_email.md。

为什么要有这个脚本：邮件里的附件大小与 MD5 每次重打包都会变，写死在文档里必然过期。
这里统一从 `dist/` 现算，正文只保留不随打包变化的叙述。

用法::

    python scripts/ops/email_draft.py            # 打印邮件全文
    python scripts/ops/email_draft.py --write    # 同时写入 dist/EMAIL_DRAFT.txt
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "submission_email.md"
ZIP = ROOT / "dist" / "Final-2026001411-俞锦越.zip"
BUNDLE = ROOT / "dist" / "final-project.bundle"
OUT = ROOT / "dist" / "EMAIL_DRAFT.txt"


def md5(path: Path) -> str:
    """分块算 MD5，避免把上 GB 的文件一次读进内存。"""
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def zip_entries(path: Path) -> int:
    """数压缩包里的条目数（目录项也算，与 make_submission_zip 的口径一致）。"""
    with zipfile.ZipFile(path) as z:
        return len(z.namelist())


def head_commit() -> str:
    """取当前提交号；取不到就返回占位串（不影响其余内容）。"""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "(未取到)"


def body_text() -> str:
    """从文档里截出「老师好，」到文件末尾的正文部分。"""
    text = DOC.read_text(encoding="utf-8")
    idx = text.find("老师好，")
    if idx < 0:
        raise SystemExit("docs/submission_email.md 里找不到正文起点「老师好，」")
    return text[idx:].strip()


def main() -> int:
    """组装邮件文本：现算附件信息 + 拼正文；--write 时写入 dist/EMAIL_DRAFT.txt。"""
    ap = argparse.ArgumentParser(description="生成提交邮件文本")
    ap.add_argument("--write", action="store_true", help="同时写入 dist/EMAIL_DRAFT.txt")
    args = ap.parse_args()

    missing = [p for p in (ZIP, BUNDLE, DOC) if not p.exists()]
    if missing:
        print("缺少文件，先跑 scripts/ops/make_submission_zip.py：", [str(p) for p in missing])
        return 1

    lines = [
        "收件人: 2024001102@ruc.edu.cn",
        "主题: Final-2026001411-俞锦越",
        "",
        f"附件 1: {ZIP.name}  {ZIP.stat().st_size / 1048576:.2f} MB  {zip_entries(ZIP)} 条目  "
        f"MD5={md5(ZIP)}",
        f"附件 2: {BUNDLE.name}  {BUNDLE.stat().st_size / 1048576:.2f} MB  MD5={md5(BUNDLE)}",
        f"Git HEAD: {head_commit()}",
        "",
        "-" * 60,
        "",
        body_text(),
    ]
    text = "\n".join(lines) + "\n"
    print(text)

    if args.write:
        OUT.write_text(text, encoding="utf-8")
        print(f"[已写入] {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
