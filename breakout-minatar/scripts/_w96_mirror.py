#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 w96 的交付物镜像到会话工作目录（验收命令在会话目录里执行，用的是相对路径）。

只复制、不改内容；复制后逐文件比对 md5，避免「两处不一致」。
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

SRC = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen")
DST = Path(r"D:\AI-Company\AI-Company-s7_weightgen")
FILES = ["w96_dsh.npz", "w96_forward_log.md", "w96_rounds.json", "w96_bilinear.json",
         "w96_forward_budget.json", "w96_build.py", "w96_bilinear_check.py",
         "w96_forward.py", "w96_build_report.json", "w96_round_plan.json",
         "w96_plan.py", "w96_rounds_run.py", "w96_conclude.py", "w96_conclusion.json"]


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def main():
    rows = []
    for f in FILES:
        s = SRC / f
        if not s.exists():
            rows.append({"file": f, "ok": False, "note": "源文件不存在"})
            continue
        d = DST / f
        shutil.copy2(s, d)
        rows.append({"file": f, "bytes": s.stat().st_size,
                     "src_md5": md5(s), "dst_md5": md5(d),
                     "ok": md5(s) == md5(d)})
    # 回合数据也镜像（证据链用；体积小）
    for sub in ("w96_round_data", "w96_diag"):
        sd, dd = SRC / sub, DST / sub
        if not sd.exists():
            continue
        dd.mkdir(exist_ok=True)
        n = 0
        for p in sorted(sd.glob("*")):
            if p.is_file():
                shutil.copy2(p, dd / p.name)
                n += 1
        rows.append({"dir": sub, "files": n})
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    ok = all(r.get("ok", True) for r in rows)
    print("MIRROR_OK" if ok else "MIRROR_FAILED")


if __name__ == "__main__":
    main()
