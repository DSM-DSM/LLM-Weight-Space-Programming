#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 w96b 交付件镜像到会话工作目录（验收命令在会话目录里跑），并双向核对 md5。

验收命令 1 用的是相对路径 `w96b_forward_log.md` / `w96b_dsh.npz`，而交付件写在目标工作区根
（D:\\博士课程\\…\\s7_weightgen）。两边保持同一份内容，md5 必须一致；只镜像交付件，
不镜像 round_data 等中间产物。
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

SRC = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen")
DST = Path(r"D:\AI-Company\AI-Company-s7_weightgen")
FILES = [
    "w96b_dsh.npz", "w96b_forward_log.md", "w96b_rounds.json", "w96b_round_plan.json",
    "w96b_forward_budget.json", "w96b_stall_diag.json", "w96b_stall_diag.py",
    "w96b_build.py", "w96b_forward.py", "w96b_rounds_run.py", "w96b_build_report.json",
    "w96b_unit_check.json", "w96b_confound_check.json", "w96b_confound_check.py", "w96b_unit_check.py", "w96b_self_check.json", "w96b_self_check.py",
    "w96b_endpoint.json", "w96b_endpoint.py", "w96b_conclude.py", "w96b_conclusion.json",
    "w96b_diag_stdout.log", "w96b_delivery.json", "w96b_report.md", "w96b_conclusion.json", "w96b_preflight.json", "w96b_preflight.py", "w96b_run_phase1.log",
    "w96b_run_phase2.log", "w96b_run_launch.log",
]


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    bad = []
    for f in FILES:
        s = SRC / f
        if not s.exists():
            print("跳过（源缺）：", f)
            continue
        shutil.copy2(s, DST / f)
        a, b = md5(s), md5(DST / f)
        ok = a == b
        print("%-26s %s  %s" % (f, a[:12], "md5 一致" if ok else "**md5 不一致**"))
        if not ok:
            bad.append(f)
    # 目录也带过去（只读参考用）
    for d in ("w96b_round_data",):
        dst = DST / d
        if not dst.exists():
            shutil.copytree(SRC / d, dst)
            print("已复制目录", d)
    print("\n不一致文件：", bad or "无")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
