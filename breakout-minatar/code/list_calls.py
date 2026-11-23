#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""列出所有归档批次：文件、条数、以及每条内容属于哪个任务对。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen")


def main():
    files = sorted((ROOT / "calls").glob("*.jsonl"))
    if not files:
        print("calls/ 下没有归档")
        return
    print("%-26s %6s  %-10s %s" % ("文件", "条数", "首条阶段", "任务特征"))
    print("-" * 78)
    for f in files:
        n = 0
        first = None
        pairs = set()
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                n += 1
                r = json.loads(line)
                if first is None:
                    first = r
                p = r.get("prompt", "")
                if "「三」还是" in p or "数字三" in p:
                    pairs.add("三/八")
                elif "「零」还是" in p or "数字零" in p:
                    pairs.add("零/一")
                elif "十个数字" in p:
                    pairs.add("十分类")
                elif "三类" in p or "四类" in p:
                    pairs.add("多选")
                else:
                    pairs.add("其他")
        print("%-26s %6d  %-10s %s" % (f.name, n,
                                       (first or {}).get("stage", "-"),
                                       ",".join(sorted(pairs)) or "-"))


if __name__ == "__main__":
    main()
