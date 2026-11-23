#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从归档里抽出指定批次的 prompt 与 response，便于人工复核。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen")


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else "s7_feedback_01"
    stage = sys.argv[2] if len(sys.argv) > 2 else "F_反馈"
    item = sys.argv[3] if len(sys.argv) > 3 else "round0"
    p = ROOT / "calls" / ("%s.jsonl" % run_id)
    if not p.exists():
        print("找不到归档：%s" % p)
        return
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("stage") != stage or r.get("item") != item:
                continue
            print("=" * 76)
            print("run_id=%s stage=%s item=%s  finish=%s  正文=%d字" %
                  (r["run_id"], r["stage"], r["item"],
                   r.get("finish_reason"), r.get("response_chars", 0)))
            print("=" * 76)
            print("--- PROMPT 全文（%d 字符）---" % r.get("prompt_chars", 0))
            print(r.get("prompt", ""))
            print("\n--- RESPONSE 全文 ---")
            print(r.get("response", ""))
            print("\n--- PARSED ---")
            print(json.dumps(r.get("parsed"), ensure_ascii=False))
            return
    print("没有匹配记录")


if __name__ == "__main__":
    main()
