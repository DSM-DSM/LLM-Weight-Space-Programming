# -*- coding: utf-8 -*-
"""打印轮次表（markdown），供 summary 粘贴。"""
from __future__ import annotations

import json

log = json.load(open("rounds_log.json", encoding="utf-8")) \
    if __import__("os").path.exists("rounds_log.json") else []
print("| 轮 | 改了什么 | 200 局均分 | 接球率 | |δ|≥12px 占比 | 每次接球得分 | 备注 |")
print("|:---:|---|---:|---:|---:|---:|---|")
for e in log:
    fb = e.get("feedback") or {}
    s = fb.get("fb1_score") or {}
    c = fb.get("fb9_catch_rate_by_delta") or {}
    catch, miss = c.get("catch") or [], c.get("miss") or []
    tot = [x + y for x, y in zip(catch, miss)]
    rate = sum(catch) / max(1, sum(catch) + sum(miss)) if catch else None
    ge12 = (sum(tot[3:]) / max(1, sum(tot))) if tot else None
    g = fb.get("fb8_gain_per_catch") or {}
    gn = sum(g.get("n") or [])
    gsum = sum((0.0 if v is None else v) * n for v, n in zip(g.get("mean_gain") or [], g.get("n") or []))
    edits = e.get("reasoning", {}).get("edits") or []
    short = "; ".join(edits)[:70].replace("|", "/")
    mean = s.get("mean")
    print(f"| {e.get('round')} | {short} | "
          f"{'' if mean is None else f'{mean:.2f}'} | "
          f"{'' if rate is None else f'{rate:.3f}'} | "
          f"{'' if ge12 is None else f'{ge12:.2f}'} | "
          f"{'' if not gn else f'{gsum / gn:.2f}'} | {e.get('note', '')[:40]} |")
