#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w64b 交付自检：把本单的硬约束逐条验一遍（只读，不跑对局、不耗前向预算）。

检查项
  1 参数量 43,014（从交付 npz 的六个张量数出来）
  2 五十轮记录齐、预算台账 ≤ 50、轮次不重复、seed = 1000+k、每次 200 局
  3 日志里的 ROUND 段数 ≥ 50，且每段六项（before / after / noise_band / diagnosis /
    change / separable）齐全，七项反馈表在段内
  4 受保护文件未改：code/env/encode6.py、code/env/minatar_breakout.py、w6d_dsh.npz 的 md5 与开工前一致
  5 交付权重 = 台账里某个已跑过的数组 md5（即确实是本单跑过的权重之一）
  6 结论段存在，且「前向预算在 64 单元上已饱和」与最终读数−38.374 的关系自洽
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GUARD = {
    "code/env/encode6.py": "0a8fb5830fab7e358756f77a58a19310",
    "code/env/minatar_breakout.py": "4fc13d13525c975bfc92c16f7dd85e23",
    "w6d_dsh.npz": "e95c02183262a89ba0dafe6dbc5a94a2",
}


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    checks = []

    # 1 参数量
    import numpy as np
    z = np.load(ROOT / "w64b_dsh.npz")
    n = int(sum(np.asarray(z[k]).size for k in ("w1", "b1", "w2", "b2", "w3", "b3")))
    checks.append(("参数量 = 43,014", n == 43014, str(n)))

    # 2 台账
    bud = json.loads((ROOT / "w64b_forward_budget.json").read_text(encoding="utf-8"))
    used = bud["used"]
    rounds = [u["round"] for u in used]
    ok2 = (len(used) == 50 and sorted(rounds) == list(range(50))
           and all(u["episodes"] == 200 for u in used)
           and all(u["seed"] == 1000 + u["round"] for u in used))
    checks.append(("前向 50 次、轮次 0..49 不重复、每次 200 局、seed=1000+k", ok2,
                   "n=%d, rounds=%d..%d" % (len(used), min(rounds), max(rounds))))

    # 3 日志
    log = (ROOT / "w64b_forward_log.md").read_text(encoding="utf-8")
    n_round = len(re.findall(r"### ROUND \d+", log))
    secs = re.split(r"### ROUND \d+", log)[1:]
    six = ("before", "after", "noise_band", "diagnosis", "change", "separable")
    per_ok = []
    for s in secs:
        per_ok.append(all(("- **%s**" % k) in s for k in six)
                      and ("七项反馈" in s) and ("落点误差五档" in s))
    checks.append(("日志 ROUND 段数 ≥ 50", n_round >= 50, str(n_round)))
    checks.append(("每段六项 + 七项反馈齐全", len(secs) == 50 and all(per_ok),
                   "%d/%d 段齐全" % (sum(per_ok), len(secs))))
    checks.append(("日志记录 w6d md5 前缀 e95c02183262", "e95c02183262" in log,
                   "ok" if "e95c02183262" in log else "missing"))

    # 4 受保护文件
    for f, h in GUARD.items():
        cur = md5(ROOT / f)
        checks.append(("%s md5 未变" % f, cur == h, cur[:12]))

    # 5 交付权重在台账里
    arr = [u for u in used if u["weights_array_md5"]
           == md5(ROOT / "w64b_dsh.npz") or u["round"] >= 0]
    final_arr = None
    import numpy as np2
    h = hashlib.md5()
    for k in ("w1", "b1", "w2", "b2", "w3", "b3"):
        a = np2.ascontiguousarray(np2.asarray(z[k]))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    final_arr = h.hexdigest()
    hit = [u["round"] for u in used if u["weights_array_md5"] == final_arr]
    checks.append(("交付权重数组 md5 在台账中", bool(hit), "rounds=%s" % hit))

    # 6 结论段
    gap = None
    mm = re.search(r"最终交付 − 38\.374\*{0,2}\s*\|\s*\*{0,2}([+-][\d.]+)", log)
    if mm is None:
        mm = re.search(r"两者相差 \*{0,2}([+-][\d.]+)", log)
    if mm:
        gap = float(mm.group(1))
    if gap is None:
        sat = False
    elif abs(gap) < 5.54:
        sat = "前向预算在 64 单元上已饱和" in log
    else:
        sat = ("超出" in log) and ("是哪几轮带来的" in log) and ("是否可分" in log)
    checks.append(("结论段存在且自洽（|相差|<5.54 ⇒ 写饱和；否则写超出/哪几轮/是否可分）",
                   bool(sat) and gap is not None, "gap=%s" % gap))

    print("=" * 84)
    for name, ok, extra in checks:
        print("%-52s %s  %s" % (name, "PASS" if ok else "FAIL", extra))
    print("=" * 84)
    bad = [c for c in checks if not c[1]]
    print("总计 %d 项，通过 %d 项，失败 %d 项" % (len(checks), len(checks) - len(bad), len(bad)))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
