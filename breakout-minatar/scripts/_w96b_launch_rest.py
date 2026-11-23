#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""等 R11-R40 跑完 → 跑 R41-R50（端点两块）→ 收尾（定版/重建日志/端点/结论/自检/镜像）。

单独做成一个后台任务，避免人在旁边反复轮询；任何一步失败都会打印出来。
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen")
DATA = ROOT / "w96b_round_data"
PY = sys.executable


def run(args):
    print("\n$ " + " ".join(str(a) for a in args), flush=True)
    r = subprocess.run([PY] + [str(a) for a in args], cwd=str(ROOT),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in (r.stdout or "").strip().splitlines()[-6:]:
        print("  " + line, flush=True)
    if r.returncode != 0:
        print("  [stderr] " + (r.stderr or "")[-1500:], flush=True)
        raise SystemExit("步骤失败：%s" % (args,))


def main():
    t0 = time.time()
    print("等 R11-R40 落盘（每 15s 查一次）……", flush=True)
    while not (DATA / "w96b_round40_forward.json").exists():
        time.sleep(15)
        miss = [k for k in range(11, 41) if not (DATA / ("w96b_round%d_forward.json" % k)).exists()]
        print("  已完成 %d/30（缺 %s），已等 %.0fs"
              % (30 - len(miss), miss[:6] or "无", time.time() - t0), flush=True)
        if time.time() - t0 > 3600:
            raise SystemExit("等 R40 超时 1 小时，停")

    print("\nR11-R40 完成，开始端点两块 R41-R50", flush=True)
    run(["w96b_rounds_run.py", "--from", "41", "--to", "50"])
    print("\n开始收尾", flush=True)
    run(["_w96b_finalize.py"])
    print("\nLAUNCH_REST_DONE", flush=True)


if __name__ == "__main__":
    main()
