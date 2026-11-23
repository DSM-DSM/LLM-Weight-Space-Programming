#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""补测：h_diff 与 h_pd 两份中间权重（前一轮因未上传而被跳过）。

复用 retest_all.py 的评估函数，保证与主表完全同口径。
"""
from __future__ import annotations

import json
import os
import sys

# retest_all 已一起重组到 code/eval/：把本脚本目录也挂上，避免依赖 cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
import retest_all as R                                    # noqa: E402

CASES = [
    ("h_diff", "breakout_weights/h_diff.npz", "breakout"),
    ("h_pd", "breakout_weights/h_pd.npz", "breakout"),
    ("h_pd_asterix", "breakout_weights/h_pd.npz", "asterix"),
    ("h_diff_asterix", "breakout_weights/h_diff.npz", "asterix"),
]


def main():
    out = []
    for name, path, game in CASES:
        try:
            per = [R.eval_weights(path, game, s)[0] for s in R.SEEDS]
        except FileNotFoundError:
            print("跳过缺失:", path, flush=True)
            continue
        row = R.summarize(name, per)
        row["game"] = game
        out.append(row)
        print("%-16s %-9s mean=%7.3f ci95=[%6.2f,%6.2f] per_seed=%s"
              % (name, game, row["mean"], row["ci95"][0], row["ci95"][1],
                 row["per_seed"]), flush=True)
    with open("supplement_results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print("\n已写出 supplement_results.json", flush=True)


if __name__ == "__main__":
    main()
