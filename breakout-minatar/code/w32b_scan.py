#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w32b 掉球细节扫描（只读：不跑对局、不消耗前向预算）。

回答三个诊断问题：
1. 掉球前 8 帧里，球在哪一行进入"最后一次下降"（行 ≤3 表示穿砖带、极高不确定）；
2. 掉球前的 logit 差是否指向正确的一侧（判"预测难"还是"够不着/sticky"）；
3. 掉球列与挡板列的差在最后几帧怎么变（一步错还是被迫）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "w32b_round_data"


def scan(k):
    p = DATA / ("w32b_round%d_forward.json" % k)
    r = json.loads(p.read_text(encoding="utf-8"))
    det = r["drop_detail"]
    n = len(det)
    # 掉球最后一帧：球行分布
    rows = {}
    for d in det:
        tail = d["tail"]
        if not tail:
            continue
        by = tail[-1][1]
        rows[by] = rows.get(by, 0) + 1
    # 掉球前 3 帧里，动作与"球相对挡板"的方向是否一致（a1=左, a3=右）
    agree = {"ball_left_move_left": 0, "ball_left_other": 0,
             "ball_right_move_right": 0, "ball_right_other": 0,
             "aligned_stay": 0, "aligned_move": 0}
    for d in det:
        for (t, by, bx, ty, tx, px, a, lg31, lg0) in d["tail"][-3:]:
            if bx < px:
                agree["ball_left_move_left" if a == 1 else "ball_left_other"] += 1
            elif bx > px:
                agree["ball_right_move_right" if a == 3 else "ball_right_other"] += 1
            else:
                agree["aligned_stay" if a == 0 else "aligned_move"] += 1
    # 掉球前最后一帧的 logit 差（正 = 想右）
    lg = [d["tail"][-1][7] for d in det if d["tail"]]
    nz = [x for x in lg if abs(x) > 0.5]
    return {
        "round": k,
        "score_mean": r["score_mean"],
        "score_std": r["score_std"],
        "n_drops": n,
        "drop_by_last_ball_row": dict(sorted(rows.items())),
        "tail3_action_face": agree,
        "last_frame_logit": {"n_zero(|x|<=0.5)": len(lg) - len(nz), "n_nz": len(nz),
                             "mean_abs_nz": round(sum(abs(x) for x in nz) / max(len(nz), 1), 2)},
    }


if __name__ == "__main__":
    ks = [int(x) for x in sys.argv[1:]] or [0, 1]
    for k in ks:
        if (DATA / ("w32b_round%d_forward.json" % k)).exists():
            print(json.dumps(scan(k), ensure_ascii=False))
