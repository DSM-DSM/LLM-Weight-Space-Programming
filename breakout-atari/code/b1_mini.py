# -*- coding: utf-8 -*-
"""B1 紧凑反馈：把一轮合并后的九项压成一行，省上下文。"""
from __future__ import annotations

import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fb", required=True)
    a = ap.parse_args()
    d = json.load(open(a.fb, encoding="utf-8"))
    s = d["fb1_score"]
    c = d["fb9_catch_rate_by_delta"]
    catch, miss = c["catch"], c["miss"]
    tot = [x + y for x, y in zip(catch, miss)]
    allc, allm = sum(catch), sum(miss)
    rate = allc / max(1, allc + allm)
    share_lt8 = sum(tot[:2]) / max(1, sum(tot))
    share_ge12 = sum(tot[3:]) / max(1, sum(tot))
    g = d["fb8_gain_per_catch"]
    gn = sum(g["n"])
    gsum = sum((0.0 if v is None else v) * n for v, n in zip(g["mean_gain"], g["n"]))
    f = d["fb3_action_freq"]["rates"]
    print(f"{d['tag']}: mean={s['mean']:.2f} ci=[{s['ci95'][0]:.2f},{s['ci95'][1]:.2f}] "
          f"len={d['fb2_lengths']['mean']:.0f} "
          f"pPRINT act=[{f[0]:.2f},{f[1]:.2f},{f[2]:.2f},{f[3]:.2f}] "
          f"catch={rate:.3f} dlt<8={share_lt8:.2f} ge12={share_ge12:.2f} "
          f"gain/catch={gsum / max(1, gn):.2f} drops/ep={d['fb5_drop']['total_drops'] / d['episodes']:.1f} "
          f"fire={d['fb6_fire_unserved']['rate']:.2f} "
          f"rate_by_d={[None if v is None else round(v, 2) for v in c['rate']]}")


if __name__ == "__main__":
    main()
