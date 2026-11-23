# -*- coding: utf-8 -*-
"""B1 合并：把 10 路 shard 的 feedback JSON 合并成一份，并打印紧凑摘要（供人/模型读反馈用）。"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np

EDGES = [0, 4, 8, 12, 16, 24, 10 ** 6]


def load(paths):
    rows = []
    for p in sorted(paths):
        with open(p, encoding="utf-8") as f:
            rows.append(json.load(f))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--glob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--brief", action="store_true")
    a = ap.parse_args()
    rows = load(glob.glob(a.glob))
    if not rows:
        raise SystemExit("没有 shard JSON")

    scores = np.concatenate([np.asarray(r["scores"], dtype=float) for r in rows])
    lengths = np.concatenate([np.asarray(r["lengths"], dtype=int) for r in rows])
    groups = []
    for r in rows:
        groups += list(r["episode_groups"])
    acts = np.sum([r["fb3_action_freq"]["counts"] for r in rows], axis=0)
    cond = {}
    for k in ("left", "aligned", "right"):
        c = np.sum([r["fb4_cond_action"][k]["counts"] for r in rows], axis=0)
        cond[k] = {"frames": int(np.sum([r["fb4_cond_action"][k]["frames"] for r in rows])),
                   "counts": c.tolist(),
                   "rates": (c / max(1, int(c.sum()))).tolist()}
    drops_col = np.sum([r["fb5_drop"]["by_col"] for r in rows], axis=0)
    drops_row = np.sum([r["fb5_drop"]["by_row"] for r in rows], axis=0)
    unserved = int(np.sum([r["fb6_fire_unserved"]["unserved_steps"] for r in rows]))
    fire_un = int(np.sum([r["fb6_fire_unserved"]["fire_when_unserved"] for r in rows]))
    cleared = np.sum([r["fb7_bricks_cleared_by_col"]["cleared"] for r in rows], axis=0)
    gain_n = np.sum([r["fb8_gain_per_catch"]["n"] for r in rows], axis=0)
    gain_sum = np.zeros(len(gain_n), dtype=np.float64)
    for r in rows:
        g = r["fb8_gain_per_catch"]
        for i, (mg, n) in enumerate(zip(g["mean_gain"], g["n"])):
            gain_sum[i] += 0.0 if mg is None else float(mg) * float(n)
    catch = np.sum([r["fb9_catch_rate_by_delta"]["catch"] for r in rows], axis=0)
    miss = np.sum([r["fb9_catch_rate_by_delta"]["miss"] for r in rows], axis=0)
    sd = float(scores.std(ddof=1)) if scores.size > 1 else 0.0
    half = 1.959963984540054 * sd / np.sqrt(max(1, scores.size))
    per_seed = [float(np.mean([s for s, g in zip(scores, groups) if g == k]))
                for k in sorted(set(groups))]
    ln = np.asarray(lengths, dtype=float)
    res = {
        "tag": a.tag,
        "episodes": int(scores.size),
        "weights_info": rows[0]["weights_info"],
        "sticky": rows[0]["sticky"],
        "fb1_score": {"mean": float(scores.mean()), "std": sd,
                      "ci95": [float(scores.mean() - half), float(scores.mean() + half)],
                      "median": float(np.median(scores)),
                      "min": float(scores.min()), "max": float(scores.max()),
                      "nonzero_episodes": int((scores > 0).sum()),
                      "per_seed_means": per_seed},
        "fb2_lengths": {"mean": float(ln.mean()), "median": float(np.median(ln)),
                        "p10": float(np.percentile(ln, 10)), "p90": float(np.percentile(ln, 90)),
                        "min": int(ln.min()), "max": int(ln.max())},
        "fb3_action_freq": {"counts": acts.tolist(),
                            "rates": (acts / max(1, acts.sum())).tolist(),
                            "action_meaning": ["NOOP", "FIRE", "RIGHT", "LEFT"]},
        "fb4_cond_action": cond,
        "fb5_drop": {"by_col": drops_col.tolist(), "by_row": drops_row.tolist(),
                     "total_drops": int(drops_col.sum())},
        "fb6_fire_unserved": {"unserved_steps": unserved, "fire_when_unserved": fire_un,
                              "rate": (fire_un / unserved) if unserved else None},
        "fb7_bricks_cleared_by_col": {"cleared": cleared.tolist(),
                                      "share": (cleared / max(1e-9, cleared.sum())).tolist()},
        "fb8_gain_per_catch": {"edges_px": EDGES, "n": gain_n.tolist(),
                               "mean_gain": [float(gain_sum[i] / gain_n[i]) if gain_n[i] else None
                                             for i in range(len(gain_n))]},
        "fb9_catch_rate_by_delta": {"edges_px": EDGES, "catch": catch.tolist(),
                                    "miss": miss.tolist(),
                                    "rate": [float(catch[i] / (catch[i] + miss[i]))
                                             if (catch[i] + miss[i]) else None
                                             for i in range(len(catch))]},
        "frames_with_ball": int(np.sum([r["frames_with_ball"] for r in rows])),
        "shards": [{"shard": r["shard"], "episodes": r["episodes"],
                    "mean": r["fb1_score"]["mean"]} for r in rows],
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    if a.brief:
        b = {
            "tag": res["tag"], "eps": res["episodes"],
            "mean": round(res["fb1_score"]["mean"], 4),
            "std": round(res["fb1_score"]["std"], 2),
            "ci95": [round(v, 3) for v in res["fb1_score"]["ci95"]],
            "nonzero_eps": res["fb1_score"]["nonzero_episodes"],
            "len_mean": round(res["fb2_lengths"]["mean"], 1),
            "len_p10_p90": [round(res["fb2_lengths"]["p10"], 0), round(res["fb2_lengths"]["p90"], 0)],
            "act_rate": [round(v, 3) for v in res["fb3_action_freq"]["rates"]],
            "cond_left": [round(v, 3) for v in cond["left"]["rates"]],
            "cond_align": [round(v, 3) for v in cond["aligned"]["rates"]],
            "cond_right": [round(v, 3) for v in cond["right"]["rates"]],
            "cond_frames": {k: cond[k]["frames"] for k in cond},
            "n_drops": res["fb5_drop"]["total_drops"],
            "drops_col": res["fb5_drop"]["by_col"],
            "drops_row": res["fb5_drop"]["by_row"],
            "fire_unserved": round(res["fb6_fire_unserved"]["rate"] or 0.0, 3),
            "unserved_steps": res["fb6_fire_unserved"]["unserved_steps"],
            "cleared_by_col": [round(v, 1) for v in res["fb7_bricks_cleared_by_col"]["cleared"]],
            "gain_n_by_delta": res["fb8_gain_per_catch"]["n"],
            "gain_mean_by_delta": [None if v is None else round(v, 2)
                                   for v in res["fb8_gain_per_catch"]["mean_gain"]],
            "catch_n": catch.tolist(), "miss_n": miss.tolist(),
            "catch_rate_by_delta": [None if v is None else round(v, 3)
                                    for v in res["fb9_catch_rate_by_delta"]["rate"]],
        }
        print(json.dumps(b, ensure_ascii=False))


if __name__ == "__main__":
    main()
