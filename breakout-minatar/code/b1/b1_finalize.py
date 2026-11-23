# -*- coding: utf-8 -*-
"""B1 收尾：把轮次台账 + 最终评测 + 行为测量装配成交付件（远端执行）。

产出：
    /data2/atari_work/b1/atari_B1_w128.npz                最终权重（= 最佳轮次权重）
    /data2/atari_work/b1/atari_B1_w128_rounds.json        每轮：推理链 + 显式编辑 + 九项反馈
    /data2/atari_work/b1/atari_B1_w128_eval_sticky010.json 1,000 局
    /data2/atari_work/b1/atari_B1_w128_eval_sticky025.json 1,000 局
    /data2/atari_work/b1/atari_B1_lead_usage.json         行为测量（非跟列证据）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", default="/data2/atari_work/b1/rounds_log.json")
    ap.add_argument("--best", required=True, help="最佳轮次的 tag，如 b1_r07")
    ap.add_argument("--weights", default=None, help="缺省 = weights/<best>.npz")
    ap.add_argument("--eval010", default=None)
    ap.add_argument("--eval025", default=None)
    ap.add_argument("--lead", default=None)
    ap.add_argument("--outdir", default="/data2/atari_work/b1")
    ap.add_argument("--noise", default=None, help="噪声带 JSON（可选）")
    a = ap.parse_args()

    wpath = a.weights or os.path.join(a.outdir, "weights", a.best + ".npz")
    dst = os.path.join(a.outdir, "atari_B1_w128.npz")
    shutil.copyfile(wpath, dst)
    log = json.load(open(a.rounds, encoding="utf-8"))
    rounds = []
    for e in log:
        r = dict(e)
        r["weights_sha256"] = e.get("build", {}).get("out_sha256")
        rounds.append(r)
    out = {
        "deliverable": "atari_B1_w128_rounds.json",
        "final_tag": a.best,
        "final_weights": dst,
        "final_weights_sha256": sha256_of(dst),
        "params_expected": 119556,
        "architecture": "800->128->128->4（w1 128x800, b1 128, w2 128x128, b2 128, w3 4x128, b3 4）",
        "eval_protocol": {"episodes": 1000, "seed_mode": "group", "frameskip": 4,
                          "max_agent_steps": 10000, "sticky": [0.1, 0.25],
                          "action_selection": "softmax 采样"},
        "rounds": rounds,
        "n_rounds": len(rounds),
    }
    if a.eval010 and os.path.exists(a.eval010):
        d = json.load(open(a.eval010, encoding="utf-8"))
        out["final_eval_sticky010"] = {k: d[k] for k in ("mean", "std", "ci95", "median",
                                                         "episodes", "mean_steps",
                                                         "per_seed_means", "nonzero_episodes",
                                                         "timing")}
    if a.eval025 and os.path.exists(a.eval025):
        d = json.load(open(a.eval025, encoding="utf-8"))
        out["final_eval_sticky025"] = {k: d[k] for k in ("mean", "std", "ci95", "median",
                                                         "episodes", "mean_steps",
                                                         "per_seed_means", "nonzero_episodes",
                                                         "timing")}
    if a.lead and os.path.exists(a.lead):
        out["lead_usage"] = json.load(open(a.lead, encoding="utf-8"))
    if a.noise and os.path.exists(a.noise):
        out["noise_band"] = json.load(open(a.noise, encoding="utf-8"))
    dstj = os.path.join(a.outdir, "atari_B1_w128_rounds.json")
    with open(dstj, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({"rounds": len(rounds), "final_tag": a.best,
                      "npz_sha256": out["final_weights_sha256"],
                      "eval010": out.get("final_eval_sticky010", {}).get("mean"),
                      "eval025": out.get("final_eval_sticky025", {}).get("mean")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
