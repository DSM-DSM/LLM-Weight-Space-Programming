# -*- coding: utf-8 -*-
"""B1 噪声带：同权重、同局数、不同分片↔局映射的两次 200 局测量 → 协议噪声带。"""
from __future__ import annotations

import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="stride 分片的合并 JSON")
    ap.add_argument("--b", required=True, help="block 分片的合并 JSON")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    A = json.load(open(args.a, encoding="utf-8"))
    B = json.load(open(args.b, encoding="utf-8"))
    ma = A["fb1_score"]["mean"]
    mb = B["fb1_score"]["mean"]
    sa = [s["mean"] for s in A.get("shards", [])]
    sb = [s["mean"] for s in B.get("shards", [])]
    res = {
        "episodes_each": A["episodes"],
        "stride": {"mean": ma, "std": A["fb1_score"]["std"],
                   "ci95": A["fb1_score"]["ci95"],
                   "between_shard_std": float(np.std(sa, ddof=1)) if len(sa) > 1 else None,
                   "se_of_mean_from_shards": float(np.std(sa, ddof=1) / np.sqrt(len(sa)))
                   if len(sa) > 1 else None},
        "block": {"mean": mb, "std": B["fb1_score"]["std"],
                  "ci95": B["fb1_score"]["ci95"],
                  "between_shard_std": float(np.std(sb, ddof=1)) if len(sb) > 1 else None,
                  "se_of_mean_from_shards": float(np.std(sb, ddof=1) / np.sqrt(len(sb)))
                  if len(sb) > 1 else None},
        "protocol_drift_abs": abs(ma - mb),
        "note": ("同一权重、同样 200 局，只改「分片↔局」的映射（stride 取模 vs block 连续块）；"
                 "两者之差即该局数下的采样/分片噪声带量级，可与任务书给的 ±3 漂移对照。"),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("episodes_each", "protocol_drift_abs")}
                     | {"stride_mean": ma, "block_mean": mb}, ensure_ascii=False))


if __name__ == "__main__":
    main()
