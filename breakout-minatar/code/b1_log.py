# -*- coding: utf-8 -*-
"""B1 轮次台账：把「本轮 spec + 推理链 + 落盘信息 + 九项反馈」追加进 rounds_log.json。"""
from __future__ import annotations

import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--fb", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = json.load(open(a.spec, encoding="utf-8"))
    build = json.load(open(a.build, encoding="utf-8"))
    fb = json.load(open(a.fb, encoding="utf-8"))
    entry = {
        "round": spec.get("round"),
        "tag": spec.get("tag"),
        "note": spec.get("note"),
        "base": spec.get("base"),
        "reasoning": spec.get("reasoning"),
        "spec_layers": spec.get("layers"),
        "build": {"params_total": build["params_total"], "nonzero": build["nonzero"],
                  "out_sha256": build["out_sha256"],
                  "edits": [e for e in build["edits"] if "params_total" not in e]},
        "feedback": {k: fb[k] for k in fb if k != "shards"},
        "shards": fb.get("shards"),
    }
    log = []
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            log = json.load(f)
    log = [e for e in log if e.get("round") != entry["round"]]
    log.append(entry)
    log.sort(key=lambda e: (e.get("round") is None, e.get("round")))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=1)
    print(json.dumps({"rounds_logged": [e["round"] for e in log],
                      "mean": fb["fb1_score"]["mean"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
