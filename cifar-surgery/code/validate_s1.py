#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S1 独立结构与口径校验；不修改任何实验数据。"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ART = Path(__file__).resolve().parent.parent
CELLS = [(t, "resnet18", r, s) for t in ("T1", "T2") for r in (0.0, 0.1, 0.3) for s in (42, 43, 44)]
CELLS += [(t, "cnn_small", 0.1, s) for t in ("T1", "T2") for s in (42, 43, 44)]
LLMS = ("kimi-k3.1-pro", "deepseek-v4.1-flash")


def f(x):
    return float(x) if x not in (None, "") else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    rp = ART / "results_s1.csv"
    rows = list(csv.DictReader(open(rp, encoding="utf-8-sig")))
    need = ["task", "model", "arm", "rho", "seed", "host", "gpu", "acc_clean", "acc_hard", "dog_fp",
            "cat_recall", "dog_recall", "collateral", "edit_frac", "note"]
    assert all(c in rows[0] for c in need)
    assert len(rows) >= 312, len(rows)
    key = lambda r: (r["task"], r["model"], float(r["rho"]), int(r["seed"]))
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
        assert r["host"] and r["gpu"]
        assert r["status"] in ("ok", "failed", "skipped_NO_HEADROOM"), r["status"]
        for c in ("acc_clean", "acc_hard", "dog_fp", "cat_recall", "dog_recall", "collateral"):
            v = f(r[c])
            if v is not None:
                assert 0 <= v <= 1, (c, v)
        ef = f(r["edit_frac"])
        if r["arm"] in ("A5", "A7", "A10") and r["status"] == "ok":
            assert ef is not None and 0 <= ef <= 0.030001, (r["arm"], ef)
        if r["task"] == "T2" and r["status"] == "ok":
            assert abs(float(r["acc_clean"]) - float(r["acc_hard"])) < 1e-12
    feas = list(csv.DictReader(open(ART / "feasibility_s1.csv", encoding="utf-8-sig")))
    fmap = {(r["task"], r["model"], float(r["rho"]), int(r["seed"])): r for r in feas}
    assert len(feas) == 24
    for cell in CELLS:
        got = groups[cell]
        arms = Counter(r["arm"] for r in got)
        for arm in ("A0p", "A1", "A2p", "A3_500", "A3_2000", "A10"):
            assert arms[arm] == 1, (cell, arm, arms[arm])
        assert arms["A7"] == 5 and arms["A5"] == 2, (cell, arms)
        assert sorted(int(r["sub_seed"]) for r in got if r["arm"] == "A7") == list(range(5))
        assert all(r["status"] == "ok" for r in got if r["arm"] != "A5")
        a0 = next(r for r in got if r["arm"] == "A0p")
        a1 = next(r for r in got if r["arm"] == "A1")
        metric = "acc_hard" if cell[0] == "T1" else "acc_clean"
        hr = float(a0[metric]) - float(a1[metric])
        fr = fmap[cell]
        assert abs(hr - float(fr["headroom"])) < 1e-7
        assert (hr >= 0.02) == (fr["gate"] == "OK")
        for lm in LLMS:
            a5 = [r for r in got if r["arm"] == "A5" and r["llm_model"] == lm]
            assert len(a5) == 1
            r = a5[0]
            if hr < 0.02:
                assert r["status"] == "skipped_NO_HEADROOM"
            else:
                assert r["status"] in ("ok", "failed")
    # 每个真实 A5 调用都必须有原文与记账；提示词不得含干净差值或测试指标。
    budget = json.load(open(ART / "edit_budget.json", encoding="utf-8"))
    for k in ("layers_summary", "layers_full", "sandbox", "calls"):
        assert k in budget
    assert budget["sandbox"]["forward_budget"] == 0
    assert budget["calls"], "没有任何 api_call"
    callfiles = list((ART / "llm_calls").glob("A5_*.json"))
    assert callfiles
    for p in callfiles:
        rec = json.load(open(p, encoding="utf-8"))
        if rec.get("status") == "ok":
            assert rec.get("attempts") and rec.get("prompt")
            # 原始 API 响应在 attempts 中逐次保存。
            for a in rec["attempts"]:
                if "raw_response" in a:
                    assert a["raw_response"].get("choices")
            prompt = rec["prompt"]
            for forbidden in ("acc_clean", "acc_hard", "dog_fp", "delta_top4_singular_values", "a0_ckpt"):
                assert forbidden not in prompt, (p.name, forbidden)
    for p in (ART / "results_s1.csv", ART / "feasibility_s1.csv", ART / "edit_budget.json"):
        assert not re.search(r"sk-[A-Za-z0-9]{16,}", p.read_text(encoding="utf-8"))
    logp = ART / "run_s1.log"
    text = logp.read_text(encoding="utf-8")
    assert logp.stat().st_size >= 30000
    assert "api_call" in text
    assert not re.search(r"sk-[A-Za-z0-9]{16,}", text)
    report = ART / "s1_report.md"
    rtext = report.read_text(encoding="utf-8")
    assert report.stat().st_size >= 3000
    for k in ("两种任务", "headroom", "ResNet-18", "小 CNN", "结论"):
        assert k in rtext
    assert not re.search(r"sk-[A-Za-z0-9]{16,}", rtext)
    if args.final:
        assert text.rstrip().endswith("S1_OK")
    print("VALIDATE_S1_OK rows=%d cells=%d feasibility=%d llm_call_files=%d api_calls=%d log_bytes=%d report_bytes=%d final=%s" %
          (len(rows), len(groups), len(feas), len(callfiles), len(budget["calls"]), logp.stat().st_size,
           report.stat().st_size, args.final))


if __name__ == "__main__":
    main()
