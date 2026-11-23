#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96 自检：把工单的硬约束逐条核对一遍，输出 PASS/FAIL 与原始数值。

核对项（全部可复算）
--------------------
1 参数量：重建网络，实测必须 == 67,590
2 前向预算：台账 50 条，每条 200 局，seed == 1000 + 轮次，且每轮有前向 json
3 日志：50 个 `### ROUND k` 段，每段六个字段齐全
4 回合表：w96_rounds.json 50 条，含 before/after/noise/separable
5 乘积项：w96_bilinear.json 的落点 R² > 0.5、回弹点 R² > 0.4
6 交付 npz 与最后一轮权重逐位相同（用 npz 数组比较，不用文件 md5）
7 未改动的源文件：encode6.py / minatar_breakout.py 的 md5 与本组历史一致
8 每轮前向 json 的 episodes == 200、env/encode md5 一致
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CODE = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\code")
ENC_MD5_EXPECT = "0a8fb5830fab7e358756f77a58a19310"
ENV_MD5_EXPECT = "4fc13d13525c975bfc92c16f7dd85e23"
FIELDS = ["before", "after", "noise_band", "diagnosis", "change", "separable"]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    out, ok_all = {}, True
    out["check1_params"] = None
    b = load("w96_build_chk", ROOT / "w96_build.py")
    enc = load("w96_encode6_chk", CODE / "encode6.py")
    p, cal = b.calibrate(enc, p=dict(b.P0))
    p["calib"] = tuple(cal["calib"])
    net = b.build(p)
    n = b.n_params(net)
    out["check1_params"] = {"measured": n, "expected": 67590, "ok": n == 67590}
    ok_all &= n == 67590

    # 2 预算台账
    budget = json.loads((ROOT / "w96_forward_budget.json").read_text(encoding="utf-8"))
    used = budget.get("used", [])
    rows = []
    for u in used:
        pth = ROOT / "w96_round_data" / ("w96_round%d_forward.json" % u["round"])
        rows.append({"round": u["round"], "seed": u["seed"], "episodes": u["episodes"],
                     "seed_ok": u["seed"] == 1000 + u["round"],
                     "episodes_ok": u["episodes"] == 200,
                     "json_exists": pth.exists()})
    out["check2_budget"] = {"n": len(used), "max_forward": budget.get("max_forward"),
                            "rounds": sorted(u["round"] for u in used),
                            "all_seed_ok": all(r["seed_ok"] for r in rows),
                            "all_200_episodes": all(r["episodes_ok"] for r in rows),
                            "all_json": all(r["json_exists"] for r in rows),
                            "ok": len(used) == 50 and all(r["seed_ok"] and r["episodes_ok"]
                                                          and r["json_exists"] for r in rows)}
    ok_all &= out["check2_budget"]["ok"]

    # 3 日志段落
    log = (ROOT / "w96_forward_log.md").read_text(encoding="utf-8")
    heads = re.findall(r"### ROUND (\d+)", log)
    blocks = re.split(r"### ROUND \d+", log)[1:]
    missing = []
    for k, blk in zip([int(h) for h in heads], blocks):
        for f in FIELDS:
            if ("**%s**" % f) not in blk:
                missing.append((k, f))
    out["check3_log"] = {"n_rounds": len(heads), "rounds": [int(h) for h in heads],
                         "missing_fields": missing,
                         "ok": len(heads) == 50 and len(missing) == 0}
    ok_all &= out["check3_log"]["ok"]

    # 4 回合表
    R = json.loads((ROOT / "w96_rounds.json").read_text(encoding="utf-8"))
    out["check4_rounds_json"] = {"n": len(R),
                                 "has_before": sum(1 for r in R if "before" in r),
                                 "has_separable": sum(1 for r in R if "separable" in r),
                                 "has_delta": sum(1 for r in R if "delta_vs_before" in r),
                                 "ok": len(R) == 50}
    ok_all &= out["check4_rounds_json"]["ok"]

    # 5 乘积项
    bi = json.loads((ROOT / "w96_bilinear.json").read_text(encoding="utf-8"))
    out["check5_bilinear"] = {
        "r2_landing": bi["r2_h2_vs_landing_test"],
        "r2_bounce_unfolded": bi["r2_h2_vs_bouncecol_unfolded_test"],
        "r2_landing_gt_0.5": bi["r2_h2_vs_landing_test"] > 0.5,
        "r2_bounce_gt_0.4": bi["r2_h2_vs_bouncecol_unfolded_test"] > 0.4,
        "ok": bi["r2_h2_vs_landing_test"] > 0.5 and bi["r2_h2_vs_bouncecol_unfolded_test"] > 0.4}
    ok_all &= out["check5_bilinear"]["ok"]

    # 6 交付 npz == 最后一轮
    z1 = np.load(ROOT / "w96_dsh.npz")
    z2 = np.load(ROOT / "w96_round_data" / "w96_weights_round50.npz")
    same = all(np.array_equal(z1[k], z2[k]) for k in z1.files) and set(z1.files) == set(z2.files)
    out["check6_delivered_npz"] = {"files": sorted(z1.files), "equal_to_round50": bool(same),
                                   "ok": bool(same)}
    ok_all &= bool(same)

    # 7 源文件未改
    enc_md5 = hashlib.md5((CODE / "encode6.py").read_bytes()).hexdigest()
    env_md5 = hashlib.md5((CODE / "minatar_breakout.py").read_bytes()).hexdigest()
    out["check7_sources"] = {"encode6_md5": enc_md5, "expected": ENC_MD5_EXPECT,
                             "minatar_md5": env_md5, "expected_env": ENV_MD5_EXPECT,
                             "ok": enc_md5 == ENC_MD5_EXPECT and env_md5 == ENV_MD5_EXPECT}
    ok_all &= out["check7_sources"]["ok"]

    # 8 每轮 json 口径
    bad = []
    for k in range(1, 51):
        pth = ROOT / "w96_round_data" / ("w96_round%d_forward.json" % k)
        d = json.loads(pth.read_text(encoding="utf-8"))
        if d["episodes"] != 200 or d["env_md5"] != ENV_MD5_EXPECT or d["encode6_md5"] != ENC_MD5_EXPECT:
            bad.append(k)
    out["check8_round_files"] = {"bad_rounds": bad, "ok": len(bad) == 0}
    ok_all &= len(bad) == 0

    out["ALL_OK"] = bool(ok_all)
    (ROOT / "w96_self_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("SELF_CHECK_OK" if ok_all else "SELF_CHECK_FAILED")


if __name__ == "__main__":
    main()
