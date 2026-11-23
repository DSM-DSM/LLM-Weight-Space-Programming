#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""施工预检：把 50 轮计划里的每个配置都构造一遍（不跑局、不消耗前向），确认不抛异常、参数量对、
以及目标 npz 的 md5 是否与已知基线的 md5 相同（用来区分「真正改了权重」与「配置等价」）。

用途：在把前向预算花出去之前，先确认计划里的 50 个配置都能建出来；顺带给出每轮权重 md5 前缀，
方便事后核对日志里的 md5 与计划是否对应。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CODE = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\code")
PLAN = ROOT / "w96b_round_plan.json"
W96_MD5 = "e7422184ec51215aacda708ca7988c6b"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


B = load("w96b_build_pre", ROOT / "w96b_build.py")
ENC = load("w96b_encode6_pre", CODE / "encode6.py")


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))["rounds"]
    rows = []
    tmp = Path(tempfile.mkdtemp())
    for k in range(1, 51):
        ent = plan.get(str(k))
        if ent is None:
            rows.append(dict(round=k, ok=False, err="计划缺该轮"))
            continue
        p = dict(B.P0)
        for key, val in ent.get("params", {}).items():
            p[key] = tuple(val) if isinstance(val, list) else val
        try:
            if p.get("freeze_calib"):
                p["calib"] = tuple(p["freeze_calib"])
            else:
                # 与前向器同一口径：用 calibrate 返回的**六位小数**系数（w96 的构造也是这么做的，
                # 所以未取整的 lstsq 解会让 md5 对不上 w96）
                p, cal = B.calibrate(ENC, p)
                p["calib"] = tuple(cal["calib"])
            net = B.build(p)
            n = B.n_params(net)
            f = tmp / ("w%d.npz" % k)
            np.savez(f, **net)
            md5 = hashlib.md5(f.read_bytes()).hexdigest()
            rows.append(dict(round=k, ok=(n == 67590), n_params=n, md5=md5,
                             equals_w96=(md5 == W96_MD5), title=ent.get("title", "")[:30]))
        except Exception as e:                     # noqa: BLE001
            rows.append(dict(round=k, ok=False, err="%s: %s" % (type(e).__name__, e)))
    out = dict(note="50 轮配置的构造预检（不跑局、不消耗前向预算）",
               n_ok=sum(1 for r in rows if r.get("ok")), n=len(rows),
               rounds_equal_to_w96=[r["round"] for r in rows if r.get("equals_w96")],
               rows=rows)
    (ROOT / "w96b_preflight.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    print("构造预检：%d/%d 通过" % (out["n_ok"], out["n"]))
    bad = [r for r in rows if not r.get("ok")]
    if bad:
        print("失败：", json.dumps(bad, ensure_ascii=False))
    print("与 w96 权重完全相同的轮次：", out["rounds_equal_to_w96"])
    for r in rows:
        if r.get("ok"):
            print("  R%-3d %s %s" % (r["round"], r["md5"][:12],
                                     "（= w96）" if r["equals_w96"] else ""))


if __name__ == "__main__":
    main()
