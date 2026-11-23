#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96b 新单元的合成状态自检：hold_r8 / lead_dir 是否在**该动的那一类帧**上生效。

只跑合成状态（不做局运行，不消耗前向预算）：
 1. 余量单元 82~86 在六类帧上的取值是否与设计一致；
 2. hold_r8=1/2/3 是否只在对应帧型上把动作压成 a0（且其余帧动作分布不变）；
 3. lead_dir 是否让瞄准列偏移 = lead_dir·球水平方向（用 aim_map 的 |err| 量）。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CODE = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\code")
U_HOLD = {1: 82, 2: 83, 3: 84}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


B = load("w96b_build_chk", ROOT / "w96b_build.py")
ENC = load("w96b_encode6_chk", CODE / "encode6.py")


def prep(p):
    """按前向器同一口径准备参数（freeze_calib 时跳过重解）。"""
    if p.get("freeze_calib"):
        p["calib"] = tuple(p["freeze_calib"])
    else:
        p, cal = B.calibrate(ENC, p)
        p["calib"] = tuple(cal["calib"])
    return p, B.build(p)


def unit_vals(net, r, c, tr, tc, pad):
    x = ENC.flatten(ENC.encode(B.make_state(r, c, tr, tc, pad))).astype(np.float64)
    lg, _, h2 = B.forward(net, x)
    return [float(h2[u]) for u in (82, 83, 84, 85, 86)], lg


def cases():
    return [
        ("正常下降 r6c4", 6, 4, 5, 3),
        ("正常上升 r5c4", 5, 4, 6, 3),
        ("砖块回弹 r4c5", 4, 5, 4, 4),
        ("第8行侧面弹回", 8, 5, 8, 4),
        ("第8行接球", 8, 5, 8, 5),
        ("左墙贴 r6c0", 6, 0, 5, 0),
    ]


def main():
    out = {"note": "合成状态自检（不跑局、不消耗前向预算）", "unit_checks": [],
           "hold_checks": [], "lead_dir_aim": {}}
    p0 = dict(B.P0)

    for hold, lead in ((0, 0.0), (1, 0.0), (2, 0.0), (3, 0.0), (0, 0.5)):
        p = dict(p0)
        p["hold_r8"], p["lead_dir"] = hold, lead
        if lead:
            p["freeze_calib"] = list(B.W96_CALIB)
        p, net = prep(p)
        for (lab, r, c, tr, tc) in cases():
            vals, lg = unit_vals(net, r, c, tr, tc, 5)
            out["unit_checks"].append(dict(
                hold=hold, lead_dir=lead, frame=lab, r=r, c=c, tr=tr, tc=tc,
                u82_hold1=round(vals[0], 3), u83_hold2=round(vals[1], 3),
                u84_hold3=round(vals[2], 3), u85_dir=round(vals[3], 3),
                u86_one=round(vals[4], 3), action=int(np.argmax(lg)),
                gap=round(float(lg[3] - lg[1]), 2)))

    # hold 只压对应帧型
    for hold in (1, 2, 3):
        p = dict(p0)
        p["hold_r8"] = hold
        p, net = prep(p)
        rows = []
        for (lab, r, c, tr, tc) in cases():
            acts = []
            for pad in range(10):
                lg, _, _ = B.forward(net, ENC.flatten(ENC.encode(
                    B.make_state(r, c, tr, tc, pad))).astype(np.float64))
                acts.append(int(np.argmax(lg)))
            rows.append(dict(frame=lab, all_a0=bool(all(a == 0 for a in acts)), acts=acts))
        out["hold_checks"].append(dict(hold_r8=hold, unit=U_HOLD[hold], rows=rows))

    # lead_dir 的瞄准偏移（必须冻结校准，否则被校准吸收）
    for lead in (0.0, 0.25, 0.5, -0.5):
        p = dict(p0)
        p["lead_dir"] = lead
        p["freeze_calib"] = list(B.W96_CALIB)
        p, net = prep(p)
        am = B.aim_map(net, ENC)
        out["lead_dir_aim"][str(lead)] = dict(
            desc_abs=am["desc"]["err_abs_mean"], asc_abs=am["asc"]["err_abs_mean"],
            desc_err=am["desc"]["err_mean"], asc_err=am["asc"]["err_mean"])

    (ROOT / "w96b_unit_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    print("== 余量单元取值（hold=0, lead=0 基线不接线，全部为 0 属正常）==")
    for c in out["unit_checks"]:
        if c["hold"] == 0 and c["lead_dir"] == 0.0:
            print("  %-14s act=%d（未接线）" % (c["frame"], c["action"]))
    print("== hold=2 时的单元取值 ==")
    for c in out["unit_checks"]:
        if c["hold"] == 2:
            print("  %-14s u83(侧面弹回)=%+.2f u82=%+.2f u84=%+.2f act=%d"
                  % (c["frame"], c["u83_hold2"], c["u82_hold1"], c["u84_hold3"], c["action"]))
    print("== hold 生效帧型 ==")
    for h in out["hold_checks"]:
        print("  hold_r8=%d：" % h["hold_r8"]
              + "；".join("%s→%s" % (r["frame"], "全a0" if r["all_a0"] else "混合")
                          for r in h["rows"]))
    print("== lead_dir 瞄准偏移（|err| 应为 |lead_dir|）==")
    print("  " + json.dumps(out["lead_dir_aim"], ensure_ascii=False))
    print("已写 w96b_unit_check.json")


if __name__ == "__main__":
    main()
