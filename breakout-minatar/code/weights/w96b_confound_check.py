#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证「R18 塌到 0 分是冻结校准与上升族斜率冲突」这一说法（合成状态，不跑局、不消耗前向）。

对照四组，各算合成状态上的动作一致率：
  A 基线（校准重解）
  B 基线 + 冻结校准          → 应与 A 相同（冻结的就是 A 解出的系数）
  C asc_w=1.5 + 校准重解      → asc_w 的干净效应
  D asc_w=1.5 + 冻结校准      → 与 R18 同配置；若上升相一致率崩掉，则 R18 的 0 分是校准冲突
输出 w96b_confound_check.json。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\code")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


B = load("w96b_build_cf", ROOT / "w96b_build.py")
ENC = load("w96b_encode6_cf", CODE / "encode6.py")


def prep(p):
    if p.get("freeze_calib"):
        p["calib"] = tuple(p["freeze_calib"])
    else:
        p, cal = B.calibrate(ENC, p)
        p["calib"] = tuple(cal["calib"])
    return p, B.build(p)


def main():
    CAL = list(B.W96_CALIB)
    cases = {
        "A_基线_校准重解": dict(),
        "B_基线_冻结校准": dict(freeze_calib=CAL),
        "C_ascw1.5_校准重解": dict(asc_w=1.5),
        "D_ascw1.5_冻结校准": dict(asc_w=1.5, freeze_calib=CAL),
        "E_lead0.5_冻结校准": dict(lead_dir=0.5, freeze_calib=CAL),
        "F_lead0.5_校准重解": dict(lead_dir=0.5),
    }
    out = {"note": "合成状态（不跑局、不消耗前向预算）：检验冻结校准与上升族斜率改动的冲突",
           "rows": []}
    for name, over in cases.items():
        p = dict(B.P0)
        p.update(over)
        p, net = prep(p)
        ev = B.evaluate(net, ENC)
        am = B.aim_map(net, ENC)
        out["rows"].append(dict(case=name, agree_dn=round(ev["agree_dn"], 4),
                                agree_up=round(ev["agree_up"], 4),
                                agree_all=round(ev["agree_all"], 4),
                                aim_desc_abs=am["desc"]["err_abs_mean"],
                                aim_asc_abs=am["asc"]["err_abs_mean"]))
        print("%-20s 下降一致 %.4f  上升一致 %.4f  合计 %.4f | 瞄准误差 下降 %.3f 上升 %.3f"
              % (name, ev["agree_dn"], ev["agree_up"], ev["agree_all"],
                 am["desc"]["err_abs_mean"], am["asc"]["err_abs_mean"]))
    (ROOT / "w96b_confound_check.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("已写 w96b_confound_check.json")


if __name__ == "__main__":
    main()
