#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96 读数标定表：给出四个族在落点 0~9 上的读数误差（单位：列）。

不跑局、不消耗前向预算；只对合成状态做前向，用来看「落点 → 读数」这条
映射是否真的线性、误差有多大、误差在哪些行上变大（上升相 b=3 假设的适用范围）。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "w96_readout_table.json"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


b = load("w96_build", ROOT / "w96_build.py")
enc = load("w96_encode6", b.CODE / "encode6.py")


def read_cols(net, r, c, tr, tc, pad):
    x = enc.flatten(enc.encode(b.make_state(r, c, tr, tc, pad))).astype(np.float64)
    lg, _, _ = b.forward(net, x)
    return float(lg[3] - lg[1]) / (2.0 * b.P0["C_out"]), lg


def main():
    p = dict(b.P0)
    p, cal = b.calibrate(enc, p)
    net = b.build(p)
    rows = []
    # 下降相：对每个 (r, c, s) 取真实落点 L；读数（换算成列）应等于 L − pad
    for phase, rng in ((1, range(0, 9)), (-1, range(0, 9))):
        for s in (1, -1):
            for r in rng:
                for c in range(10):
                    tr, tc = (r - 1, c - s) if phase > 0 else (r + 1, c - s)
                    if not (0 <= tr <= 9 and 0 <= tc <= 9):
                        continue
                    L = b.true_landing(r, c, tr, tc, s, phase)
                    for pad in (0, L):
                        v, _ = read_cols(net, r, c, tr, tc, pad)
                        rows.append(dict(phase=phase, r=r, c=c, s=s, L=L, pad=pad,
                                         read=round(v, 3), err=round(v - (L - pad), 3)))
    # 汇总：误差分布（按相位、按行）
    summ = {}
    for phase, lab in ((1, "descend"), (-1, "ascend")):
        sel = [z for z in rows if z["phase"] == phase and z["pad"] == z["L"]]
        errs = np.array([z["err"] for z in sel])
        summ[lab] = dict(n=len(sel), mean=round(float(errs.mean()), 3),
                         sd=round(float(errs.std()), 3),
                         max_abs=round(float(np.abs(errs).max()), 3),
                         frac_within_half=round(float((np.abs(errs) <= 0.5).mean()), 4))
        byrow = {}
        for rr in range(0, 9):
            e = np.array([z["err"] for z in sel if z["r"] == rr])
            if len(e):
                byrow[str(rr)] = round(float(np.abs(e).max()), 2)
        summ[lab]["max_abs_by_row"] = byrow
    OUT.write_text(json.dumps(dict(summ=summ, calib=cal, rows=rows),
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
