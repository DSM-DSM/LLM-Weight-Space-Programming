#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96 并行跑轮：把指定轮次分给 N 个进程同时跑（每轮独立 seed、独立 weights 快照）。

并行只影响墙钟，不影响任何一轮的读数：每轮的 seed = 1000 + k 固定，前向局数固定 200，
权重由 w96_round_plan.json 里那一轮的结构常数决定。进程之间不共享任何可变状态：
  - 每轮自己写 w96_round_data/w96_weights_round{k}.npz 与 w96_round{k}_forward.json；
  - 不碰 w96_dsh.npz、不碰 budget 台账、不碰日志（这三样由主进程事后按轮次顺序统一生成）。
用法：
    python w96_parallel.py --from 6 --to 50 --workers 8
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "w96_round_data"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


F = load("w96_forward_mod", ROOT / "w96_forward.py")


def run_round(k):
    pth = DATA / ("w96_round%d_forward.json" % k)
    if pth.exists():
        d = json.loads(pth.read_text(encoding="utf-8"))
        return k, d["score_mean"], d["score_std"], d["elapsed_sec"], "skip"
    p, cal, entry = F.params_for_round(k)
    net = F.BUILD.build(p)
    assert F.BUILD.n_params(net) == 67590
    DATA.mkdir(parents=True, exist_ok=True)
    snap = DATA / ("w96_weights_round%d.npz" % k)
    np_savez = __import__("numpy").savez
    np_savez(snap, **net)
    r = F.run_forward(k, net)
    r["params"] = {kk: (list(v) if isinstance(v, tuple) else v) for kk, v in p.items()}
    r["calib"] = cal
    r["plan_entry"] = entry
    r["weights_md5"] = hashlib.md5(snap.read_bytes()).hexdigest()
    tmp = pth.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(pth)          # 原子落盘：主进程不会读到半个文件
    return k, r["score_mean"], r["score_std"], r["elapsed_sec"], "done"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="k0", type=int, default=6)
    ap.add_argument("--to", dest="k1", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    import multiprocessing as mp
    rounds = [k for k in range(a.k0, a.k1 + 1)]
    t0 = time.time()
    print("并行跑 R%d~R%d，%d 个进程" % (a.k0, a.k1, a.workers))
    sys.stdout.flush()
    with mp.Pool(processes=a.workers) as pool:
        for (k, mean, sd, el, st) in pool.imap_unordered(run_round, rounds):
            print("R%-3d %9.3f  sd %7.3f  %.0fs  %s" % (k, mean, sd, el, st))
            sys.stdout.flush()
    print("全部完成，墙钟 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
