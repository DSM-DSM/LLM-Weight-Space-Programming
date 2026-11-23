# -*- coding: utf-8 -*-
"""B1 权重落盘器：把 spec JSON 里**人写的显式数字**放进 npz，不做任何计算或公式推导。

spec 结构（spec 里每个数都是逐条写出来的常量；本脚本只做「赋值」这一个动作）
{
  "round": 1,
  "tag": "b1_r01",
  "note": "第 1 轮：从零手写稀疏数组",
  "base": null,                    # null=从零；或上一轮 npz 路径（先原样载入，再叠加显式编辑）
  "layers": {
     "w1": {"shape": [128, 800], "fill": 0.0,
            "set":   [[row, col, val], ...],
            "block": [{"row": 2, "cols": [12, 20, ...], "val": -2.0},
                      {"row": 3, "mask": {"ch": 1, "rows": [0, 1, ...],
                                          "cols": [0, 1, ...]}, "val": -2.0}]},
     "b1": {"shape": [128], "fill": 0.0, "set": [[idx, 0, val], ...]},
     "w2": {"shape": [128, 128], "fill": 0.0, "set": [...]},
     "b2": {"shape": [128], "fill": 0.0, "set": [...]},
     "w3": {"shape": [4, 128], "fill": 0.0, "set": [...]},
     "b3": {"shape": [4], "fill": 0.0, "set": [...]}
  }
}
base 存在时 shape 可省：数组先由 base 原样载入（即"上一轮的数组"），再叠加 set/block
（即"对上一轮数组的显式数值编辑"）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

LAYERS = ("w1", "b1", "w2", "b2", "w3", "b3")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(spec):
    base = spec.get("base")
    arrs = {}
    if base:
        z = np.load(base)
        arrs = {k: np.array(z[k], dtype=np.float64) for k in z.files}
        z.close()

    logs = []
    for name in LAYERS:
        cfg = spec["layers"].get(name)
        if cfg is None:
            continue
        if name in arrs and "shape" not in cfg:
            a = arrs[name]
        else:
            shape = cfg.get("shape")
            if shape is None:
                raise ValueError(f"{name} 既不在 base 里也没有 shape")
            a = np.full(tuple(int(s) for s in shape), float(cfg.get("fill", 0.0)),
                        dtype=np.float64)
        for item in cfg.get("set", []):
            r, c, v = item
            if len(a.shape) == 1:
                old = float(a[int(r)])
                a[int(r)] = float(v)
                logs.append({"layer": name, "idx": int(r), "old": old, "new": float(v)})
            else:
                old = float(a[int(r), int(c)])
                a[int(r), int(c)] = float(v)
                logs.append({"layer": name, "row": int(r), "col": int(c),
                             "old": old, "new": float(v)})
        for blk in cfg.get("block", []):
            r = int(blk["row"])
            v = float(blk["val"])
            if "mask" in blk:
                # 只是**寻址**：按编码器的公开布局 idx = (row*10 + col)*8 + ch 展开格点，
                # 值仍取 block 里写好的那个显式常数。
                m = blk["mask"]
                ch = int(m["ch"])
                cols = [(int(rr) * 10 + int(cc)) * 8 + ch
                        for rr in m["rows"] for cc in m["cols"]]
                label = {"ch": ch, "n_addr": len(cols)}
            else:
                cols = [int(c) for c in blk["cols"]]
                label = None
            if len(a.shape) == 1:
                raise ValueError(f"{name} 是 1 维，不能用 block")
            for c in cols:
                a[r, c] = v
            logs.append({"layer": name, "row": r, "val": v,
                         "cols": label if label else cols})
        arrs[name] = a

    missing = [k for k in LAYERS if k not in arrs]
    if missing:
        raise KeyError(f"缺少层 {missing}")
    logs.append({"params_total": int(sum(arrs[k].size for k in LAYERS)),
                 "shapes": {k: list(arrs[k].shape) for k in LAYERS}})
    return arrs, logs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    with open(a.spec, encoding="utf-8") as f:
        spec = json.load(f)
    arrs, logs = build(spec)
    np.savez_compressed(a.out, **arrs)
    info = {
        "spec": os.path.abspath(a.spec),
        "spec_sha256": sha256_of(a.spec),
        "out": os.path.abspath(a.out),
        "out_sha256": sha256_of(a.out),
        "round": spec.get("round"),
        "tag": spec.get("tag"),
        "note": spec.get("note"),
        "params": {k: int(arrs[k].size) for k in LAYERS},
        "params_total": int(sum(arrs[k].size for k in LAYERS)),
        "nonzero": {k: int(np.count_nonzero(arrs[k])) for k in LAYERS},
        "edits": logs,
    }
    if a.log:
        with open(a.log, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: info[k] for k in ("round", "tag", "params_total", "nonzero",
                                           "out_sha256")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
