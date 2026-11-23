# -*- coding: utf-8 -*-
"""独立复核：不 import w_a1_k4，只从 npz 与 diag json 读回核对。"""
import json
import os

import numpy as np

NPZ = "bn_repro_a1_k4_rep0.npz"
DIAG = "bn_repro_a1_k4_diag.json"

ok = True


def check(name, cond, detail=""):
    global ok
    print(("PASS" if cond else "FAIL"), name, detail)
    ok = ok and cond


check("npz exists", os.path.isfile(NPZ), "%d bytes" % os.path.getsize(NPZ))
check("diag exists", os.path.isfile(DIAG), "%d bytes" % os.path.getsize(DIAG))

with np.load(NPZ) as z:
    keys = sorted(z.files)
    w1, b1, w2, b2 = z["w1"], z["b1"], z["w2"], z["b2"]

check("npz keys", keys == ["b1", "b2", "w1", "w2"], str(keys))
check("shapes", w1.shape == (4, 400) and b1.shape == (4,)
      and w2.shape == (6, 4) and b2.shape == (6,),
      str((w1.shape, b1.shape, w2.shape, b2.shape)))
check("dtypes float64", all(a.dtype == np.float64 for a in (w1, b1, w2, b2)),
      str([a.dtype.name for a in (w1, b1, w2, b2)]))
check("total numbers 1634", w1.size + b1.size + w2.size + b2.size == 1634,
      str(w1.size + b1.size + w2.size + b2.size))
check("finite", bool(np.isfinite(w1).all() and np.isfinite(b1).all()
                     and np.isfinite(w2).all() and np.isfinite(b2).all()))

w1_nonzero = int((np.abs(w1) > 1e-9).sum())
row_nonzero = [int((np.abs(w1[j]) > 1e-9).sum()) for j in range(4)]
check("w1_nonzero >= 1400", w1_nonzero >= 1400, "%d / 1600 = %.4f" % (w1_nonzero, w1_nonzero / 1600))
check("each row >= 200", all(r >= 200 for r in row_nonzero), str(row_nonzero))
nz = np.abs(w1[np.abs(w1) > 1e-9])
check("min |nonzero| >= 0.005", float(nz.min()) >= 0.005, "min=%.4f max=%.4f" % (nz.min(), nz.max()))

ch_idx = {c: [i for i in range(400) if i % 4 == c] for c in range(4)}
means = {c: float(np.abs(w1[:, ch_idx[c]]).mean()) for c in range(4)}
for j in range(4):
    for c in (0, 1):
        v = w1[j, ch_idx[c]]
        check("unit%d ch%d both signs" % (j, c),
              bool((v > 0).any() and (v < 0).any()),
              "pos=%d neg=%d" % (int((v > 0).sum()), int((v < 0).sum())))

with open(DIAG, encoding="utf-8") as f:
    d = json.load(f)

check("diag w1_nonzero", d["w1_nonzero"] == w1_nonzero, str(d["w1_nonzero"]))
check("diag w1_size", d["w1_size"] == 1600, str(d["w1_size"]))
check("diag row_nonzero", d["row_nonzero"] == row_nonzero, str(d["row_nonzero"]))
check("diag ch0/ch1/ch3 mean_abs", all(abs(d[k] - means[c]) < 1e-12 for k, c in
                                       (("ch0_mean_abs", 0), ("ch1_mean_abs", 1), ("ch3_mean_abs", 3))),
      "json=(%.6f, %.6f, %.6f) recomputed=(%.6f, %.6f, %.6f)"
      % (d["ch0_mean_abs"], d["ch1_mean_abs"], d["ch3_mean_abs"], means[0], means[1], means[3]))
check("diag w2 matches npz", np.allclose(np.array(d["w2"], dtype=np.float64), w2),
      json.dumps(d["w2"]))
check("diag b2 matches npz", np.allclose(np.array(d["b2"], dtype=np.float64), b2),
      json.dumps(d["b2"]))
check("diag note nonempty", isinstance(d["note"], str) and len(d["note"]) > 10, d["note"])
check("diag logit_std > 0.01", float(d["logit_std"]) > 0.01, "%.8f" % d["logit_std"])
check("diag lmr signs opposite",
      d["act1_left_minus_right"] * d["act3_left_minus_right"] < 0,
      "act1=%.8f act3=%.8f" % (d["act1_left_minus_right"], d["act3_left_minus_right"]))

print("OVERALL", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
