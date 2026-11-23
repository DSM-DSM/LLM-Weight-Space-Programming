#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2 交付的独立自检：不复用生成逻辑，逐项重算并断言，输出 atari_v2_selfcheck.json。

检查项
-----
1. 编码器：10x10x8 / flat 800 / vx,vy 归一化尺度
2. 校验报告：verdict、方向可观测率 ≥0.95、落点误差中位 ≤0.6、ch0..ch5 与 v1 逐位相同
3. 权重：npz 形状与参数量 = H*800+H+H²+H+4H+4；h1/h2 非零行数
4. 50 轮记录：轮数 = 50；每轮 accepted 与 band = 1.96*√(se_before²+se_after²) 的重算一致
5. 八份评测：episodes=1000、scores 长度 1000、mean = sum(scores)/1000（重算）、
   per_seed_means 重算、encoder_flat_dim=800、指向 v2、sticky 与文件名一致
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np

OUT = "/data2/atari_work/v2/out"
ENC_JSON = "/data2/atari_work/v2/atari_encoder_v2.json"
Z95 = 1.959963984540054
WIDTHS = (32, 64, 96, 128)
res = {"checks": [], "ok": True}


def chk(name, ok, detail=""):
    res["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
    if not ok:
        res["ok"] = False
    print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""))


# ---------------------------------------------------------------- 1 编码器
enc_path = "/data2/atari_work/code/atari_encode_v2.py"
spec = importlib.util.spec_from_file_location("enc_v2_check", enc_path)
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
chk("encoder: FLAT_DIM==800", E.FLAT_DIM == 800, str(E.FLAT_DIM))
chk("encoder: N_CH==8 且 (10,10,8)", E.N_CH == 8 and (E.N_ROW, E.N_COL) == (10, 10))
chk("encoder: VEL_SCALE==6.0", E.VEL_SCALE == 6.0, str(E.VEL_SCALE))
e = E.AtariEncoder()
chk("encoder: 有 encode/reset/flatten", all(hasattr(e, m) for m in ("encode", "reset", "flatten")))
chk("encoder: 复用 v1（ch0..ch5 同一段代码）", hasattr(E, "V1") and E.V1.__name__.endswith("v1_for_v2"),
    getattr(E.V1, "__file__", "?"))

# ---------------------------------------------------------------- 2 校验报告
d = json.load(open(ENC_JSON, encoding="utf-8"))
s1, s3, s4 = d["s1_v1_six_channels"], d["s3_direction_observability"], d["s4_landing_error"]
chk("enc json: verdict = 可行", d["verdict"] == "可行", d["verdict"])
chk("enc json: 方向可观测率 >= 0.95", s3["direction_observable_rate_v2"] >= 0.95,
    "%.4f" % s3["direction_observable_rate_v2"])
med = s4["C_construction_by_class_count"]["K=3"]["median"]
chk("enc json: 落点误差中位 <= 0.6 列", med <= 0.6, "%.4f" % med)
chk("enc json: ch0..ch5 与 v1 逐位相同", s1["ch0_ch5_bitwise_equal_to_v1_rate"] == 1.0,
    "%.6f" % s1["ch0_ch5_bitwise_equal_to_v1_rate"])
chk("enc json: 速度匹配率（≤1px）>= 0.99",
    d["s2_velocity_match"]["velocity_match_rate_within_1px"] >= 0.99,
    "%.6f" % d["s2_velocity_match"]["velocity_match_rate_within_1px"])
chk("enc json: 冒烟评测 flat_dim==800",
    d.get("smoke_eval", {}).get("encoder_flat_dim") == 800,
    str(d.get("smoke_eval", {}).get("encoder_flat_dim")))

# ---------------------------------------------------------------- 3 权重
for H in WIDTHS:
    z = np.load(os.path.join(OUT, f"atari_v2_w{H}.npz"))
    w1 = z["w1"]
    nparam = int(sum(int(z[k].size) for k in ("w1", "b1", "w2", "b2", "w3", "b3")))
    formula = H * 800 + H + H * H + H + 4 * H + 4
    chk(f"w{H} npz: w1 shape (H,800)", w1.shape == (H, 800), str(w1.shape))
    chk(f"w{H} npz: 参数量 = 算式", nparam == formula, f"{nparam} vs {formula}")
    nz1 = int((np.abs(w1).sum(axis=1) > 0).sum())
    nz2 = int((np.abs(z["w2"]).sum(axis=1) > 0).sum())
    chk(f"w{H} npz: h1/h2 非零行", nz1 > 0 and nz2 > 0, f"h1 {nz1}, h2 {nz2}")

# ---------------------------------------------------------------- 4 50 轮
for H in WIDTHS:
    r = json.load(open(os.path.join(OUT, f"atari_v2_w{H}_rounds.json"), encoding="utf-8"))
    rounds = r["rounds"]
    chk(f"w{H} rounds: 轮数 = 50", len(rounds) == 50, str(len(rounds)))
    bad_band, bad_acc, bad_chain = [], [], []
    last_acc_after = None
    for k, x in enumerate(rounds):
        if x.get("stats") is None:          # 容量不足被跳过的轮次
            continue
        nb_b, nb_a = x.get("noise_band_before"), x.get("noise_band_after")
        band = float(x["band_diff"])
        if nb_b is None:                    # 第 1 轮没有 before
            last_acc_after = float(x["after"])
            continue
        # ① band 恒等式：band_diff = √(noise_band_before² + noise_band_after²)
        if abs((float(nb_b) ** 2 + float(nb_a) ** 2) ** 0.5 - band) > 5e-4:
            bad_band.append(k + 1)
        # ② 接受判据：after − before > band（严格大于）
        if bool(float(x["after"]) - float(x["before"]) > band) != bool(x["accepted"]):
            bad_acc.append(k + 1)
        # ③ 链式一致：before 必须等于上一次被接受那轮的 after（被回滚的轮不改基线）
        if last_acc_after is not None and abs(float(x["before"]) - last_acc_after) > 5e-4:
            bad_chain.append(k + 1)
        if x["accepted"]:
            last_acc_after = float(x["after"])
    chk(f"w{H} rounds: band = √(se_before²+se_after²) 重算一致", not bad_band, str(bad_band))
    chk(f"w{H} rounds: 接受判据 after−before>band 重算一致", not bad_acc, str(bad_acc))
    chk(f"w{H} rounds: 基线链（before = 上次接受的 after）一致", not bad_chain, str(bad_chain))
    chk(f"w{H} rounds: final_params / final_K 存在",
        "final_params" in r and "final_K" in r, f"K={r.get('final_K')}")

# ---------------------------------------------------------------- 5 八份评测
for H in WIDTHS:
    for suf, sticky in (("010", 0.1), ("025", 0.25)):
        e = json.load(open(os.path.join(OUT, f"atari_v2_w{H}_eval_sticky{suf}.json"), encoding="utf-8"))
        sc = np.asarray(e["scores"], dtype=np.float64)
        chk(f"w{H} s{suf}: episodes=1000 且 scores 长度 1000",
            e["episodes"] == 1000 and sc.size == 1000, f"{e['episodes']}/{sc.size}")
        chk(f"w{H} s{suf}: mean = sum(scores)/1000 重算",
            abs(float(sc.mean()) - float(e["mean"])) < 1e-5,
            "%.6f vs %.6f" % (sc.mean(), e["mean"]))
        chk(f"w{H} s{suf}: sticky 与文件名一致",
            abs(float(e["sticky_repeat_action_probability"]) - sticky) < 1e-12,
            str(e["sticky_repeat_action_probability"]))
        chk(f"w{H} s{suf}: flat_dim=800 且 encoder 指向 v2",
            e["encoder_flat_dim"] == 800 and "atari_encode_v2" in e["encoder"],
            os.path.basename(e["encoder"]))
        grp = e["episode_seed_groups"]
        groups = [k for k, g in enumerate(grp) for _ in g]
        rec = [float(np.mean([s for s, g in zip(e["scores"], groups) if g == k]))
               for k in range(len(grp))]
        chk(f"w{H} s{suf}: per_seed_means 重算一致",
            len(groups) == sc.size and all(abs(a - b) < 1e-6 for a, b in zip(rec, e["per_seed_means"])),
            str([round(v, 3) for v in rec]))

with open(os.path.join(OUT, "atari_v2_selfcheck.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=1)
n_fail = sum(1 for c in res["checks"] if not c["ok"])
print("=== %s（%d 项检查，%d 项失败）" % ("全部通过" if res["ok"] else "存在失败", len(res["checks"]), n_fail))
sys.exit(0 if res["ok"] else 1)
