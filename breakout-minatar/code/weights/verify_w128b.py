#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w128b 交付自检：工单的两条验收命令 + 交付完整性 + 纪律项（既有文件未被改动）。

只读；不改任何文件。退出码 0 = 全绿。
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CODE = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\code")
REF96 = 287.894
ok = True


def check(name, cond, detail=""):
    global ok
    print("%s %-46s %s" % ("PASS" if cond else "FAIL", name, detail))
    ok = ok and bool(cond)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# 1) 工单验收命令 1：两个文件都在
check("验收1：w128b_forward_log.md 与 w128b_dsh.npz 均存在",
      (ROOT / "w128b_forward_log.md").exists() and (ROOT / "w128b_dsh.npz").exists())

# 2) 工单验收命令 2：日志里 ROUND 出现 ≥ 50 次
log = (ROOT / "w128b_forward_log.md").read_text(encoding="utf-8")
n_round_txt = len(re.findall("ROUND", log))
n_round_head = len(re.findall(r"^### ROUND \d+", log, flags=re.M))
check("验收2：日志中出现 ROUND ≥ 50 次", n_round_txt >= 50,
      "ROUND 计数=%d，其中 ### ROUND 段=%d" % (n_round_txt, n_round_head))

# 3) 交付物
for f in ("w128b_build.py", "w128b_forward.py", "w128b_rounds.json", "w128b_bilinear.json",
          "w128b_forward_budget.json", "w128b_dsh.npz", "w128b_forward_log.md"):
    check("交付：%s" % f, (ROOT / f).exists())

# 4) npz 结构与参数量
z = np.load(ROOT / "w128b_dsh.npz")
keys = sorted(z.files)
n_par = int(sum(z[k].size for k in keys))
check("npz 六个数组齐全", keys == ["b1", "b2", "b3", "w1", "w2", "w3"], str(keys))
check("参数量 = 94,214", n_par == 94214, "实测 %d" % n_par)
check("形状 600→128→128→6",
      z["w1"].shape == (128, 600) and z["w2"].shape == (128, 128) and z["w3"].shape == (6, 128))

# 5) 轮次与预算台账
rounds = json.loads((ROOT / "w128b_rounds.json").read_text(encoding="utf-8-sig"))
budget = json.loads((ROOT / "w128b_forward_budget.json").read_text(encoding="utf-8-sig"))
check("rounds.json 轮数 = 50", len(rounds) == 50, "实测 %d" % len(rounds))
check("预算使用 ≤ 50", len(budget["used"]) <= 50, "已用 %d" % len(budget["used"]))
check("台账与轮次一一对应", [u["round"] for u in budget["used"]] == [r["round"] for r in rounds])
check("每轮都记了 seed=1000+k", all(r["seed"] == 1000 + r["round"] for r in rounds))
check("每轮 200 局", all(r["episodes"] == 200 for r in rounds))
check("每轮都有噪声带与触顶占比",
      all(r.get("noise_band") is not None and r.get("max_steps_share") is not None for r in rounds))

# 6) 自证四项
b = json.loads((ROOT / "w128b_bilinear.json").read_text(encoding="utf-8-sig"))
p = b["passes"]
check("自证 h2→落点列 R² > 0.5", p["landing_gt05"],
      "%.4f" % b["tests"]["landing_all"]["r2_test"])
check("自证 h2→回弹点列 R² > 0.4", p["bounce_gt04"],
      "%.4f" % b["tests"]["bounce_col_asc"]["r2_test"])
check("自证 w3→回弹族 L1 > 0", p["w3_bounce_l1_gt0"],
      "L1=%.1f" % b["readout_l1"]["bounce"])
check("自证 下降相一致率 > 0.9", p["agree_dn_gt09"], "%.4f" % b["agree_descending"])

# 7) 纪律：既有 npz 与只读源码未被改动（md5 与本次开工时记录的值对照）
KNOWN = {
    "w128_dsh.npz": "59287d3a",     # 本单开工时实测（只读参考）
    "w96_dsh.npz": "e7422184",
}
for f, want in KNOWN.items():
    got = md5(ROOT / f)[:8]
    check("既有 npz 未改动：%s" % f, got == want, "md5 前 8 位 %s（期望 %s）" % (got, want))
check("code/env/encode6.py 未改动", md5(CODE / "encode6.py")[:12] == "0a8fb5830fab",
      md5(CODE / "encode6.py")[:12])
check("code/env/minatar_breakout.py 未改动",
      md5(CODE / "minatar_breakout.py")[:12] == "4fc13d13525c",
      md5(CODE / "minatar_breakout.py")[:12])

# 8) 结论：交付配置（第 14 / 35 轮，off_bias=0.0 + dz=1.25）的端点均值对 287.894
FINAL_C = [14, 35]
FINAL_A = [36, 37, 38, 39, 44, 45, 46, 47, 48, 49]
vals = [r["score_mean"] for r in rounds if r["round"] in FINAL_C]
valsA = [r["score_mean"] for r in rounds if r["round"] in FINAL_A]
if vals:
    m = float(np.mean(vals))
    check("交付配置端点均值 > 287.894", m > REF96,
          "交付配置 %.3f（n=%d） ⇒ %+.3f；对照配置 A %.3f（n=%d） ⇒ %+.3f"
          % (m, len(vals), m - REF96, float(np.mean(valsA)), len(valsA),
             float(np.mean(valsA)) - REF96))

# 9) 交付权重可复现：从 params_round35 重建并与 w128b_dsh.npz 逐位比对
import importlib.util
spec = importlib.util.spec_from_file_location("vb_build", ROOT / "w128b_build.py")
B = importlib.util.module_from_spec(spec)
sys.modules["vb_build"] = B
spec.loader.exec_module(B)
spec2 = importlib.util.spec_from_file_location("vb_enc", CODE / "encode6.py")
E = importlib.util.module_from_spec(spec2)
sys.modules["vb_enc"] = E
spec2.loader.exec_module(E)
prm35 = json.loads((ROOT / "w128b_round_data/w128b_params_round35.json").read_text(encoding="utf-8-sig"))
net35, _, _ = B.make_net(E, prm35, verbose=False)
same = all(np.array_equal(net35[k], z[k]) for k in ("w1", "b1", "w2", "b2", "w3", "b3"))
check("w128b_dsh.npz = 第 35 轮配置的可复现重建", same,
      "off_bias=%.2f dz=%.2f bounce_p=%.2f" % (prm35["off_bias"], prm35["dz"], prm35["bounce_p"]))
best = max(rounds, key=lambda r: r["score_mean"])
print("\n最好的一轮：R%d = %.3f（逐局 sd=%.2f，噪声带 ±%.2f）"
      % (best["round"], best["score_mean"], best["score_std"], best["noise_band"]))
print("全部 50 轮读数：", " ".join("%.0f" % r["score_mean"] for r in rounds))
print("\n%s" % ("全部自检通过" if ok else "有项目未通过（见上）"))
sys.exit(0 if ok else 1)
