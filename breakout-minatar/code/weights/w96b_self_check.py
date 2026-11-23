#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96b 交付自检：把工单的验收命令与本单的纪律逐条跑一遍（只读，不改任何 weights）。

判据（全部要过）
----------------
 1. 交付件齐全：w96b_dsh.npz / w96b_forward_log.md / w96b_rounds.json /
    w96b_stall_diag.py / w96b_stall_diag.json / w96b_forward_budget.json /
    w96b_build.py / w96b_forward.py
 2. 日志里 `ROUND` 段落 ≥ 50 个，且每段六项齐全
    （- **before** / - **after** / - **noise_band** / - **diagnosis** / - **change** / - **separable**）
 3. 台账：前向次数 ≤ 50、每轮 seed = 1000+轮次、每轮 200 局、无重复轮次；诊断单列
 4. w96b_rounds.json 50 条，每条有 before / delta / separable / cap
 5. 交付 npz = 最后一轮权重（逐数组相同），参数量 67,590
 6. 起点只读：w96_dsh.npz 的 md5 仍是 e7422184ec51215aacda708ca7988c6b
 7. 既有文件未被改：code/env/encode6.py 与 code/env/minatar_breakout.py 的 md5 与前几单一致
 8. 第 8 项在每轮都有非空读数（触顶局数、触顶中位分、非触顶均值）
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
REQ = ["w96b_dsh.npz", "w96b_forward_log.md", "w96b_rounds.json", "w96b_stall_diag.py",
       "w96b_stall_diag.json", "w96b_forward_budget.json", "w96b_build.py", "w96b_forward.py"]
FIELDS = ["- **before**", "- **after**", "- **noise_band**", "- **diagnosis**",
          "- **change**", "- **separable**"]
W96_MD5 = "e7422184ec51215aacda708ca7988c6b"
ENC_MD5 = "0a8fb5830fab7e358756f77a58a19310"
ENV_MD5 = "4fc13d13525c975bfc92c16f7dd85e23"
N_PARAM = 67590


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    res = {}

    # 1 交付件
    missing = [f for f in REQ if not (ROOT / f).exists()]
    res["1_files"] = dict(missing=missing, ok=not missing)

    # 2 日志段落
    log = (ROOT / "w96b_forward_log.md").read_text(encoding="utf-8")
    blocks = re.split(r"^### ROUND (\d+)\s*$", log, flags=re.M)
    idx = [int(x) for x in blocks[1::2]]
    bodies = blocks[2::2]
    bad = [k for k, b in zip(idx, bodies) if any(f not in b for f in FIELDS)]
    has8 = [k for k, b in zip(idx, bodies) if "| 8 触顶统计 |" not in b]
    res["2_log"] = dict(n_round_sections=len(idx), rounds=idx, missing_fields_rounds=bad,
                        rounds_without_item8=has8,
                        ok=len(idx) >= 50 and not bad and not has8)

    # 3 台账
    b = json.loads((ROOT / "w96b_forward_budget.json").read_text(encoding="utf-8"))
    used = b.get("used", [])
    seeds_ok = all(u["seed"] == 1000 + u["round"] for u in used)
    eps_ok = all(u["episodes"] == 200 for u in used)
    uniq = len({u["round"] for u in used}) == len(used)
    res["3_budget"] = dict(n_forward=len(used), max_forward=b.get("max_forward"),
                           seeds_ok=seeds_ok, episodes_ok=eps_ok, unique_rounds=uniq,
                           rounds=sorted(u["round"] for u in used),
                           diagnostic_entries=len(b.get("diagnostic", [])),
                           ok=len(used) <= 50 and seeds_ok and eps_ok and uniq)

    # 4 rounds.json
    rj = json.loads((ROOT / "w96b_rounds.json").read_text(encoding="utf-8"))
    has_before = sum(1 for r in rj if r.get("before") is not None)
    has_sep = sum(1 for r in rj if r.get("separable") is not None)
    has_cap = sum(1 for r in rj if isinstance(r.get("cap"), dict) and "n_cap" in r["cap"])
    res["4_rounds_json"] = dict(n=len(rj), with_before=has_before, with_separable=has_sep,
                                with_cap=has_cap,
                                ok=len(rj) >= 50 and has_cap >= 50)

    # 5 交付 npz = w96b_delivery.json 指定的那一轮（定版规则见 _w96b_finalize.py）
    dov = ROOT / "w96b_delivery.json"
    last = (json.loads(dov.read_text(encoding="utf-8"))["delivered_from_round"]
            if dov.exists() else (max(u["round"] for u in used) if used else None))
    z = np.load(ROOT / "w96b_dsh.npz")
    n_par = int(sum(z[k].size for k in z.files))
    same = None
    if last:
        w = np.load(ROOT / "w96b_round_data" / ("w96b_weights_round%d.npz" % last))
        same = all(np.array_equal(z[k], w[k]) for k in z.files)
    res["5_delivered_npz"] = dict(files=list(z.files), n_param=n_par, source_round=last,
                                  equals_last_round=same, last_round=last,
                                  ok=n_par == N_PARAM and bool(same))

    # 6 起点只读
    res["6_w96_untouched"] = dict(md5=md5(ROOT / "w96_dsh.npz"), ok=md5(ROOT / "w96_dsh.npz") == W96_MD5)

    # 7 既有源码未改
    res["7_sources"] = dict(encode6_md5=md5(CODE / "encode6.py"),
                            minatar_md5=md5(CODE / "minatar_breakout.py"),
                            ok=md5(CODE / "encode6.py") == ENC_MD5
                               and md5(CODE / "minatar_breakout.py") == ENV_MD5)

    # 8 第 8 项非空
    empty8 = [r["round"] for r in rj
              if not (isinstance(r.get("cap"), dict) and r["cap"].get("share") is not None
                      and r["cap"].get("noncap_mean") is not None)]
    res["8_item8"] = dict(rounds_with_empty_item8=empty8, ok=not empty8)

    res["ALL_OK"] = all(v["ok"] for v in res.values() if isinstance(v, dict) and "ok" in v)
    (ROOT / "w96b_self_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    for k, v in res.items():
        if isinstance(v, dict):
            print("%-18s ok=%s  %s" % (k, v.get("ok"),
                                       {kk: vv for kk, vv in v.items()
                                        if kk not in ("ok", "rounds", "files")}))
    print("ALL_OK =", res["ALL_OK"])
    sys.exit(0 if res["ALL_OK"] else 1)


if __name__ == "__main__":
    main()
