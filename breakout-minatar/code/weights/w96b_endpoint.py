#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96b 端点汇总：把最后两组 5×200 局读数（基线块 / 定版块）合成 1,000 局终评并比较。

为什么最后要这样分块
--------------------
w96 的终评是 5 seed × 200 局 = 1,000 局（seed 1000-1004，均值 287.894）。本单只有 50 次前向，
所以把最后 10 次前向切成两块：
    R41-R45：基线（= w96 权重）  5 × 200 = 1,000 局
    R46-R50：定版（本单选定配置） 5 × 200 = 1,000 局
两块是**同一口径、同一权重构造、不同 seed**的独立 1,000 局估计，逐局 sd 约 248，
故 1,000 局的标准误 ≈ 7.8，两块之差的标准误 ≈ 11.1，95% 带 ±21.8。
这个带比单轮 200 局的 ±34.3 窄，用来回答「定版是否真的把均值推高了」。

同时给出触顶统计与「分数 = k·步数」恒等式的直接读数。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "w96b_round_data"
OUT = ROOT / "w96b_endpoint.json"
BASE_BLOCK = [41, 42, 43, 44, 45]
FINAL_BLOCK = [46, 47, 48, 49, 50]


def load_block(rounds):
    sc, st, caps = [], [], []
    ok = True
    for k in rounds:
        p = DATA / ("w96b_round%d_forward.json" % k)
        if not p.exists():
            ok = False
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        sc.append(np.array(r["per_episode_scores"], dtype=np.float64))
        st.append(np.array(r["per_episode_steps"], dtype=np.int64))
        caps.append(r["cap"]["n_cap"])
    if not sc:
        return None
    return dict(scores=np.concatenate(sc), steps=np.concatenate(st),
                n_cap=int(sum(caps)), rounds=rounds, complete=ok)


def describe(blk, label):
    s, t = blk["scores"], blk["steps"]
    n = s.size
    sd = float(s.std(ddof=1))
    se = sd / np.sqrt(n)
    cap = t >= 10000
    return dict(label=label, rounds=blk["rounds"], n=n, n_cap=int(cap.sum()),
                cap_share=round(float(cap.mean()), 4),
                mean=round(float(s.mean()), 3), sd=round(sd, 3), se=round(float(se), 3),
                ci95=[round(float(s.mean() - 1.96 * se), 3), round(float(s.mean() + 1.96 * se), 3)],
                median=float(np.median(s)), min=float(s.min()), max=float(s.max()),
                steps_mean=round(float(t.mean()), 1), steps_median=float(np.median(t)),
                cap_score_median=float(np.median(s[cap])) if cap.any() else None,
                cap_score_mean=round(float(s[cap].mean()), 2) if cap.any() else None,
                cap_steps_mean=round(float(t[cap].mean()), 1) if cap.any() else None,
                noncap_mean=round(float(s[~cap].mean()), 3) if (~cap).any() else None,
                score_per_step=round(float(s.sum() / max(t.sum(), 1)), 6),
                quantiles={q: float(np.percentile(s, q)) for q in (1, 5, 25, 50, 75, 95, 99)})


def main():
    b, f = load_block(BASE_BLOCK), load_block(FINAL_BLOCK)
    out = {"note": "最后两组 5×200 局读数合成 1,000 局终评；与 w96 的 287.894 同口径",
           "base_block_rounds": BASE_BLOCK, "final_block_rounds": FINAL_BLOCK,
           "w96_eval_1000": dict(mean=287.894, ci95=[272.540, 303.248], sd=247.725,
                                 cap_share=0.086, cap_episodes=86)}
    if b:
        out["baseline"] = describe(b, "基线（w96 权重）1,000 局")
    if f:
        out["final"] = describe(f, "定版 1,000 局")
    if b and f:
        s1, s2 = b["scores"], f["scores"]
        se1 = s1.std(ddof=1) / np.sqrt(s1.size)
        se2 = s2.std(ddof=1) / np.sqrt(s2.size)
        se_d = float(np.sqrt(se1 ** 2 + se2 ** 2))
        d = float(s2.mean() - s1.mean())
        out["comparison"] = dict(
            delta=round(d, 3), se_delta=round(se_d, 3),
            ci95_delta=[round(d - 1.96 * se_d, 3), round(d + 1.96 * se_d, 3)],
            separable=bool(abs(d) > 1.96 * se_d),
            verdict=("定版均值%s基线的 95%% 带（Δ=%+.3f，±%.3f）"
                     % ("超出" if abs(d) > 1.96 * se_d else "未超出", d, 1.96 * se_d)),
            cap_share_delta=round(float((f["steps"] >= 10000).mean()
                                        - (b["steps"] >= 10000).mean()), 4),
        )
        # 触顶局与均值的关系：把触顶局当作「被上限截断的最高分」看它的贡献
        cap2 = f["steps"] >= 10000
        out["cap_arithmetic"] = dict(
            final_n_cap=int(cap2.sum()),
            final_cap_mean=round(float(s2[cap2].mean()), 2) if cap2.any() else None,
            final_noncap_mean=round(float(s2[~cap2].mean()), 2) if (~cap2).any() else None,
            final_mean_without_cap_episodes=round(float(s2[~cap2].mean()), 2) if (~cap2).any() else None,
            interpretation=("把触顶局整块拿掉，均值会从 %.2f 掉到 %.2f（−%.2f）——"
                            "「消除触顶」与「抬高均值」在这套环境里是反方向的"
                            % (float(s2.mean()), float(s2[~cap2].mean()),
                               float(s2.mean() - s2[~cap2].mean()))) if cap2.any() else "无触顶局",
        )
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k in ("baseline", "final", "comparison")},
                     ensure_ascii=False, indent=1)[:2200])
    if "comparison" in out:
        print(out["comparison"]["verdict"])
    print("已写", OUT.name)


if __name__ == "__main__":
    main()
