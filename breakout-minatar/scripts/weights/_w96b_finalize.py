#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w96b 收尾：台账补诊断 → 端点两块 → 定版决策 → 重建日志 → 结论 → 自检 → 镜像。

定版规则（先写在日志里，再看数据，避免事后找理由）
--------------------------------------------------
比较 R41-R45（基线 1,000 局）与 R46-R50（定版候选 1,000 局）：
  * 若候选**可分地**更高（Δ > 1.96·SE），交付候选；
  * 否则（含候选更低）交付**基线**（= w96 权重本体）——两边统计上等价时选构造更简单、不引入
    冻结校准与新单元的那一个。
这条规则同时防止「从 17 个探测里挑最大值」式的选择性偏差。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen")
DATA = ROOT / "w96b_round_data"
PY = sys.executable


def run(args):
    print("\n$ " + " ".join(str(a) for a in args), flush=True)
    r = subprocess.run([PY] + [str(a) for a in args], cwd=str(ROOT),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in (r.stdout or "").strip().splitlines()[-12:]:
        print("  " + line, flush=True)
    if r.returncode != 0:
        print("  [stderr] " + (r.stderr or "")[-1500:], flush=True)
        raise SystemExit("步骤失败：%s" % (args,))
    return r.stdout


def patch_diag_ledger():
    bud = json.loads((ROOT / "w96b_forward_budget.json").read_text(encoding="utf-8"))
    diag = json.loads((ROOT / "w96b_stall_diag.json").read_text(encoding="utf-8"))
    bud["diagnostic"] = [{
        "run": 1, "episodes": 200, "seed": 1000,
        "purpose": "第一版：四项必答（是否触顶 / 末200帧周期性 / 动作锁死 / 僵持相位）+ 分数步数比",
        "result": dict(score_mean=diag["global_stall_indicators"]["score_mean"],
                       score_sd=diag["global_stall_indicators"]["score_sd"],
                       n_cap=diag["question_1_cap"]["n_cap"]),
    }, {
        "run": 2, "episodes": 200, "seed": 1000,
        "purpose": "加死因分类（末帧动作是否把挡板挪出安全列）",
        "result": "同一读数（确定性重跑）",
    }, {
        "run": 3, "episodes": 200, "seed": 1000,
        "purpose": "修正撞墙停留帧的方向推断（球列=轨迹列=0/9 时真实方向已翻向内侧）",
        "result": "同一读数（确定性重跑）",
    }, {
        "run": 4, "episodes": 200, "seed": 1000,
        "purpose": "改记**实际执行动作**（sticky 会把动作换成上一帧动作），死因才判得准",
        "result": dict(n_death=diag["death_attribution"]["n_death"],
                       sticky_kill=diag["death_cause"]["sticky_kill"],
                       pos_err_side=diag["death_cause"]["side_err"],
                       pos_err_far=diag["death_cause"]["far_err"]),
    }, {
        "run": 5, "episodes": 200, "seed": 1000,
        "purpose": "补末 200 帧边际分布（球列/球行/挡板列）与状态复现度，正式作答工单第②问",
        "result": dict(repeat_share=diag["question_1_cap"]["repeat_share_mean"],
                       ball_col_hist=diag["question_1_cap"]["ball_col_hist_mean"]),
    }]
    bud["diagnostic_note"] = ("工单第 1 条要求的停滞诊断：200 局、seed=1000，单列不计入 50 轮前向预算。"
                              "共跑 5 次，每次都是同一协议（确定性），逐局分数五次完全相同"
                              "（均值 301.500、逐局 sd 258.588、触顶 21 局），"
                              "差别只在诊断输出项越补越全；以第 5 次为正式版本。")
    (ROOT / "w96b_forward_budget.json").write_text(
        json.dumps(bud, ensure_ascii=False, indent=2), encoding="utf-8")
    print("台账：诊断 5 次已单列；前向记录 %d 条" % len(bud.get("used", [])))


def main():
    patch_diag_ledger()

    # 端点两块（必须先跑，定版决策要用它的比较结果）
    run(["w96b_endpoint.py"])
    ep = json.loads((ROOT / "w96b_endpoint.json").read_text(encoding="utf-8"))
    cmp_ = ep.get("comparison")
    if not cmp_:
        raise SystemExit("端点比较缺失：R41-R50 是否都跑完了？")

    # 定版决策
    candidate_better = cmp_["separable"] and cmp_["delta"] > 0
    src_round = 50 if candidate_better else 45
    reason = ("定版候选（R46-50）比基线块（R41-45）可分地更高：Δ=%+.3f，95%% 区间 [%+.3f, %+.3f]"
              % (cmp_["delta"], cmp_["ci95_delta"][0], cmp_["ci95_delta"][1])
              if candidate_better else
              ("定版候选与基线块不可分辨（Δ=%+.3f，95%% 区间 [%+.3f, %+.3f]）%s；"
               "按预先写好的规则交付基线（w96 权重本体，构造最简单）"
               % (cmp_["delta"], cmp_["ci95_delta"][0], cmp_["ci95_delta"][1],
                  "且候选更低" if cmp_["delta"] < 0 else "")))
    src = DATA / ("w96b_weights_round%d.npz" % src_round)
    z = np.load(src)
    net = {k: z[k] for k in z.files}
    assert int(sum(v.size for v in net.values())) == 67590
    np.savez(ROOT / "w96b_dsh.npz", **net)
    (ROOT / "w96b_delivery.json").write_text(json.dumps(dict(
        delivered_from_round=src_round, rule="候选可分地更高才交付候选，否则交付基线",
        endpoint_comparison=cmp_, reason=reason,
        delivered_npz="w96b_dsh.npz",
        baseline_block=[41, 42, 43, 44, 45], candidate_block=[46, 47, 48, 49, 50],
    ), ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n定版：w96b_dsh.npz ← 第 %d 轮权重\n  %s" % (src_round, reason))

    run(["w96b_rounds_run.py", "--relog"])
    run(["w96b_conclude.py"])
    run(["w96b_self_check.py"])
    run(["_w96b_mirror.py"])
    print("\n全部完成")


if __name__ == "__main__":
    main()
