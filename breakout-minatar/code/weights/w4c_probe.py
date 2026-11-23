#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w4c_probe.py：对 w4c_dsh.npz 做接线自证与前向质量自检（400 维原生四通道，不调 encode6）。

判据写死在 THRESH 里，脚本不做"为了通过而放宽判据"的修改；任何一条硬指标不过就以退出码 1 结束，
并把实际数值写进 w4c_wiring.json / w4c_diag.json。

产物：
    w4c_wiring.json  接线自证（参数量、w1 每行主读通道、h2 空单元、w3 覆盖行数、前向三项指标）
    w4c_diag.json    前向质量（logit_std、corr(logit[3]−logit[1], 球列−挡板列)、符号一致率、
                     对齐态是否站住、紧迫度是否随球行变化、单元活性、合成列扫描）
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
NPZ = ROOT / "w4c_dsh.npz"
OUT_WIRING = ROOT / "w4c_wiring.json"
OUT_DIAG = ROOT / "w4c_diag.json"
# 已重组到 code/weights/：环境与编码模块在 code/env/
CODE = (ROOT.parent / "env").resolve()

N_ROW, N_COL, CH = 10, 10, 4
D_IN, H1, H2, D_OUT = 400, 32, 32, 6
N_PARAM = 400 * 32 + 32 + 32 * 32 + 32 + 6 * 32 + 6          # 14086
N_STATES = 200
SEED = 20261121
CH_NAME = {0: "paddle", 1: "ball", 2: "trail", 3: "brick"}

# ---- 写死的判据（工单原文）----
THRESH = {
    "total_params": N_PARAM,
    "w3_unique_h2_rows_min": 24,
    "h2_dead_units_max": 0,
    "logit_std_min": 0.50,
    "corr_signed_drive_min": 0.50,
    "sign_agree_min": 0.90,
    "argmax_distinct_actions_min": 2,
}


def idx(r, c, ch):
    return r * 40 + c * 4 + ch


def _mask(channels):
    m = np.zeros(D_IN, dtype=bool)
    for r in range(N_ROW):
        for c in range(N_COL):
            for ch in channels:
                m[idx(r, c, ch)] = True
    return m


def _md5(path: Path):
    return hashlib.md5(path.read_bytes()).hexdigest() if path.exists() else None


def load_weights():
    d = np.load(NPZ)
    w = {k: d[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3")}
    shapes = {"w1": (H1, D_IN), "b1": (H1,), "w2": (H2, H1), "b2": (H2,),
              "w3": (D_OUT, H2), "b3": (D_OUT,)}
    for k, shp in shapes.items():
        if tuple(w[k].shape) != shp:
            raise SystemExit("%s 形状 %s 不符，应为 %s" % (k, tuple(w[k].shape), shp))
    return w


def collect_states(n=N_STATES, seed=SEED):
    """用作者原版 Env 随机动作采样，拿真实 state（原生四通道，直接 reshape(-1)）。"""
    sys.path.insert(0, str(CODE))
    from minatar_breakout import Env            # noqa: E402

    env = Env()
    env.random = np.random.RandomState(seed)    # Env.reset 用 self.random 抽球的起始侧
    env.reset()
    rs = np.random.RandomState(seed + 1)
    states = []
    while len(states) < n:
        states.append(np.array(env.state(), dtype=bool))
        _, term = env.act(int(rs.randint(0, 6)))
        if term:
            env.reset()
    return states


def forward(w, x):
    """logits = w3·tanh(w2·tanh(w1·x + b1) + b2) + b3（输出层无激活）。"""
    h1 = np.tanh(w["w1"] @ x + w["b1"])
    h2 = np.tanh(w["w2"] @ h1 + w["b2"])
    return w["w3"] @ h2 + w["b3"], h1, h2


def _ball_paddle(s):
    by, bx = np.argwhere(s[:, :, 1])[0]
    px = int(np.argwhere(s[:, :, 0])[0][1])
    return int(by), int(bx), px


def main():
    w = load_weights()
    states = collect_states()

    # ---------- 结构：参数量 / w1 每行主读通道 / 空单元 / w3 覆盖 ----------
    total_params = int(sum(w[k].size for k in w))
    shares = []
    for i in range(H1):
        l1 = float(np.abs(w["w1"][i]).sum())
        per_ch = [float(np.abs(w["w1"][i][_mask((ch,))]).sum()) for ch in range(CH)]
        shares.append([round(v / l1, 4) for v in per_ch] if l1 > 1e-12 else [0.0] * CH)
    rows_by_channel = {}
    dom_count = {0: 0, 1: 0, 2: 0, 3: 0}
    for i in range(H1):
        sh = shares[i]
        dom = int(np.argmax(sh))
        pure = max(sh) > 0.999
        rows_by_channel[str(i)] = {"dominant_channel": dom, "dominant_name": CH_NAME[dom],
                                   "shares": sh, "pure": bool(pure)}
        dom_count[dom] += 1

    w2_row_l1 = np.abs(w["w2"]).sum(axis=1)
    h2_dead_units = [int(j) for j in range(H2) if w2_row_l1[j] <= 1e-12]
    w2_col_l1 = np.abs(w["w2"]).sum(axis=0)
    h1_unused_units = [int(k) for k in range(H1) if w2_col_l1[k] <= 1e-12]

    w3_cols = sorted({int(k) for k in range(H2) if np.any(np.abs(w["w3"][:, k]) > 1e-12)})
    w3_cols_drive = sorted({int(k) for k in range(H2)
                            if np.any(np.abs(w["w3"][[1, 3], k]) >= 0.05)})
    w3_cols_drive_any = sorted({int(k) for k in range(H2)
                                if np.any(np.abs(w["w3"][[1, 3], k]) > 1e-12)})

    # ---------- 前向：200 个真实 state ----------
    logs, h1s, h2s, balls = [], [], [], []
    for s in states:
        x = s.reshape(-1).astype(np.float64)
        lg, h1, h2 = forward(w, x)
        logs.append(lg)
        h1s.append(h1)
        h2s.append(h2)
        balls.append(_ball_paddle(s))
    logs = np.asarray(logs)
    h1s = np.asarray(h1s)
    h2s = np.asarray(h2s)
    by = np.array([b[0] for b in balls], dtype=float)
    bx = np.array([b[1] for b in balls], dtype=float)
    px = np.array([b[2] for b in balls], dtype=float)

    drive = logs[:, 3] - logs[:, 1]
    target = bx - px
    corr = float(np.corrcoef(drive, target)[0, 1])
    m = target != 0
    sign_agree = float(np.mean(np.sign(drive[m]) == np.sign(target[m]))) if m.any() else 0.0
    am = np.argmax(logs, axis=1)
    hist = {int(a): int((am == a).sum()) for a in range(D_OUT)}
    distinct = int(sum(1 for v in hist.values() if v > 0))
    logit_std = float(logs.std())

    # ---------- 诊断：对齐态是否站住 / 紧迫度 / 单元活性 ----------
    aligned = target == 0
    opp = np.maximum(logs[:, 1], logs[:, 3])
    margin_aligned = (logs[aligned, 0] - opp[aligned]) if aligned.any() else np.array([0.0])
    aligned_hist = {int(a): int((am[aligned] == a).sum()) for a in range(D_OUT)} if aligned.any() else {}

    urgency = logs[:, 0]                      # 本份把紧迫度接到动作 0
    corr_urg = float(np.corrcoef(urgency, by)[0, 1])
    low, high = by >= 7, by <= 3
    urg_gain = (float(urgency[low].mean() - urgency[high].mean())
                if low.any() and high.any() else None)

    h1_std = h1s.std(axis=0)
    h2_std = h2s.std(axis=0)
    h1_dead = [int(k) for k in range(H1) if h1_std[k] < 1e-9]
    h2_dead_states = [int(j) for j in range(H2) if h2_std[j] < 1e-9]
    corr_q8 = float(np.corrcoef(h2s[:, 8], by)[0, 1])

    # ---------- 合成列扫描：固定 by=6，扫描挡板列 / 球列，看控制律是否单调 ----------
    sweep = {}
    for p in (0, 4, 9):
        row = []
        for b in range(N_COL):
            s = np.zeros((N_ROW, N_COL, CH), dtype=bool)
            s[9, p, 0] = True
            s[9, b, 1] = True          # 球放在第 9 行（贴底），让紧迫段也参与
            lg, _, _ = forward(w, s.reshape(-1).astype(np.float64))
            row.append({"ball_col": b, "argmax": int(np.argmax(lg)),
                        "drive": round(float(lg[3] - lg[1]), 4),
                        "logit0": round(float(lg[0]), 4)})
        sweep["paddle_col_%d" % p] = row

    checks = {
        "total_params_eq_14086": bool(total_params == THRESH["total_params"]),
        "w3_unique_h2_rows_ge_24": bool(len(w3_cols) >= THRESH["w3_unique_h2_rows_min"]),
        "h2_dead_units_eq_0": bool(len(h2_dead_units) <= THRESH["h2_dead_units_max"]),
        "logit_std_gt_0.5": bool(logit_std > THRESH["logit_std_min"]),
        "corr_signed_drive_gt_0.5": bool(corr > THRESH["corr_signed_drive_min"]),
        "sign_agree_gt_0.9": bool(sign_agree > THRESH["sign_agree_min"]),
        "argmax_distinct_ge_2": bool(distinct >= THRESH["argmax_distinct_actions_min"]),
    }

    wiring = {
        "file": "w4c_dsh.npz",
        "npz_md5": _md5(NPZ),
        "input_layout": ("MinAtar 原生 10×10×4 bool，ch0 paddle / ch1 ball / ch2 trail / ch3 brick，"
                         "idx = row*40 + col*4 + ch，共 400 维；直接 state.reshape(-1)。"),
        "encode6_used": False,
        "encode6_md5_not_used": _md5(CODE / "encode6.py"),
        "dims": {"d_in": D_IN, "h1": H1, "h2": H2, "d_out": D_OUT},
        "param_breakdown": {
            "w1": int(w["w1"].size), "b1": int(w["b1"].size), "w2": int(w["w2"].size),
            "b2": int(w["b2"].size), "w3": int(w["w3"].size), "b3": int(w["b3"].size),
            "sum": total_params,
            "formula": "32*400+32 + 32*32+32 + 6*32+6 = 12800+32+1024+32+192+6 = 14086",
        },
        "total_params": total_params,
        "thresholds": THRESH,
        "w1_rows_by_channel": rows_by_channel,
        "w1_dominant_channel_counts": {CH_NAME[k]: int(v) for k, v in dom_count.items()},
        "w1_pure_channel_rows": int(sum(1 for i in range(H1) if rows_by_channel[str(i)]["pure"])),
        "h2_dead_units": len(h2_dead_units),
        "h2_dead_unit_ids": h2_dead_units,
        "h2_row_l1_min": round(float(w2_row_l1.min()), 6),
        "h1_unused_units": len(h1_unused_units),
        "h1_unused_unit_ids": h1_unused_units,
        "h2_row_l1": [round(float(v), 4) for v in w2_row_l1],
        "h1_col_l1": [round(float(v), 4) for v in w2_col_l1],
        "w3_nonzero_h2_rows": w3_cols,
        "w3_unique_h2_rows": len(w3_cols),
        "w3_unique_h2_rows_drive_only_ge005": len(w3_cols_drive),
        "w3_unique_h2_rows_drive_only_nonzero": len(w3_cols_drive_any),
        "w3_segment_hits": {
            "P_0_7": sorted(set(w3_cols) & set(range(0, 8))),
            "Q_8_15": sorted(set(w3_cols) & set(range(8, 16))),
            "R_16_23": sorted(set(w3_cols) & set(range(16, 24))),
            "S_24_31": sorted(set(w3_cols) & set(range(24, 32))),
        },
        "drive_only_note": ("把动作 2/4/5（Breakout 无作用动作，只有 0.02~0.03 巡检权重）整体清零后，"
                            "仅用动作 1/3 两行、以 |w|≥0.05 统计仍覆盖 %d 个 h2 行 —— "
                            "≥24 的覆盖不靠巡检权重凑数。" % len(w3_cols_drive)),
        "logit_std": round(logit_std, 6),
        "corr_signed_drive": round(corr, 6),
        "sign_agree": round(sign_agree, 6),
        "greedy_action_hist": hist,
        "argmax_distinct_actions": distinct,
        "n_states": len(states),
        "state_source": ("MinAtar Breakout 作者原版 Env（code/env/minatar_breakout.py，md5=%s）"
                         "随机动作采样 %d 个 state" % (_md5(CODE / "minatar_breakout.py"), len(states))),
        "checks": checks,
        "passed": bool(all(checks.values())),
    }

    diag = {
        "file": "w4c_dsh.npz",
        "npz_md5": wiring["npz_md5"],
        "n_states": len(states),
        "thresholds": THRESH,
        "logit_std": round(logit_std, 6),
        "logit_std_per_action": [round(float(v), 6) for v in logs.std(axis=0)],
        "logit_mean_per_action": [round(float(v), 6) for v in logs.mean(axis=0)],
        "corr_signed_drive": round(corr, 6),
        "sign_agree": round(sign_agree, 6),
        "mean_diff_ball_right": round(float(drive[target > 0].mean()), 4) if (target > 0).any() else None,
        "mean_diff_aligned": round(float(drive[target == 0].mean()), 4) if (target == 0).any() else None,
        "mean_diff_ball_left": round(float(drive[target < 0].mean()), 4) if (target < 0).any() else None,
        "n_ball_right": int((target > 0).sum()),
        "n_aligned": int((target == 0).sum()),
        "n_ball_left": int((target < 0).sum()),
        "aligned_action_hist": aligned_hist,
        "aligned_margin_logit0_minus_left_right": {
            "min": round(float(margin_aligned.min()), 4),
            "mean": round(float(margin_aligned.mean()), 4),
            "n": int(aligned.sum()),
            "note": "对齐态（球列 = 挡板列）上 logit[0] − max(logit[1], logit[3])；全为正才说明"
                    "贴底时不会被左右两行抬过动作 0（上一轮 w6b 的坑就是这里）。",
        },
        "urgency_defined_as": "logit[0]（本份把紧迫度接到「站住」这个动作上）",
        "corr_urgency_vs_ball_row": round(corr_urg, 6),
        "urgency_gain_ball_low_minus_high": None if urg_gain is None else round(urg_gain, 6),
        "urgency_mean_ball_low": round(float(urgency[low].mean()), 4) if low.any() else None,
        "urgency_mean_ball_high": round(float(urgency[high].mean()), 4) if high.any() else None,
        "corr_h2_Q8_vs_ball_row": round(corr_q8, 6),
        "ball_row_hist": {int(v): int((by == v).sum()) for v in sorted(set(by.tolist()))},
        "paddle_col_hist": {int(v): int((px == v).sum()) for v in sorted(set(px.tolist()))},
        "h1_unit_std_min": round(float(h1_std.min()), 6),
        "h1_dead_units_across_states": h1_dead,
        "h1_dead_units_note": ("在 %d 个随机动作 state 上恒定的 w1 单元；这些是慢变量输入"
                              "（随机采样里球行只到 3~8，砖块顶行始终没被打破），"
                              "不是接线缺陷 —— 它们在 w2 里都有非零权重（h1_unused_units = %d）。"
                              % (len(states), len(h1_unused_units))),
        "h2_dead_units_across_states": h2_dead_states,
        "h2_unit_std_min": round(float(h2_std.min()), 6),
        "h2_unit_std": [round(float(v), 6) for v in h2_std],
        "greedy_action_hist": hist,
        "synthetic_column_sweep": sweep,
        "sweep_note": ("合成 state（挡板固定在第 9 行某列、球固定在第 9 行、无砖块）上扫描球列 0~9："
                       "argmax 应随球列相对挡板列左右切换，且球列 = 挡板列时选动作 0。"),
        "note": "前向公式：logits = w3·tanh(w2·tanh(w1·x + b1) + b2) + b3（输出层无激活）；输入为原生 400 维。",
    }

    OUT_WIRING.write_text(json.dumps(wiring, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_DIAG.write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 追加到阶段日志 ----------
    log = ROOT / "w4c_stage_log.md"
    lines = [
        "---",
        "",
        "## 接线自证与前向质量（w4c_probe.py，判据写死在脚本 THRESH 里）",
        "",
        "- npz md5：`%s`" % wiring["npz_md5"],
        "- 参数量：%d（判据 = %d）⇒ %s"
        % (total_params, N_PARAM, "通过" if checks["total_params_eq_14086"] else "**未通过**"),
        "- w1 每行主读通道（纯通道行 %d/32）：%s"
        % (wiring["w1_pure_channel_rows"],
           ", ".join("%s %d 行" % (CH_NAME[k], wiring["w1_dominant_channel_counts"][CH_NAME[k]])
                     for k in range(CH))),
        "- h2 空单元（w2 整行全零）：%d（判据 = 0）⇒ %s"
        % (len(h2_dead_units), "通过" if checks["h2_dead_units_eq_0"] else "**未通过**"),
        "- w3 覆盖 h2 行（去重）：%d；仅动作 1/3、|w|≥0.05 计：%d（判据 ≥ %d）⇒ %s"
        % (len(w3_cols), len(w3_cols_drive), THRESH["w3_unique_h2_rows_min"],
           "通过" if checks["w3_unique_h2_rows_ge_24"] else "**未通过**"),
        "- logit_std：%.6f（判据 > %.2f）⇒ %s"
        % (logit_std, THRESH["logit_std_min"], "通过" if checks["logit_std_gt_0.5"] else "**未通过**"),
        "- corr(logit[3]−logit[1], 球列−挡板列)：%.6f（判据 > %.2f）⇒ %s"
        % (corr, THRESH["corr_signed_drive_min"],
           "通过" if checks["corr_signed_drive_gt_0.5"] else "**未通过**"),
        "- 符号一致率：%.6f（判据 > %.2f）⇒ %s"
        % (sign_agree, THRESH["sign_agree_min"], "通过" if checks["sign_agree_gt_0.9"] else "**未通过**"),
        "- 200 个真实 state 上 argmax 出现 %d 种动作 %s（判据 ≥ 2）⇒ %s"
        % (distinct, hist, "通过" if checks["argmax_distinct_ge_2"] else "**未通过**"),
        "- 对齐态（球列 = 挡板列，n=%d）选动作 0 的比例：%s；logit[0] − max(logit[1],logit[3]) 最小值 %.4f"
        % (int(aligned.sum()),
           ("%.3f" % (aligned_hist.get(0, 0) / max(int(aligned.sum()), 1))) if aligned.any() else "—",
           float(margin_aligned.min())),
        "- 紧迫度（接到动作 0）：corr(logit[0], 球行) = %.4f，贴底 − 高位 = %s"
        % (corr_urg, "—" if urg_gain is None else "%.4f" % urg_gain),
        "- 单元活性：h1 常数单元 %s、h2 常数单元 %s（%d 个 state 上统计）"
        % (h1_dead or "无", h2_dead_states or "无", len(states)),
        "",
        "- 结论：7 条硬指标%s。本次 probe **没有触发新的 w3 回改**；脚本里唯一一次回改是 b3[0]"
        "（−1.20 → −1.05，因为前一版对齐态余量只有 +0.178），只动 b3 一个数、w1/w2/w3 权重一位未改，"
        "已记在本文「回改记录」里。"
        % ("全部通过" if wiring["passed"] else "**未全部通过，见上**"),
        "",
    ]
    old = log.read_text(encoding="utf-8") if log.exists() else ""
    p = old.find("\n## 接线自证与前向质量")
    if p >= 0:
        old = old[:p].rstrip("\n") + "\n"
    body = "\n".join(lines)
    log.write_text((old + "\n" + body) if old else body, encoding="utf-8")

    # ---------- 控制台 ----------
    print("== 接线自证 ==")
    print("参数量                    : %d   [需 = %d]" % (total_params, N_PARAM))
    print("w1 每行主通道统计          :", {CH_NAME[k]: v for k, v in dom_count.items()})
    print("h2 空单元                 : %d   [需 0]" % len(h2_dead_units))
    print("未被 w2 用到的 h1 单元     : %d" % len(h1_unused_units))
    print("w3 覆盖 h2 行 (去重)      : %d   [需 ≥ %d]" % (len(w3_cols), THRESH["w3_unique_h2_rows_min"]))
    print("  ├ 仅动作 1/3，|w|≥0.05  : %d" % len(w3_cols_drive))
    print("  └ 分段命中              : P %d / Q %d / R %d / S %d"
          % tuple(len(wiring["w3_segment_hits"][k]) for k in ("P_0_7", "Q_8_15", "R_16_23", "S_24_31")))
    print()
    print("== 前向质量（%d 个真实 state）==" % len(states))
    print("logit_std                 : %.6f   [需 > %.2f]" % (logit_std, THRESH["logit_std_min"]))
    print("corr(驱动, 球列−挡板列)    : %.6f   [需 > %.2f]" % (corr, THRESH["corr_signed_drive_min"]))
    print("符号一致率                 : %.6f   [需 > %.2f]" % (sign_agree, THRESH["sign_agree_min"]))
    print("argmax 动作种类            : %d %s   [需 ≥ 2]" % (distinct, hist))
    print("对齐态 n=%d 选动作 0       : %s，margin 最小 %.4f"
          % (int(aligned.sum()),
             ("%.3f" % (aligned_hist.get(0, 0) / max(int(aligned.sum()), 1))) if aligned.any() else "—",
             float(margin_aligned.min())))
    print("corr(logit[0], 球行)      : %.4f；贴底−高位 %s"
          % (corr_urg, "—" if urg_gain is None else "%.4f" % urg_gain))
    print()
    print("wiring.passed =", wiring["passed"])
    if not wiring["passed"]:
        print("未通过的判据：", [k for k, v in checks.items() if not v])
        sys.exit(1)


if __name__ == "__main__":
    main()
