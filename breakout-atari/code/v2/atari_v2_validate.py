#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2 编码器校验：像素速度通道能不能把「方向可观测率」从 35% 抬到接近 100%，并把落点误差压到 ≤0.6 列。

口径（与 v1 校验 atari_validate_ram.py 对齐，便于直接比数）
--------------------------------------------------------
    200 局随机策略（动作均匀采样）、sticky=0.25（ALE 默认）、env.reset(seed=7000+局号)、
    TimeLimit(10000) agent step、frameskip=4；每一步同时取像素帧与 RAM 真值逐帧比对。
    同时并行跑一份 v1 编码器（atari_encode.AtariEncoder）作为 6 通道参照。

四组指标
--------
1. v1 六通道不劣化：ch0..ch5 与 v1 输出逐位相同（不是"重新实现"，是同一段代码）；挡板左沿
   精确率、球坐标/格号精确率与 v1 报告值同口径比对。
2. 速度精确匹配率：|vx_enc − vx_truth| ≤ 1 px 且 |vy_enc − vy_truth| ≤ 1 px 的帧占比
   （分母 = 本帧与上一帧都检测到球、且 RAM 判定球在场的帧；v1 球检测 x 方向有 92 帧贴墙被裁
   1 px，故用 1 px 容差）。
3. 方向可观测率：|vx| ≥ 2 的帧占比（目标 ≥95%）。同时给出 v1 的格子级口径
   （本帧球格列 != 上一帧球格列）作为对照。
4. 落点预测误差：像素级反射模型（已知 vx,vy 与墙位置 6..152，球在行 187 触板，解析推折返落点），
   三种信息档位分别给连续列误差与量化到列后的误差：
       A 像素档   ：用检测到的像素坐标 + 编码器像素速度（信息上界）
       B 车间档   ：用球格中心 + 编码器像素速度（网格接口下能拿到的最好）
       C 构造档   ：用球格中心 + 按速度类别量化的斜率 α=1.25·|vx|/|vy|（网络真正能读到的）
       R 对照     ：v1 格子差分口径（单值 α=1.55，方向不可观测时退化为跟列）

用法
----
    /data2/envs/atari/bin/python atari_v2_validate.py --episodes 200 \
        --out atari_encoder_v2.json --npz atari_v2_validate.npz [--smoke smoke.json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from collections import Counter

import ale_py
import gymnasium as gym
import numpy as np

gym.register_envs(ale_py)

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- RAM 真值口径（与 code/atari_validate_ram.py 完全一致）
PAD_OFFSET = 47
BALL_X_OFFSET = 49
BALL_Y_OFFSET = 9
BALL_INPLAY_Y = (8, 179)

# ---- 几何（与 atari_probe_landing.py 一致）
Y_CONTACT = 187
X_LO, X_HI = 6, 152
GRID_COL_PX = 14.4
GRID_ROW_PX = 18.0
ROW_TO_CONTACT = (Y_CONTACT - 17) / GRID_ROW_PX - 0.5   # 球格中心到 187 行的格行数（r=0 时 8.944）


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fold_x(x, lo=X_LO, hi=X_HI):
    """把无限延伸的 x 折回 [lo, hi]（周期 2*span）——像素级反射模型。"""
    x = np.asarray(x, dtype=np.float64)
    span = float(hi - lo)
    m = (x - lo) % (2 * span)
    return np.where(m > span, 2 * span - m, m) + lo


def map_col_arr(x):
    return np.clip((np.asarray(x, dtype=np.float64) - 8) * 10 // 144, 0, 9).astype(int)


def collect(episodes, seed0, sticky, max_steps, enc_path=None, log=sys.stderr):
    enc_path = enc_path or os.path.join(HERE, os.pardir, "encoder", "atari_encode_v2.py")  # 编码器在 code/encoder/
    if not os.path.exists(enc_path):
        enc_path = "/data2/atari_work/code/atari_encode_v2.py"
    V2 = load_mod(enc_path, "atari_encode_v2")
    V1 = V2.V1
    env = gym.make("ALE/Breakout-v5", frameskip=4, repeat_action_probability=float(sticky))
    env = gym.wrappers.TimeLimit(env, max_episode_steps=max_steps)
    rng = np.random.default_rng(seed0)

    keys = ("ep", "step", "present_t", "det_present", "det_r", "det_c", "det_x", "det_y",
            "vx_enc", "vy_enc", "x_t", "y_t", "vx_t", "vy_t", "pad_t", "pad_det",
            "ch3456_same", "ball_grid_same", "pad_same", "ram99", "ram101")
    rec = {k: [] for k in keys}
    vel_hist = Counter()
    t0 = time.time()
    n_steps = 0
    n_ch_equal = 0
    n_ch_checked = 0

    for ep in range(episodes):
        obs, info = env.reset(seed=seed0 + ep)
        enc2 = V2.AtariEncoder()
        enc2.reset()
        enc1 = V1.AtariEncoder()
        enc1.reset()
        step = 0
        prev = None      # (x_t, y_t) 上一 step 的 RAM 球位置（同局同 step-1）
        while True:
            d = enc2.detect(obs)
            ram = np.asarray(env.unwrapped.ale.getRAM())
            y101 = int(ram[101])
            present = bool(BALL_INPLAY_Y[0] <= y101 <= BALL_INPLAY_Y[1])
            x_t = int(ram[99]) - BALL_X_OFFSET
            y_t = y101 + BALL_Y_OFFSET
            pad_t = int(ram[72]) - PAD_OFFSET

            x8 = enc2.encode(obs)
            x6_v1 = enc1.encode(obs)
            # v1 六通道逐位对比（v2 的 ch0..ch5 必须与 v1 输出完全相同）
            ch_same = bool(np.array_equal(x8[:, :, :6], x6_v1))
            n_ch_equal += int(ch_same)
            n_ch_checked += 1

            ball_d = d["ball"]
            pad_d = d["paddle"]
            det_present = ball_d is not None
            # 速度真值：只在本帧与上一 step 都 RAM 在场时定义
            if present and prev is not None:
                vx_t, vy_t = x_t - prev[0], y_t - prev[1]
            else:
                vx_t = vy_t = 0
            # 编码器速度是否定义：本帧与上一帧都检测到球
            if det_present and enc2.prev_px is not None:
                pass  # enc2.vx/vy 已在本帧 encode 中算好
            rec["ep"].append(ep)
            rec["step"].append(step)
            rec["present_t"].append(int(present))
            rec["det_present"].append(int(det_present))
            rec["det_r"].append(-1 if ball_d is None else int(ball_d["grid_row"]))
            rec["det_c"].append(-1 if ball_d is None else int(ball_d["grid_col"]))
            rec["det_x"].append(-1 if ball_d is None else int(ball_d["left"]))
            rec["det_y"].append(-1 if ball_d is None else int(ball_d["top"]))
            rec["vx_enc"].append(float(enc2.vx))
            rec["vy_enc"].append(float(enc2.vy))
            rec["x_t"].append(x_t if present else -999)
            rec["y_t"].append(y_t if present else -999)
            rec["vx_t"].append(vx_t)
            rec["vy_t"].append(vy_t)
            rec["pad_t"].append(pad_t)
            rec["pad_det"].append(-1 if pad_d is None else int(pad_d["left"]))
            rec["ch3456_same"].append(int(ch_same))
            rec["ball_grid_same"].append(
                int(det_present and present and ball_d["grid_row"] == V1.map_row(y_t + 1)
                    and ball_d["grid_col"] == V1.map_col(max(8, min(151, x_t)))))
            rec["pad_same"].append(int(pad_d is not None and pad_d["left"] == pad_t))
            rec["ram99"].append(int(ram[99]))
            rec["ram101"].append(y101)
            if present and prev is not None:
                vel_hist[(int(vx_t), int(vy_t))] += 1

            prev = (x_t, y_t) if present else None
            step += 1
            n_steps += 1
            obs, r, term, trunc, info = env.step(int(rng.integers(0, 4)))
            if term or trunc:
                break
        if (ep + 1) % 20 == 0:
            print(f"[validate] {ep + 1}/{episodes} eps steps={n_steps} "
                  f"t={time.time() - t0:.0f}s", file=log, flush=True)
    env.close()

    arr = {k: np.asarray(v) for k, v in rec.items()}
    return arr, vel_hist, n_ch_equal, n_ch_checked, time.time() - t0


def hist_from_arr(arr):
    """从原始帧里重算 (vx_truth, vy_truth) 联合直方图（仅在场且上一步也在场的帧）。"""
    present = arr["present_t"] == 1
    ep = arr["ep"]
    prev_same = np.zeros(len(ep), dtype=bool)
    prev_same[1:] = (ep[1:] == ep[:-1])
    present_prev = np.concatenate([[False], present[:-1]])
    ok = present & prev_same & present_prev
    return Counter((int(a), int(b)) for a, b in zip(arr["vx_t"][ok], arr["vy_t"][ok]))


def analyze(arr, vel_hist=None, n_ch_equal=None, n_ch_checked=None, wall=0.0, classes_all=None):
    if vel_hist is None:
        vel_hist = hist_from_arr(arr)
    if n_ch_checked is None:
        n_ch_checked = int(len(arr["ep"]))
        n_ch_equal = int(arr["ch3456_same"].sum())
    ep = arr["ep"]
    present = arr["present_t"] == 1
    det = arr["det_present"] == 1
    r = arr["det_r"]
    c = arr["det_c"]
    xd, yd = arr["det_x"], arr["det_y"]
    vxe, vye = arr["vx_enc"], arr["vy_enc"]
    xt, yt = arr["x_t"], arr["y_t"]
    vxt, vyt = arr["vx_t"], arr["vy_t"]
    pad = arr["pad_t"]

    # 上一 step 同局（用于 v1 格子差分口径与速度定义）
    prev_same = np.zeros(len(ep), dtype=bool)
    prev_same[1:] = (ep[1:] == ep[:-1])
    c_prev = np.concatenate([[-1], c[:-1]])
    r_prev = np.concatenate([[-1], r[:-1]])
    present_prev = np.concatenate([[False], present[:-1]])
    det_prev = np.concatenate([[False], det[:-1]])

    # ---------------- 1) v1 六通道不劣化
    n_in_play = int(present.sum())
    vis = present & det
    ball_left_ok = int(((xd == np.maximum(8, np.minimum(151, xt))) & vis).sum())
    ball_top_ok = int(((yd == yt) & vis).sum())
    grid_ok = int(arr["ball_grid_same"].sum())
    pad_ok = int(arr["pad_same"].sum())
    sec1 = dict(
        frames_total=int(len(ep)),
        frames_ball_in_play=n_in_play,
        frames_ball_visible=int(vis.sum()),
        frames_ball_invisible=int(n_in_play - vis.sum()),
        ch0_ch5_bitwise_equal_to_v1_rate=float(n_ch_equal / max(1, n_ch_checked)),
        ch0_ch5_bitwise_checked_frames=int(n_ch_checked),
        paddle_exact_match_rate=float(pad_ok / max(1, len(ep))),
        paddle_exact_match_frames=pad_ok,
        ball_left_exact_rate_visible=float(ball_left_ok / max(1, vis.sum())),
        ball_top_exact_rate_visible=float(ball_top_ok / max(1, vis.sum())),
        ball_grid_exact_rate_visible=float(grid_ok / max(1, vis.sum())),
        ball_grid_exact_rate_all_in_play=float(grid_ok / max(1, n_in_play)),
        ball_presence_accuracy=float(((det == present)).mean()),
        v1_reference=dict(paddle_exact_match_rate=0.9999489691773832,
                          ball_grid_exact_rate_all_in_play=0.9995772415007926,
                          ball_left_exact_rate_visible=1.0,
                          ball_top_exact_rate_visible=1.0,
                          source="atari_encoder.json -> validation（v1 同口径 200 局）"),
    )

    # ---------------- 2) 速度精确匹配
    # 「速度已定义」= 本帧与上一 step 都在同一局、两帧 RAM 都判在场、两帧像素上都检测到球
    vel_defined = vis & present & prev_same & present_prev & det_prev
    dvx = np.abs(vxe - vxt)
    dvy = np.abs(vye - vyt)
    vok = (dvx <= 1) & (dvy <= 1) & vel_defined
    exact = (dvx == 0) & (dvy == 0) & vel_defined
    sec2 = dict(
        numerator_frames=int(vok.sum()), denominator_frames=int(vel_defined.sum()),
        velocity_match_rate_within_1px=float(vok.sum() / max(1, vel_defined.sum())),
        velocity_exact_rate=int(exact.sum()) / max(1, int(vel_defined.sum())),
        vx_match_rate_within_1px=float((dvx[vel_defined] <= 1).mean()),
        vy_match_rate_within_1px=float((dvy[vel_defined] <= 1).mean()),
        vx_mad_px=float(np.abs(vxe - vxt)[vel_defined].mean()),
        vy_mad_px=float(np.abs(vye - vyt)[vel_defined].mean()),
        definition=("分母 = 本帧与上一 step 都检测到球、且两帧 RAM 都判定球在场的帧；"
                    "分子 = |vx−vx_truth| ≤ 1 且 |vy−vy_truth| ≤ 1（1 px 容差吸收贴墙被裁 1 px）"),
    )

    # ---------------- 3) 方向可观测率
    dir_v2 = float((np.abs(vxe[vel_defined]) >= 2).mean())
    dir_v2_any = float(((np.abs(vxe[vel_defined]) >= 2) | (np.abs(vye[vel_defined]) >= 2)).mean())
    # 落点计算相关帧：下降且已在砖块带下方（与 v1 探针同口径）
    below = vel_defined & (vyt > 0) & (yt > 94)
    s_v1 = np.sign(c - c_prev).astype(int)
    s_v1[(c_prev < 0) | (~prev_same)] = 0
    dir_v1 = float((s_v1[below] != 0).mean()) if below.any() else None
    dir_v2_below = float((np.abs(vxe[below]) >= 2).mean()) if below.any() else None
    sec3 = dict(
        direction_observable_rate_v2=dir_v2,
        direction_observable_rate_v2_any_axis=dir_v2_any,
        denominator_frames=int(vel_defined.sum()),
        direction_observable_rate_v2_descending_below_band=dir_v2_below,
        direction_observable_rate_v1_grid_rule_descending_below_band=dir_v1,
        direction_observable_rate_v1_reference=0.3504,
        definition=("v2：分母 = 速度已定义的帧，分子 = |vx| ≥ 2 的帧；"
                    "v1：分母 = 同帧里「下降且球已在砖块带下方」，分子 = 球格列相对上一 step 发生变化"),
        velocity_histogram_top=[dict(v=list(k), n=int(v)) for k, v in vel_hist.most_common(12)],
    )

    # ---------------- 4) 落点预测误差
    sel = below & present & (vyt > 0) & (np.abs(vyt) >= 1)
    xt_s, yt_s = xt[sel], yt[sel]
    vxt_s, vyt_s = vxt[sel], vyt[sel]
    xd_s, yd_s = xd[sel], yd[sel]
    vxe_s, vye_s = vxe[sel], vye[sel]
    r_s, c_s, pad_s = r[sel], c[sel], pad[sel]
    x_truth = fold_x(xt_s + vxt_s * (Y_CONTACT - yt_s) / vyt_s)

    def cont_err(x_pred):
        return np.abs(x_pred - x_truth) / GRID_COL_PX

    def summarise(e, tag):
        return dict(tag=tag, n=int(len(e)), median=float(np.median(e)), mean=float(e.mean()),
                    p90=float(np.percentile(e, 90)),
                    within_0p6_col=float((e <= 0.6).mean()),
                    within_1p0_col=float((e <= 1.0).mean()))

    models = {}
    # A 像素档：检测到的像素坐标 + 编码器像素速度
    with np.errstate(divide="ignore", invalid="ignore"):
        xa = fold_x(xd_s + vxe_s * (Y_CONTACT - yd_s) / vye_s)
        ea = cont_err(xa)
        # B 车间档：球格中心 + 编码器像素速度
        x0 = 8 + GRID_COL_PX * (c_s + 0.5)
        y0 = 17 + GRID_ROW_PX * (r_s + 0.5)
        xb = fold_x(x0 + vxe_s * (Y_CONTACT - y0) / vye_s)
        eb = cont_err(xb)
        # R 对照：v1 格子差分口径（单值 α，方向不可观测时退回跟列）
        a_v1 = 1.55
        s = np.sign(c_s - c_prev[sel])
        s[(c_prev[sel] < 0) | (~prev_same[sel])] = 0
        L = c_s + s * a_v1 * (ROW_TO_CONTACT - r_s)
        for _ in range(4):
            L = np.where(L > 9, 18 - L, np.where(L < 0, -L - 1, L))
        L = np.clip(L, 0, 9)
        xr = 8 + GRID_COL_PX * (L + 0.5)
        er = cont_err(xr)

        # C 构造档：按速度类别量化的斜率。类别 = (|vx|, |vy|) 并按该帧量级在
        # 「下降且已在砖块带下方」子集里的出现次数排序（类别表要给构造用，必须按真正用到的帧排）
        avail = Counter()
        for k, n in vel_hist.items():
            if int(k[0]) != 0 and int(k[1]) > 0:
                avail[(abs(int(k[0])), int(k[1]))] += int(n)
        classes = classes_all or [k for k, _ in avail.most_common()]
        avx = np.abs(vxe_s).round().astype(int)
        avy = vye_s.round().astype(int)
        per_k = {}
        for K in (1, 2, 3, 4, 5):
            chosen = classes[:K]
            ratio = np.full(len(avx), np.nan)
            for (a_, b_) in chosen:
                hit = (avx == a_) & (avy == b_)
                ratio[hit] = a_ / b_
            # 未覆盖的类别：退化到跟列（lead = 0）
            Lc = np.where(np.isfinite(ratio), c_s + np.sign(vxe_s) * 1.25 * ratio
                          * (ROW_TO_CONTACT - r_s), c_s)
            for _ in range(4):
                Lc = np.where(Lc > 9, 18 - Lc, np.where(Lc < 0, -Lc - 1, Lc))
            Lc = np.clip(Lc, 0, 9)
            xc = 8 + GRID_COL_PX * (Lc + 0.5)
            ec = cont_err(xc)
            cover = float(np.isfinite(ratio).mean())
            per_k[f"K={K}"] = dict(classes=[list(t) for t in chosen], coverage=cover,
                                   **summarise(ec, f"C 构造档 K={K}"))
        models["C_construction_by_class_count"] = per_k
        models["A_pixel"] = summarise(ea, "A 像素档（信息上界）")
        models["B_cell_center_with_encoder_velocity"] = summarise(eb, "B 车间档（球格中心 + 像素速度）")
        models["R_v1_grid_rule"] = summarise(er, "R v1 格子差分口径（α=1.55）")
        # 量化到列后的一致率（球格列量化 vs 真值落点列）
        col_true = map_col_arr(x_truth)
        models["column_quantized"] = {
            "A": float((map_col_arr(xa) == col_true).mean()),
            "B": float((map_col_arr(xb) == col_true).mean()),
            "R": float((map_col_arr(xr) == col_true).mean()),
            "note": "把预测落点与真值落点都用编码器的 map_col 量化到 0..9 列后的一致率",
        }
    models["n_frames"] = int(sel.sum())
    models["class_choice_rule"] = ("按 (|vx|,|vy|) 联合分布从高到低取前 K 类；未覆盖类别的帧"
                                   "在 C 档退化为跟列（与构造里 track 族的默认一致）")
    return sec1, sec2, sec3, models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--sticky", type=float, default=0.25)
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--npz", default=None)
    ap.add_argument("--smoke", default=None, help="atari_eval.py --encoder v2 的冒烟 JSON")
    ap.add_argument("--enc", default="/data2/atari_work/code/atari_encode_v2.py", help="v2 编码器路径")
    ap.add_argument("--reuse", action="store_true",
                    help="复用已存在的 --npz 原始帧（跳过采集），只重算指标")
    a = ap.parse_args()

    if a.reuse and a.npz and os.path.exists(a.npz):
        z = np.load(a.npz)
        arr = {k: z[k] for k in z.files}
        vel_hist = None
        n_eq = n_chk = None
        wall = 0.0
        print(f"[reuse] 复用 {a.npz}：{len(arr['ep'])} 帧", flush=True)
    else:
        arr, vel_hist, n_eq, n_chk, wall = collect(a.episodes, a.seed, a.sticky,
                                                   a.max_steps, enc_path=a.enc)
        if a.npz:
            np.savez_compressed(a.npz, **arr)
    sec1, sec2, sec3, models = analyze(arr, vel_hist, n_eq, n_chk, wall)

    # ---------------- verdict
    dir_rate = sec3["direction_observable_rate_v2"]
    k1 = models["C_construction_by_class_count"]["K=1"]
    k4 = models["C_construction_by_class_count"]["K=4"]
    med_c4 = k4["median"]
    ok_dir = dir_rate >= 0.95
    ok_land = med_c4 <= 0.6
    ch_ok = (sec1["ch0_ch5_bitwise_equal_to_v1_rate"] == 1.0
             and sec1["ball_grid_exact_rate_all_in_play"] >= 0.9995
             and sec1["paddle_exact_match_rate"] >= 0.9999)
    verdict = ("可行" if (ok_dir and ok_land and ch_ok) else "不可行")
    res = {
        "encoder": "code/encoder/atari_encode_v2.py",
        "flat_dim": 800,
        "output_shape": [10, 10, 8],
        "channels": ["ch0 挡板", "ch1 球", "ch2 砖块", "ch3 上一帧球格", "ch4 挡板列灰阶",
                     "ch5 球列灰阶", "ch6 vx（新增）", "ch7 vy（新增）"],
        "protocol": ("200 局随机策略（动作均匀采样）、sticky=0.25、env.reset(seed=7000+局号)、"
                     "TimeLimit(10000)、frameskip=4；每步同时取像素帧与 RAM 真值；"
                     "并行跑一份 v1 编码器做 6 通道参照"),
        "episodes": a.episodes, "seed_base": a.seed, "sticky": a.sticky,
        "wall_seconds": round(wall, 1),
        "s1_v1_six_channels": sec1,
        "s2_velocity_match": sec2,
        "s3_direction_observability": sec3,
        "s4_landing_error": models,
        "targets": {"direction_observable_rate": ">= 0.95", "landing_median_col": "<= 0.6"},
        "smoke_eval": json.load(open(a.smoke, encoding="utf-8")) if a.smoke and os.path.exists(a.smoke) else None,
        "verdict": verdict,
        "verdict_checks": {"direction_ok": bool(ok_dir), "landing_ok": bool(ok_land),
                           "v1_channels_ok": bool(ch_ok),
                           "direction_measured": dir_rate, "landing_median_C_K4": med_c4},
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("verdict", "verdict_checks", "s2_velocity_match",
                                          "s3_direction_observability")},
                     ensure_ascii=False, indent=1, default=float))
    print("已写", a.out)


if __name__ == "__main__":
    main()
