# -*- coding: utf-8 -*-
"""用 ALE 的 RAM 真值校验像素检测：逐帧比对球与挡板坐标，保留原始失败记录。

RAM 布局（实测得出，见 atari_encoder.json 的 ram_layout）
----------------------------------------------------------------
    RAM[72]  (0x48) 挡板 x：像素左沿 = RAM[72] - 47      （范围 55..191 -> 8..144）
    RAM[99]  (0x63) 球   x：像素左沿 = RAM[99] - 49      （范围 55..201 -> 6..152）
    RAM[101] (0x65) 球   y：像素上沿 = RAM[101] + 9      （范围 84..177 -> 93..186）
    球是否在场：8 <= RAM[101] <= 179；不在场时 RAM[101] 为 0 或 180..208（球已掉出场地）

推导方式：对每个 RAM 字节，在 s in {1,2,4} 与 offset 回扫下找与像素检测量的最大一致率
（_atari_work/probe_c.py），RAM[72]/[99]/[101] 的一致率 100% / 99.76% / 100%，其余字节
最高 < 20%，因此偏移唯一。

两类"像素上不可见"的失败（本文件按机制分开统计，见输出里的 invisible_by_cause）
-------------------------------------------------------------------------
* wall_hidden : 球在 x=6 或 151 附近、整 2 px 落在左右墙（各 8 px 宽）之后；
* brick_occluded : 球整个压在仍存在的砖块 cell 下（碰撞前 1 帧），或被砖块盖住 1~3 行。

用法
----
    python atari_validate_ram.py --episodes 200 --policy random --out out.json --npz out.npz
    python atari_validate_ram.py --episodes 30  --policy tracker --out hard.json --npz hard.npz

    random  : 均匀随机动作（任务书要求的口径）
    tracker : 简单跟球策略，专门把球打进砖块带，覆盖最难场景
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

import ale_py
import gymnasium as gym
import numpy as np

import atari_encode as E

gym.register_envs(ale_py)

PAD_OFFSET = 47     # 像素挡板左沿 = RAM[72] - PAD_OFFSET
BALL_X_OFFSET = 49  # 像素球左沿   = RAM[99] - BALL_X_OFFSET
BALL_Y_OFFSET = 9   # 像素球上沿   = RAM[101] + BALL_Y_OFFSET
BALL_INPLAY_Y = (8, 179)  # RAM[101] 在此闭区间内表示球在场

ASCII = {
    (0, 0, 0): ".",
    (142, 142, 142): "W",
    (200, 72, 72): "R",
    (198, 108, 58): "r",
    (180, 122, 48): "o",
    (162, 162, 42): "y",
    (72, 160, 72): "g",
    (66, 72, 200): "b",
    (66, 158, 130): "c",
}


def ascii_region(obs, r0, r1, c0, c1):
    o = np.asarray(obs)
    lines = []
    for r in range(max(0, r0), min(210, r1)):
        s = ""
        for c in range(max(0, c0), min(160, c1)):
            s += ASCII.get(tuple(int(v) for v in o[r, c]), "?")
        lines.append(f"{r:3d} {s}")
    return lines


def ram_truth(ram):
    pad_left = int(ram[72]) - PAD_OFFSET
    vis_left = max(E.FIELD_COL_LO, pad_left)
    vis_right = min(E.FIELD_COL_HI, pad_left + E.PAD_WIDTH_MAX - 1)
    pad = {"left": pad_left, "ram72": int(ram[72]),
           "vis_left": vis_left, "vis_right": vis_right,
           "grid_col": E.map_col((vis_left + vis_right) // 2)}
    inplay = BALL_INPLAY_Y[0] <= int(ram[101]) <= BALL_INPLAY_Y[1]
    if not inplay:
        ball = {"present": False, "ram99": int(ram[99]), "ram101": int(ram[101])}
    else:
        x, y = int(ram[99]) - BALL_X_OFFSET, int(ram[101]) + BALL_Y_OFFSET
        vx_l, vx_r = max(E.FIELD_COL_LO, x), min(E.FIELD_COL_HI, x + 1)
        ball = {"present": True, "left": x, "top": y,
                "vis_left": vx_l, "vis_right": vx_r,
                "ram99": int(ram[99]), "ram101": int(ram[101]),
                "grid_row": E.map_row(y + 1), "grid_col": E.map_col((vx_l + vx_r) // 2),
                "in_band": (y + 3 >= E.BRICK_ROW_LO) and (y <= E.BRICK_ROW_LO + 35),
                "hidden_by_wall": (vx_l > vx_r)}
    return pad, ball


def tracker_action(ball, paddle):
    """跟球策略（只用于制造难例）：不跟球就 FIRE。"""
    if ball is None:
        return 1
    if paddle is None:
        return 0
    if ball["center_x"] < paddle["center"] - 2:
        return 3
    if ball["center_x"] > paddle["center"] + 2:
        return 2
    return 0


def run(policy="random", episodes=200, seed0=7000, max_steps=10000, sticky=0.25, log=sys.stderr):
    env = gym.make("ALE/Breakout-v5", repeat_action_probability=sticky)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=max_steps)
    rng = np.random.default_rng(seed0)
    enc = E.AtariEncoder()

    keys = ("ep", "step", "action", "pad_det", "ram72", "ball_det_left", "ball_det_top",
            "ball_det_w", "ball_det_h", "ram99", "ram101", "ball_in_band",
            "ball_clipped", "truth_grid_row", "truth_grid_col", "det_grid_row",
            "det_grid_col", "truth_pad_grid", "det_pad_grid")
    rec = {k: [] for k in keys}
    fails = []
    reasons = Counter()
    n_in_play = n_absent = n_band = 0
    n_visible_in_play = 0
    pad_ok = ball_xy_ok = ball_presence_ok = 0
    ball_left_ok = ball_top_ok = 0
    ball_grid_ok = pad_grid_ok = 0
    pad_abs, bx_abs, by_abs = [], [], []
    inv_cause = Counter()
    y_err_hist = Counter()
    y_err_band_hist = Counter()
    y_err_belowband_hist = Counter()

    for ep in range(episodes):
        obs, info = env.reset(seed=seed0 + ep)
        enc.reset()
        step = 0
        while True:
            d = enc.detect(obs)
            ram = np.asarray(env.unwrapped.ale.getRAM())
            pad_t, ball_t = ram_truth(ram)
            ball_d, pad_d = d["ball"], d["paddle"]

            # ---------------- 挡板
            pad_det = -1 if pad_d is None else pad_d["left"]
            if pad_d is not None:
                ok = pad_det == pad_t["left"]
                pad_ok += int(ok)
                pad_abs.append(abs(pad_det - pad_t["left"]))
                pad_grid_ok += int(pad_d["grid_col"] == pad_t["grid_col"])
                if not ok:
                    reasons["paddle_left_mismatch"] += 1
                    fails.append({"kind": "paddle", "ep": ep, "step": step,
                                  "det_left": pad_det, "det_right": pad_d["right"],
                                  "truth_left": pad_t["left"],
                                  "ram72": pad_t["ram72"],
                                  "ball_present": ball_t["present"],
                                  "ball_px": [ball_t.get("left"), ball_t.get("top")] if ball_t["present"] else None})
            else:
                reasons["paddle_missing"] += 1
                fails.append({"kind": "paddle_missing", "ep": ep, "step": step, "ram72": pad_t["ram72"]})

            # ---------------- 球
            det_left = -1 if ball_d is None else ball_d["left"]
            det_top = -1 if ball_d is None else ball_d["top"]
            rec["pad_det"].append(pad_det)
            rec["ram72"].append(pad_t["ram72"])
            rec["ball_det_left"].append(det_left)
            rec["ball_det_top"].append(det_top)
            rec["ball_det_w"].append(-1 if ball_d is None else ball_d["w"])
            rec["ball_det_h"].append(-1 if ball_d is None else ball_d["h"])
            rec["ram99"].append(ball_t["ram99"])
            rec["ram101"].append(ball_t["ram101"])
            rec["truth_pad_grid"].append(pad_t["grid_col"])
            rec["det_pad_grid"].append(-1 if pad_d is None else pad_d["grid_col"])

            if ball_t["present"]:
                n_in_play += 1
                n_band += int(ball_t["in_band"])
                rec["ball_clipped"].append(int(ball_t["left"] != ball_t["vis_left"]
                                               or ball_t["left"] + 1 != ball_t["vis_right"]))
                rec["ball_in_band"].append(int(ball_t["in_band"]))
                rec["truth_grid_row"].append(ball_t["grid_row"])
                rec["truth_grid_col"].append(ball_t["grid_col"])
                if ball_d is None:
                    if ball_t["hidden_by_wall"]:
                        cause = "wall_hidden"
                    elif ball_t["in_band"]:
                        cause = "brick_occluded"
                    else:
                        cause = "other"
                    inv_cause[cause] += 1
                    reasons["ball_invisible_" + cause] += 1
                    rec["det_grid_row"].append(-1)
                    rec["det_grid_col"].append(-1)
                    if len(fails) < 5000:
                        fails.append({"kind": "ball_invisible", "cause": cause,
                                      "ep": ep, "step": step,
                                      "truth_left": ball_t["left"], "truth_top": ball_t["top"],
                                      "ram99": ball_t["ram99"], "ram101": ball_t["ram101"],
                                      "in_band": bool(ball_t["in_band"]),
                                      "ascii": ascii_region(obs, ball_t["top"] - 4, ball_t["top"] + 8,
                                                            ball_t["left"] - 7, ball_t["left"] + 9)})
                else:
                    ball_presence_ok += 1
                    n_visible_in_play += 1
                    rec["det_grid_row"].append(ball_d["grid_row"])
                    rec["det_grid_col"].append(ball_d["grid_col"])
                    b_grid_ok = (ball_d["grid_row"] == ball_t["grid_row"]
                                 and ball_d["grid_col"] == ball_t["grid_col"])
                    ball_grid_ok += int(b_grid_ok)
                    x_ok = (ball_d["left"] == ball_t["vis_left"]
                            and ball_d["right"] == ball_t["vis_right"])
                    y_ok = ball_d["top"] == ball_t["top"]
                    ball_left_ok += int(x_ok)
                    ball_top_ok += int(y_ok)
                    ball_xy_ok += int(x_ok and y_ok)
                    bx_abs.append(abs(ball_d["left"] - ball_t["left"]))
                    by_abs.append(abs(ball_d["top"] - ball_t["top"]))
                    dy = ball_d["top"] - ball_t["top"]
                    y_err_hist[int(dy)] += 1
                    (y_err_band_hist if ball_t["in_band"] else y_err_belowband_hist)[int(dy)] += 1
                    if not (x_ok and y_ok):
                        why = [n for n, ok in (("x", x_ok), ("y", y_ok)) if not ok]
                        reasons["ball_" + "_".join(why) + "_mismatch"] += 1
                        if len(fails) < 5000:
                            fails.append({"kind": "ball_xy", "why": why, "ep": ep, "step": step,
                                          "det_left": ball_d["left"], "det_right": ball_d["right"],
                                          "det_top": ball_d["top"], "det_w": ball_d["w"],
                                          "det_h": ball_d["h"], "det_occ_top": ball_d["occluded_top"],
                                          "det_occ_bottom": ball_d["occluded_bottom"],
                                          "truth_left": ball_t["left"], "truth_top": ball_t["top"],
                                          "vis_left": ball_t["vis_left"], "vis_right": ball_t["vis_right"],
                                          "ram99": ball_t["ram99"], "ram101": ball_t["ram101"],
                                          "clipped": bool(ball_t["left"] != ball_t["vis_left"]
                                                          or ball_t["left"] + 1 != ball_t["vis_right"]),
                                          "in_band": bool(ball_t["in_band"]),
                                          "ascii": ascii_region(obs, ball_t["top"] - 4, ball_t["top"] + 8,
                                                                ball_t["left"] - 7, ball_t["left"] + 9)})
            else:
                n_absent += 1
                rec["ball_clipped"].append(0)
                rec["ball_in_band"].append(0)
                rec["truth_grid_row"].append(-1)
                rec["truth_grid_col"].append(-1)
                if ball_d is None:
                    ball_presence_ok += 1
                    rec["det_grid_row"].append(-1)
                    rec["det_grid_col"].append(-1)
                else:
                    reasons["ball_false_positive"] += 1
                    rec["det_grid_row"].append(ball_d["grid_row"])
                    rec["det_grid_col"].append(ball_d["grid_col"])
                    if len(fails) < 5000:
                        fails.append({"kind": "ball_false_positive", "ep": ep, "step": step,
                                      "det_left": ball_d["left"], "det_top": ball_d["top"],
                                      "det_w": ball_d["w"], "det_h": ball_d["h"],
                                      "ram99": ball_t["ram99"], "ram101": ball_t["ram101"],
                                      "ascii": ascii_region(obs, ball_d["top"] - 4, ball_d["top"] + 8,
                                                            ball_d["left"] - 7, ball_d["left"] + 9)})

            rec["ep"].append(ep)
            rec["step"].append(step)
            if policy == "random":
                a = int(rng.integers(0, 4))
            elif policy == "tracker":
                a = tracker_action(ball_d, pad_d)
            else:
                raise ValueError(policy)
            rec["action"].append(a)
            obs, r, term, trunc, info = env.step(a)
            step += 1
            if term or trunc:
                break
        if (ep + 1) % 20 == 0:
            print(f"[{policy}] {ep + 1}/{episodes} eps steps={len(rec['ep'])} "
                  f"in_play={n_in_play} fails={len(fails)}", file=log, flush=True)
    env.close()

    steps = len(rec["ep"])
    pad_frames = sum(1 for v in rec["pad_det"] if v >= 0)
    res = {
        "policy": policy,
        "sticky_repeat_action_probability": sticky,
        "episodes": episodes,
        "seed_base": seed0,
        "total_steps": steps,
        "frames_ball_in_play": n_in_play,
        "frames_ball_absent": n_absent,
        "frames_ball_in_brick_band": n_band,
        "frames_ball_wall_clipped": int(sum(rec["ball_clipped"])),
        "pad_detected_frames": pad_frames,
        "paddle_exact_match_rate": pad_ok / max(1, pad_frames),
        "paddle_matched_frames": pad_ok,
        "paddle_mad_pixels": float(np.mean(pad_abs)) if pad_abs else None,
        "paddle_max_abs_err_pixels": int(np.max(pad_abs)) if pad_abs else None,
        "paddle_grid_exact_rate": pad_grid_ok / max(1, pad_frames),
        "ball_visible_frames": n_visible_in_play,
        "ball_invisible_frames": n_in_play - n_visible_in_play,
        "ball_left_exact_rate_visible": ball_left_ok / max(1, n_visible_in_play),
        "ball_top_exact_rate_visible": ball_top_ok / max(1, n_visible_in_play),
        "ball_xy_exact_rate_visible": ball_xy_ok / max(1, n_visible_in_play),
        "ball_xy_exact_rate_all_in_play": ball_xy_ok / max(1, n_in_play),
        "ball_grid_exact_rate_visible": ball_grid_ok / max(1, n_visible_in_play),
        "ball_grid_exact_rate_all_in_play": ball_grid_ok / max(1, n_in_play),
        "ball_presence_accuracy": ball_presence_ok / max(1, steps),
        "ball_x_mad_pixels": float(np.mean(bx_abs)) if bx_abs else None,
        "ball_y_mad_pixels": float(np.mean(by_abs)) if by_abs else None,
        "ball_x_max_abs_err_pixels": int(np.max(bx_abs)) if bx_abs else None,
        "ball_y_max_abs_err_pixels": int(np.max(by_abs)) if by_abs else None,
        "invisible_by_cause": dict(inv_cause),
        "ball_y_signed_err_hist_visible": {int(k): int(v) for k, v in sorted(y_err_hist.items())},
        "ball_y_signed_err_hist_in_band": {int(k): int(v) for k, v in sorted(y_err_band_hist.items())},
        "ball_y_signed_err_hist_below_band": {int(k): int(v) for k, v in sorted(y_err_belowband_hist.items())},
        "failure_count": len(fails),
        "failure_reasons": dict(reasons),
    }
    return res, rec, fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--policy", default="random", choices=["random", "tracker"])
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--sticky", type=float, default=0.25)
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--npz", default=None)
    ap.add_argument("--max-failure-examples", type=int, default=60)
    a = ap.parse_args()

    res, rec, fails = run(policy=a.policy, episodes=a.episodes, seed0=a.seed,
                          max_steps=a.max_steps, sticky=a.sticky)
    res["failure_examples"] = fails[:a.max_failure_examples]
    res["failure_examples_total"] = len(fails)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    if a.npz:
        np.savez_compressed(
            a.npz, **{k: np.asarray(v) for k, v in rec.items()},
            fail_kind=np.asarray([f["kind"] for f in fails]) if fails else np.asarray([], dtype="<U4"),
            fail_ep=np.asarray([f["ep"] for f in fails], dtype=np.int32),
            fail_step=np.asarray([f["step"] for f in fails], dtype=np.int32),
        )
    print(json.dumps({k: v for k, v in res.items() if k != "failure_examples"},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
