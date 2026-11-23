# -*- coding: utf-8 -*-
"""独立校验 code/encoder/atari_encode.py 是否满足任务书对六通道/600 维的规定。

与 atari_validate_ram.py 的区别：那个比「检测得准不准」（RAM 真值），这个比「编码对不对」
（通道语义、形状、轨迹、灰阶平面、列映射），并用合成帧验坐标映射。用法：

    /data2/envs/atari/bin/python code/env/verify_encoder_spec.py
"""
from __future__ import annotations

import sys

import ale_py
import gymnasium as gym
import numpy as np

sys.path.insert(0, "code")
import atari_encode as E  # noqa: E402

gym.register_envs(ale_py)
FAILS = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("  " + detail if detail else ""))
    if not cond:
        FAILS.append(name)


def main():
    # ---------------- 1. 形状 / 维度
    check("FLAT_DIM==600", E.FLAT_DIM == 600, f"FLAT_DIM={E.FLAT_DIM}")
    env = gym.make("ALE/Breakout-v5", frameskip=4, repeat_action_probability=0.1)
    obs, _ = env.reset(seed=1000)
    enc = E.AtariEncoder()
    x = enc.encode(obs)
    check("shape==(10,10,6)", x.shape == (10, 10, 6), str(x.shape))
    check("dtype==float32", x.dtype == np.float32, str(x.dtype))
    check("flatten==600", enc.flatten(obs).shape == (600,), str(enc.flatten(obs).shape))
    check("weights 接口维度一致", E.FLAT_DIM == int(np.prod(x.shape)))

    # ---------------- 2. 合成帧：已知位置的球/挡板 -> 映射对不对
    def synth(ball_xy=None, paddle_left=8):
        o = np.zeros((210, 160, 3), dtype=np.uint8)
        o[17:189, 8:152] = 0                      # 场地黑
        o[189:193, paddle_left:paddle_left + 16] = E.BALL_COLOR   # 挡板 16 px
        if ball_xy is not None:
            bx, by = ball_xy
            o[by:by + 4, bx:bx + 2] = E.BALL_COLOR               # 球 2x4
        return o

    for bx, by, want_col, want_row in [(8, 180, 0, 9), (77, 100, 4, 4), (150, 60, 9, 2)]:
        # 注意 x=150 时球右沿越界到墙，仅用 left 映射；y=60 落在砖块带（这里合成帧无砖块）
        o = synth(ball_xy=(bx, by), paddle_left=8)
        d = E.detect(o)
        got_col = d["ball"]["grid_col"] if d["ball"] else None
        got_row = d["ball"]["grid_row"] if d["ball"] else None
        check(f"合成球 ({bx},{by}) -> 网格 ({got_row},{got_col})", (got_row, got_col) == (want_row, want_col),
              f"want ({want_row},{want_col})")
        check(f"合成球 ({bx},{by}) 左沿检测={d['ball']['left'] if d['ball'] else None}", d["ball"] is not None and d["ball"]["left"] == bx)

    o = synth(ball_xy=None, paddle_left=56)
    d = E.detect(o)
    check("合成挡板 left=56 检测到 56", d["paddle"] is not None and d["paddle"]["left"] == 56,
          str(d["paddle"]))

    # ---------------- 3. 通道语义（跑真实轨迹逐帧核对）
    enc = E.AtariEncoder()
    rng = np.random.default_rng(7)
    n_ok_trace = n_trace = 0
    n_ok_ch0 = n_ch0 = 0
    n_ok_ch4 = n_ch4 = 0
    n_ok_ch5 = n_ch5 = 0
    prev_ball_cell = None
    for ep in range(6):
        obs, _ = env.reset(seed=1000 + ep)
        enc.reset()
        prev_ball_cell = None
        for t in range(250):
            d = enc.detect(obs)
            x = enc.encode(obs)
            ball, pad = d["ball"], d["paddle"]
            # ch0：非零只允许出现在第 8、9 行
            nz_rows = np.nonzero(x[:, :, 0].sum(axis=1) > 0)[0]
            n_ch0 += 1
            n_ok_ch0 += int(all(r in E.PADDLE_ROWS for r in nz_rows)) and int(len(nz_rows)) <= 2
            # ch3：等于上一帧 ch1 的格
            if prev_ball_cell is not None:
                n_trace += 1
                rr, cc = prev_ball_cell
                n_ok_trace += int(x[rr, cc, 3] == 1.0 and x[:, :, 3].sum() == 1.0)
            prev_ball_cell = (ball["grid_row"], ball["grid_col"]) if ball else None
            # ch4：整平面同一灰度 = 挡板列号/9
            if pad is not None:
                n_ch4 += 1
                want = pad["grid_col"] / 9.0
                n_ok_ch4 += int(np.allclose(x[:, :, 4], want, atol=1e-6))
            else:
                n_ch4 += 1
                n_ok_ch4 += int(np.all(x[:, :, 4] == 0))
            # ch5：整平面同一灰度 = 球列号/9；球不在场则全零
            n_ch5 += 1
            if ball is not None:
                want = ball["grid_col"] / 9.0
                n_ok_ch5 += int(np.allclose(x[:, :, 5], want, atol=1e-6))
            else:
                n_ok_ch5 += int(np.all(x[:, :, 5] == 0))
            # ch1：球在场时恰有 1 格为 1
            if ball is not None:
                check_once = int(x[:, :, 1].sum()) == 1
                if not check_once:
                    check("ch1 单格", False, f"sum={x[:, :, 1].sum()}")
                    break
            # ch2：取值 0..1
            if not (0.0 <= float(x[:, :, 2].min()) and float(x[:, :, 2].max()) <= 1.0 + 1e-6):
                check("ch2 范围 0..1", False, f"{x[:, :, 2].min()}..{x[:, :, 2].max()}")
            a = int(rng.integers(0, 4))
            obs, r, term, trunc, _ = env.step(a)
            if term or trunc:
                break
    env.close()
    check(f"ch0 只在下两行 ({n_ok_ch0}/{n_ch0})", n_ok_ch0 == n_ch0)
    check(f"ch3 = 上一帧球格 ({n_ok_trace}/{n_trace})", n_ok_trace == n_trace)
    check(f"ch4 斜面 = 挡板列号/9 ({n_ok_ch4}/{n_ch4})", n_ok_ch4 == n_ch4)
    check(f"ch5 斜面 = 球列号/9 ({n_ok_ch5}/{n_ch5})", n_ok_ch5 == n_ch5)

    # ---------------- 4. 列映射：单调、覆盖 8..151、整除
    cols = [E.map_col(x) for x in range(8, 152)]
    check("列映射单调不减", all(b >= a for a, b in zip(cols, cols[1:])))
    check("列映射覆盖 0..9", min(cols) == 0 and max(cols) == 9, f"{min(cols)}..{max(cols)}")
    rows = [E.map_row(y) for y in range(17, 197)]
    check("行映射单调不减且覆盖 0..9", all(b >= a for a, b in zip(rows, rows[1:])) and min(rows) == 0 and max(rows) == 9)
    check("挡板行 189..192 -> 第 9 行", {E.map_row(y) for y in range(189, 193)} == {9})
    check("砖块带 57..92 落在网格行 2..4", {E.map_row(y) for y in range(57, 93)} == {2, 3, 4},
          str(sorted({E.map_row(y) for y in range(57, 93)})))

    print("\n==== 结论:", "全部通过" if not FAILS else f"{len(FAILS)} 项失败: {FAILS}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
