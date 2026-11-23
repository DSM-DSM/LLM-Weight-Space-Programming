# -*- coding: utf-8 -*-
"""Atari Breakout 像素编码器 v2：210x160x3 单帧 -> 10x10x8 = 800 维（v1 六通道 + 像素级球速）。

为什么要有 v2（机制）
------------------
球每个 agent step 在像素上位移 (±4..6, ±4..6) px，但网格只有 10x10，一格是 14.4 px（列）
/ 18 px（行），换算成格子只有 0.22~0.42 格/步。于是「本帧球格 − 上一帧球格」在 65% 的步里
是零 —— 实测 A 路方向只有 35.0% 的步可观测（atari_A_summary.md §5 第 2 条），线性构造只能
拿到一个单值斜率 α 去猜方向，落点误差中位 1.48 列 > 挡板接球容差 0.6 列。
**但像素级位移每步都有 4~6 px，在像素层面方向 100% 可观测** —— 所以把像素速度直接写进通道。

八通道定义
----------
ch0 挡板       与 v1 完全同义：只写场地下两行，挡板占据的格 = 1
ch1 球         与 v1 完全同义：球占据的格 = 1
ch2 砖块       与 v1 完全同义：6x18 真砖块按像素面积占比压到 10x10
ch3 球轨迹     与 v1 完全同义：上一帧球所在格 = 1（需要状态）
ch4 挡板列灰阶 与 v1 完全同义：整平面填 挡板格列号 / 9
ch5 球列灰阶   与 v1 完全同义：整平面填 球格列号 / 9；球不在场时整平面为 0
ch6 vx         **新增**：球所在格填 vx/6.0（带符号，实测范围 ±4..6 px ⇒ 约 ±0.67..1.0），
               其余格为 0；球不在场或上/本帧缺测时为 0
ch7 vy         **新增**：球所在格填 vy/6.0，其余格为 0（同上）

    vx/vy = 当前帧球像素坐标 − 上一帧球像素坐标（像素级，不是格子级）
    坐标取球左上角 (left, top)。逐局状态：AtariEncoder.reset() 清零。

与 v1 的关系（只读复用，不改 v1）
-------------------------------
本文件**不复制** v1 的检测逻辑，而是在导入时按文件路径加载同目录的 atari_encode.py，直接调用
它的 detect() / encode_one() / map_row() / map_col() / 几何常量。因此
    ch0..ch5 与 v1 逐位相同（不是「重新实现」，是同一段代码）
    RAM 偏移（RAM[99]−49 球x、RAM[101]+9 球y、RAM[72]−47 挡板）、坐标映射
    （列 8..151→0..9、行 17..196→0..9）、球检测（含遮挡推断与砖块带内 +1 行标定）全部沿用。

用法
----
    from atari_encode_v2 import AtariEncoder, FLAT_DIM
    enc = AtariEncoder()
    x8 = enc.encode(obs)     # (10,10,8) float32，同时更新球格与像素速度
    x800 = enc.flatten(obs)  # (800,)
    enc.vx, enc.vy           # 本帧像素速度（px / agent step），球不在场时为 0
    enc.reset()              # 每局开始调用，清零轨迹与速度状态

评测脚本直接用路径指过来即可（评测脚本本来就带 --encoder 参数）：
    python code/atari_eval.py --weights w.npz --encoder code/encoder/atari_encode_v2.py --episodes 10
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np

# ---------------------------------------------------------------- 形状常量
N_ROW, N_COL = 10, 10
N_CH = 8                          # v1 六通道 + vx + vy
FLAT_DIM = N_ROW * N_COL * N_CH   # 800
VEL_SCALE = 6.0                   # vx/vy 的归一化尺度：实测单步位移上限 6 px
CH_VX, CH_VY = 6, 7


# ---------------------------------------------------------------- 只读加载 v1
def _load_v1():
    """按文件路径加载同目录的 atari_encode.py（不 import 模块名，避免 sys.path 依赖）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "atari_encode.py")
    if not os.path.exists(path):
        raise FileNotFoundError(f"v2 编码器需要同目录的 v1 编码器：{path}")
    name = "_atari_encode_v1_for_v2"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


V1 = _load_v1()

# v1 的公开接口与常量在这里原样转发（校验脚本、构造脚本都按 v1 的名字用）
detect = V1.detect
detect_bricks = V1.detect_bricks
detect_paddle = V1.detect_paddle
detect_ball = V1.detect_ball
encode_one = V1.encode_one
pixels_to_grid = V1.pixels_to_grid
bricks_to_pixel_mask = V1.bricks_to_pixel_mask
map_row = V1.map_row
map_col = V1.map_col

FIELD_ROW_LO, FIELD_ROW_HI = V1.FIELD_ROW_LO, V1.FIELD_ROW_HI
FIELD_COL_LO, FIELD_COL_HI = V1.FIELD_COL_LO, V1.FIELD_COL_HI
PAD_ROW_LO, PAD_ROW_HI = V1.PAD_ROW_LO, V1.PAD_ROW_HI
BRICK_ROW_LO, BRICK_ROW_H = V1.BRICK_ROW_LO, V1.BRICK_ROW_H
BRICK_COL_LO, BRICK_CELL_W = V1.BRICK_COL_LO, V1.BRICK_CELL_W
BRICK_N_ROW, BRICK_N_COL = V1.BRICK_N_ROW, V1.BRICK_N_COL
GRID_ROW_OFFSET, GRID_ROW_SPAN = V1.GRID_ROW_OFFSET, V1.GRID_ROW_SPAN
GRID_COL_OFFSET, GRID_COL_SPAN = V1.GRID_COL_OFFSET, V1.GRID_COL_SPAN
BALL_COLOR, WALL_COLOR = V1.BALL_COLOR, V1.WALL_COLOR
PAD_WIDTH_MAX = V1.PAD_WIDTH_MAX


# ---------------------------------------------------------------- 球像素位置
def ball_px(ball):
    """球检测结果 -> (left, top) 像素左上角；球不在场返回 None。

    左上角而不是中心：RAM 真值就是 (RAM[99]−49, RAM[101]+9)，用同一口径才能与 RAM 对齐
    （v1 校验里球左沿/上沿在可见帧上的精确率都是 100%）。
    """
    if ball is None:
        return None
    return (int(ball["left"]), int(ball["top"]))


# ---------------------------------------------------------------- 编码器
class AtariEncoder:
    """带球轨迹（ch3）与像素速度（ch6/ch7）状态。每局开始调用 reset()。"""

    def __init__(self):
        self.prev_ball = None      # (网格行, 网格列)：v1 的 ch3 语义
        self.prev_px = None        # (left, top)：像素速度用
        self.vx = 0.0              # 本帧像素速度（px / agent step）
        self.vy = 0.0
        self.frames = 0

    def reset(self):
        self.prev_ball = None
        self.prev_px = None
        self.vx = 0.0
        self.vy = 0.0
        self.frames = 0

    def detect(self, obs):
        return V1.detect(obs)

    def encode(self, obs):
        """(210,160,3) -> (10,10,8) float32。ch3 用**本帧之前**保存的球格；ch6/7 用本帧与上帧像素差。"""
        d = V1.detect(obs)
        x6 = V1.encode_one(obs, d["bricks"], d["paddle"], d["ball"])   # (10,10,6)，v1 同义
        out = np.zeros((N_ROW, N_COL, N_CH), dtype=np.float32)
        out[:, :, :6] = x6

        ball = d["ball"]
        px = ball_px(ball)
        # 速度：本帧像素坐标 − 上一帧像素坐标；任一帧缺测则速度为 0（不猜）
        if px is not None and self.prev_px is not None:
            self.vx = float(px[0] - self.prev_px[0])
            self.vy = float(px[1] - self.prev_px[1])
        else:
            self.vx = 0.0
            self.vy = 0.0

        if ball is not None:
            r, c = int(ball["grid_row"]), int(ball["grid_col"])
            out[r, c, CH_VX] = np.float32(self.vx / VEL_SCALE)
            out[r, c, CH_VY] = np.float32(self.vy / VEL_SCALE)

        # ch3 球轨迹：**上一帧**球所在格（写在本帧检测之前保存的值上）——与 v1 同一语义
        if self.prev_ball is not None:
            out[self.prev_ball[0], self.prev_ball[1], 3] = 1.0

        self.prev_ball = None if ball is None else (r, c)
        self.prev_px = px
        self.frames += 1
        return out

    def flatten(self, obs):
        """直接给网络用的 800 维输入（行优先、通道最内层）。"""
        return self.encode(obs).reshape(-1)


def encode_flat(obs, prev_ball=None):
    """函数式接口（无状态）：返回 (800,) float32；给 prev_ball=(row,col) 时填 ch3，速度恒 0。"""
    x = encode_one(obs)
    out = np.zeros((N_ROW, N_COL, N_CH), dtype=np.float32)
    out[:, :, :6] = x
    if prev_ball is not None:
        out[int(prev_ball[0]), int(prev_ball[1]), 3] = 1.0
    return out.reshape(-1)


# ---------------------------------------------------------------- 自检
def _self_check():
    import ale_py
    import gymnasium as gym

    gym.register_envs(ale_py)
    env = gym.make("ALE/Breakout-v5")
    enc = AtariEncoder()
    obs, info = env.reset(seed=0)
    enc.reset()
    x = enc.encode(obs)
    print("obs", obs.shape, obs.dtype, "-> encode", x.shape, x.dtype,
          "flat", x.reshape(-1).shape, "sum", float(x.sum()))
    for t in range(8):
        obs, r, term, trunc, info = env.step(1 if t == 0 else 0)
        x = enc.encode(obs)
        ram = np.asarray(env.unwrapped.ale.getRAM())
        print(f"t={t} vx={enc.vx:+.0f} vy={enc.vy:+.0f} "
              f"ch6nz={int((x[:, :, 6] != 0).sum())} ch7nz={int((x[:, :, 7] != 0).sum())} "
              f"ram99={int(ram[99])} ram101={int(ram[101])}")
    env.close()


if __name__ == "__main__":
    _self_check()
