# -*- coding: utf-8 -*-
"""用训练好的权重在 MinAtar Breakout 上真跑一局，渲染成可在网页里播放的 GIF。

用法：
    python make_breakout_video.py --weights w128b_dsh.npz --out demo_breakout.gif

渲染方式：MinAtar 的 state 是 10x10x4 布尔张量，四个通道分别是
挡板、球、轨迹、砖块。这里把它放大成像素图，叠上分数与步数，逐帧存 GIF。
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 已重组到 code/eval/：环境与编码模块在 code/env/，这里按新位置挂路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "env"))

from minatar_breakout import Env  # noqa: E402

# 格子像素边长：28 → 45（工单要求 42~48）。GIF 里的格子是纯色方块，
# 放大不掉清晰度，所以直接把整帧画大，而不是渲染完再插值放大。
CELL = 45          # 每个格子的像素边长（28 时整帧 300×346，45 时 470×514）
MARGIN = 10
PANEL_H = 44       # 顶部信息栏高度（只放一行字，原来是两行 46）

# 通道配色（RGBA）
C_PADDLE = (151, 31, 48)     # 人大红：挡板
C_BALL = (44, 44, 44)        # 深灰：球
C_TRAIL = (200, 180, 184)    # 浅灰粉：轨迹
C_BRICK = (176, 120, 24)     # 砖块
C_BG = (253, 248, 248)
C_GRID = (232, 216, 218)


def load_weights(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def forward(w, x):
    """600 -> N -> N -> 6，tanh 隐层。"""
    h = np.tanh(w["w1"] @ x + w["b1"])
    h = np.tanh(w["w2"] @ h + w["b2"])
    return w["w3"] @ h + w["b3"]


def encode(game):
    """与 code/env/encode6.py 的 encode() 一致的六通道编码。

    注意：本脚本只用到其中四个原生通道的信息（挡板/球/轨迹/砖块），
    另外两个语义通道在 encode6 里由规则算出，这里直接复用真实实现，
    避免手写两套编码造成不一致。
    """
    from encode6 import encode as encode6, flatten

    return flatten(encode6(game))


def softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def render_frame(game, score, step, episode):
    """把当前 state 画成一帧。"""
    s = game.state()  # (10,10,4) bool
    W = MARGIN * 2 + 10 * CELL
    H = PANEL_H + MARGIN * 2 + 10 * CELL
    img = Image.new("RGB", (W, H), C_BG)
    d = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 28)
    except Exception:
        font = ImageFont.load_default()

    # 顶部只留一行：局数 + 得分 + 步数。
    # 原来第二行「MinAtar Breakout · 600→128→128→6（94,214 参数）」已删——
    # 那几个数字页面的图注里都写了，GIF 自己不必再写一遍。
    d.text((MARGIN, 6), f"第 {episode} 局   得分 {score}   步数 {step}", fill=(151, 31, 48), font=font)

    ox, oy = MARGIN, PANEL_H + MARGIN
    # 网格底
    d.rectangle([ox, oy, ox + 10 * CELL, oy + 10 * CELL], fill=(255, 255, 255), outline=C_GRID)
    for i in range(11):
        d.line([ox + i * CELL, oy, ox + i * CELL, oy + 10 * CELL], fill=C_GRID)
        d.line([ox, oy + i * CELL, ox + 10 * CELL, oy + i * CELL], fill=C_GRID)

    def cell_rect(r, c):
        x0 = ox + c * CELL + 2
        y0 = oy + r * CELL + 2
        return [x0, y0, x0 + CELL - 4, y0 + CELL - 4]

    # 通道顺序取自 minatar_breakout.py：paddle=0, ball=1, trail=2, brick=3
    for r in range(10):
        for c in range(10):
            if s[r, c, 3]:
                d.rectangle(cell_rect(r, c), fill=C_BRICK)
            if s[r, c, 2]:
                d.rectangle(cell_rect(r, c), fill=C_TRAIL)
            if s[r, c, 1]:
                d.ellipse(cell_rect(r, c), fill=C_BALL)
            if s[r, c, 0]:
                d.rectangle(cell_rect(r, c), fill=C_PADDLE)

    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="w128b_dsh.npz")
    ap.add_argument("--out", default="demo_breakout.gif")
    ap.add_argument("--episode", type=int, default=1, help="取第几局（按 seed 1000+k）")
    ap.add_argument("--max-steps", type=int, default=3000, help="最多录多少步，控制 GIF 体积")
    ap.add_argument("--stride", type=int, default=10, help="每 N 步取一帧（格子放大到 45 后取 10，压体积）")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--info", default="", help="额外写出的 json 路径")
    args = ap.parse_args()

    w = load_weights(args.weights)
    game = Env()
    seed = 1000 + (args.episode - 1)
    game.random.seed(seed)
    game.reset()

    score = 0
    step = 0
    frames = []
    rng = np.random.default_rng(seed)

    while step < args.max_steps and not game.terminal:
        x = encode(game.state())
        p = softmax(forward(w, x))
        a = int(rng.choice(len(p), p=p))
        r, terminated = game.act(a)
        score += r
        step += 1
        if step % args.stride == 0:
            frames.append(render_frame(game, score, step, args.episode))
        if terminated:
            break

    frames.append(render_frame(game, score, step, args.episode))

    if not frames:
        print("没有采到任何帧")
        return

    frames[0].save(
        args.out,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / args.fps),
        loop=0,
        optimize=True,
    )

    info = {
        "weights": args.weights,
        "weights_md5_prefix": None,
        "seed": seed,
        "episode": args.episode,
        "steps": step,
        "score": int(score),
        "frames": len(frames),
        "frame_size": list(frames[0].size),
        "cell": CELL,
        "stride": args.stride,
        "fps": args.fps,
        "out": args.out,
        "size_bytes": os.path.getsize(args.out),
    }
    import hashlib

    with open(args.weights, "rb") as fh:
        info["weights_md5_prefix"] = hashlib.md5(fh.read()).hexdigest()[:12]
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if args.info:
        with open(args.info, "w", encoding="utf-8") as fh:
            json.dump(info, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
