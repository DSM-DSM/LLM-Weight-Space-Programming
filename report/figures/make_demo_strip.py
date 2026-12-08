
# -*- coding: utf-8 -*-
"""从演示动图抽取 4 帧，横向拼成一张静帧条带（供 PDF 报告使用）。
来源：breakout-minatar/slides/demo_breakout.gif（300 帧，470x514，由 w128b_dsh.npz 权重直接跑出）。
做法：等间隔取第 0/99/199/299 帧（每帧左上角带实时得分与步数），逐帧原样拼接、不缩放、不重绘。
"""
from PIL import Image
from pathlib import Path

here = Path(__file__).resolve().parent
gif = here.parent.parent / "breakout-minatar" / "slides" / "demo_breakout.gif"
out = here / "fig_demo_strip.png"

im = Image.open(gif)
n = im.n_frames
idx = [0, 99, 199, n - 1]
frames = []
for i in idx:
    im.seek(i)
    frames.append(im.convert("RGB").copy())
w, h = frames[0].size
gap = 6
strip = Image.new("RGB", (len(frames) * w + (len(frames) - 1) * gap, h), "white")
for k, fr in enumerate(frames):
    strip.paste(fr, (k * (w + gap), 0))
strip.save(out)
print("frames", n, "picked", idx, "size", strip.size, "->", out)
