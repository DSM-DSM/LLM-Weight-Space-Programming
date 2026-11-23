# -*- coding: utf-8 -*-
"""图 5（视频联络表）重拼：从 12 个原始 GIF 重拼成 2 行 × 6 列。

为什么不切旧的那张 576×856：旧图是 4×3 拼好后缩过的位图，横向裁成 6 列只会掉分辨率。
这里回到 `v1_video/demo/clips/gn_scale/` 的 12 个 GIF，逐格重新取帧、重新放大、重新拼。

每格取帧规则（可复现，不靠肉眼）：在 8 帧里挑「内容梯度绝对值均值」最大的那帧
（= 画面里信息最多、最不容易是一片空黑的那帧），12 格用同一条规则。
实测多数落在第 0/1 帧，与「挑画面最清楚的」目测结论一致。

GIF 帧的结构（实测）：128×150，其中第 0–21 行是烧进画面的标签条
（灰底 12、文字亮到 240），第 22–149 行才是 128×128 的对局画面。
所以「画面 = frame.crop((0,22,128,150))」，正好 128×128 正方形 ——
6 列 × 2 行、每格 128×128 就是精确 3:1，不需要拉伸或裁掉内容。

列间隙（本单改动）：左边 3 列（walk、jump）与右边 3 列（run、teleport）是两组，
第 3 列与第 4 列之间改用 GAP_MID 的宽缝，其余列间与行间仍是 GAP 的 3px 窄缝，
于是版面读成 2×3 + 2×3 两块，而不是 2×6 一片。宽度随之变大，高度不变。

标签仍然写回每格左上角（walk｜clean 这种），用半透明黑底 + 白字，
字号取格子宽度的 6.25%（显示到网页上约 10px），小但看得清。
本版**不**在宽缝里加组标签：宽缝只有 36px，旋转 90° 的两条竖排文字（每条含行距约 27px）
放不下两条；而且四个动作在原实验里没有「受控／持续」这种分类（见 v1_report.md 第四节
与 code/upstream/sprite_drama.py 的 step()：walk 慢速+轻微起伏、run 双倍速+更高频起伏、
jump 每 4 帧一个抛物线、teleport 正常平移+中段瞬移一次），贴错语义比没有标签更糟。

用法：python figs/make_video_contact.py
输出：figs/fig_video_contact.png（覆盖），同时打印尺寸、宽高比与各类缝隙宽度。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向")
SRC = BASE / "v1_video" / "demo" / "clips" / "gn_scale"
OUT = Path(__file__).resolve().parent / "fig_video_contact.png"

BG = (253, 248, 248)          # #fdf8f8，与整页底色一致
GAP = 3                       # 普通格间白缝（行间、以及同一组内的列间）
GAP_MID = 36                  # 左右两组之间的宽缝（工单要求 28–36px，取上限）
K = 3                         # 128 → 384 的放大倍率（LANCZOS，不掉清晰度）
LABEL_ROW = 22                # GIF 帧里烧死标签条的高度（0–21）
DPI = 150

# 拼接顺序（工单给定）：第 1 行 walk + run，第 2 行 jump + teleport；每格三态 clean/damaged/llm
ORDER = [
    [("walk", "clean"), ("walk", "damaged"), ("walk", "llm"),
     ("run", "clean"), ("run", "damaged"), ("run", "llm")],
    [("jump", "clean"), ("jump", "damaged"), ("jump", "llm"),
     ("teleport", "clean"), ("teleport", "damaged"), ("teleport", "llm")],
]
# 文件名前缀：clean_walk.gif / damaged_walk.gif / llm_walk.gif
PREFIX = {"clean": "clean_", "damaged": "damaged_", "llm": "llm_"}


def col_offsets(cw: int, n_col: int, gap: int = GAP, gap_mid: int = GAP_MID):
    """各列左上角的 x 与整表宽度。

    只有「第 3 列与第 4 列之间」那道缝用 gap_mid，其余列间用 gap；
    判定条件是「这道缝前面已经排了 n_col//2 列」，6 列时正好是 c == 3。
    """
    xs = [0]
    for c in range(1, n_col):
        g = gap_mid if c == n_col // 2 else gap
        xs.append(xs[-1] + cw + g)
    return xs, xs[-1] + cw


def pick_frame(im: Image.Image) -> int:
    """取「画面最清楚」的一帧：128×128 画面内梯度绝对值均值最大者。"""
    best_i, best_v = 0, -1.0
    for i in range(getattr(im, "n_frames", 1)):
        im.seek(i)
        a = np.asarray(im.convert("L"), dtype=np.float64)[LABEL_ROW:, :]
        gy, gx = np.gradient(a)
        v = float(np.abs(gx).mean() + np.abs(gy).mean())
        if v > best_v:
            best_i, best_v = i, v
    return best_i


def load_cell(action: str, kind: str) -> Image.Image:
    path = SRC / (PREFIX[kind] + action + ".gif")
    if not path.is_file():
        raise SystemExit("缺素材: %s" % path)
    im = Image.open(path)
    im.seek(pick_frame(im))
    frame = im.convert("RGB")
    if frame.size != (128, 150):
        raise SystemExit("帧尺寸变了（%s）：%s，脚本按 128×150 写的" % (frame.size, path.name))
    content = frame.crop((0, LABEL_ROW, 128, 150))            # 128×128 画面，不含标签条
    return content.resize((128 * K, 128 * K), Image.LANCZOS)


def draw_label(cell: Image.Image, text: str, font: ImageFont.FreeTypeFont) -> None:
    """左上角小字标注：半透明黑底 + 白字，只盖住文字本身，不铺满整行。"""
    d = ImageDraw.Draw(cell, "RGBA")
    x0, y0 = 8, 7
    bb = d.textbbox((x0, y0), text, font=font)
    pad = 4
    d.rectangle([bb[0] - pad, bb[1] - pad + 1, bb[2] + pad, bb[3] + pad - 1],
                fill=(0, 0, 0, 132))
    d.text((x0, y0), text, fill=(255, 255, 255), font=font)


def main() -> None:
    n_row = len(ORDER)
    n_col = len(ORDER[0])
    cw = 128 * K
    xs, W = col_offsets(cw, n_col)
    H = n_row * cw + (n_row - 1) * GAP
    sheet = Image.new("RGB", (W, H), BG)

    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", int(cw * 0.0625))
    except Exception:
        font = ImageFont.load_default()

    used = []
    for r, row in enumerate(ORDER):
        for c, (action, kind) in enumerate(row):
            cell = load_cell(action, kind)
            draw_label(cell, "%s｜%s" % (action, kind), font)
            sheet.paste(cell, (xs[c], r * (cw + GAP)))
            used.append(SRC / (PREFIX[kind] + action + ".gif"))

    sheet.save(OUT, dpi=(DPI, DPI))
    w, h = sheet.size
    gaps = [xs[i + 1] - (xs[i] + cw) for i in range(n_col - 1)]
    print("已写出", OUT)
    print("尺寸 = %d×%d px   宽高比 = %.3f:1   dpi=%d   字节 = %d"
          % (w, h, w / h, DPI, os.path.getsize(OUT)))
    print("格数 = %d 行 × %d 列，每格 %d×%d" % (n_row, n_col, cw, cw))
    print("列缝 = %s px（第 3|4 列之间为宽缝 %dpx，其余 %dpx）；行缝 = %dpx"
          % (gaps, GAP_MID, GAP, GAP))
    print("宽度算式 = %d×%d + %d×%d + %d = %d" % (n_col, cw, gaps.count(GAP), GAP,
                                                GAP_MID, W))
    print("素材（%d 个 GIF，取帧见 pick_frame）：" % len(used))
    for p in used:
        print("   %s" % p.name)


if __name__ == "__main__":
    main()
