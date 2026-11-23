# -*- coding: utf-8 -*-
"""任务三：图 3（50 轮脉络图）的紧凑版 —— Nature / Science 期刊图表做法。

与 drawio 那版（fig_wsp_map.drawio / fig_wsp_map.png，保留不动）的区别只在版式：
- 主链横向排成一条，节点用方角小盒子，盒内只放「轮次 + 分数」两个数；
- 主链下方两行补充：第 2 行是同一容量的五项消融（灰底、左对齐成一行），
  第 3 行是三条结论（浅色卡片，顶部一道短红线做区分，不压字）；
- 细线箭头（lw 0.9）、方角、颜色克制：深红 #971f30 只给三个关键跃迁用，
  失败轮（第 11 轮）红边框 + 浅红底，消融用灰底，定案节点浅红底。

四层信息与原图一一对应，没有增删结论：
  主链 第 0 / 1 / 4–8 / 11 / 17 轮 + 定案 第 34–49 轮；
  消融 五项；定案池化（16 次重复、3,200 局、119.5）；三条结论。

坐标一律按「像素」写（xlim 0–2000 / ylim 0–690，dpi 150），改位置就是改数字。
字体 Microsoft YaHei，正文字号 11pt（2000px 缩到网页宽 1000px 时约 11.5px，仍可读）。

自检（不通过就 raise，不留半成品）：
  1) 每段文字的渲染宽度不得越过它自己的右边界（节点备注不越出节点、卡片正文不越出卡片）；
  2) 任意两段文字的外框不得相交；
  3) 文字不得越出画布。

用法：python figs/make_wsp_map_nature.py
输出：figs/fig_wsp_map_nature.png（新文件，不覆盖 fig_wsp_map.png）
"""
from __future__ import annotations

import itertools
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent / "fig_wsp_map_nature.png"

# ---------- 尺寸与配色 ----------
W_PX, H_PX, DPI = 2000, 690, 150
BG = "#fdf8f8"
INK = "#2b2b2b"
INK_2 = "#6b5a5d"
RED = "#971f30"
RED_FILL = "#f7e4e6"      # 失败轮底色（浅红）
RED_LT = "#fbf1f2"        # 定案节点底色
GREY_FILL = "#ecebe7"     # 消融底色
GREY_EDGE = "#b6b1a9"
CARD_FILL = "#fbf4f4"
HAIR = "#ded5d5"
NEUTRAL = "#8c8184"

FS_BODY = 11.0            # 正文下限（工单要求 ≥ 11pt）
FS_TITLE = 15.5
FS_NODE_K = 12.0
FS_NODE_V = 18.0
FS_CARD_T = 12.0
LS = 26.0                 # 11pt 正文行距（px）

_CANDS = ["Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
_avail = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((c for c in _CANDS if c in _avail), "DejaVu Sans")

plt.rcParams.update({
    "font.sans-serif": [FONT] + _CANDS,
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
})

# ---------- 内容（数值全部来自本轮实验记录，与原图一致） ----------
CHAIN = [
    # (轮次, 分数文本, 备注行（每行 ≤ 12 个汉字，由自检兜底）, 样式)
    ("第 0 轮", "7.70", ["起点：上一版最优配置", "连续 PD 读数 + 死区 4"], "plain"),
    ("第 1 轮", "38.27", ["跃迁一：换掉读数表示", "方向×帧数四情形 + 折返族", "增益 +30.6"], "jump"),
    ("第 4–8 轮", "64.17", ["第 8 轮再跃迁", "死区 4→8 压住采样尾巴",
                            "读出行增益 6→10", "判向更硬"], "jump"),
    ("第 11 轮", "27.07", ["失败：瞄准点挪到第 9 行", "游戏切进原地往返停滞相",
                           "124/200 局跑满一万步", "全数退回（第 12 轮 23.79）"], "fail"),
    ("第 17 轮", "116.83", ["跃迁二：提前量回到 2", "同一参数第 4 轮是反方向",
                            "首次跨过 100（+23.3）"], "jump"),
    ("第 34–49 轮", "119.5", ["定案：16 次重复读数", "池化 3,200 局",
                              "后面没再改权重，只测噪声"], "final"),
]

ABLATION = [
    ("去折返族", ["61.6 / 67.1", "损失 −52"]),
    ("去贴墙方向修正", ["25.3 / 27.3", "损失 −91"]),
    ("去上升相四情形", ["3.3 / 3.4", "损失 −113"]),
    ("零对照：关掉度量单元", ["109.5 / 127.8", "损失 ≈ 0（本就零贡献）"]),
    ("微调：C、Kc、k_g", ["第 30–33 轮各自 6→12", "均落在噪声内，判不可分"]),
]

CONCLUSION = [
    ("01　分数几乎全部来自三轮",
     ["第 1、8、17 轮拿到绝大部分增益；",
      "其余 47 轮零分可提升，第 4–6 轮与第 11 轮",
      "都是反方向：表示没换对之前调参没有意义。"]),
    ("02　前向预算买到的是诊断",
     ["消融与噪声尺子都在第 18 轮之后才做得出来。",
      "多给 40 次前向让模型知道哪一项在扛分，",
      "而不是多试对了几次。"]),
    ("03　同容量内部，构造值 6 倍以上",
     ["128 单元那一格从 58.6 走到 349.3，参数一个没动；",
      "差别全在相位例外、方向墙修正与合取尺度上。"]),
]

# ---------- 版式常量（自上而下） ----------
Y_TITLE = 648.0
Y_SUB = 612.0
NY0, NH = 512.0, 84.0          # 主链节点
Y_NOTE0 = 496.0                # 备注首行基线
Y_DIV1 = 398.0
Y_AB_HEAD = 380.0
AY0, AH = 314.0, 34.0          # 消融盒子
Y_AB_NUM0 = 290.0              # 消融数字首行
Y_DIV2 = 236.0
Y_CC_HEAD = 218.0
CY0, CY1 = 50.0, 196.0         # 结论卡片
Y_CARD_T = 170.0               # 卡片标题基线
Y_CARD_B0 = 140.0              # 卡片正文首行

LEFT, RIGHT = 30.0, W_PX - 30.0

# 自检用：记录每段文字的左右边界要求
_LIMITS: list[tuple[object, float, float, str]] = []


def main() -> None:
    fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_PX)
    ax.set_ylim(0, H_PX)
    ax.set_facecolor(BG)
    ax.axis("off")

    def txt(x, y, s, size=FS_BODY, color=INK, weight="normal", ha="left",
            xlim=None, half=None, tag=""):
        """xlim = 右边界（ha=left 用）；half = 以 x 为中心时的可用半宽（ha=center 用）。"""
        t = ax.text(x, y, s, fontsize=size, color=color, weight=weight,
                    ha=ha, va="baseline", zorder=6)
        if half is not None:
            _LIMITS.append((t, float(x) - float(half) + 1.0, float(x) + float(half) - 1.0,
                            tag or s))
        elif xlim is not None:
            _LIMITS.append((t, float(x), float(xlim), tag or s))
        return t

    def box(x, y, w, h, fc, ec, lw=1.0, z=3):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                               linewidth=lw, zorder=z, joinstyle="miter"))

    # ============ 页眉 ============
    txt(LEFT, Y_TITLE, "50 次前向预算下的权重生成脉络", FS_TITLE, INK, "bold",
        xlim=RIGHT, tag="标题")
    txt(LEFT, Y_SUB, "分数 = 该轮 200 局读数（第 34–49 轮为 16 次重复的池化均值）。"
                     "深红 = 三个关键跃迁，红边 = 失败轮，灰 = 消融对照。"
                     "网络 600→32→32→6，20,486 个参数。",
        FS_BODY, INK_2, xlim=RIGHT, tag="副标题")

    # ============ 第 1 行：主链 ============
    n = len(CHAIN)
    gap = 34.0
    nw = (RIGHT - LEFT - gap * (n - 1)) / n
    for i, (k, v, notes, kind) in enumerate(CHAIN):
        x = LEFT + i * (nw + gap)
        if kind == "jump":
            # 盒内白字；盒**下方**的备注是画在浅底上的，必须用深红，不能用白
            fc, ec, tc, vc, ncol, lw = RED, RED, "#ffffff", "#ffffff", RED, 1.0
        elif kind == "fail":
            fc, ec, tc, vc, ncol, lw = RED_FILL, RED, RED, RED, RED, 1.4
        elif kind == "final":
            fc, ec, tc, vc, ncol, lw = RED_LT, RED, RED, RED, RED, 1.4
        else:
            fc, ec, tc, vc, ncol, lw = BG, NEUTRAL, INK, INK, INK_2, 1.0
        box(x, NY0, nw, NH, fc, ec, lw)
        txt(x + nw / 2, NY0 + 50, k, FS_NODE_K, tc, ha="center", half=nw / 2,
            tag="节点轮次 %s" % k)
        txt(x + nw / 2, NY0 + 13, v, FS_NODE_V, vc, "bold", ha="center", half=nw / 2,
            tag="节点分数 %s" % k)

        # 备注：左对齐，宽度不得超过节点宽度
        for j, ln in enumerate(notes):
            t = ax.text(x, Y_NOTE0 - j * LS, ln, fontsize=FS_BODY, color=ncol,
                        ha="left", va="baseline", zorder=6)
            _LIMITS.append((t, x, x + nw, "备注 %s / %s" % (k, ln)))

        if i < n - 1:
            nxt = CHAIN[i + 1][3]
            ax.add_patch(FancyArrowPatch(
                (x + nw + 3, NY0 + NH / 2), (x + nw + gap - 3, NY0 + NH / 2),
                arrowstyle="-|>", mutation_scale=9, linewidth=0.9,
                color=RED if nxt == "jump" else NEUTRAL,
                linestyle=(0, (3, 2)) if nxt == "final" else "-", zorder=4))

    # ============ 第 2 行：消融五项（一行、左对齐） ============
    ax.plot([LEFT, RIGHT], [Y_DIV1, Y_DIV1], color=HAIR, lw=0.8, zorder=2)
    txt(LEFT, Y_AB_HEAD,
        "第 18–29 轮：同一容量下逐个关掉构造（参数始终 20,486），用损失量证明每一项都在扛分",
        FS_BODY, INK, "bold", xlim=RIGHT, tag="消融小标题")

    m = len(ABLATION)
    agap = 18.0
    aw = (RIGHT - LEFT - agap * (m - 1)) / m
    for i, (name, lines) in enumerate(ABLATION):
        x = LEFT + i * (aw + agap)
        box(x, AY0, aw, AH, GREY_FILL, GREY_EDGE, 0.9)
        txt(x + 8, AY0 + 11, name, FS_BODY, INK, xlim=x + aw - 4, tag="消融名 %s" % name)
        for j, ln in enumerate(lines):
            t = ax.text(x + 8, Y_AB_NUM0 - j * LS, ln, fontsize=FS_BODY, color=INK_2,
                        ha="left", va="baseline", zorder=6)
            _LIMITS.append((t, x + 8, x + aw - 4, "消融数值 %s / %s" % (name, ln)))

    # ============ 第 3 行：三条结论 ============
    ax.plot([LEFT, RIGHT], [Y_DIV2, Y_DIV2], color=HAIR, lw=0.8, zorder=2)
    txt(LEFT, Y_CC_HEAD, "结论", FS_BODY, INK, "bold", xlim=RIGHT, tag="结论小标题")

    pads = 26.0
    cw = (RIGHT - LEFT - pads * 2) / 3
    for i, (title, body) in enumerate(CONCLUSION):
        x = LEFT + i * (cw + pads)
        box(x, CY0, cw, CY1 - CY0, CARD_FILL, HAIR, 0.9)
        # 短红线压在上边框上（原来放在标题上方 2px 处，视觉上像划到「01」；改到正好贴顶边）
        ax.plot([x, x + 46], [CY1, CY1], color=RED, lw=2.6,
                solid_capstyle="butt", zorder=5)
        txt(x + 10, Y_CARD_T, title, FS_CARD_T, RED, "bold", xlim=x + cw - 6,
            tag="结论标题 %d" % (i + 1))
        for j, ln in enumerate(body):
            t = ax.text(x + 10, Y_CARD_B0 - j * LS, ln, fontsize=FS_BODY, color=INK,
                        ha="left", va="baseline", zorder=6)
            _LIMITS.append((t, x + 10, x + cw - 6, "结论正文 %d / %s" % (i + 1, ln)))

    fig.canvas.draw()
    audit()                     # 自检：宽度/重叠/越界，不过就 raise

    fig.savefig(OUT, dpi=DPI, facecolor=BG)
    plt.close(fig)
    from PIL import Image
    with Image.open(OUT) as im:
        im.convert("RGB").save(OUT, dpi=(DPI, DPI))
        w, h = im.size
    print("已写出", OUT)
    print("尺寸 = %d×%d px   宽高比 = %.3f:1   dpi=%d   字节 = %d"
          % (w, h, w / h, DPI, os.path.getsize(OUT)))
    print("字体 = %s；正文 %.0fpt / 节点分数 %.0fpt / 标题 %.1fpt"
          % (FONT, FS_BODY, FS_NODE_V, FS_TITLE))


def audit() -> None:
    """逐段量渲染宽度并两两查重叠；任何一项不过就 raise（不留带遮挡的成品）。"""
    fig = plt.gcf()
    ax = fig.axes[0]
    inv = ax.transData.inverted()
    r = fig.canvas.get_renderer()

    bad = []
    for t, x0, x1, tag in _LIMITS:
        bb = t.get_window_extent(renderer=r)
        a, b = ax.transData.inverted().transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        if a[0] < x0 - 0.6 or b[0] > x1 + 0.6:
            bad.append("%-28s 需要 %7.1f–%7.1f，实际 %7.1f–%7.1f"
                       % (tag[:28], x0, x1, a[0], b[0]))
    if bad:
        raise SystemExit("文字越界 %d 处（超出自己的右边界）：\n  " % len(bad) + "\n  ".join(bad))

    # 全部文字的框两两比较（同一行内左右相邻的备注/数字也算，宁严勿宽）
    boxes = []
    for t in ax.texts:
        bb = t.get_window_extent(renderer=r)
        p0 = inv.transform([bb.x0, bb.y0])
        p1 = inv.transform([bb.x1, bb.y1])
        boxes.append((t.get_text()[:18], p0[0], p0[1], p1[0], p1[1]))

    hits = []
    for (s1, a0, b0, a1, b1), (s2, c0, d0, c1, d1) in itertools.combinations(boxes, 2):
        if a0 < c1 - 1.0 and c0 < a1 - 1.0 and b0 < d1 - 1.0 and d0 < b1 - 1.0:
            hits.append("«%s» × «%s»" % (s1, s2))
    if hits:
        raise SystemExit("文字互相压到 %d 处：\n  " % len(hits) + "\n  ".join(hits))

    oob = [s for s, a0, b0, a1, b1 in boxes
           if a0 < 2 or b0 < 2 or a1 > W_PX - 2 or b1 > H_PX - 2]
    if oob:
        raise SystemExit("文字越出画布：%s" % oob)
    print("自检通过：%d 段文字均在自己的边界内，两两无重叠，无越出画布。"
          % len(boxes))


if __name__ == "__main__":
    main()
