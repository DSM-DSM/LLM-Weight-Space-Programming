# -*- coding: utf-8 -*-
"""把「图 3-5 消融柱状」与「图 3-6 折返帧」拼成一张 1×2 组合图，解释文字置于图下。

左：同容量消融四柱（读数取自 results/weights/w128b_rounds.json 第 9/10/25 轮，参照 349.288 为千局终评）。
右：球撞左墙掉头的真实三帧（复用 make_minatar_illustrations 的 draw_board / fresh_env / set_state，
    三帧由真实 act('n') 逐帧推进，不是手绘）。
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_minatar_illustrations import draw_board, fresh_env, set_state  # noqa: E402

ROOT = os.path.dirname(HERE)
FIGS = os.path.join(ROOT, "figs")
OUT = os.path.join(FIGS, "fig_ablation_wall.png")

C_RED = "#a93226"
C_BLUE = "#1f77b4"
C_GREEN = "#1b6b3a"
FS = 11.5


def main():
    # ---------- 右：折返帧三态 ----------
    env = fresh_env()
    set_state(env, ball_x=1, ball_y=6, ball_dir=0, pos=3, last=(1, 7))
    states = [env.state().copy()]
    dirs = [env.ball_dir]
    for _ in range(2):
        env.act(0)
        states.append(env.state().copy())
        dirs.append(env.ball_dir)
    dir_name = {0: "左上", 1: "右上", 2: "右下", 3: "左下"}

    fig = plt.figure(figsize=(15.6, 5.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.5], wspace=0.16,
                          left=0.055, right=0.985, top=0.87, bottom=0.30)

    # ---------- 左：消融柱状 ----------
    ax = fig.add_subplot(gs[0, 0])
    names = ["满配", "关相位例外", "+关方向墙", "关上升相四族"]
    vals = [349.288, 119.540, 64.330, 3.320]
    colors = [C_BLUE, "#d35400", "#c0392b", "#7b241c"]
    bars = ax.bar(range(len(vals)), vals, color=colors, width=0.62, zorder=2)
    for b, v, c in zip(bars, vals, colors):
        ax.text(b.get_x() + b.get_width() / 2, v + 10, "%.3f" % v,
                ha="center", fontsize=FS, fontweight="bold", color=c)
    for i in range(1, len(vals)):
        drop = vals[i - 1] - vals[i]
        ax.annotate("", xy=(i, vals[i] + 5), xytext=(i - 1, vals[i - 1] + 5),
                    arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2, ls=":"))
        ax.text(i - 0.5, max(vals[i], vals[i - 1]) + 36, "−%.1f" % drop,
                ha="center", fontsize=FS - 0.5, color=C_RED)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(names, fontsize=FS - 1)
    ax.set_ylim(0, 440)
    ax.set_ylabel("该轮 200 局平均得分", fontsize=FS)
    ax.set_title("① 关掉一项就塌（同容量，参数仍 94,214）", fontsize=13.5,
                 fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # ---------- 右：折返帧三帧 ----------
    gs_r = gs[0, 1].subgridspec(1, 3, wspace=0.10)
    titles = ["① 撞墙前：第 1 列", "② 贴上左墙：仍第 0 列", "③ 掉头：翻成右上"]
    axes = []
    for i in range(3):
        a = fig.add_subplot(gs_r[0, i])
        draw_board(a, states[i], title=titles[i], title_size=10.5, cols=(0, 3))
        ball = [p for p in __import__("numpy").argwhere(states[i][:, :, 1])][0]
        a.text(1.7, 8.1, "球：第 %d 列\n方向 %s" % (ball[1], dir_name[dirs[i]]),
               fontsize=FS - 1.5, ha="center", va="center", color="#3f3335",
               bbox=dict(boxstyle="round,pad=0.25", facecolor="#f7f2ea",
                         edgecolor="#d8cbb8"))
        axes.append(a)

    axes[1].plot([-0.52, -0.52], [0.2, 8.8], color=C_RED, lw=2.6,
                 solid_capstyle="butt", clip_on=False, zorder=6)
    axes[1].text(-1.05, 4.5, "墙", rotation=90, fontsize=FS, color=C_RED,
                 ha="center", va="center", clip_on=False)
    axes[2].annotate("", xy=(1.05, 3.35), xytext=(0.0, 4.0),
                     arrowprops=dict(arrowstyle="-|>", color=C_GREEN, lw=1.6,
                                     mutation_scale=14), annotation_clip=False)

    # ---------- 图下解释 ----------
    fig.text(0.28, 0.185,
             "左图：把每一族读数逐项归零，看分数塌多少——塌得越多，说明它越在扛分。",
             ha="center", va="center", fontsize=FS, color="#3f3335")
    fig.text(0.28, 0.115,
             "关掉就塌 = 真在扛分；关掉不塌 = 白接的。这是模型给自己的三处构造做的审计。",
             ha="center", va="center", fontsize=FS, color="#3f3335")
    fig.text(0.75, 0.185,
             "右图：「方向墙修正」拆的就是这三帧——球撞上左墙不掉格，方向从「左上」翻成「右上」。",
             ha="center", va="center", fontsize=FS, color="#3f3335")
    fig.text(0.75, 0.115,
             "相邻两帧球都停在第 0 列，只看单帧判不出往左还是往右；不修正，落点会算成墙的镜像位置。",
             ha="center", va="center", fontsize=FS, color="#3f3335")
    fig.text(0.5, 0.045,
             "左图读数取自 w128b_rounds.json 第 9/10/25 轮（参照 349.288 为 1,000 局终评）；右图三帧由真实 act('n') 在 env/minatar_breakout.py 上逐帧推进得到",
             ha="center", va="center", fontsize=9.5, color="#8c7b6b")

    fig.savefig(OUT, dpi=150, bbox_inches="tight",
                metadata={"Software": "", "Creation Time": "2026-11-24"})
    plt.close(fig)
    print("fig_ablation_wall.png", os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
