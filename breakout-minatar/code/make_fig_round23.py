# -*- coding: utf-8 -*-
"""3.3-3 拆页用的两张示意图：① 试错的加-崩-撤三点 ② 消融的自证四柱。

数据出处：results/weights/w128b_rounds.json（第 1/2/3 轮 = 325.935 / 33.060 / 351.805，
第 9/10/25 轮消融 = 119.540 / 64.330 / 3.320），参照 349.288 为 1,000 局终评。
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, "figs")

C_RED = "#a93226"
C_GREEN = "#1b6b3a"
C_GRAY = "#7f8c8d"
C_BLUE = "#1f77b4"


def save(fig, name):
    path = os.path.join(FIGS, name)
    fig.savefig(path, dpi=150, bbox_inches="tight",
                metadata={"Software": "", "Creation Time": "2026-11-24"})
    plt.close(fig)
    print(name, os.path.getsize(path), "bytes")
    return path


def fig_trial():
    """① 试错：325.935 → 加 0.25 → 崩到 33.060 → 撤回 351.805。"""
    xs = [1, 2, 3]
    ys = [325.935, 33.060, 351.805]
    labels = ["第 1 轮\n（起点）", "第 2 轮\n加了 0.25 列", "第 3 轮\n撤回"]
    colors = [C_GRAY, C_RED, C_GREEN]

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.plot(xs, ys, color=C_GRAY, lw=1.6, ls="--", zorder=1)
    for x, y, c in zip(xs, ys, colors):
        ax.scatter([x], [y], s=190, color=c, zorder=3, edgecolor="white", linewidth=1.6)
        ax.annotate("%.3f" % y, (x, y), textcoords="offset points", xytext=(0, 16),
                    ha="center", fontsize=13, color=c, fontweight="bold")

    ax.annotate("", xy=(2, 60), xytext=(1, 300),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.6,
                                connectionstyle="arc3,rad=-0.25"))
    ax.text(1.5, 190, "加 0.25\n想留余量", ha="center", fontsize=11, color=C_RED)
    ax.annotate("", xy=(3, 320), xytext=(2, 55),
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.6,
                                connectionstyle="arc3,rad=0.25"))
    ax.text(2.55, 175, "自己诊断出「整体偏右」\n撤回", ha="center", fontsize=11, color=C_GREEN)

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_xlim(0.6, 3.4)
    ax.set_ylim(0, 400)
    ax.set_ylabel("该轮 200 局平均得分", fontsize=12)
    ax.set_title("① 试错：改一个旋钮 → 崩了 → 自己撤回", fontsize=14, fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.5, -0.04,
             "读数取自 w128b_rounds.json 第 1/2/3 轮；一崩一撤之间没有人工干预，原因由模型在下一轮自行给出",
             ha="center", fontsize=9.5, color="#8c7b6b")
    return save(fig, "fig_trial_025.png")


def fig_ablation():
    """② 自证：关掉一项看塌多少（同容量，单元一个不少）。"""
    names = ["满配\n（1,000 局终评）", "关相位例外", "+ 关方向墙修正", "关上升相四族"]
    vals = [349.288, 119.540, 64.330, 3.320]
    colors = [C_BLUE, "#d35400", "#c0392b", "#7b241c"]

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    bars = ax.bar(range(len(vals)), vals, color=colors, width=0.62, zorder=2)
    for i, (b, v) in enumerate(zip(bars, vals)):
        ax.text(b.get_x() + b.get_width() / 2, v + 9, "%.3f" % v,
                ha="center", fontsize=12.5, fontweight="bold", color=colors[i])
    for i in range(1, len(vals)):
        drop = vals[i - 1] - vals[i]
        ax.annotate("", xy=(i, vals[i] + 4), xytext=(i - 1, vals[i - 1] + 4),
                    arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2, ls=":"))
        ax.text(i - 0.5, max(vals[i], vals[i - 1]) + 34, "−%.1f" % drop,
                ha="center", fontsize=11, color=C_RED)

    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(names, fontsize=11.5)
    ax.set_ylim(0, 430)
    ax.set_ylabel("该轮 200 局平均得分", fontsize=12)
    ax.set_title("② 自证：关掉一项就塌，说明它真在扛分", fontsize=14, fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.5, -0.04,
             "同容量对照：单元一个不少、参数仍 94,214，只把某一族读数归零；读数取自 w128b_rounds.json 第 9/10/25 轮",
             ha="center", fontsize=9.5, color="#8c7b6b")
    return save(fig, "fig_ablation.png")


if __name__ == "__main__":
    fig_trial()
    fig_ablation()
