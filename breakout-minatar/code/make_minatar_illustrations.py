#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第三章 3.3 节四张 MinAtar 打砖块讲解图的生成器（可重跑、字节级可复现）。

用法（任意工作目录均可，脚本内路径全部基于 __file__ 解析）：
    D:\\Anaconda\\python.exe D:\\LLM-Weight-Space-Programming\\breakout-minatar\\code\\make_minatar_illustrations.py

四张图全部基于**真实环境代码** env/minatar_breakout.py 构造状态后渲染，
不画凭空示意图：该环境纯 numpy（class Env，channels = paddle:0 / ball:1 /
trail:2 / brick:3，state() 返回 10×10×4 布尔），脚本按路径 importlib 加载它，
只把 pos / ball_x / ball_y / ball_dir / last_x / last_y / brick_map 摆成目标帧；
撞墙折返与落点两处更是直接调真实 act() 一帧帧推进出来的。

产物（只新增，不删任何旧图）：
    figs/fig_minatar_grid.png      一帧放大 + 顶部列号 0–9 + 左侧行号 0–9   →「第 0 列」
    figs/fig_minatar_wall.png      球在最左列撞左墙的连续三帧                 →「折返帧 / 折返边界」
    figs/fig_minatar_landing.png   一帧 + 真实飞行轨迹与落点叠加               →「落点读数」
    figs/fig_minatar_deadzone.png  0–9 列一维条 + 死区半宽 0.75 + 读数偏差     →「死区」「决策裕度」

可复现：无随机数（env.random 固定 seed）、无时间戳，savefig 固定 dpi 与 metadata，
同一台机器重跑 md5 不变（脚本末尾把四个 md5 打出来，便于核对）。
"""
import hashlib
import importlib.util
import os

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(HERE, "env", "minatar_breakout.py")
OUT_DIR = os.path.normpath(os.path.join(HERE, "..", "figs"))

FIG_GRID = os.path.join(OUT_DIR, "fig_minatar_grid.png")
FIG_WALL = os.path.join(OUT_DIR, "fig_minatar_wall.png")
FIG_LANDING = os.path.join(OUT_DIR, "fig_minatar_landing.png")
FIG_DEADZONE = os.path.join(OUT_DIR, "fig_minatar_deadzone.png")

# 全中文：微软雅黑优先，退到黑体；负号用 ASCII 形态（axes.unicode_minus=False）
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["pdf.fonttype"] = 42

# 四通道合成后的配色（与页面红色系一致）
C_BG = "#fdfaf5"
C_BRICK = "#c8955a"
C_TRAIL = "#c9d3e4"
C_BALL = "#1b1b1b"
C_PADDLE = "#c0392b"
CMAP = ListedColormap([C_BG, C_BRICK, C_TRAIL, C_BALL, C_PADDLE])
DPI = 200
SAVE_META = {"Software": None}

FS = 10          # 正文字号
FS_SMALL = 9     # 标注字号


# ===================== 真实环境加载与状态构造 =====================
def load_env_class():
    """按路径加载真实环境代码（不复制、不改动）。"""
    if not os.path.isfile(ENV_PATH):
        raise SystemExit("找不到真实环境代码: " + ENV_PATH)
    spec = importlib.util.spec_from_file_location("minatar_breakout_env", ENV_PATH)
    if spec is None or spec.loader is None:
        raise SystemExit("无法按路径加载 MinAtar Breakout 环境: " + ENV_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Env


def fresh_env(seed=20261124):
    """新环境 + 固定随机种子后 reset（reset 里有 randint(2) 决定发球侧，必须固定）。"""
    env = load_env_class()()
    env.random = np.random.RandomState(seed)
    env.reset()
    return env


def set_state(env, ball_x, ball_y, ball_dir, pos, last=None, brick_rows=(1, 2, 3)):
    """把环境摆成目标帧：只改状态属性，不改环境代码里的任何一行逻辑。"""
    env.ball_x = int(ball_x)
    env.ball_y = int(ball_y)
    env.ball_dir = int(ball_dir)
    env.pos = int(pos)
    if last is None:
        last = (ball_x, ball_y)
    env.last_x, env.last_y = int(last[0]), int(last[1])
    brick = np.zeros((10, 10))
    for r in brick_rows:
        brick[r, :] = 1.0
    env.brick_map = brick
    env.strike = False
    env.terminal = False
    return env


# ===================== 画板 =====================
def draw_board(ax, state, title=None, col_labels=True, row_labels=True,
               title_size=11, cell_edge="#e2d8cb", cols=(0, 9)):
    """把 10×10×4 布尔状态合成一张四色画面（砖块 / 轨迹 / 球 / 挡板）。

    cols 可把画面横向裁到某几列（撞墙那张只画第 0–3 列，格子放大、球与墙看得更清）；
    列号仍是全局列号，裁完照样对得上 10×10 画面的第几列。
    """
    c0, c1 = cols
    st = state[:, c0:c1 + 1, :]
    n = c1 - c0 + 1
    code = np.zeros((10, n), dtype=int)
    code[st[:, :, 3]] = 1          # brick
    code[st[:, :, 2]] = 2          # trail
    code[st[:, :, 1]] = 3          # ball
    code[st[:, :, 0]] = 4          # paddle
    ax.imshow(code, cmap=CMAP, vmin=-0.5, vmax=4.5, interpolation="nearest",
              extent=(c0 - 0.5, c1 + 0.5, 9.5, -0.5), zorder=1)
    for k in range(1, 10):
        ax.plot([c0 - 0.5, c1 + 0.5], [k - 0.5, k - 0.5], color=cell_edge, lw=0.7,
                zorder=2)
    for k in range(c0 + 1, c1 + 1):
        ax.plot([k - 0.5, k - 0.5], [-0.5, 9.5], color=cell_edge, lw=0.7, zorder=2)
    ax.add_patch(Rectangle((c0 - 0.5, -0.5), n, 10, fill=False, lw=1.4,
                           edgecolor="#8c7b6b", zorder=4))
    ball = np.argwhere(state[:, :, 1])
    if len(ball):
        by, bx = int(ball[0][0]), int(ball[0][1])
        ax.add_patch(Circle((bx, by), 0.30, facecolor=C_BALL, edgecolor="white",
                            lw=1.0, zorder=5))
    ax.set_xlim(c0 - 0.5, c1 + 0.5)
    ax.set_ylim(9.5, -0.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(range(c0, c1 + 1))
    ax.set_yticks(range(10))
    ax.set_xticklabels([str(i) for i in range(c0, c1 + 1)] if col_labels else [])
    ax.set_yticklabels([str(i) for i in range(10)] if row_labels else [])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelsize=FS_SMALL, colors="#5c5148")
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=title_size, color="#3f3335", pad=12)
    return ax


def save_png(fig, path):
    if not os.path.isdir(OUT_DIR):
        raise SystemExit("缺 figs 目录: " + OUT_DIR)
    fig.savefig(path, dpi=DPI, facecolor="white", metadata=dict(SAVE_META))
    plt.close(fig)
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


# ===================== 图 3-1：网格与列号（解释「第 0 列」）=====================
def fig_grid():
    env = fresh_env()
    set_state(env, ball_x=3, ball_y=5, ball_dir=2, pos=5, last=(2, 4))
    st = env.state()

    fig = plt.figure(figsize=(7.4, 6.0))
    ax = fig.add_axes([0.17, 0.235, 0.47, 0.60])
    draw_board(ax, st)

    # 第 0 列整列加浅红底：这是「第 0 列」的主标注
    ax.add_patch(Rectangle((-0.5, -0.5), 1.0, 10.0, facecolor="#e74c3c", alpha=0.13,
                           edgecolor="none", zorder=0))
    ax.annotate("第 0 列 = 画面最左边那一列", xy=(-0.30, 7.5), xytext=(1.3, 8.0),
                fontsize=FS_SMALL, color="#a93226", ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                          edgecolor="#e8b4ae", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#a93226", lw=1.0))

    # 右侧四处标注，分别点住砖块 / 轨迹 / 球 / 挡板
    for text, xy, ytext, color, ls in [
        ("第 1–3 行 = 砖块", (9.3, 2.0), 2.0, "#3f3335", "-"),
        ("轨迹 = 球上一帧的位置", (2.4, 3.75), 4.4, "#3f3335", "->"),
        ("球（这一帧）", (3.4, 4.85), 5.6, "#3f3335", "->"),
        ("第 9 行 = 挡板行", (5.6, 9.0), 9.0, "#a93226", "->"),
    ]:
        ax.annotate(text, xy=xy, xytext=(10.4, ytext), fontsize=FS_SMALL,
                    color=color, va="center", ha="left", annotation_clip=False,
                    arrowprops=dict(arrowstyle=ls, color="#8c7b6b" if color == "#3f3335"
                                    else color, lw=0.9))

    handles = [
        Rectangle((0, 0), 1, 1, facecolor=C_BRICK, edgecolor="none"),
        Rectangle((0, 0), 1, 1, facecolor=C_TRAIL, edgecolor="none"),
        Line2D([], [], marker="o", linestyle="none", markersize=7,
               markerfacecolor=C_BALL, markeredgecolor="white"),
        Rectangle((0, 0), 1, 1, facecolor=C_PADDLE, edgecolor="none"),
    ]
    ax.legend(handles, ["砖块", "轨迹", "球", "挡板"], loc="upper center",
              bbox_to_anchor=(0.5, -0.075), ncol=4, fontsize=FS_SMALL,
              frameon=False, handlelength=1.0, columnspacing=1.4,
              handletextpad=0.5)

    fig.text(0.5, 0.115,
             "球落在第 0 列 = 从画面最左边漏掉：挡板只有站到第 0 列才接得住",
             ha="center", va="center", fontsize=FS + 0.5, color="#a93226")
    fig.text(0.5, 0.068,
             "列号 0–9 从左到右，行号 0–9 从上到下；球每帧沿对角线走一格",
             ha="center", va="center", fontsize=FS_SMALL, color="#5c5148")
    fig.text(0.5, 0.026,
             "画面取自 env/minatar_breakout.py 的真实 state()：四通道布尔量合成后的样子",
             ha="center", va="center", fontsize=FS_SMALL - 1.0, color="#8c7b6b")
    return save_png(fig, FIG_GRID)


# ===================== 图 3-2：撞墙掉头（解释「折返帧」）=====================
def fig_wall():
    env = fresh_env()
    set_state(env, ball_x=1, ball_y=6, ball_dir=0, pos=3, last=(1, 7))
    states = [env.state().copy()]
    dirs = [env.ball_dir]
    for _ in range(2):
        env.act(0)                      # 真实 act('n')：挡板不动，只让球飞一帧
        states.append(env.state().copy())
        dirs.append(env.ball_dir)

    dir_name = {0: "左上", 1: "右上", 2: "右下", 3: "左下"}
    fig = plt.figure(figsize=(7.8, 6.3))
    xs = [0.045, 0.365, 0.685]
    titles = ["① 撞墙前一帧：第 1 列", "② 贴上左墙：仍第 0 列", "③ 掉头：方向翻成右上"]
    for i, x in enumerate(xs):
        # 只画第 0–3 列：格子放大，球与左墙看得更清
        ax = fig.add_axes([x, 0.30, 0.27, 0.56])
        draw_board(ax, states[i], title=titles[i], title_size=9.5, cols=(0, 3))
        ball = np.argwhere(states[i][:, :, 1])[0]
        ax.text(2.0, 8.0, "球：第 %d 列 / 第 %d 行\n方向 %s"
                % (ball[1], ball[0], dir_name[dirs[i]]),
                fontsize=FS_SMALL - 1.0, ha="center", va="center", color="#3f3335",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#f7f2ea",
                          edgecolor="#d8cbb8"))

    # 第 2 格：把左墙画成一条粗红竖线（墙在 0 列外侧边界）
    ax2 = fig.axes[1]
    ax2.plot([-0.52, -0.52], [0.2, 8.8], color="#a93226", lw=2.6,
             solid_capstyle="butt", clip_on=False, zorder=6)
    ax2.text(-1.05, 4.5, "墙", rotation=90, fontsize=FS, color="#a93226",
             ha="center", va="center", clip_on=False)
    # 第 3 格：掉头方向
    ax3 = fig.axes[2]
    ax3.annotate("", xy=(1.05, 3.35), xytext=(0.0, 4.0),
                 arrowprops=dict(arrowstyle="-|>", color="#1b6b3a", lw=1.6,
                                 mutation_scale=14), annotation_clip=False)

    fig.text(0.5, 0.215,
             "这三帧就是折返帧（日志原术语：折返边界 / 折返帧）：球撞到左墙后不掉格，只是方向从「左上」翻成「右上」，",
             ha="center", va="center", fontsize=FS, color="#3f3335")
    fig.text(0.5, 0.163,
             "所以相邻两帧的球都停在第 0 列，只看单帧判断不出它下一步往左还是往右——这几帧难判就难在这里。",
             ha="center", va="center", fontsize=FS, color="#3f3335")
    fig.text(0.5, 0.110,
             "不按折返修正，球会被判成继续往左飞，落点就落到墙的镜像位置：本来该往右接的球会被算成该往左接。",
             ha="center", va="center", fontsize=FS, color="#a93226")
    fig.text(0.5, 0.058,
             "三个画面只画了第 0–3 列（左边四列放大）；三帧由真实 act('n') 逐帧推进得到，不是手绘示意",
             ha="center", va="center", fontsize=FS_SMALL - 1.0, color="#8c7b6b")
    return save_png(fig, FIG_WALL)


# ===================== 图 3-3：预测落点（解释「落点读数」）=====================
def fig_landing():
    start = (1, 6, 3)                      # 球现在第 1 列 / 第 6 行 / 方向左下（贴着左墙那一侧）
    paddle_col = 0

    # 落点用「不可能接到球」的挡板位（pos=-1）跑真实 act('n')，一直落到第 9 行
    probe = fresh_env()
    set_state(probe, ball_x=start[0], ball_y=start[1], ball_dir=start[2], pos=-1,
              last=(start[0] + 1, start[1] - 1))
    path = [(probe.ball_x, probe.ball_y)]
    bounces = 0
    for _ in range(40):
        prev_dir = probe.ball_dir
        probe.act(0)
        if probe.ball_dir != prev_dir:
            bounces += 1
        path.append((probe.ball_x, probe.ball_y))
        if probe.terminal:
            break
    if not probe.terminal:
        raise SystemExit("落点图：球没有在 40 帧内落到第 9 行，状态构造有问题")
    landing_col = path[-1][0]
    frames = len(path) - 1                 # 还要飞几帧（含撞墙折返）

    env = fresh_env()
    set_state(env, ball_x=start[0], ball_y=start[1], ball_dir=start[2], pos=paddle_col,
              last=(start[0] + 1, start[1] - 1))

    fig = plt.figure(figsize=(7.8, 6.4))
    ax = fig.add_axes([0.09, 0.235, 0.52, 0.62])
    draw_board(ax, env.state())

    # 真实飞行轨迹（逐帧折线，到落点为止）
    xs = [p[0] for p in path]
    ys = [p[1] for p in path]
    ax.plot(xs, ys, color="#1b6b3a", lw=1.6, ls="--", marker="o", ms=3.4,
            mfc="white", mec="#1b6b3a", zorder=6)
    ax.add_patch(Circle((landing_col, 9.0), 0.44, facecolor="none",
                        edgecolor="#1b6b3a", lw=1.8, zorder=7))
    ax.add_patch(Rectangle((landing_col - 0.44, 8.56), 0.88, 0.88, fill=False,
                           lw=1.2, ls=":", edgecolor="#1b6b3a", zorder=7))
    ax.add_patch(Rectangle((paddle_col - 0.44, 8.56), 0.88, 0.88, fill=False,
                           lw=1.2, ls=":", edgecolor="#a93226", zorder=7))

    # 右侧标注
    ax.annotate("球现在在第 %d 列" % start[0], xy=(start[0] + 0.42, start[1]),
                xytext=(10.4, 5.0), fontsize=FS_SMALL, color="#1b1b1b",
                va="center", ha="left", annotation_clip=False,
                arrowprops=dict(arrowstyle="->", color="#1b1b1b", lw=0.9))
    ax.annotate("还要飞 %d 帧\n（含撞左墙折返 %d 次）" % (frames, bounces),
                xy=(9.0, 6.3), xytext=(10.4, 6.6), fontsize=FS_SMALL,
                color="#a93226", va="center", ha="left", annotation_clip=False,
                arrowprops=dict(arrowstyle="->", color="#a93226", lw=0.9))
    ax.annotate("落点：第 %d 列" % landing_col, xy=(landing_col + 0.5, 9.0),
                xytext=(10.4, 9.0), fontsize=FS_SMALL, color="#1b6b3a",
                va="center", ha="left", annotation_clip=False,
                arrowprops=dict(arrowstyle="->", color="#1b6b3a", lw=0.9))
    ax.annotate("挡板在第 %d 列\n差 %d 列，该往%s挪"
                % (paddle_col, abs(landing_col - paddle_col),
                   "左" if landing_col < paddle_col else "右"),
                xy=(paddle_col - 0.5, 9.0), xytext=(10.4, 8.0), fontsize=FS_SMALL,
                color="#a93226", va="center", ha="left", annotation_clip=False,
                arrowprops=dict(arrowstyle="->", color="#a93226", lw=0.9))

    un_fold = start[0] - frames
    un_fold_clamped = max(0, min(9, un_fold))
    fig.text(0.5, 0.175,
             "落点读数 = 球现在第几列 + 球还要飞几帧（撞墙要先折返）：第 %d 列 → 飞 %d 帧（折返 %d 次）→ 第 %d 列"
             % (start[0], frames, bounces, landing_col),
             ha="center", va="center", fontsize=FS + 0.5, color="#1b6b3a")
    fig.text(0.5, 0.125,
             "不折返就会算到第 %d 列（夹回第 %d 列），与真实第 %d 列差 %d 列——挡板以为不用动，球就从旁边漏掉。"
             % (un_fold, un_fold_clamped, landing_col, abs(un_fold_clamped - landing_col)),
             ha="center", va="center", fontsize=FS, color="#a93226")
    fig.text(0.5, 0.075,
             "挡板要挪几列，比的就是「落点读数」与「挡板当前列」这两个数。",
             ha="center", va="center", fontsize=FS_SMALL, color="#3f3335")
    fig.text(0.5, 0.030,
             "轨迹与落点由真实 act('n') 逐帧推进得到（env/minatar_breakout.py）",
             ha="center", va="center", fontsize=FS_SMALL - 1.0, color="#8c7b6b")
    return save_png(fig, FIG_LANDING)


# ===================== 图 3-4：死区与决策裕度 =====================
def fig_deadzone():
    paddle_col = 0.0
    true_landing = 1.0
    read_err = 0.36
    readout = true_landing - read_err          # 读数被拉低 0.36 列 → 0.64
    dead_half = 0.75

    fig = plt.figure(figsize=(9.6, 5.6))
    ax = fig.add_axes([0.06, 0.28, 0.90, 0.58])
    ax.set_xlim(-1.0, 9.6)
    ax.set_ylim(-2.2, 2.95)

    # 0–9 列的一维示意条
    for c in range(10):
        ax.add_patch(Rectangle((c - 0.5, -0.42), 1.0, 0.84,
                               facecolor="#f7f2ea", edgecolor="#d8cbb8", lw=0.9, zorder=1))
        ax.text(c, -0.72, str(c), ha="center", va="center", fontsize=FS, color="#5c5148")

    # 死区带：挡板列 ±0.75 列
    ax.add_patch(Rectangle((paddle_col - dead_half, -0.42), 2 * dead_half, 0.84,
                           facecolor="#f1c40f", alpha=0.42, edgecolor="#b7950b",
                           lw=1.0, ls="--", zorder=2))
    # 挡板列
    ax.add_patch(Rectangle((paddle_col - 0.42, -0.42), 0.84, 0.84,
                           facecolor=C_PADDLE, edgecolor="#7b241c", lw=1.0, zorder=3))
    ax.text(paddle_col, 0.0, "挡板", ha="center", va="center", fontsize=FS_SMALL,
            color="white", zorder=4)

    # 真实落点（黑实线）与落点读数（橙虚线）
    ax.plot([true_landing, true_landing], [0.45, 1.55], color="#1b1b1b", lw=1.8, zorder=6)
    ax.plot([readout, readout], [0.45, 1.15], color="#e67e22", lw=1.8, ls="-", zorder=6)
    ax.annotate("真实落点：第 %d 列" % int(round(true_landing)), xy=(true_landing, 1.55),
                xytext=(true_landing + 0.22, 1.62),
                fontsize=FS_SMALL, color="#1b1b1b", ha="left", va="center",
                annotation_clip=False)
    ax.annotate("落点读数：第 %.2f 列" % readout, xy=(readout, 1.12),
                xytext=(readout - 0.18, 1.34),
                fontsize=FS_SMALL, color="#d35400", ha="right", va="center",
                annotation_clip=False)
    # 读数偏差 0.36 列
    ax.annotate("", xy=(true_landing, 0.62), xytext=(readout, 0.62),
                arrowprops=dict(arrowstyle="<|-|>", color="#e67e22", lw=1.3,
                                mutation_scale=11))
    ax.text(readout + 0.10, 0.95, "读数偏 0.36 列", ha="left", va="center",
            fontsize=FS_SMALL, color="#d35400")
    # 差 1 列该挪一步
    ax.annotate("", xy=(true_landing, 2.62), xytext=(paddle_col, 2.62),
                arrowprops=dict(arrowstyle="<|-|>", color="#1b6b3a", lw=1.3,
                                mutation_scale=11))
    ax.text((true_landing + paddle_col) / 2.0 + 0.14, 2.74, "差 1 列：挡板该挪一步",
            ha="left", va="bottom", fontsize=FS_SMALL, color="#1b6b3a")
    # 死区半宽标注（条下方括号）
    ax.annotate("", xy=(paddle_col, -1.02), xytext=(paddle_col + dead_half, -1.02),
                arrowprops=dict(arrowstyle="<|-|>", color="#b7950b", lw=1.1,
                                mutation_scale=10))
    ax.text(paddle_col + dead_half / 2.0, -1.12,
            "死区半宽 0.75 列\n（误差小于它就不动）", ha="center", va="top",
            fontsize=FS_SMALL - 0.5, color="#8a6d0b")

    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    fig.text(0.5, 0.235,
             "挡板到真实落点差 1 列，读数又偏了 0.36 列：1 − 0.36 = 0.64 列 < 死区半宽 0.75 列",
             ha="center", va="center", fontsize=FS + 0.5, color="#a93226")
    fig.text(0.5, 0.185,
             "所以读数 %.2f 落在死区里，挡板判定「不值得动」——本该挪的那 1 列被死区吃掉，球落在第 %d 列，掉球。"
             % (readout, int(round(true_landing))),
             ha="center", va="center", fontsize=FS, color="#3f3335")
    fig.text(0.5, 0.118,
             "决策裕度：挡板已经站到接球列之后还剩下的容错余量。它一旦比 10% 的重复动作能挪动的那一下还薄，",
             ha="center", va="center", fontsize=FS, color="#3f3335")
    fig.text(0.5, 0.068,
             "球就会被那 10% 的随机重复动作挤出接球范围——所以「站到位」不等于「接得住」。",
             ha="center", va="center", fontsize=FS, color="#3f3335")
    fig.text(0.5, 0.022,
             "横轴 = 列号 0–9（与 10×10 画面同列号）；死区半宽 0.75 列取自日志原文",
             ha="center", va="center", fontsize=FS_SMALL - 1.0, color="#8c7b6b")
    return save_png(fig, FIG_DEADZONE)


def main():
    if not os.path.isdir(OUT_DIR):
        raise SystemExit("缺 figs 目录: " + OUT_DIR)
    print("环境代码（只读）:", ENV_PATH)
    print("输出目录:", OUT_DIR)
    results = [
        ("fig_minatar_grid.png", fig_grid()),
        ("fig_minatar_wall.png", fig_wall()),
        ("fig_minatar_landing.png", fig_landing()),
        ("fig_minatar_deadzone.png", fig_deadzone()),
    ]
    for name, md5 in results:
        path = os.path.join(OUT_DIR, name)
        print("  %-26s %8d bytes  md5=%s" % (name, os.path.getsize(path), md5))
    print("四张讲解图已生成（%d 张）" % len(results))


if __name__ == "__main__":
    main()
