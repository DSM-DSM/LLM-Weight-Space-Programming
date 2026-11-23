# -*- coding: utf-8 -*-
"""画第 3 章那张「50 轮前向轨迹」折线图（figs/fig_w128b_50rounds.png）。

2026-11-24 第二轮改动：主角从 w32b（600→32→32→6，20,486 参数）换成 w128b
（600→128→128→6，94,214 参数）。换主角的唯一理由是「同配置对照」：
results/baseline/ppo_600_wide.json 里只有 width=128 这条与 w128b 严格同配置
（同结构、同参数量 94,214、1 亿步、3 个训练 seed 取最优、1,000 局评测 20.120），
所以图上那条蓝色水平虚线才是一条真参照线，而不是「差不多配置」的对照。
旧图 figs/fig_w32b_50rounds.png 保留不删（归档），页面不再引用。

数据只读：results/weights/w128b_rounds.json（50 条，每轮含 round / title /
score_mean / delta_vs_before / noise_band）；参照线读 results/baseline/ppo_600_wide.json
的 width=128 条目顶层 eval_mean。横轴 = 前向轮次（0–49），纵轴 = 该轮 200 局平均分。

标注规则（不是人工挑的，脚本自己按数据判）：
  1) 大幅轮（判据 A）：|delta_vs_before| 同时大于「本轮与前一轮噪声带中较大者的
     NOISE_K 倍」与 DELTA_FLOOR 分。w128b 的分数是 11.94 一路跳到 325.94 的量级，
     200 局读数在满分档自带 ±36~±40 的带，所以倍数取 3.0（w32b 那版是 1.25，
     因为它全程在 100 分以内、带宽只有几分）。
  2) 消融轮（判据 B）：标题以「对照消融」或「容量对照」开头的轮次——这是设计出来的
     实验，不是一次改动。判据 B 保证三处同容量消融（相位例外 / 方向墙修正 /
     上升相四族）都在图上，其中「关方向墙修正」按判据 A 差一点不够格（Δ55.21 对
     3.0×19.63 = 58.9），正是靠判据 B 才没被漏掉。
  3) 末段平台（判据 C）：标题以「候选 A」开头的 10 次重复读数——它们不是改动，
     只画一条灰虚线标出平台均值，不占上面的标注名额。
  4) 判据 A 与 B 命中的轮次必须都在 LABELS 里有名字（≤12 字），少一条 raise；
     LABELS 里有、判据却没命中的，也 raise，防止数据变了图却不跟着变。
  5) 画完做几何自检：所有标注文字框两两不重叠、也不压到蓝色 PPO 线，
     不满足就 raise（改坐标重跑），避免肉眼看不出来的标注重叠。

可复现：固定字体、固定 dpi、savefig 的 metadata 写死（Software 与 Creation Time），
同一份数据重跑 md5 不变。路径全部基于 __file__ 解析，不依赖运行时 cwd。

用法：python code/make_fig_line_chart.py
输出：figs/fig_w128b_50rounds.png（12×5 英寸，dpi 150）
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")          # 无显示环境也能出图；必须在 pyplot 之前设置
import matplotlib.pyplot as plt
from matplotlib.text import Text

# 全中文：微软雅黑优先，缺字回退黑体；负号用 ASCII，避免方框
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ===================== 路径（一律基于 __file__，不依赖 cwd） =====================
HERE = Path(__file__).resolve().parent                      # breakout-minatar/code
PROJ = HERE.parent                                          # breakout-minatar
JSON_PATH = PROJ / "results" / "weights" / "w128b_rounds.json"    # 50 轮台账（只读）
PPO_PATH = PROJ / "results" / "baseline" / "ppo_600_wide.json"    # 同配置 PPO 参照（只读）
OUT_PATH = PROJ / "figs" / "fig_w128b_50rounds.png"               # 输出图

# ===================== 标注口径（见模块 docstring 的 1)-5)） =====================
NOISE_K = 3.0                 # 判据 A：|delta| 至少是两轮噪声带较大者的 3 倍
DELTA_FLOOR = 40.0            # 且绝对变化不少于 40 分
ABLATION_PREFIX = ("对照消融", "容量对照")   # 判据 B
PLATEAU_PREFIX = "候选 A"                    # 判据 C
PLATEAU_SPAN = (36, 49)       # 灰虚线横跨的轮次范围（含端点）

# 命中判据 A 或 B 的轮次 → 标注名（从该轮 title 提炼，每条 ≤ 12 字）
LABELS = {
    1: "硬合取上线",         # 「硬化合取（K_c 6 / K_off 150）+ 上升阶梯加密…」
    2: "瞄准领先崩掉",       # 「瞄准领先 0.25 列（补偿 sticky 0.1 的动作重复）」
    3: "撤回，回到定版",     # 「撤回瞄准领先（lead 0.25→0），定版配置的重复读数」
    5: "死区放宽对照",       # 「死区放宽到 0.875 列作反向对照（dz 1.75）」
    9: "消融：关相位例外",   # 「对照消融：关掉相位例外（退回 w128 的相位单元）」
    10: "消融：关方向墙修正",  # 「对照消融：关掉方向墙修正」
    11: "回定版配置复读",    # 「定版配置的第 3 次独立读数（dz 1.5）」
    25: "消融：关上升相四族",  # 「容量对照：整块关掉上升相四族（48 单元读数归零）」
    26: "阶梯改回 8 阈值",   # 「上升阶梯改回 8 阈值 × 1.2 列（覆盖 0.5~8.9）」
    29: "相位幅度收一档",    # 「相位例外幅度收一档（ph_c 15→12）」
    32: "死区收到 0.55 列",  # 「死区 0.55 列（dz 1.1）」
    33: "瞄准滞后对照",      # 「瞄准滞后半列（lead −0.25）作方向对照」
    34: "挡板斜率 4→5",      # 「挡板累积斜率 4→5」
}

# 标注位置（文本锚点）：轮次 → (x, y, ha, va)。位置手写，相邻标注上下错开；
# 画完由 check_annotations() 复核不重叠、不压参照线，改坐标后必须重跑。
TEXT_POS = {
    1: (2.0, 445.0, "left", "center"),
    2: (2.0, -18.0, "left", "center"),
    3: (3.0, 405.0, "left", "center"),
    5: (9.0, 130.0, "left", "center"),
    9: (8.4, 92.0, "right", "center"),
    10: (9.5, 45.0, "left", "center"),
    11: (12.2, 258.0, "left", "center"),
    25: (23.6, -18.0, "right", "center"),
    26: (25.5, 405.0, "right", "center"),
    29: (30.2, -18.0, "left", "center"),
    32: (29.0, 445.0, "left", "center"),
    33: (33.4, 120.0, "left", "center"),
    34: (35.0, 405.0, "left", "center"),
}


def is_big_move(rows, i):
    """判据 A：这一轮的变化明显越过两轮噪声带中较大者的 NOISE_K 倍。"""
    row = rows[i]
    d = row.get("delta_vs_before")
    if i == 0 or d is None:
        return False           # 第 0 轮没有「vs 前一轮」，不参与
    nb = max(float(row["noise_band"]), float(rows[i - 1]["noise_band"]))
    return abs(float(d)) > NOISE_K * nb and abs(float(d)) > DELTA_FLOOR


def is_ablation(row):
    """判据 B：设计出来的消融轮（标题前缀）。"""
    return str(row.get("title", "")).startswith(ABLATION_PREFIX)


def check_annotations(fig, ax, texts, ppo_y):
    """几何自检：标注文字框两两不重叠，也不压到蓝色 PPO 参照线。

    返回每条标注的数据坐标框，供主流程在自述里打印（便于人工复核摆放）。
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # 注意：Annotation.get_window_extent() 会把引线一起算进去，量出来的框
    # 是从锚点到文字的整块区域；这里只要文字框本身，所以显式调 Text 的实现。
    boxes = [(t.get_text(), Text.get_window_extent(t, renderer)) for t in texts]
    inv = ax.transData.inverted()
    layout = []
    for name, bb in boxes:
        (x0, y0) = inv.transform((bb.x0, bb.y0))
        (x1, y1) = inv.transform((bb.x1, bb.y1))
        layout.append("%s → x[%.1f, %.1f] y[%.1f, %.1f]" % (name, x0, x1, y0, y1))
    bad = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                bad.append("文字框重叠：「%s」×「%s」" % (boxes[i][0], boxes[j][0]))
    ppo_pix = ax.transData.transform((0.0, ppo_y))[1]
    for name, bb in boxes:
        if bb.y0 <= ppo_pix <= bb.y1:
            bad.append("文字框压住 PPO 参照线：「%s」" % name)
    if bad:
        raise SystemExit("标注几何自检未通过，请调整 TEXT_POS 后重跑：\n  " + "\n  ".join(bad))
    return layout


def main():
    with io.open(JSON_PATH, encoding="utf-8") as fh:
        rows = json.load(fh)
    rows = sorted(rows, key=lambda r: r["round"])
    if [r["round"] for r in rows] != list(range(len(rows))):
        raise SystemExit("w128b_rounds.json 的 round 不是 0..N 连续整数，拒绝作图")
    n_round = len(rows)

    with io.open(PPO_PATH, encoding="utf-8") as fh:
        ppo_rows = json.load(fh)
    ppo128 = [r for r in ppo_rows if int(r.get("width", -1)) == 128]
    if len(ppo128) != 1:
        raise SystemExit("ppo_600_wide.json 里 width=128 的条目不是恰好 1 条")
    ppo_y = float(ppo128[0]["eval_mean"])
    if int(ppo128[0].get("params", -1)) != 94214:
        raise SystemExit("PPO width=128 的参数量不是 94,214，「同配置」前提不成立")

    xs = [r["round"] for r in rows]
    ys = [r["score_mean"] for r in rows]

    # ---- 判据 A / B 挑出该标注的轮次，并与 LABELS 对齐 ----
    big = [rows[i]["round"] for i in range(n_round) if is_big_move(rows, i)]
    abl = [r["round"] for r in rows if is_ablation(r)]
    need = sorted(set(big) | set(abl))
    missing = [rd for rd in need if rd not in LABELS]
    if missing:
        raise SystemExit("判据新命中了没有标注名的轮次 %s，"
                         "请先在 LABELS 里补一条 ≤12 字的名字" % missing)
    extra = [rd for rd in LABELS if rd not in need]
    if extra:
        raise SystemExit("LABELS 里的轮次 %s 已不再被判据命中，请核对数据或删掉该条" % extra)
    for rd in need:
        if len(LABELS[rd]) > 12:
            raise SystemExit("第 %d 轮的标注名超过 12 字：%s" % (rd, LABELS[rd]))

    # ---- 判据 C：末段候选 A 的重复读数平台 ----
    cand = [r for r in rows if str(r.get("title", "")).startswith(PLATEAU_PREFIX)]
    if len(cand) != 10:
        raise SystemExit("候选 A 的重复读数应为 10 条，实际 %d 条" % len(cand))
    plateau = sum(float(r["score_mean"]) for r in cand) / len(cand)
    p_lo = min(float(r["score_mean"]) for r in cand)
    p_hi = max(float(r["score_mean"]) for r in cand)

    # ---- 画 ----
    fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
    ax.plot(xs, ys, color="#971f30", lw=1.6, marker="o", ms=3.4,
            mfc="#971f30", mec="white", mew=0.6, zorder=3,
            label="每轮 200 局平均分")
    # 消融轮用实心三角另标一次：这三轮是设计出来的实验，不是一次普通改动
    ax.plot(abl, [rows[rd]["score_mean"] for rd in abl], ls="none", marker="v",
            ms=6.5, mfc="#3f3335", mec="white", mew=0.8, zorder=4,
            label="对照消融轮（关掉一项构造看掉多少）")

    # 同配置 PPO：蓝色水平虚线 + 线旁标注
    ax.axhline(ppo_y, color="#1f77b4", lw=1.3, ls=(0, (6, 3)), zorder=2,
               label="同配置 PPO 1 亿步（600→128→128→6，1,000 局）：%.2f" % ppo_y)
    ax.text(n_round - 1.4, ppo_y + 14.0, "同配置 PPO 1 亿步：%.2f" % ppo_y,
            ha="right", va="bottom", fontsize=9.0, color="#1f77b4", zorder=5)

    # 末段候选 A 平台：一条灰虚线横跨末段，标出「这里不再改结构，只是重复读数」
    ax.plot([PLATEAU_SPAN[0] - 0.5, PLATEAU_SPAN[1] + 0.5], [plateau, plateau],
            color="#6b5a5d", lw=0.9, ls=(0, (4, 3)), zorder=2,
            label="末段候选 A 的 %d 次重复读数均值 %.1f" % (len(cand), plateau))

    # 关键轮标注：带细引线，位置见 TEXT_POS
    by_round = {r["round"]: r for r in rows}
    texts = []
    for rd in need:
        tx, ty, ha, va = TEXT_POS[rd]
        texts.append(ax.annotate(
            "%d 轮 %s" % (rd, LABELS[rd]),
            xy=(rd, by_round[rd]["score_mean"]), xytext=(tx, ty),
            ha=ha, va=va, fontsize=8.6, color="#4a3d40",
            arrowprops=dict(arrowstyle="-", lw=0.6, color="#9a8a8d",
                            shrinkA=2, shrinkB=3),
            zorder=4,
        ))
    texts.append(ax.text(PLATEAU_SPAN[1] + 0.4, plateau - 16.0,
                         "末段 %d 次重复读数" % len(cand),
                         ha="right", va="top", fontsize=9.0,
                         color="#4a3d40", zorder=4))

    ax.set_xlabel("前向轮次（第 0 轮 = 补全版初建，第 49 轮 = 定案）", fontsize=10.5)
    ax.set_ylabel("该轮 200 局平均得分", fontsize=10.5)
    ax.set_title("w128b（600→128→128→6，94,214 参数）50 轮前向的得分轨迹",
                 fontsize=12, pad=10)
    ax.set_xlim(-1.2, PLATEAU_SPAN[1] + 1.6)
    ax.set_ylim(-40, 460)
    ax.set_xticks(list(range(0, 50, 5)) + [49])
    ax.set_yticks(list(range(0, 401, 50)))
    ax.grid(True, which="major", axis="both", ls=":", lw=0.6, color="#c9b8bb", alpha=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    # 不画图例：两条虚线的含义都写在线上（蓝色 PPO 数值、灰色末段平台读数），
    # 红折线与黑三角由图注说明。w128b 这条曲线本身占满了画布，图例放哪儿都会压标注。
    fig.tight_layout()

    layout = check_annotations(fig, ax, texts, ppo_y)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # metadata 写死：不写死的话 matplotlib 会把版本号与创建时间写进 PNG，md5 每次不同
    fig.savefig(OUT_PATH, dpi=150,
                metadata={"Software": "", "Creation Time": "2026-11-24"})
    plt.close(fig)

    # ---- 自述：便于每次重跑后核对标注与数值 ----
    print("written:", OUT_PATH)
    print("读数范围：第 0 轮 %.3f → 第 %d 轮 %.3f（最小 %.3f / 最大 %.3f）"
          % (ys[0], xs[-1], ys[-1], min(ys), max(ys)))
    print("判据 A（|Δ| > %.1f×两轮较大噪声带 且 |Δ| > %.0f 分）命中 %d 轮：%s"
          % (NOISE_K, DELTA_FLOOR, len(big), "、".join(str(rd) for rd in big)))
    print("判据 B（标题以 %s 开头）命中 %d 轮：%s"
          % ("/".join(ABLATION_PREFIX), len(abl), "、".join(str(rd) for rd in abl)))
    for rd in need:
        row = by_round[rd]
        d = row.get("delta_vs_before")
        nb = max(float(row["noise_band"]), float(rows[rd - 1]["noise_band"]))
        print("  第 %2d 轮 读数 %7.3f  Δ %+8.3f  两轮较大带 %6.3f（%.2f 倍）"
              "  → 标注「%s」  ← 原 title：%s"
              % (rd, row["score_mean"], d, nb, abs(d) / nb, LABELS[rd], row["title"]))
    print("判据 C（末段候选 A 的 %d 次重复读数）：均值 %.4f，端点 %.3f ~ %.3f"
          % (len(cand), plateau, p_lo, p_hi))
    print("同配置 PPO（600→128→128→6、94,214 参数、1 亿步、3 seed 取最优）"
          "1,000 局均值：%.3f" % ppo_y)
    print("几何自检：%d 条标注两两不重叠、且都不压 PPO 参照线；摆放如下（数据坐标）"
          % len(texts))
    for line in layout:
        print("  " + line)


if __name__ == "__main__":
    main()
