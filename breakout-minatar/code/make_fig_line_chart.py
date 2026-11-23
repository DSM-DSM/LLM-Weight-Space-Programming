# -*- coding: utf-8 -*-
"""画第 3 章那张「50 轮前向轨迹」折线图（figs/fig_w32b_50rounds.png）。

数据只读：results/w32b_rounds.json（50 条，每轮含 round / title / score_mean /
delta_vs_before / noise_band）。横轴 = 前向轮次（0–49），纵轴 = 该轮 200 局平均分。

标注规则（不是人工挑的，脚本自己按数据判）：
  1) 自动判据：|delta_vs_before| > 1.25 × noise_band，且 |delta| > 15 分
     ——「这一轮的变化明显越过本轮的噪声带」才算一次实质改动；
  2) 同权重重复读数、消融后的恢复读数（标题里带「同权重 / 重复读数 / 恢复 /
     回到 / 定案配置」）不算新改动，即使越带也不单独标注，避免一张图上十几条字；
  3) 命中 1) 且未命中 2) 的轮次必须都在 LABELS 里有名字（名字从该轮 title 提炼、
     不超过 12 字）；少一条就 raise，防止以后数据变了图却不跟着变；
  4) 末段（第 34–49 轮，标题全是「定案配置第 k 次重复读数」）另起一条虚线标出平台，
     不占 12 字的修改名。

标注位置一律手写坐标（相邻标注上下错开），位置写错会肉眼看得见——脚本末尾把每条
标注的文字框与折线的交点报出来，供复核。

可复现：固定字体、固定 dpi、savefig 的 metadata 写死（Software 与 Creation Time），
同一份数据重跑 md5 不变。路径全部基于 __file__ 解析，不依赖运行时 cwd。

用法：python code/make_fig_line_chart.py
输出：figs/fig_w32b_50rounds.png（约 12×5 英寸，dpi 150）
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")          # 无显示环境也能出图；必须在 pyplot 之前设置
import matplotlib.pyplot as plt

# 全中文：微软雅黑优先，缺字回退黑体；负号用 ASCII，避免方框
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ===================== 路径（一律基于 __file__，不依赖 cwd） =====================
HERE = Path(__file__).resolve().parent            # breakout-minatar/code
PROJ = HERE.parent                                # breakout-minatar
JSON_PATH = PROJ / "results" / "w32b_rounds.json"  # 50 轮台账（只读）
OUT_PATH = PROJ / "figs" / "fig_w32b_50rounds.png"  # 输出图

# ===================== 标注口径（见模块 docstring 的 1)-4)） =====================
NOISE_K = 1.25          # |delta| 至少是本轮噪声带的 1.25 倍才算越带
DELTA_FLOOR = 15.0      # 且绝对变化不少于 15 分（低于这个数的越带只是小抖动）
NOT_NEW_KEYWORDS = ("同权重", "重复读数", "恢复", "回到", "定案配置")
PLATEAU_ROUNDS = (34, 49)   # 末段重复读数平台的范围（含端点）

# 命中自动判据的轮次 → 标注名（从该轮 title 提炼，每条 ≤ 12 字）
# 这里同时留着原 title 的关键词，便于核对「名字确实来自该轮改动」。
LABELS = {
    1: "四情形分段上线",    # 「四情形符号族整体上线：下降相四情形 + 上升相四情形」
    8: "压死区+判向力度",   # 「读出行增益 C 6 → 10（判方向更硬）」，前一轮是抬死区
    11: "瞄准点挪到最底行",  # 「下降相瞄准点挪到第 9 行到达列：t_off 0 → +1」
    16: "上升相提前量归零",  # 「把上升相提前量归零：t_up 6 → 0」
    17: "提前 2 帧，跃迁",   # 「上升相提前量 t_up 0 → 2」
    18: "消融：关折返族",    # 「消融：去掉折返族（use_fold=False）」
    21: "消融：关撞墙修正",  # 「消融：去掉贴墙停留帧的方向修正（use_wall=False）」
    27: "消融：关上升相分段",  # 「消融：去掉上升相四情形（use_asc=False）」
}

# 标注位置（文本锚点）：轮次 → (x, y, ha, va)。位置手写，相邻标注上下错开。
TEXT_POS = {
    1: (1.6, 30.0, "left", "top"),
    8: (7.3, 50.0, "right", "center"),
    11: (11.6, 20.0, "left", "center"),
    16: (13.5, 100.0, "right", "center"),
    17: (17.3, 129.0, "left", "center"),
    18: (17.5, 48.0, "right", "center"),
    21: (20.4, 34.0, "right", "center"),
    27: (26.4, 8.5, "right", "center"),
}


def is_big_move(row):
    """这一轮的变化是否明显越过本轮噪声带（自动判据 1)）。"""
    d, nb = row.get("delta_vs_before"), row.get("noise_band")
    if d is None or not nb:
        return False           # 第 0 轮没有「vs 前一轮」，不参与
    return abs(d) > NOISE_K * nb and abs(d) > DELTA_FLOOR


def is_new_change(row):
    """是不是一次新改动（而不是同权重重复读数或消融后的恢复读数，判据 2)）。"""
    return not any(kw in row.get("title", "") for kw in NOT_NEW_KEYWORDS)


def main():
    with io.open(JSON_PATH, encoding="utf-8") as fh:
        rows = json.load(fh)
    rows = sorted(rows, key=lambda r: r["round"])
    if [r["round"] for r in rows] != list(range(len(rows))):
        raise SystemExit("w32b_rounds.json 的 round 不是 0..N 连续整数，拒绝作图")

    xs = [r["round"] for r in rows]
    ys = [r["score_mean"] for r in rows]

    # ---- 用自动判据挑出该标注的轮次，并与 LABELS 对齐 ----
    auto = [r["round"] for r in rows if is_big_move(r) and is_new_change(r)]
    missing = [rd for rd in auto if rd not in LABELS]
    if missing:
        raise SystemExit("自动判据新命中了没有标注名的轮次 %s，"
                         "请先在 LABELS 里补一条 ≤12 字的名字" % missing)
    extra = [rd for rd in LABELS if rd not in auto]
    if extra:
        raise SystemExit("LABELS 里的轮次 %s 已不再通过自动判据，请核对数据或删掉该条" % extra)
    for rd in auto:
        if len(LABELS[rd]) > 12:
            raise SystemExit("第 %d 轮的标注名超过 12 字：%s" % (rd, LABELS[rd]))

    # ---- 末段平台 ----
    tail = [r["score_mean"] for r in rows
            if PLATEAU_ROUNDS[0] <= r["round"] <= PLATEAU_ROUNDS[1]]
    if not tail:
        raise SystemExit("末段重复读数平台取不到读数，检查 PLATEAU_ROUNDS")
    plateau_mean = sum(tail) / len(tail)

    # ---- 画 ----
    fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
    ax.plot(xs, ys, color="#971f30", lw=1.6, marker="o", ms=3.4,
            mfc="#971f30", mec="white", mew=0.6, zorder=3,
            label="每轮 200 局平均分")

    # 末段平台：一条虚线横跨末段，标出「这里不再改权重，只是重复读数」
    ax.plot([PLATEAU_ROUNDS[0] - 0.5, PLATEAU_ROUNDS[1] + 0.5],
            [plateau_mean, plateau_mean], color="#6b5a5d", lw=0.9,
            ls=(0, (4, 3)), zorder=2, label="末段 %d 次重复读数的均值 %.1f"
            % (len(tail), plateau_mean))

    # 关键轮标注：带细引线，位置见 TEXT_POS
    by_round = {r["round"]: r for r in rows}
    for rd in auto:
        row = by_round[rd]
        tx, ty, ha, va = TEXT_POS[rd]
        ax.annotate(
            "%d 轮 %s" % (rd, LABELS[rd]),
            xy=(rd, row["score_mean"]), xytext=(tx, ty),
            ha=ha, va=va, fontsize=9.2, color="#4a3d40",
            arrowprops=dict(arrowstyle="-", lw=0.6, color="#9a8a8d",
                            shrinkA=2, shrinkB=3),
            zorder=4,
        )

    # 末段平台文字的落点：右上方空白区
    ax.text(PLATEAU_ROUNDS[1] + 0.6, 145.0,
            "末段 %d 次重复读数" % len(tail),
            ha="right", va="center", fontsize=9.2, color="#4a3d40", zorder=4)

    ax.set_xlabel("前向轮次（第 0 轮 = 初始权重，第 49 轮 = 定案）", fontsize=10.5)
    ax.set_ylabel("该轮 200 局平均得分", fontsize=10.5)
    ax.set_title("w32b（600→32→32→6，20,486 参数）50 轮前向的得分轨迹",
                 fontsize=12, pad=10)
    ax.set_xlim(-1.2, PLATEAU_ROUNDS[1] + 1.6)
    ax.set_ylim(-6, 152)
    ax.set_xticks(list(range(0, 50, 5)) + [49])
    ax.grid(True, which="major", axis="both", ls=":", lw=0.6, color="#c9b8bb", alpha=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    fig.tight_layout()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # metadata 写死：不写死的话 matplotlib 会把版本号与创建时间写进 PNG，md5 每次不同
    fig.savefig(OUT_PATH, dpi=150,
                metadata={"Software": "", "Creation Time": "2026-11-24"})
    plt.close(fig)

    # ---- 自述：便于每次重跑后核对标注与数值 ----
    print("written:", OUT_PATH)
    print("读数范围：第 0 轮 %.3f → 第 %d 轮 %.3f（最小 %.3f / 最大 %.3f）"
          % (ys[0], xs[-1], ys[-1], min(ys), max(ys)))
    print("自动判据（|delta| > %.2f×noise 且 |delta| > %.0f 分，排除重复/恢复读数）"
          "命中 %d 轮：%s"
          % (NOISE_K, DELTA_FLOOR, len(auto), "、".join(str(rd) for rd in auto)))
    for rd in auto:
        row = by_round[rd]
        print("  第 %2d 轮 |Δ|=%6.2f 噪声带 %6.3f（%.2f 倍）→ 标注「%s」  ← 原 title：%s"
              % (rd, abs(row["delta_vs_before"]), row["noise_band"],
                 abs(row["delta_vs_before"]) / row["noise_band"],
                 LABELS[rd], row["title"]))
    skipped = [r["round"] for r in rows
               if is_big_move(r) and not is_new_change(r)]
    print("越带但未标注（同权重重复读数或恢复读数）%d 轮：%s"
          % (len(skipped), "、".join(str(rd) for rd in skipped)))
    print("末段平台（第 %d–%d 轮，%d 次 200 局重复读数）：均值 %.4f"
          % (PLATEAU_ROUNDS[0], PLATEAU_ROUNDS[1], len(tail), plateau_mean))


if __name__ == "__main__":
    main()
