"""画"样本数 × 步数"二维阈值地图：全量微调相对零样本的 MSE 变化。

这个脚本干什么
--------------
读 `results/threshold/scan.csv`（由 `run_threshold_scan.py` 扫出来的网格：每个
(样本数, 步数) 组合跑了多个种子），把同一格的多个种子取平均，画成一张热力图：
颜色与格子里的数字都是**相对零样本的百分比变化**，正数表示比"完全不适配"还差（遗忘），
负数表示比不适配更好（真学到了东西）。图上还叠加 "步/样本 = 常数" 的虚线等值线，
因为真正决定会不会崩的是这个比值，而不是步数或样本数单独的大小。

数据口径
--------
CSV 列：`samples, steps, steps_per_sample, seed, mse, ssim`。
需要留意两点：
- 扫描网格不是全的（只跑了部分组合），缺的格子留作空白、**不填 0**；
- 同格多行（不同 seed）取算术平均，所以图上没有误差棒——这张图表达的是"曲面形状"，
  种子间的方差在 `results/threshold/` 的原始 CSV 里，正文按需单独引用。

输入
----
- `--csv`（默认 `results/threshold/scan.csv`）；
- `--out`（默认 `report/figs/threshold.png`）。

输出
----
- 一张带色条的热力图（PNG，180 dpi）；
- stdout 打印输出路径。

什么时候用
----------
报告/slides 需要"阈值边界"这张图时。换了扫描网格（比如把样本数扩到 128、或加噪声档位）之后重画。
注意 `B0` 常量是硬编码的锚点：改数据规模或换 ckpt 后零样本 MSE 会变，必须同步改它，
否则整张图的百分比都会偏——而图看起来完全正常，这是最危险的一类错。
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from pathlib import Path

import matplotlib
# WHY 提前切 Agg：无显示器环境下默认 backend 会尝试开窗口而失败。
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# WHY 中文优先的字体列表：标题、轴标签、格子外注都是中文，缺字形会变方框。
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
# WHY 关掉 unicode_minus：中文字体缺 U+2212 字形。
plt.rcParams["axes.unicode_minus"] = False

# WHY 把零样本基线写死成常量，而不是从 CSV 里算：
# B0 是"一步都不微调"的参照，它本身不可能出现在扫描表里（表里每一行都训过）。
# 写成带注释的常量，是为了让"这张图上所有百分比都基于同一个锚点"这件事可核对。
B0 = 0.016967  # 零样本在域 B 的 MSE（base48，干净）


def main() -> None:
    """读 CSV → 聚合成网格 → 相对化 → 画热力图与等值线 → 存 png。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/threshold/scan.csv")
    ap.add_argument("--out", default="report/figs/threshold.png")
    args = ap.parse_args()

    # WHY 显式 utf-8 读文本：CSV 里没有中文，但列名与 Windows 默认编码的兼容问题会让
    # 换机器时行为不一致；统一 utf-8 读到内容再交给 DictReader，跨平台才稳。
    rows = list(csv.DictReader(Path(args.csv).read_text(encoding="utf-8").splitlines()))
    # WHY 显式判空退出：路径写错与扫描真没跑都会得到空 rows，
    # 静默画出一张空白图是最难查的失败方式。
    if not rows:
        raise SystemExit("scan.csv 为空")
    # WHY 先取 sorted 的唯一值当两个轴：热力图的轴必须是"有序且无重复"的坐标，
    # 直接按 CSV 出现顺序铺格子会让图的形状随文件行序变化。
    samples = sorted({int(r["samples"]) for r in rows})
    steps = sorted({int(r["steps"]) for r in rows})
    # WHY 先按 (样本数, 步数) 分桶收集所有种子的 MSE 再平均：
    # 扫描表是一个 seed 一行，必须聚合成一格一值才能画热力图。
    agg: dict[tuple[int, int], list[float]] = {}
    for r in rows:
        agg.setdefault((int(r["samples"]), int(r["steps"])), []).append(float(r["mse"]))
    # WHY 缺格填 np.nan 而不是 0：扫描网格不是全满的，填 0 会被读成"相对零样本变化 -100%"，
    # 图上凭空多出一片"效果极好"的深蓝区域。nan 会让它留白，并且能对症跳过标注。
    grid = np.array([[st.mean(agg[(s, t)]) if (s, t) in agg else np.nan
                      for t in steps] for s in samples])
    # WHY 相对化：绝对 MSE 都挤在 0.01~0.03，肉眼比色几乎分不开；
    # 换算成相对零样本的变化百分比，"崩了"（正）与"学到东西"（负）才有足够的动态范围。
    rel = (grid - B0) / B0 * 100.0          # 正 = 比不适配更差

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    # WHY 固定 vmin/vmax 而不是让 matplotlib 自动缩放：自动缩放会让两版扫描图
    # "看起来一样红"，读者无法跨版本比较恶化程度。固定的代价是超出 ±60/160 的值会被截断，
    # 但边界之外本来就已经是"崩了"，截断不影响结论。
    # WHY aspect="auto"：步数是几何级数（100→3000），等比例绘制会把大多数列压成一条线。
    im = ax.imshow(rel, cmap="RdBu_r", vmin=-60, vmax=160, aspect="auto")
    # WHY 用整数下标 + 文本标签，而不是 imshow 的 extent：网格坐标不是数值轴上的等距点
    # （8 和 64 之间跨了三倍），用下标当坐标、把真实数值写成刻度标签，
    # 才是"每格等宽、但刻度显示真实值"的读法。
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([str(t) for t in steps])
    ax.set_yticks(range(len(samples)))
    ax.set_yticklabels([str(s) for s in samples])
    ax.set_xlabel("微调预算步数")
    ax.set_ylabel("微调样本数")
    ax.set_title("全量微调相对零样本的 MSE 变化（红=更差，蓝=更好）")

    for i, s in enumerate(samples):
        for j, t in enumerate(steps):
            # WHY 跳过 nan：缺格没有数值可标；同时避免把 "nan" 三个字画进格子里。
            if np.isnan(grid[i, j]):
                continue
            v = grid[i, j]
            # WHY 文字颜色按 |rel|>70 切换：深红/深蓝底上黑字完全看不清。
            # 70 是经验阈值——超过它的色块已经被映射到接近色阶两端。
            # WHY 同时标绝对值与相对值：读者要能对着原始 MSE 核对（报告表格里引用的就是绝对值），
            # 也要能一眼看出相对零样本是变好还是变坏。
            ax.text(j, i, f"{v:.4f}\n({rel[i, j]:+.0f}%)", ha="center", va="center",
                    fontsize=7.2, color="white" if abs(rel[i, j]) > 70 else "#111")

    # 步/样本 等值线（在 log 网格上标注）
    # WHY 要画这几条等值线：真正决定"会不会崩"的是 步数/样本数 这个比值，
    # 而热力图的横纵轴分别是两个绝对量。画出等值线，读者才能看出边界是**沿着等比值线**走的，
    # 从而把结论从"低于某步数就崩"纠正为"比值超过某个量级就崩"。
    for ratio, label in ((12.5, "12.5"), (25, "25"), (75, "75")):
        xs, ys = [], []
        for j, t in enumerate(steps):
            # 对每条等值线：给定这一列的步数 t，反解出满足 t/s = ratio 的样本数 s。
            s_val = t / ratio
            if samples[0] <= s_val <= samples[-1]:
                xs.append(j)
                # WHY 用 log10 插值把"样本数"映射到"行下标"：样本数是几何增长（8/16/32/64），
                # 线性插值会让等值线在图上被画成弯曲的抛物线；在 log 坐标下 t/s=常数
                # 正好是一条直线，读者才看得出"沿等比值"。
                ys.append(np.interp(np.log10(s_val), np.log10(samples), range(len(samples))))
        # WHY 至少两个点才画：单点连不成线（matplotlib 画不出可见线），
        # 这种情况说明该比值在网格范围内只擦到一个角，标出去反而误导。
        if len(xs) >= 2:
            ax.plot(xs, ys, "--", lw=1.1, color="#333")
            # WHY 只在末端标一次文字、且下移 0.12：等值线沿途标满会盖住格子里的数字；
            # 下移是为了不压在最后一个格子的标注上。
            ax.text(xs[-1], ys[-1] - 0.12, f"步/样本={label}", fontsize=7.5, color="#333")

    # WHY 色条标签把单位写全："相对零样本 MSE 变化（%）"——色条常被单独截图引用，
    # 只写 "%" 时读者无法判断这是相对什么的变化。
    fig.colorbar(im, ax=ax, label="相对零样本 MSE 变化（%）")
    fig.tight_layout()
    out = Path(args.out)
    # WHY 先建目录：report/figs 可能还不存在，savefig 不会自动创建父目录。
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    # WHY 关 figure：连续重出图时不关会累积内存。
    plt.close(fig)
    print(str(out))


if __name__ == "__main__":
    main()
