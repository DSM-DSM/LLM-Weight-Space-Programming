"""画"遗忘度"对比图：模型适配到域 B 之后，回头看源域（域 A）还剩多少能力。

这个脚本干什么
--------------
读 `results/summary/forgetting.csv`，把 4 行实验画成两联柱状图：
左图是域 A 验证 MSE（越低越好），右图是域 A 验证 SSIM（越高越好）。
同一组柱子在两张图里各画一遍，是因为 MSE 对"整体错多少"敏感、SSIM 对"结构还在不在"敏感，
只看其中一个都可能得出相反结论（本项目里确实出现过 MSE 与 SSIM 反向的情况）。

数据口径
--------
CSV 的每一行是"一次适配实验**结束后**，把这个模型重新拿回域 A 评测"的结果：
`experiment`（实验名）、`domainA_mse`、`domainA_ssim`、`adapt_ckpt`（用的是哪份权重）、
`note`（噪声设置）。四行按固定顺序排列：适配前基线 → 全量微调 1200 步 →
全量微调 3000 步 → Ours 受限编辑。CSV 由 `docs/reproduce.md` 第 3.10 节的命令生成，
本脚本只读不写，绝不自己算指标。

输入
----
- `--csv`（默认 `results/summary/forgetting.csv`）；
- `--out`（默认 `report/figs/forgetting.png`）。

输出
----
- 一张 1 行 × 2 列的 PNG（180 dpi）；
- stdout 打印输出路径。

什么时候用
----------
报告/slides 需要"灾难性遗忘"这张证据图时。换了适配实验、改了 CSV 行之后要重画；
想换措辞请改图内标题，但**别改这里读的列名**——CSV 是原始记录，不是本脚本的私有格式。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
# WHY 在 import pyplot 之前切到 Agg：无显示器环境下默认 backend 会尝试开窗口而失败；
# 顺序反了 backend 就已经定死了。
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# WHY 中文优先的字体列表：柱子下面的实验名和标题都是中文，缺字形会变成一排方框。
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
# WHY 关掉 unicode_minus：中文字体缺 U+2212 的字形，负号会显示成豆腐块。
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    """读 CSV → 画 MSE/SSIM 两联柱图 → 存 png。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/summary/forgetting.csv")
    ap.add_argument("--out", default="report/figs/forgetting.png")
    args = ap.parse_args()
    # WHY 用 read_text(encoding="utf-8") 再交给 DictReader，而不是直接 open()：
    # 实验名里有中文，Windows 默认会用 GBK 打开、当场 UnicodeDecodeError；
    # 显式 utf-8 让脚本在 Windows 与 Linux 上读到同一份内容。
    rows = list(csv.DictReader(Path(args.csv).read_text(encoding="utf-8").splitlines()))
    labels = [r["experiment"] for r in rows]
    # WHY 显式 float()：CSV 里全是字符串，不转的话 matplotlib 会当成类别轴画出一堆空柱。
    mse = [float(r["domainA_mse"]) for r in rows]
    ssim = [float(r["domainA_ssim"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    # WHY 颜色是按"实验分成三族"手写在行序上的：基线（蓝）/ 两档全量微调（同一个橙）/
    # Ours 受限编辑（绿）。两档全量微调故意共用一色，读者才能把它们读成同一族里的"轻/重"。
    # 代价是这份列表必须与 CSV 的行数、行序严格对齐——往 forgetting.csv 里插一行，
    # 这里就得同步加一个颜色，否则柱子会静默错位（颜色说 A 是基线，实际画的是 B）。
    colors = ["#4c72b0", "#dd8452", "#dd8452", "#55a868"]
    for ax, vals, title in ((axes[0], mse, "域 A 验证 MSE（越低越好）"),
                            (axes[1], ssim, "域 A 验证 SSIM（越高越好）")):
        bars = ax.bar(range(len(vals)), vals, color=colors)
        ax.set_xticks(range(len(vals)))
        # WHY 旋转 18°、字号 8.5：实验名很长（"B1 全量微调 1200步/16样本"），
        # 横排会互相压住；倾斜是"能读全名"与"不占掉半张图"之间的折中。
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=11)
        # WHY 只开 y 向网格：读者要比的是柱高，纵向辅助线已经够用；
        # 横向网格会穿过柱子，把 0.0695 这种小数值的视觉效果搅乱。
        ax.grid(axis="y", alpha=0.3)
        for b, v in zip(bars, vals):
            # WHY 按数值大小切换小数位（<1 用 3 位、≥1 用 4 位）：本图所有数值都在 1 以下，
            # 实际走的是 .3f 分支——MSE 0.026/0.062/0.073、SSIM 0.704/0.069 这类，
            # 3 位小数已经足够把相邻柱区分开。≥1 的分支是给以后往同一段代码塞别的指标
            # （例如十几 dB 的 PSNR）留的：那时 .3f 会把 12.34 写成 12.340，纯属噪声。
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}" if v < 1 else f"{v:.4f}",
                    ha="center", va="bottom", fontsize=8)
    # WHY 把结论写进总标题：报告引用这张图时的论点是"全量微调几乎抹掉先验、受限编辑基本无损"，
    # 让图自己把结论说出来，可以避免正文与图各讲一套（数字变了但标题没改是常见事故）。
    fig.suptitle("适配到域 B 之后，源域（域 A）还剩多少：全量微调几乎抹掉先验，受限编辑基本无损",
                 fontsize=11.5)
    # WHY rect=(0, 0, 1, 0.94)：给总标题留出顶部空间，否则 suptitle 会压在子图标题上。
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = Path(args.out)
    # WHY 先建目录：report/figs 可能还不存在，savefig 不会自动创建父目录。
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    # WHY 关 figure：连续出图时不关会累积内存。
    plt.close(fig)
    print(str(out))


if __name__ == "__main__":
    main()
