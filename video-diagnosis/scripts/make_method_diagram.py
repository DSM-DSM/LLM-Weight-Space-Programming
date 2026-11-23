"""画"神经外科闭环"示意图：报告与 slides 共用同一张图。

这个脚本干什么
--------------
用 matplotlib 的图元（圆角框 + 带箭头的连线）画出完整的闭环流程：
上行主链路 病人(域 A 模型) → ① 体检 → ② 开方 → ③ 校验 → ④ 手术 → 术后模型(域 B 适配)，
中行 ⑤ 康复＋门控 与 术后评估，底部一条"下一轮"退化箭头绕回病人。
右上角没有标题框，标题与脚注是两行纯文本。

输入
----
- `--out`（默认 `report/figs/method_loop.png`）；
- **不读任何数据**：图里没有数字，全部是流程与措辞。改图的唯一理由是流程/措辞变了。

输出
----
- 一张 PNG（190 dpi，按内容紧裁）；
- stdout 打印输出路径。

什么时候用
----------
- 报告 §方法 与 slides 的方法页**引用同一个文件**，所以改一次两边同时更新，不会出现版本差；
- 手术原语数量、轮数上限、分工描述（LLM 只负责 ①→②）这类文字发生变化时必须重出这张图，
  否则图会与正文互相矛盾。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
# WHY 提前切 Agg：无显示器环境下默认 backend 会尝试开窗口而失败。
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

# WHY 中文优先的字体列表：框里全是中文，缺字形会渲染成方框，整张图不可用。
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
# WHY 关掉 unicode_minus：中文字体缺 U+2212 字形，负号会成豆腐块。
plt.rcParams["axes.unicode_minus"] = False

# WHY 把两种墨色提成模块常量，而不是在几十处写字面色值：
# 全图要"同一层级的线/字完全同色"，散落的十六进制容易改一处漏一处，最后出现两种近似的深蓝。
INK = "#1b2b3a"      # 文字主色
EDGE = "#2f4f6f"     # 连线/边框主色


def box(ax, x0, y0, x1, y1, text, fc="#eef2f7", ec=EDGE, fs=10, bold=False):
    """在 (x0,y0)-(x1,y1) 画一个圆角框，文字居中。

    Args:
        ax: 目标轴（坐标是 [0,1] 归一化后的）。
        x0, y0, x1, y1: 框的左下角与右上角。
        text: 框内文字；用换行符分行（每个框都是两到三行的"名称 + 要点"）。
        fc: 填充色——用来给"这一步由谁负责"分组。
        ec: 边框色。
        fs: 字号。
        bold: 起点/终点（病人、术后模型）加粗，强调它们是状态而不是步骤。

    Returns:
        None（就地绘制）。
    """
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                # WHY 用圆角而不是方角：这张图要读的是"流程节点"，
                                # 圆角把节点与"数据/产物"在视觉上区分开；pad 留出一点边距，
                                # 免得框线贴着文字。
                                boxstyle="round,pad=0.008,rounding_size=0.018",
                                linewidth=1.2, facecolor=fc, edgecolor=ec))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal", color=INK)


def arrow(ax, p0, p1, color=EDGE, rad=0.0):
    """从 p0 指向 p1 画一条带箭头头部的连线。

    Args:
        ax: 目标轴。
        p0: 起点 (x, y)。
        p1: 终点 (x, y)。
        color: 线色。
        rad: 曲率；0 为直线，负值让弧线往一侧鼓出去（用于绕开方框）。

    Returns:
        None（就地绘制）。
    """
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=13,
                                 linewidth=1.25, color=color,
                                 # WHY 曲率走 arc3：底部那条"下一轮 → 病人"的反馈箭头必须绕过
                                 # 中行的两个盒子，用直线会直接穿框；把曲率做成参数就能只对那一条生效。
                                 connectionstyle=f"arc3,rad={rad}"))


def main() -> None:
    """按归一化坐标摆好方框与箭头 → 加标题/脚注 → 存 png。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report/figs/method_loop.png")
    args = ap.parse_args()
    out = Path(args.out)
    # WHY 先建目录：report/figs 可能还不存在，savefig 不会自动创建父目录。
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    # WHY 用 [0,1]×[0,1] 的归一化坐标系而不是像素坐标：版面比例与画布尺寸解耦。
    # 换 figsize（比如 slides 想要更扁）时所有方框、箭头会自动等比缩放，不用重算锚点。
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    # WHY 关掉坐标轴：示意图形状是人工排的，刻度与边框只会增加噪声。
    ax.axis("off")

    # --- 上行主链路：六个节点 ---
    # WHY 每一列的 x 都是手写常量，而不是循环算出来的等分：这张图的宽度被节点文字的长短
    # （"② 开方 / DeepSeek 输出 / 处方 JSON"最长）牵着走，等分会把窄内容的节点撑得过宽、
    # 把长文本挤成两行。手排的代价是改动时要连带检查相邻间隙。
    top0, top1 = 0.60, 0.84
    # WHY 起点用暖橙、终点用绿色：这一对是"状态"（病人 / 术后模型），中间五步是"过程"。
    box(ax, 0.01, top0, 0.15, top1, "域 A 预训练模型\n（病人）", fc="#fdf1e3", bold=True)
    box(ax, 0.19, top0, 0.33, top1, "① 体检\n权重谱 / 死通道\n梯度 / 抖动", fs=9.5)
    # WHY ② 用蓝色底：它是唯一由 LLM 完成的决策环节；③④⑤ 用别的颜色，
    # 颜色本身就说明了"哪一段是模型判断、哪一段是确定性代码"。
    box(ax, 0.37, top0, 0.51, top1, "② 开方\nDeepSeek 输出\n处方 JSON", fc="#e8eef9", fs=9.5)
    box(ax, 0.55, top0, 0.66, top1, "③ 校验\nSchema\n硬约束", fc="#f2eef9", fs=9.5)
    box(ax, 0.70, top0, 0.80, top1, "④ 手术\n6 原语", fc="#f9eeee", fs=9.5)
    box(ax, 0.84, top0, 0.99, top1, "术后模型\n（域 B 适配）", fc="#e6f4ea", bold=True)

    # WHY 箭头端点各向内收 0.004：直接连到框的边界上会被圆角边框盖住，
    # 视觉上像是箭头从框里长出来而不是指向框。
    for x0, x1 in ((0.15, 0.19), (0.33, 0.37), (0.51, 0.55), (0.66, 0.70), (0.80, 0.84)):
        arrow(ax, (x0 + 0.004, (top0 + top1) / 2), (x1 - 0.004, (top0 + top1) / 2))

    # --- 中行：康复与门控、术后评估 ---
    mid0, mid1 = 0.31, 0.50
    # WHY ⑤ 的边框换成深绿：它是闭环的"质量闸门"（不优于最佳就回滚），
    # 与普通步骤相比更需要被记住，所以给它独立的边框色而不是只靠填充色。
    box(ax, 0.62, mid0, 0.90, mid1,
        "⑤ 康复 + 门控\n只训被改到的参数\n不优于最佳则回滚",
        fc="#eef7f0", ec="#2f6f4f", fs=9)
    box(ax, 0.28, mid0, 0.46, mid1, "术后评估\nMSE / PSNR / SSIM", fc="#f7f2ee", fs=9)

    # WHY 三条箭头的锚点都手写在具体坐标上（而不是从方框对象反查）：方框是画在归一化
    # 坐标系里的图元，反查边界要额外算补丁的包围盒；这张图的节点很少，手写反而更直白。
    arrow(ax, (0.75, top0), (0.75, mid1))                                # ④ → ⑤
    arrow(ax, (0.62, (mid0 + mid1) / 2), (0.46, (mid0 + mid1) / 2))      # ⑤ → 评估
    arrow(ax, (0.88, mid1), (0.93, top0))                                # ⑤ → 术后模型

    # --- 底行：反馈回下一轮 ---
    bot0, bot1 = 0.09, 0.21
    # WHY 这一格用中性灰：它是"回到开头"的元信息，不是闭环里的一步，颜色上不该抢戏。
    box(ax, 0.14, bot0, 0.52, bot1, "下一轮：体检 → 开方 → 手术（最多 5 轮，预算受控）",
        fc="#f0f0f0", ec="#8a8a8a", fs=9.5)
    arrow(ax, (0.37, mid0), (0.37, bot1))                                # 评估 → 下一轮
    # WHY rad=-0.30：这条从底行左侧绕回起点的反馈线必须绕开左边的空白区，
    # 直线会贴着页面边缘、看起来像"掉出去"；负弧度让它从外圈兜回来，闭环才画得成环。
    arrow(ax, (0.145, bot1), (0.08, top0), rad=-0.30)                    # 下一轮 → 病人

    # WHY 标题直接写在坐标上而不是用 ax.set_title：这张图没有坐标轴，
    # set_title 会锚在轴顶，位置不好控制；写死 y 才能让标题紧贴内容顶部。
    ax.text(0.5, 0.955, "神经外科闭环：体检 → 开方 → 校验 → 手术 → 康复与门控",
            ha="center", va="center", fontsize=13, fontweight="bold", color=INK)
    # WHY 把"分工"写成脚注：这是本项目最容易被人误解的一点——不是让 LLM 直接改权重，
    # 而是让它只在封闭操作库里挑选、由确定性代码执行，并且每轮落盘、可离线重放。
    # 图里再说一次，是因为很多人只看图不看正文。
    ax.text(0.5, 0.005, "LLM 只负责 ①→② 的决策；③④⑤ 由确定性代码执行，处方与指标逐轮落盘、可离线重放",
            ha="center", va="bottom", fontsize=9, color="#555")

    # WHY dpi=190：这张图在 slides 里可能全屏显示，位图必须留足分辨率；
    # WHY bbox_inches="tight"：去掉画布四周的空白，插入报告版心后不会左右各多一段白。
    fig.savefig(out, dpi=190, bbox_inches="tight")
    # WHY 关 figure：连续重出图时不关会累积内存。
    plt.close(fig)
    print(str(out))


if __name__ == "__main__":
    main()
