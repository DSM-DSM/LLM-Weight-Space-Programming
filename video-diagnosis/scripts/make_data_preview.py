"""画两个域的数据预览：各取一条序列，把 12 帧排成一条时间轴并标出输入/目标分界。

这个脚本干什么
--------------
从 `data/moving_proc/moving_val.npz`（域 A）与 `data/sprite/sprite_val.npz`（域 B）里
各挑一条**最能说明问题**的序列，把 12 帧横向拼成一条轴：前 4 帧（红字"输入 4 帧"）是
模型看得到的，后 8 帧（蓝字"目标 8 帧"）是要预测的。这张图在报告里承担一个论证：
两个域的数据接口完全一致（64×64 灰度、4→8 帧），所以后面的迁移实验里"域差异"才是唯一变量。

输入
----
- `--out`（默认 `report/figs/data_preview.png`）；
- 隐式依赖两份 val npz：`frames` 字段、(N,12,64,64) uint8。缺文件会直接 FileNotFoundError。

输出
----
- 一张 2 行 × 1 列的 PNG（上行域 A、下行域 B），180 dpi；
- stdout 打印输出路径。

什么时候用
----------
- 换数据生成器 / 改数据规模之后，出报告图之前先跑一次，确认样本仍"有内容"；
- 报告或 slides 需要"数据长什么样"这张图时。
不做训练、不写 npz，重跑只覆盖那一张 png。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
# WHY 在 import pyplot 之前就选 Agg：默认 backend 在无显示器的环境下会尝试开窗口并报错，
# 而这条 import 顺序是不能反的——pyplot 一旦导入，backend 就定下来了。
matplotlib.use("Agg")
# WHY 下面两个 import 带 noqa: E402：按 linter 的规矩 import 应该在最前面，
# 但这里必须先执行 use("Agg")，所以只能把它们后置。
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# WHY 字体列表把中文放在前面：图里的"输入 4 帧"等标注是中文，找不到中文字体时会渲染成方框；
# DejaVu Sans 只作最后兜底，保证至少数字和拉丁字母不会消失。
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
# WHY 关掉 unicode_minus：中文字体里没有 U+2212（真减号）的字形，负号会变成豆腐块；
# 关掉后 matplotlib 改用 ASCII 的 '-'。
plt.rcParams["axes.unicode_minus"] = False


def strip(ax, frames: np.ndarray) -> None:
    """把 12 帧沿 x 轴首尾相接画在同一个坐标轴上，并标注输入/目标分界。

    Args:
        ax: 目标 matplotlib 轴。
        frames: (12,H,W) 的 uint8 序列。

    Returns:
        None（就地绘制）。
    """
    n = len(frames)
    # WHY 用 extent=(i, i+1, 0, 1) 把每帧贴到同一坐标系里，而不是开 12 个 subplot：
    # 要表达的是"一条连续时间轴"，逐帧贴图让帧间距恰好是 1 个单位——既省掉 subplot 之间的
    # 布局余量，也让"输入/目标分界"这条竖线能一笔贯穿整个画面。
    for i, f in enumerate(frames):
        # WHY 固定 vmin=0 / vmax=255：数据是 uint8。不写量程时 matplotlib 会按每帧自身的
        # min/max 拉伸对比度，暗淡的帧被拉亮后看着"内容更多"，跨域比较立刻失真。
        ax.imshow(f, cmap="gray", vmin=0, vmax=255, extent=(i, i + 1, 0, 1))
    ax.set_xlim(0, n)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    # 输入/目标分界
    # WHY 分界线固定画在 x=4：这是整个项目的硬口径（4 帧输入、8 帧目标），
    # 不是按数据推断出来的——把它写死在这里，图和数据口径就不可能各说各话。
    ax.plot([4, 4], [0, 1], "-", color="#c0392b", lw=2)
    # WHY 文字抬高到 y=1.06：让标签悬在画面上方而不是压在帧内容上（压在帧上会挡掉运动主体）。
    ax.text(2, 1.06, "输入 4 帧", ha="center", va="bottom", fontsize=9, color="#c0392b")
    ax.text(8, 1.06, "目标 8 帧", ha="center", va="bottom", fontsize=9, color="#2f4f6f")
    # WHY 用极浅的灰线（1..n-1）分隔帧：读者需要数出"第几帧"才能对上时间轴，
    # 但分隔线不能抢掉红色分界线的视觉优先级，所以只给 0.4 线宽、接近背景的灰。
    for i in range(1, n):
        ax.plot([i, i], [0, 1], "-", color="#dddddd", lw=0.4)


def main() -> None:
    """读两份 val 数据 → 各挑一条最亮的序列 → 画成两行图 → 存 png。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report/figs/data_preview.png")
    args = ap.parse_args()

    # WHY 读 val 而不是 train：这张图要说明"模型没见过这种数据也会被要求预测"，
    # 用训练集样本会让人怀疑图里的清晰度来自记忆而不是任务本身。
    A = np.load("data/moving_proc/moving_val.npz")["frames"]
    B = np.load("data/sprite/sprite_val.npz")["frames"]
    # 挑最“有内容”的样本（总亮度最大），让预览更能说明问题
    # WHY 用总亮度当"内容丰富度"的代理指标：两个目标块/角色都在画面内、且没有互相遮盖时
    # 像素总量最大。这是零成本可算的判据，不需要人工标注"好样本"，也保证换数据后图能自动更新。
    # WHY 求和轴是 (1,2,3)：shape 是 (N,12,H,W)，这三个轴正好是帧×高×宽，得到每条序列一个标量。
    # WHY 外面套 int()：np.argmax 返回 numpy 整数，直接当索引在新版 numpy 里会告警。
    a = A[int(np.argmax(A.sum(axis=(1, 2, 3))))]
    b = B[int(np.argmax(B.sum(axis=(1, 2, 3))))]

    # WHY 11×3.4 的宽扁比例：12 帧要横向排开，行高必须压扁，否则单行就占满一页；
    # 两个域上下叠放，读者一眼就能对比"同一个接口、两种内容"。
    fig, axes = plt.subplots(2, 1, figsize=(11, 3.4))
    strip(axes[0], a)
    # WHY rotation=0 且 labelpad=28：域名要横排贴在图的左侧，不留出边距会被画布裁掉。
    axes[0].set_ylabel("域 A\n双目标运动", fontsize=10, rotation=0, ha="right", va="center",
                       labelpad=28)
    strip(axes[1], b)
    axes[1].set_ylabel("域 B\nsprite 剧情", fontsize=10, rotation=0, ha="right", va="center",
                       labelpad=28)
    # WHY 标题把"接口完全一致"和"生成器全部自研"这两句写进图里：这是报告里需要被图直接支撑的
    # 两个论点（数据同构 ⇒ 迁移实验干净；自研 ⇒ 零版权依赖），读者不看正文也能拿到。
    # WHY y=1.02：标题略高于画布，配合 bbox_inches="tight" 不会丢。
    fig.suptitle("两个域的数据：接口完全一致（64×64 灰度，4 帧输入 → 8 帧目标），生成器全部自研",
                 fontsize=11.5, y=1.02)
    fig.tight_layout()
    out = Path(args.out)
    # WHY 先建目录：report/figs 可能还没生成，savefig 不会自己创建父目录，会直接抛错。
    out.parent.mkdir(parents=True, exist_ok=True)
    # WHY dpi=180：报告里的图会把宽度缩到版心（约 16cm），180 dpi 缩放后仍锐利；
    # WHY bbox_inches="tight"：去掉四周留白，否则两行图之间会多一条显眼的白色空带。
    fig.savefig(out, dpi=180, bbox_inches="tight")
    # WHY 关掉 figure：这个脚本会被批量调用/循环出图，不关会累积 figure 占内存并触发告警。
    plt.close(fig)
    print(str(out))


if __name__ == "__main__":
    main()
