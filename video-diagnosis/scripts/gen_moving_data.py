"""生成域 A 数据：自研的 MovingMNIST 风格"双数字块匀速运动"序列。

这个脚本干什么
--------------
调 `neurosurg.data.mnist_motion.save_split()`，分别生成 train/val/test 三个切分，
落成 `moving_{split}.npz` + `manifest.json`；再导出一张前 3 条序列的 12 帧网格预览图。

数据口径（写死在这里的每一处都是有意的）
--------------------------------------
- 每条序列 12 帧、64×64、uint8 灰度；**前 4 帧为模型输入、后 8 帧为预测目标**
  （与域 B 完全一致，所以两个域可以共用同一个 loader，"域差异"才是迁移实验唯一的变量）；
- 画面内容：两张 28×28 的 MNIST 数字块叠加，速度取 ±1/±2/±3 像素每帧，碰到边框反弹；
- 三个切分分别用 `seed`、`seed+1e6`、`seed+2e6` 生成 —— 同一切分内部可复现，
  不同切分之间不会撞出同一条序列。

输入
----
- `--out`（默认 `data/moving_proc`）、`--seed`（默认 0）、
  `--n-train` / `--n-val` / `--n-test`（默认 10000 / 500 / 500）；
- 首次运行会经 torchvision 下载 MNIST 原始图像到 `data/mnist_raw`（约 11 MB）。

输出
----
- `<out>/moving_train.npz`、`moving_val.npz`、`moving_test.npz`（`frames` 字段，(N,12,64,64) uint8）；
- `<out>/manifest.json`（各切分条数与路径）；
- `<out>/preview_train.png`（3 条序列 × 12 帧的拼图，供人工质检）；
- stdout 一份 JSON：`meta`（各切分信息）+ `preview`（预览图路径）。

什么时候用
----------
复现的第一步（`reproduce.py` 的 `pretrain_a` 阶段依赖它）。日常实验**不要**重跑：
生成 10000 条要几分钟、产出数百 MB，且已有 `data/moving_proc/` 时结果完全一样。
只有换 `--seed` 或改数据规模（例如做"数据质量"消融）时才需要重新生成。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurosurg.data import mnist_motion


def main() -> None:
    """解析参数 → 生成三个切分 → 出预览图 → 打印清单。"""
    ap = argparse.ArgumentParser(description="生成域A 双目标运动数据")
    # WHY 默认写 10000 而不是几百：域 A 扮演"预训练的大数据域"，样本越多越能撑起一个
    # 可迁移的先验；而"小样本"这个难点故意留给域 B。想快速跑通用 --n-train 2000 覆盖
    # （reproduce.py 就是这么做的），不要改这里的默认值——它决定了报告里 B0 的口径。
    ap.add_argument("--out", default="data/moving_proc")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=10000)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=500)
    args = ap.parse_args()
    # WHY 把随机性全部交给 save_split 里的显式 seed：数据生成器是程序化的，
    # 一旦有哪一步用了未播种的随机数，"同一条命令两次跑出不同数据"就再也查不清了。
    meta = mnist_motion.save_split(args.out, seed=args.seed, n_train=args.n_train,
                                  n_val=args.n_val, n_test=args.n_test)
    # WHY 生成完立刻导预览：这份数据没有人工标注可核对，坏样本（数字块卡在边界、画面全空）
    # 只能靠眼睛发现。一次拼图是成本最低的质检，比之后再从 npz 里挖样本便宜得多。
    p = mnist_motion.preview(args.out, "train", k=3)
    print(json.dumps({"meta": meta, "preview": str(p)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
