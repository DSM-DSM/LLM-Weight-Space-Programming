"""生成域 B 数据：全自研、零版权依赖的 sprite 剧情序列（短剧 demo 也用这份生成器）。

这个脚本干什么
--------------
调 `neurosurg.data.sprite_drama.save_split()` 生成 train/val/test 三个切分，
落成 `sprite_{split}.npz` + `manifest.json`，再导出一张前 4 条序列的 12 帧网格预览图。

数据口径（与域 A 严格同构，这才是迁移实验能成立的前提）
--------------------------------------------------
- 每条序列 12 帧、64×64、uint8 灰度；**前 4 帧输入、后 8 帧目标**；
- 画面内容：程序化像素小人（hero 圆头带眼 + villain 方块）在 4 种低强度底纹上
  走/跑/跳/停/转场，前景 sprite 强度恒为 1.0、背景压在 ~[0, 0.15]，所以"谁在动"一眼可见；
- 所有随机性来自显式种子的 numpy Generator：同一条命令必然产出同一份数据。

输入
----
- `--out`（默认 `data/sprite`）、`--seed`（默认 0）、
  `--n-train` / `--n-val` / `--n-test`（默认 2000 / 300 / 500）；
- 不读任何外部素材（无数据集下载、无版权图）。

输出
----
- `<out>/sprite_train.npz`、`sprite_val.npz`、`sprite_test.npz`（`frames` 字段，(N,12,64,64) uint8）；
- `<out>/manifest.json`、`<out>/preview_train.png`；
- stdout 一份 JSON：`manifest` + `preview` 路径。

什么时候用
----------
复现的第一步（`reproduce.py` 的 `sprite_data` 阶段）。域 B 是"小样本目标域"，
2000/300/500 这个规模本身就是一个实验设定，改它会直接改变迁移难度，
所以除非做"样本数"消融，不要随手调大；已有 `data/sprite/` 时重跑是纯浪费。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurosurg.data import sprite_drama


def main() -> None:
    """解析参数 → 生成三个切分 → 出预览图 → 打印清单。"""
    ap = argparse.ArgumentParser(description="生成 sprite 剧情数据集")
    # WHY 三个切分的默认值都偏小（2000/300/500）：域 B 的定位就是"样本稀少的目标域"，
    # 上游灾难性遗忘实验正是从"16 样本 + 多步微调"起算的。默认值写大，报告里
    # "小样本"这个结论就与自己脚本的默认设定对不上了。
    ap.add_argument("--out", default="data/sprite")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=500)
    args = ap.parse_args()
    # WHY 位置参数顺序就是 (out, seed, n_train, n_val, n_test)：这里刻意不写关键字，
    # 与 mnist_motion.save_split 的调用方式形成对照，提醒改动时先核对签名，别把 n_val 和 n_test 调换。
    manifest = sprite_drama.save_split(args.out, args.seed, args.n_train, args.n_val, args.n_test)
    # WHY k=4（域 A 那边是 3）：这份数据的看点有两种角色和四种背景，
    # 4 条序列刚好能覆盖到不同角色组合，够用于肉眼质检而不用把图拉得太长。
    prev = sprite_drama.preview(args.out, split="train", k=4)
    print(json.dumps({"manifest": manifest, "preview": str(prev)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
