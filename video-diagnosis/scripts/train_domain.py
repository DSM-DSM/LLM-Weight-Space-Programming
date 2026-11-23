"""按配置训练（域 A / 域 B 预训练共用入口）。

在本项目里的位置
----------------
    scripts/train_domain.py（本文件） → 调用 neurosurg.train.train_model()

为什么只有几十行：训练逻辑一律留在库里
--------------------------------------
两个域（A=自研双目标运动数据，B=自研 sprite 剧情数据）的训练流程完全一致，
差别只体现在配置里（domain / data / epochs / base / loss ...）。把这些差别
写进 JSON 而不是复制出两个脚本，换来三件事：

- **口径唯一**：12 帧切分（4 帧输入 + 8 帧目标）、损失、评测、按 val_mse 选
  最优权重这些逻辑只有一份，改一处两个域同时生效，不会出现"域 B 还在用旧
  口径"这种只有跨域对比时才暴露的错；
- **可复现**：报告里的每个数字都能反查到某个 commit 里的一份 JSON 配置，
  复现时不需要猜"当时跑的是哪个脚本的哪个分支"；
- **可被复用**：手术闭环（run_surgery_loop.py）与全量微调对照臂
  （run_full_finetune.py）用的是同一批 train.py 里的函数，本文件只是让人和
  shell 能把它跑起来的一层薄壳。

用法：
    python scripts/train_domain.py --config configs/movingmnist/movingmnist_small.json
    python scripts/train_domain.py --config configs/sprite/sprite_mid.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 仓库没有 pip install：脚本被直接 `python scripts/train_domain.py` 调用时，
# sys.path[0] 是 scripts/ 目录，`import neurosurg` 会失败。把仓库根插到最前面，
# 脚本就能在任意 cwd 下跑（子进程、计划任务、IDE 运行配置里的 cwd 常常不同）。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurosurg.train import train_model


def main() -> None:
    """读一份 JSON 配置，交给 train_model 跑完整训练流程。

    这里刻意"什么都不做"：种子、设备解析、数据装载、建模、损失、评测、
    保存 best.pt 全在 train_model 里。命令行入口与程序内调用必须走同一条
    路径，否则"脚本跑出来的数"和"库里调出来的数"会不一致（这会直接破坏
    报告的可复现性）。本函数唯一额外做的事是把配置按 utf-8-sig 读进来。
    """
    ap = argparse.ArgumentParser(description="训练 MiniSimVP")
    # required=True 而不是给个默认配置：带默认值的话，忘记传参时会"看起来
    # 正确地"训练成另一个域、或按另一套预算训练；宁可在这里直接报错。
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    # utf-8-sig 而不是 utf-8：Windows 上用记事本/PowerShell 保存的 JSON 常带 BOM，
    # 而 json.loads 碰到 BOM 会抛 JSONDecodeError，报错只说 "Expecting value"，
    # 很难看出是编码问题（与 run_full_finetune.py 保持同一种读法）。
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    train_model(cfg)


if __name__ == "__main__":
    main()
