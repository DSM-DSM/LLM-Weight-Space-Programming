"""单模型评估：给定一个 checkpoint 与一份 npz 数据，输出 MSE / PSNR / SSIM。

这个脚本干什么
--------------
加载 ckpt → 从权重形状反推模型结构 → 在数据上跑一次前向 → 打一份 JSON 指标。
只读文件和权重，**不改任何参数**、不写 results/、不训练。

输入
----
- `--ckpt`：`checkpoints/*/best.pt`（含 `model_state` 与可选 `cfg`）；
- `--data`：`data/sprite/sprite_*.npz` 或 `data/moving_proc/moving_*.npz`
  （两者都是 `frames` (N,12,64,64) uint8，口径完全一致，所以跨域评估不用换代码）；
- `--device`：`auto`（默认，有卡就用卡）或显式 `cpu` / `cuda`。

输出
----
- stdout 一份 JSON：`n`（样本数）/ `device` / `params`（当前可训练参数）/
  `metrics`（mse·psnr·ssim，四舍五入到 6 位）/ `ckpt_meta`（ckpt 里记录的域，缺失则 null）。

什么时候用
----------
- 量 B0（零样本迁移）这个基准数字：拿域 A 的 ckpt 直接评域 B 的数据；
- 复核任意中间模型 / 术后权重（`results/exp1/best_surgery_deepseek.pt`）到底多少分；
- 线上数字对不上时，用它把"某一份 ckpt + 某一份数据"单独钉住，隔离出是哪一环出问题。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neurosurg.eval.metrics import evaluate_batch  # noqa: E402
from neurosurg.models import MiniSimVP, count_params  # noqa: E402
from neurosurg.train import load_sprite_npz  # noqa: E402


# WHY 加 @torch.no_grad()：评估不需要计算图。省显存（这是最容易被 eval 脚本撑爆的一环），
# 同时避免误把评估结果接进某个优化器后造成"只读脚本偷偷改了权重"。
# WHY 这个名字：它读的是 npz 里的 `frames` 字段并做 4/8 切分，与训练集完全同口径；
# 函数名叫 sprite 只是历史原因，moving 数据同样是这个格式，所以跨域评估直接复用。
@torch.no_grad()
def evaluate(model, x, y, device, batch_size: int = 32) -> dict:
    """在给定数据上算样本级加权的 MSE/PSNR/SSIM 均值。

    Args:
        model: 已在 `device` 上（或即将 `.to(device)`）的模型；本函数只做前向。
        x: 输入张量 (N,4,H,W)，已归一化到 [0,1]。
        y: 目标张量 (N,8,H,W)，与 x 同口径。
        device: 前向用的设备。
        batch_size: 分批大小，默认 32。

    Returns:
        `{"mse": float, "psnr": float, "ssim": float}` 的字典。
    """
    # WHY 显式 eval()：GroupNorm 本身没有训练/推理差异，但一旦以后加了 dropout 或
    # BN（会跑滑动统计），漏掉这一行就会让同一份 ckpt 每次评出不同数字，基准数字立刻不可比。
    model.eval()
    tot = {"mse": 0.0, "psnr": 0.0, "ssim": 0.0}
    for i in range(0, len(x), batch_size):
        m = evaluate_batch(model(x[i:i + batch_size].to(device)),
                           y[i:i + batch_size].to(device))
        # WHY 按实际样本数 b 加权再除总样本数：最后一个 batch 通常不满（500 条 ÷ 32 会余 20），
        # 若直接用"各批均值再平均"，尾批会被当成整批的权重，末位小数就会和报告对不上。
        b = min(batch_size, len(x) - i)
        for k in tot:
            tot[k] += m[k] * b
    return {k: v / len(x) for k, v in tot.items()}


def main() -> None:
    """解析参数 → 载入 ckpt 与数据 → 评估 → 打印 JSON。"""
    ap = argparse.ArgumentParser(description="单模型评估")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    dev = args.device
    # WHY 把 "auto" 展开成具体设备再往下走：报告里的数字必须能回答"这是在哪个设备上算的"。
    # 有卡用卡、无卡自动落 CPU，让同一条命令在组里两种机器上都能跑完（只是速度不同）；
    # 显式传 --device cuda 时则不再兜底，让"以为有卡其实没有"当场暴露。
    device = torch.device("cuda" if (dev == "auto" and torch.cuda.is_available())
                          else (dev if dev != "auto" else "cpu"))
    # WHY map_location="cpu"：先把权重落在内存里，再 .to(device)。这样在无卡机器上不会因为
    # "缺 CUDA 设备"直接崩，也避免把整份权重临时塞进显存峰值。
    # WHY weights_only=False：ckpt 里除 state_dict 还存了 cfg 等非张量对象，
    # 新版 PyTorch 默认 weights_only=True 会拒绝加载这类文件。
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    # WHY 先 from_state_dict 再 load_state_dict（两次都用同一份权重，看起来多余）：
    # from_state_dict 从权重形状反推 base 与输入/输出帧数，**不相信配置文件**；
    # 随后 load_state_dict 若结构与权重不匹配会当场报错，而不是静默算出一堆垃圾指标。
    model = MiniSimVP.from_state_dict(ckpt["model_state"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    # WHY 数据也用同一个 loader：4 帧进、8 帧出、/255 归一化都写死在里面。
    # 评估口径与训练口径唯一的差别就只是"不更新参数"，否则分数无从比较。
    x, y = load_sprite_npz(args.data)
    m = evaluate(model, x, y, device)
    out = {"ckpt": args.ckpt, "data": args.data, "n": int(len(x)),
           "device": str(device), "params": count_params(model),
           "metrics": {k: round(v, 6) for k, v in m.items()},
           # ckpt_meta 只是"这个 ckpt 当初在哪个域训的"这条元数据；为 null 表示 ckpt 没存 cfg，
           # 不能据此推断它训坏了。
           "ckpt_meta": ckpt.get("cfg", {}).get("domain", None)}
    # WHY 四舍五入到 6 位：指标要贴进报告表格、也要能两次跑完直接 diff，
    # 保留浮点尾数会让"其实完全一致"的两次评估看起来不一样。
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
