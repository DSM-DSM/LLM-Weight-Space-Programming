"""手术原语：死单元重置（reset_dead_units）。

背景
----
ReLU 网络训练久了会出现"死通道"：某一路输出在整批数据上几乎恒为 0，
梯度也恒为 0，于是它再也不会被激活 —— 相当于这一路容量被永久浪费。
死通道的判定来自诊断模块（`per_channel_max < ε`），本文件负责把它们**重新初始化**。

与其它原语最大的不同
--------------------
这是**唯一带随机性**的操作。因此：
  - 它不是"逐位可复现"的，只能做到"同分布重采样"；
  - 执行报告会记录被重置的通道编号，康复阶段用固定种子、并把范围放宽到整个基本块，
    让新通道与邻居重新磨合。

这也解释了报告里为什么写"受限编辑的结论可复现"，而不写"每一次手术逐位可复现"。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


@torch.no_grad()
def reset_channels(model: nn.Module, conv_name: str, channels: list[int]) -> dict:
    """把指定 Conv2d 的若干**输出通道**重新初始化（Kaiming 正态 + 清零 bias）。

    参数：
        conv_name: 模块名（如 `'enc1.0'`），必须是 nn.Conv2d
        channels:  输出通道下标列表（来自诊断报告的 per_channel_max 判死结果）

    重初始化的分布：
        W[c] ~ N(0, 2 / fan_in)，fan_in = C_in × k × k
        这是 ReLU 的 Kaiming 正态（增益 √2），与常见初始化惯例一致。
        bias 置 0：让新通道从"中性"状态开始，不带额外偏移。

    越界与类型检查都要有：通道号来自 LLM 可能误写的处方/诊断拼接，
    这里若不检查，越界会静默改错张量（Python 负索引还会绕回尾部）。
    """
    modules = dict(model.named_modules())
    if conv_name not in modules:
        raise ValueError(f"未找到模块 {conv_name!r}")

    conv = modules[conv_name]
    if not isinstance(conv, nn.Conv2d):
        raise ValueError(f"{conv_name!r} 不是 Conv2d，而是 {type(conv).__name__}")

    w = conv.weight
    for c in channels:
        if not (0 <= c < w.shape[0]):
            raise ValueError(f"通道索引 {c} 越界（0..{w.shape[0] - 1}）")

        fan_in = w.shape[1] * w.shape[2] * w.shape[3]        # C_in × k × k
        w[c].normal_(0.0, math.sqrt(2.0 / fan_in))           # Kaiming normal（ReLU 增益）

        if conv.bias is not None:
            conv.bias[c].zero_()

    return {"module": conv_name, "reset_channels": list(channels)}
