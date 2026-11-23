"""手术原语：权重缩放（weight_scale）与归一化增益缩放（gn_gain_rescale）。

两者看起来都是"乘一个数"，但语义与风险完全不同：

    weight_scale     —— 动**卷积核**。会改变前向传播的特征幅值，下游跟着变。
    gn_gain_rescale  —— 只动 GroupNorm 的 γ（逐通道标量增益）。因为 GN 会先把
                        特征重新归一化，改 γ 等价于"只调这一路输出的对比度"，
                        是全库最温和的手术。

两者都开了 `@torch.no_grad()`：手术只改数值，不需要计算图。
"""

from __future__ import annotations

from fnmatch import fnmatch

import torch
import torch.nn as nn

from .registry import iter_matched_params


@torch.no_grad()
def weight_scale(model: nn.Module, pattern: str, scale: float) -> dict:
    """把作用域内所有参数乘以 scale：W ← α·W。

    参数：
        pattern: fnmatch 通配（如 `'dec2.0.weight'` 或 `'dec2*'`）
        scale:   缩放系数，必须为正；`1.0` 是恒等操作（单元测试据此逐位断言）

    返回：执行记录（写了哪些参数），供审计与 JSONL 落盘。

    为什么匹配不到要抛错：静默不做等于"处方写了但没生效"，会让实验统计失真；
    抛 ValueError 后由执行层记成 `skipped`，原因可见、可复盘。
    """
    if scale <= 0:
        raise ValueError(f"scale 须为正数，收到 {scale}")

    changed = []
    for name, p in iter_matched_params(model, pattern):
        p.mul_(scale)                       # 原地乘：保持张量身份，优化器状态仍然有效
        changed.append(name)

    if not changed:
        raise ValueError(f"pattern {pattern!r} 未匹配到任何参数")

    return {"op": "weight_scale", "pattern": pattern, "scale": scale, "params": changed}


@torch.no_grad()
def gn_gain_rescale(model: nn.Module, pattern: str, scale: float) -> dict:
    """只缩放 GroupNorm / LayerNorm 的 gain（weight），不动 bias。

    语义：γ ← β·γ。GN 的归一化会把特征重新标准化，所以这一步相当于
    "统一调整某几路通道的有效对比度"，不破坏卷积核本身。

    实现细节：
      - 只匹配 `nn.GroupNorm` / `nn.LayerNorm`：处方写 `'dec2*'` 时，
        只有 dec2 块内的归一化层会命中（卷积、ReLU 不参与）；
      - `m.weight is not None` 是必要判断：`affine=False` 的归一化层没有增益。
    """
    if scale <= 0:
        raise ValueError(f"scale 须为正数，收到 {scale}")

    changed = []
    for name, m in model.named_modules():
        if fnmatch(name, pattern) and isinstance(m, (nn.GroupNorm, nn.LayerNorm)):
            if m.weight is not None:
                m.weight.mul_(scale)
                changed.append(f"{name}.weight")

    if not changed:
        raise ValueError(f"pattern {pattern!r} 未匹配到任何 GroupNorm/LayerNorm")

    return {"op": "gn_gain_rescale", "pattern": pattern, "scale": scale, "params": changed}
