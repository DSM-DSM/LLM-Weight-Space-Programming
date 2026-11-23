"""操作库公共工具：按名匹配模块/参数，并计算"这次手术到底碰到了谁"。

这个文件是整个项目**最需要读懂**的一处，原因：

    LLM 开的处方里只写一个 pattern（如 "dec2*"），但执行时真正被改动的参数
    可能只是其中一部分（例如 gn_gain_rescale 只碰归一化层的 weight，不碰卷积核）。
    如果康复阶段按 pattern 去解冻，就会把"轻量编辑"悄悄变成"全量微调"，
    实验结论随之作废。本项目曾因这个 bug 得出过两个错误结论（详见报告 6.6）。

因此本模块提供两类信息：
    1) touched —— 操作**真正改到**的参数名（用于审计与康复范围的基准）；
    2) rehab   —— 康复训练的范围（通常等于 touched，破坏性操作会放宽到"所在基本块"）。

命名约定（与 models/minisimvp.py 一致）：
    conv_block = nn.Sequential(Conv2d, GroupNorm, ReLU)
    所以 "enc1" 是块名，"enc1.0" 是卷积、"enc1.1" 是 GN、"enc1.2" 是 ReLU。
"""

from __future__ import annotations

from fnmatch import fnmatch
from typing import Iterator

import torch.nn as nn


# ----------------------------------------------------------------------------
# 1. 按名匹配：把 pattern 翻译成具体的模块 / 参数
# ----------------------------------------------------------------------------

def match_module_names(model: nn.Module, pattern: str) -> list[str]:
    """返回与 pattern 匹配的模块名列表（'*' 匹配一切）。

    用 `fnmatch` 而不是正则：处方是 LLM 写的，通配符语义（`dec2*`、`*.weight`）
    比正则更容易让它写对，也更容易人工审阅。
    """
    return [name for name, _ in model.named_modules() if fnmatch(name, pattern)]


def iter_matched_params(model: nn.Module, pattern: str) -> Iterator[tuple[str, nn.Parameter]]:
    """迭代与 pattern 匹配的 (参数名, 参数)。

    注意：`named_parameters()` 给出的名字是**参数名**（带 `.weight` / `.bias` 后缀），
    与模块名不同。处方里写 `dec2` 匹配不到参数，必须写 `dec2*` 或 `dec2.0.weight`。
    """
    for name, p in model.named_parameters():
        if fnmatch(name, pattern):
            yield name, p


def owner_conv_of_relu(model: nn.Module, relu_name: str) -> tuple[str, nn.Conv2d] | None:
    """ReLU（如 'enc1.2'）-> 同一块里的第一个 Conv2d（如 'enc1.0'）。

    为什么需要这个映射：诊断报告里"死通道"是按 **ReLU 的输出**统计的，
    但真正要重初始化的是**产生这路激活的卷积核**（通道维度在卷积的 out_channels 上）。
    约定：ReLU 是 conv_block 里最后一个子模块，产生激活的卷积是块内第一个 Conv2d。

    返回 (卷积名, 卷积模块)；找不到时返回 None（调用方应把它记成 skipped，而不是崩溃）。
    """
    parent_name = relu_name.rsplit(".", 1)[0]        # 'enc1.2' -> 'enc1'
    parent = dict(model.named_modules()).get(parent_name)
    if parent is None:
        return None
    for child_name, child in parent.named_children():
        if isinstance(child, nn.Conv2d):
            return f"{parent_name}.{child_name}", child
    return None


# ----------------------------------------------------------------------------
# 2. touched：这个操作**真正会改到**哪些参数
# ----------------------------------------------------------------------------

def names_touched_by_op(model: nn.Module, op: dict) -> list[str]:
    """某操作**真正会改到**的参数名（康复范围与审计都以此为准）。

    逐个原语的含义：
      - gn_gain_rescale：只碰归一化层的增益（`.weight`）。它改的是 γ，不是卷积核；
      - weight_scale / magnitude_prune / svd_lowrank：碰匹配到的权重矩阵（dim>=2，
        因为 bias 与 GN 增益是 1 维，这几类操作按约定不动它们）；
      - reset_dead_units：碰匹配到的卷积的**输出通道**（通道是 out_channels 维度，
        但参数张量整体会变，所以按参数名记录）；
      - selective_unfreeze：不"改值"，但会把参数设为可训练，故按它自己的 pattern 返回。

    这张列表是"防作弊"的关键：康复阶段只允许训练这里列出的参数。
    """
    pattern = op.get("pattern", "*")
    name = op.get("op")

    # 情况 A：只动归一化增益
    if name == "gn_gain_rescale":
        out = []
        for mod_name, m in model.named_modules():
            if (
                isinstance(m, (nn.GroupNorm, nn.LayerNorm))
                and fnmatch(mod_name, pattern)
                and getattr(m, "weight", None) is not None   # 有些层 affine=False，没有 weight
            ):
                out.append(f"{mod_name}.weight")
        return out

    # 情况 B：只动卷积核（重置死通道）
    if name == "reset_dead_units":
        out = []
        for mod_name, m in model.named_modules():
            if isinstance(m, nn.Conv2d) and fnmatch(mod_name, pattern):
                out.append(f"{mod_name}.weight")
        return out

    # 情况 C：其余操作 —— 匹配到的、维度>=2 的参数
    return [n for n, p in iter_matched_params(model, pattern) if p.dim() >= 2]


# ----------------------------------------------------------------------------
# 3. rehab：康复阶段允许训练的范围
# ----------------------------------------------------------------------------

def rehab_names_for_op(model: nn.Module, op: dict, touched: list[str]) -> list[str]:
    """康复训练范围（比"改到的参数"略宽，但绝不许退化成全量微调）。

    两条规则，来自两次踩坑：

    (1) gn_gain_rescale 只康复增益本身。
        调 γ 不需要卷积配合；如果放宽到整块，轻量编辑就变成了全量微调 —— 这就是
        "康复范围泄漏" bug：曾让"只调增益"的臂实际训练了全部参数，导致错误的结论。

    (2) 其余破坏性操作放宽到"所在基本块"（参数名的第一段，如 'dec2'）。
        剪枝/低秩/重置会破坏块内协同（卷积、GN、下一层一起构成的变换），
        只练被改的那一个权重是练不回来的，必须给它一点邻居空间。

    参数：
        touched: names_touched_by_op 的结果（空列表时原样返回，调用方据此跳过康复）。
    """
    # 空 touched 或"温和操作"：康复范围 = 改动范围
    if not touched or op.get("op") == "gn_gain_rescale":
        return touched

    # 破坏性操作：把名字的第一段当作"基本块"，整块康复
    blocks = {n.split(".")[0] for n in touched}          # {'dec2', 'mid'}
    return [
        pname for pname, _ in model.named_parameters()
        if pname.split(".")[0] in blocks
    ]
