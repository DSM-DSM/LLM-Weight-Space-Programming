"""手术原语：选择性解冻（"手术式微调"的参数组配方）。

容易误解的一点：**本文件不训练任何东西。**
它只负责把模型切成"可训练 / 冻结"两半，并返回一个带 lr 的优化器参数组；
真正的训练步数由闭环编排层（`scripts/run_surgery_loop.py`）控制 ——
这样各臂的微调预算才能严格可比（预算口径统一在编排层）。

三个入口，用途不同：
    selective_unfreeze(model, pattern, lr)    —— 处方里的原语，按 pattern 解冻
    unfreeze_patterns(model, [pat...], lr)    —— 多 pattern 联合解冻（早期做法）
    unfreeze_names(model, [name...], lr)      —— 按**参数名**精确解冻（康复范围用）

关键区别（本项目的一个核心修复点）：
    pattern 解冻会连带解冻整块参数，容易把"轻量编辑"变成"全量微调"；
    names 解冻只碰指定参数（来自 `names_touched_by_op` 的精确集合），
    因此康复不会偷偷扩大范围。
"""

from __future__ import annotations

import torch.nn as nn

from .registry import iter_matched_params  # noqa: F401  （保留给外部按名匹配用）


def selective_unfreeze(model: nn.Module, pattern: str, lr: float) -> dict:
    """冻结全部参数、只解冻匹配 pattern 的参数（对应处方里的 selective_unfreeze）。

    返回的 `param_groups` 可直接喂给优化器：
        opt = torch.optim.AdamW(result["param_groups"])
    """
    return unfreeze_patterns(model, [pattern], lr)


def unfreeze_patterns(model: nn.Module, patterns: list[str], lr: float) -> dict:
    """冻结全部参数，解冻匹配任一 pattern 的参数（多块联合康复用）。

    失败兜底很重要：若没有任何 pattern 命中，会先把**全部参数恢复可训练**
    再抛错 —— 否则模型会停在全冻结状态，后续训练静默地什么都不学。
    """
    from fnmatch import fnmatch

    if lr <= 0:
        raise ValueError(f"lr 须为正数，收到 {lr}")
    if not patterns:
        raise ValueError("patterns 不能为空")

    # 第一步：先全部冻结，保证结果是"只解冻我指定的"，而不是在原状态上再放开
    for _, p in model.named_parameters():
        p.requires_grad_(False)

    # 第二步：按 pattern 解冻
    group = []
    names = []
    for name, p in model.named_parameters():
        if any(fnmatch(name, pat) for pat in patterns):
            p.requires_grad_(True)
            group.append(p)
            names.append(name)

    if not group:
        for _, p in model.named_parameters():      # 兜底：别把模型留在全冻结状态
            p.requires_grad_(True)
        raise ValueError(f"patterns {patterns!r} 未匹配到任何参数")

    return {"param_groups": [{"params": group, "lr": lr}], "unfrozen": names,
            "patterns": list(patterns), "lr": lr}


def unfreeze_names(model: nn.Module, names: list[str], lr: float) -> dict:
    """冻结全部参数，只解冻**指定的参数名**（康复阶段的主力入口）。

    names 来自 `registry.names_touched_by_op` / `rehab_names_for_op`：
    即"这次手术真正碰过的参数"（或它所在基本块）。

    与 pattern 版的关键差别：不会因为通配符过宽而顺带解冻无关参数 ——
    这正是"康复范围泄漏" bug 的修复点。
    """
    if lr <= 0:
        raise ValueError(f"lr 须为正数，收到 {lr}")

    want = set(names)
    if not want:
        raise ValueError("names 不能为空")

    all_params = dict(model.named_parameters())
    missing = want - set(all_params)
    if missing:
        # 名字写错时立刻报错，而不是"解冻了个寂寞"
        raise ValueError(f"参数名不存在：{sorted(missing)[:3]}")

    for _, p in model.named_parameters():
        p.requires_grad_(False)

    group = []
    got = []
    for name in sorted(want):                      # 排序：同一批名字的优化器顺序稳定
        p = all_params[name]
        p.requires_grad_(True)
        group.append(p)
        got.append(name)

    return {"param_groups": [{"params": group, "lr": lr}], "unfrozen": got, "lr": lr}


def unfreeze_all(model: nn.Module) -> None:
    """恢复全部参数可训练（闭环每轮结束 / 异常退出时的兜底）。

    没有这一步，一次失败的康复会让模型永久停在全冻结状态，
    下一轮"全量微调臂"就会静默地什么都不学 —— 这类 bug 极难从日志看出来。
    """
    for _, p in model.named_parameters():
        p.requires_grad_(True)
