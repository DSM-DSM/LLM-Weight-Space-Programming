"""处方执行入口：校验 → 逐条执行手术 → 返回执行报告。

它在闭环里的位置
----------------
    体检（diagnostics）→ 开方（doctor）→ **校验与执行（本文件）** → 康复 → 门控

本文件只做两件事：
    1. 执行前先 `assert_valid(rx)`：Schema 不合法的处方根本进不来；
    2. 逐条执行 6 个原语，并把"真正改到了谁"（touched）与"康复该练谁"（rehab）
       写进执行报告 —— 后两者是闭环做康复与审计的唯一依据。

两个必须理解的实现决定
----------------------
(1) **执行层容错**：Schema 合法但作用域匹配不到东西（例如处方写 `dec9*`）时，
    不抛异常、不中断整轮，而是记一条 `skipped` 并继续。理由：一轮手术里有多个
    操作，不能因为其中一个写错就丢掉前面已经生效的部分（而且回滚门控会兜底）。
(2) **selective_unfreeze 特殊对待**：它不"改值"，只是把参数设为可训练并给出 lr，
    所以它的 touched 为空（没有参数被改写），执行报告里也不追加 touched/rehab 字段，
    康复阶段由闭环直接按它自己的 pattern 训练。
"""

from __future__ import annotations

import fnmatch

import torch
import torch.nn as nn

from ..schema import PrescriptionError, assert_valid
from .lowrank import svd_lowrank
from .prune import magnitude_prune
from .registry import names_touched_by_op, owner_conv_of_relu, rehab_names_for_op
from .rescale import gn_gain_rescale, weight_scale
from .reset import reset_channels
from .unfreeze import selective_unfreeze


def _dead_channels_from_diag(
    model: nn.Module, diag: dict, pattern: str, eps: float, max_channels: int
) -> dict[str, list[int]]:
    """从诊断报告里挑出"死通道"，返回 {卷积名: [通道号...]}。

    reset_dead_units 是唯一依赖诊断数据的操作：它必须知道"哪些通道死了"。

    匹配逻辑的一个细节：报告里的键是 **ReLU 名**（形如 `enc1.2`），
    而处方写的 pattern 通常针对**块名**（`enc1` 或 `enc*`）。所以这里先取
    ReLU 名去掉最后一段得到的块名去匹配 pattern，再用 `owner_conv_of_relu`
    把 ReLU 映射回"产生这路激活的卷积"。

    超过 `max_channels` 时按"死得最透"（通道最大激活最小）优先保留 ——
    一次手术不该把所有死通道都重置，那等于把整层打回随机初始化。
    """
    acts = (diag or {}).get("activation") or {}
    candidates: list[tuple[float, str, int]] = []      # (通道最大激活, 卷积名, 通道号)

    for relu_name, info in acts.items():
        block_name = relu_name.rsplit(".", 1)[0]       # 'enc1.2' -> 'enc1'
        if not fnmatch.fnmatch(block_name, pattern):
            continue
        conv = owner_conv_of_relu(model, relu_name)    # ReLU -> 产生它的卷积
        if conv is None:
            continue
        conv_name, _ = conv
        for i, v in enumerate(info.get("per_channel_max") or []):
            if float(v) < eps:                         # 整批最大激活都低于 eps = 死
                candidates.append((float(v), conv_name, i))

    candidates.sort(key=lambda t: t[0])                # 死得最透的排最前
    result: dict[str, list[int]] = {}
    for _, conv_name, ch in candidates[:max_channels]:
        lst = result.setdefault(conv_name, [])
        if ch not in lst:
            lst.append(ch)
    return result


@torch.no_grad()
def apply_prescription(model: nn.Module, rx: dict, diag: dict | None = None) -> dict:
    """执行一条处方，返回执行报告（可直接写进 JSONL 供审计）。

    参数：
        model: 被手术的模型（就地修改）
        rx:    已通过 Schema 的处方 dict
        diag:  诊断报告（reset_dead_units 需要；其余操作可为 None）

    返回：
        {
          "round": 3,
          "operations": [
            {"op": "gn_gain_rescale", "pattern": "dec2*", "changed": [...],
             "touched": ["dec2.0.weight", ...], "rehab": [...]},
            {"op": "reset_dead_units", "skipped": True, "reason": "..."},   # 容错示例
            ...
          ]
        }

    注意 `@torch.no_grad()`：手术是"改参数数值"，不需要梯度，也不需要计算图。
    """
    assert_valid(rx)                                    # 合同检查（不合法直接抛）
    report: dict = {"round": rx.get("round"), "operations": []}

    for op in rx["operations"]:
        name = op["op"]

        # 先算出"这个操作会碰到谁"（selective_unfreeze 不改值，故不参与）
        touched = names_touched_by_op(model, op) if name != "selective_unfreeze" else []

        try:
            # ---- 逐原语分派：每个分支只做"数值操作"，不做任何决策 ----
            if name == "magnitude_prune":
                r = magnitude_prune(model, op["pattern"], op["sparsity"],
                                    op.get("scope_global", False))

            elif name == "weight_scale":
                r = weight_scale(model, op["pattern"], op["scale"])

            elif name == "gn_gain_rescale":
                r = gn_gain_rescale(model, op["pattern"], op["scale"])

            elif name == "svd_lowrank":
                r = svd_lowrank(model, op["pattern"], op["rank_ratio"])

            elif name == "reset_dead_units":
                # 先由诊断报告判定哪些通道死，再交给 reset_channels 重初始化
                dead = _dead_channels_from_diag(
                    model, diag or {}, op["pattern"], op["eps"],
                    op.get("max_channels", 256),
                )
                detail = [reset_channels(model, conv_name, channels)
                          for conv_name, channels in dead.items()]
                r = {"op": "reset_dead_units", "eps": op["eps"], "reset": detail}

            elif name == "selective_unfreeze":
                r = selective_unfreeze(model, op["pattern"], op["lr"])
                r["op"] = "selective_unfreeze"

            else:                                       # Schema 已保证到不了这里
                raise PrescriptionError(f"未知操作 {name}")

        except ValueError as e:
            # 执行期错误（如 pattern 匹配不到、通道越界）→ 记为 skipped 并继续。
            # 这是**故意**的：一轮多操作，不能因一处失手丢掉整轮。
            r = {"op": name, "pattern": op.get("pattern"),
                 "skipped": True, "reason": str(e)}

        # 把作用域信息（touched / rehab）附在报告里；selective_unfreeze 不附
        report["operations"].append(
            r if name == "selective_unfreeze"
            else {**r, "touched": touched,
                  "rehab": rehab_names_for_op(model, op, touched)}
        )

    return report
