"""处方 JSON 的结构定义与硬校验（纯标准库，无第三方依赖）。

定位
----
处方（prescription）是手术闭环里的"合同"：
    医生（LLM / 规则 / 随机采样器）只能输出符合本 Schema 的结构化 JSON；
    执行层 `ops.surgery.apply_prescription` 先 `assert_valid` 通过、再动手。

为什么把 Schema 写成"声明式表"而不是一堆 if
--------------------------------------------
1. 单一事实来源：`OP_SPECS` 同时被三处使用 —— 校验（本文件）、LLM 提示词
   （`ops_summary_for_prompt`）、以及单元测试；改一处即可全局生效。
2. LLM 友好：提示词里直接列出"必填/可选/范围"，模型不需要猜参数名。
3. 可审计：任何一次执行前都有一份"可 diff 的规格"，而不是散落在各原语里的检查。

设计上的三条硬约定
------------------
- 每个操作都必须有 `pattern`（用 fnmatch 通配，如 `dec2*`），因为作用域是手术的
  第一要素；没有作用域的"全局手术"风险太大，我们不给这个口子。
- 数值字段一律有闭区间检查（如 sparsity ∈ [0, 0.9)），避免 LLM 写出 `sparsity=1.0`
  这种"把整层清零"的自杀式处方。
- 未知字段直接报错（而不是忽略）：拼写错误（`sparsiy`）会被当场抓住，
  不会静默变成"没有剪枝"。
"""

from __future__ import annotations

import re
from typing import Any

# ---------------------------------------------------------------------------
# 操作库规格表
# ---------------------------------------------------------------------------
# 结构说明（每个操作一项）：
#   "required": {字段名: 类型}  —— 缺了直接判非法
#   "optional": {字段名: 类型}  —— 可给可不给
#   "ranges":   {字段名: (lo, hi, 含lo?, 含hi?)} —— 数值范围
#
# `finetune_steps` 出现频率最高，含义是"这个破坏性操作自带多少步康复预算"，
# 闭环会从总预算里扣减它，保证各臂口径一致。
OP_SPECS: dict[str, dict[str, Any]] = {
    # 幅度剪枝：按 |w| 把最小的那部分精确置零
    "magnitude_prune": {
        "required": {"pattern": str, "sparsity": float},
        "optional": {"scope_global": bool, "finetune_steps": int},
        "ranges": {"sparsity": (0.0, 0.9, True, False),        # [0, 0.9)：不允许剪光
                   "finetune_steps": (0, 2000, True, True)},
    },
    # 权重整体缩放：W ← αW，α=1 是恒等操作
    "weight_scale": {
        "required": {"pattern": str, "scale": float},
        "optional": {"finetune_steps": int},
        "ranges": {"scale": (0.1, 10.0, True, True),
                   "finetune_steps": (0, 2000, True, True)},
    },
    # 只调 GroupNorm 的逐通道增益（最温和的手术）
    "gn_gain_rescale": {
        "required": {"pattern": str, "scale": float},
        "optional": {"finetune_steps": int},
        "ranges": {"scale": (0.1, 10.0, True, True),
                   "finetune_steps": (0, 2000, True, True)},
    },
    # SVD 低秩近似：保留秩 = round(min(shape) × rank_ratio)
    "svd_lowrank": {
        "required": {"pattern": str, "rank_ratio": float},
        "optional": {"finetune_steps": int},
        "ranges": {"rank_ratio": (0.05, 1.0, True, True),
                   "finetune_steps": (0, 2000, True, True)},
    },
    # 死通道重初始化（唯一带随机性的操作）
    "reset_dead_units": {
        "required": {"pattern": str, "eps": float},
        "optional": {"finetune_steps": int, "max_channels": int},
        "ranges": {"eps": (1e-6, 0.1, True, True),
                   "finetune_steps": (0, 2000, True, True),
                   "max_channels": (1, 4096, True, True)},      # 一次最多重置多少通道
    },
    # 只解冻指定参数做微调（等价"小步全量微调"，是受限编辑里最强的一档）
    "selective_unfreeze": {
        "required": {"pattern": str, "lr": float},
        "optional": {"steps": int},
        "ranges": {"lr": (1e-6, 0.1, True, True),
                   "steps": (1, 2000, True, True)},
    },
}

class PrescriptionError(ValueError):
    """处方不合法（由 `assert_valid` 抛出，闭环会把它回传给医生让其重写）。"""


def _check_number(key: str, value: Any, rng: tuple | None) -> str | None:
    """检查数值是否落在 (lo, hi) 区间内；返回错误信息或 None。

    区间用四元组表示开闭：`(lo, hi, 含lo, 含hi)`，因为 `sparsity` 需要左闭右开
    （0 合法、1 非法），而 `scale` 两端都闭。
    """
    if rng is None:
        return None
    lo, hi, inc_lo, inc_hi = rng
    ok = (value >= lo if inc_lo else value > lo) and (value <= hi if inc_hi else value < hi)
    return None if ok else f"字段 {key}={value} 超出允许范围 [{lo}, {hi}]（含端点：{inc_lo},{inc_hi}）"


def validate_prescription(rx: Any) -> list[str]:
    """校验一份处方，返回**全部**错误（空列表 = 合法）。

    为什么返回错误列表而不是抛异常：闭环需要把错误原文回传给 LLM 让它自己修，
    一次给全所有问题比"报一个改一个"少几轮往返。

    顶层字段约定：
        round        int，>=0，表示第几轮（用于日志对齐）
        operations   list，非空，每个元素是一个操作
        rationale    可选 str，医生的推理（仅记录，不执行）
        budget_note  可选 str，预算说明（仅记录）
    """
    errors: list[str] = []

    # ---- 顶层 ----
    if not isinstance(rx, dict):
        return ["处方必须是 JSON 对象"]
    if "round" not in rx or not isinstance(rx["round"], int) or rx["round"] < 0:
        errors.append("缺少合法的整数字段 round（>=0）")

    ops = rx.get("operations")
    if not isinstance(ops, list) or len(ops) == 0:
        errors.append("operations 必须是非空列表")
        return errors                     # 后面逐操作检查已无意义，提前返回

    # ---- 逐操作 ----
    for i, op in enumerate(ops):
        if not isinstance(op, dict):
            errors.append(f"operations[{i}] 必须是对象")
            continue

        name = op.get("op")
        if name not in OP_SPECS:
            # 未注册的操作：直接拒绝（LLM 不能发明原语）
            errors.append(f"operations[{i}].op={name!r} 不在操作库 {sorted(OP_SPECS)} 中")
            continue

        spec = OP_SPECS[name]
        allowed = set(spec["required"]) | set(spec["optional"])

        # (a) 必需字段是否齐全
        for key in spec["required"]:
            if key not in op:
                errors.append(f"operations[{i}] 缺少必需字段 {key}")

        # (b) 每个给出的字段：未知字段 / 类型 / 范围
        for key, val in op.items():
            if key == "op":
                continue
            if key not in allowed:
                errors.append(
                    f"operations[{i}] 含未知字段 {key}（操作 {name} 只允许 {sorted(allowed)}）"
                )
                continue

            want = spec["required"].get(key) or spec["optional"].get(key)

            if want is bool:
                # 注意 bool 是 int 的子类，必须单独判，否则 True/False 会被当成整数放行
                if not isinstance(val, bool):
                    errors.append(f"operations[{i}].{key} 必须是布尔值")

            elif want is int:
                # 同样要排除 bool（isinstance(True, int) == True）
                if not isinstance(val, int) or isinstance(val, bool):
                    errors.append(f"operations[{i}].{key} 必须是整数")

            elif want is float:
                # 允许写整数（sparsity 写 0 而不是 0.0），但不能是 bool
                if not isinstance(val, (int, float)) or isinstance(val, bool):
                    errors.append(f"operations[{i}].{key} 必须是数值")
                else:
                    errors.append(_check_number(f"operations[{i}].{key}", float(val), spec["ranges"].get(key)) or "")

            elif want is str:
                # pattern：必须是合法的通配字符串
                if not isinstance(val, str) or not re.fullmatch(r"[\w.*?\[\]-]+", val or ""):
                    errors.append(
                        f"operations[{i}].{key} 必须是合法的通配模式字符串（字母数字._*?-）"
                    )

    return [e for e in errors if e != ""]


def assert_valid(rx: Any) -> None:
    """校验失败时抛 `PrescriptionError`（闭环捕获后回传给医生重试）。"""
    errors = validate_prescription(rx)
    if errors:
        raise PrescriptionError("; ".join(errors))


def ops_summary_for_prompt() -> str:
    """生成给 LLM 系统提示用的操作库摘要。

    这是"单一事实来源"的第三个用途：提示词里的参数规格不再手抄，
    而是直接由 `OP_SPECS` 渲染，改 Schema 就自动改提示词，避免两者漂移。
    """
    lines = []
    for name, spec in OP_SPECS.items():
        req = ", ".join(sorted(spec["required"]))
        opt = ", ".join(sorted(spec["optional"])) or "-"
        rng = "; ".join(f"{k}: {v[0]}~{v[1]}" for k, v in spec["ranges"].items()) or "-"
        lines.append(f"- {name}: 必填[{req}] 可选[{opt}] 范围[{rng}]")
    return "\n".join(lines)
