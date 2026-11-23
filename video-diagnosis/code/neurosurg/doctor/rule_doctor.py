"""规则医生（B2 对照臂）：只看诊断报告，按固定规则开处方，不调用任何 LLM。

它的作用是回答一个关键问题："**是不是只要有个会看诊断的东西就够，不需要 LLM？**"
如果规则医生的成绩和 LLM 接近，那 LLM 的"智能"就没有可观测价值。

规则设计（刻意保持简单、可解释、可复现）
----------------------------------------
1. **死通道规则**：按 `dead_ratio_eps` 从高到低排序，超过阈值的块 → `reset_dead_units`；
2. **兜底规则**：若没有块超过阈值，就挑"通道幅值离散度最大"的块做一次轻度增益调整
   （`gn_gain_rescale 0.95`）—— 保证每轮总有动作，不会因为"没什么可修"而空转；
3. **克制**：每轮最多 `max_ops`（默认 2）个操作，与 v2 提示词给 LLM 的约束一致，
   这样 B2 与 Ours 的"处方规模"可比。

与 LLM 医生的公平性约定
----------------------
- 用**同一份诊断报告**（闭环把同一份 `_compact(diag)` 传给两者）；
- 用**同一个执行器**与同一套 Schema（`assert_valid` 在这里也调用）；
- 康复预算参数一致（`REHAB_STEPS = 100`）。
"""

from __future__ import annotations

from ..schema import assert_valid

DEAD_THRESHOLD = 0.02   # 死通道比例阈值：低于它认为"这块不算病"
RESET_EPS = 0.01        # 重置判定阈值（与 LLM 常用值对齐，便于横向对比）
REHAB_STEPS = 100       # 每个操作的康复预算（与闭环的 steps_per_round 一致）
MAX_CHANNELS = 32       # 每块最多重置多少个通道（防止一次把整层打回随机）


def _block_of(relu_name: str) -> str:
    """'enc1.2' -> 'enc1'；用于块级 pattern。

    诊断报告的键是 ReLU 名，而处方的作用域用块名（`enc1*` 能同时命中该块的卷积与 GN）。
    """
    return relu_name.rsplit(".", 1)[0]


def _spread(stats: dict) -> float:
    """通道幅值的离散度：max / mean。

    越大说明"少数通道特别活跃、其余几乎不动"，是通道利用不均衡的信号；
    对这类块做轻度增益调整（0.95）通常无害，也不会大改模型。
    """
    vals = stats.get("per_channel_max") or []
    if not vals:
        return 0.0
    mx = max(vals)
    mean = sum(vals) / len(vals)
    return float(mx / mean) if mean > 1e-12 else 0.0


def prescribe(diag: dict, round_idx: int, max_ops: int = 2) -> dict:
    """按规则生成一条处方（结构与 LLM 处方完全一致，可被同一执行器执行）。

    流程：
        1) 按 dead_ratio_eps 降序扫描 ReLU 层；
        2) 死通道率 ≥ 阈值 → 生成 reset_dead_units（最多 max_ops 个）；
        3) 一旦遇到低于阈值的层就停止（排序保证后面都不会更高）；
        4) 若一个都没生成 → 兜底做一次增益调整。

    返回的 dict 会先过 `assert_valid`：规则医生写错参数同样会被 Schema 拦下，
    保证"对照臂不享受任何特殊待遇"。
    """
    acts = (diag or {}).get("activation", {}) or {}

    # 按死通道率排序（没有该字段的按 0 处理，排到最后）
    ranked = sorted(acts.items(), key=lambda kv: kv[1].get("dead_ratio_eps", 0.0), reverse=True)

    ops: list[dict] = []
    for relu_name, st in ranked:
        if len(ops) >= max_ops:
            break
        if st.get("dead_ratio_eps", 0.0) < DEAD_THRESHOLD:
            break                              # 已按降序，后面的只会更低
        ops.append({"op": "reset_dead_units", "pattern": f"{_block_of(relu_name)}*",
                    "eps": RESET_EPS, "max_channels": MAX_CHANNELS,
                    "finetune_steps": REHAB_STEPS})

    if not ops:
        # 没有死通道：挑幅值离散度最大的块做轻度增益调整
        cand = sorted(acts.items(), key=lambda kv: _spread(kv[1]), reverse=True)
        for relu_name, _st in cand:
            ops.append({"op": "gn_gain_rescale", "pattern": f"{_block_of(relu_name)}*",
                        "scale": 0.95, "finetune_steps": REHAB_STEPS})
            break

    rx = {"round": round_idx, "operations": ops,
          "rationale": "规则医生：按死通道比例与通道幅值离散度排序，定点复位/轻度调增益。"}
    assert_valid(rx)          # 与 LLM 处方同一套校验
    return rx
