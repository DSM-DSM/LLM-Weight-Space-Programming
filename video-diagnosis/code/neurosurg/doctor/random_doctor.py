"""随机处方医生（基准 B3）：在**合法**处方空间内均匀采样。

它要回答两个质疑：
    ① "闭环能不能不依赖 API 跑通？" —— 能，random 医生就是最小可运行版；
    ② "是不是随便动动权重也有效？" —— 这个臂给出"随机手术"的下界。

设计要点
--------
- **只采合法参数**：参数从 `OP_SPECS` 的范围里采（与 LLM 受同一套约束），
  所以随机臂不是"乱来"，而是"在合法空间里瞎选"；
- **pattern 池限定在模型真实块名**：`enc9*` 这种不存在的块会被采样器直接排除，
  避免大量处方变成"匹配不到 → skipped"的空转；
- **lr 用对数均匀**：学习率跨数量级，线性采样会让 9e-5 这种值几乎不可能出现；
- **约一半概率带可选字段**（如 `finetune_steps`）：这样随机臂里既会有"带康复"的处方，
  也会有"不带康复"的处方，能顺带暴露康复机制的作用。
"""

from __future__ import annotations

import numpy as np

from ..schema import OP_SPECS

# 默认模式池：MiniSimVP 的块名（调用方可传自己的池）
DEFAULT_PATTERNS = ["stem*", "enc1*", "enc2*", "mid*", "dec1*", "dec2*", "head*"]
GN_PATTERNS = ["stem*", "enc1*", "enc2*", "mid*", "dec1*", "dec2*"]  # head 无 GN


def _uniform_in(rng: np.random.Generator, rng_spec: tuple) -> float:
    """在 schema 给出的区间里均匀采样，并把端点按开闭修正好。

    例如 `(0.0, 0.9, True, False)` 表示 [0, 0.9)：若采到 0.9 要往外挪 1e-9，
    否则会生成一条"参数越界"的处方，被 Schema 拒绝。
    """
    lo, hi, inc_lo, inc_hi = rng_spec
    v = rng.uniform(lo, hi)
    return float(min(max(v, lo + (0 if inc_lo else 1e-9)), hi - (0 if inc_hi else 1e-9)))


def sample_prescription(rng: np.random.Generator, round_idx: int,
                        patterns: list[str] | None = None,
                        max_ops: int = 3) -> dict:
    """采一条合法处方：1~max_ops 个操作，参数全部落在 schema 允许范围内。

    采样流程：
        1) 随机决定操作个数（1~max_ops）；
        2) 对每个操作：从 6 个原语里均匀抽一个；
        3) pattern：GN 类操作避开没有 GN 的 `head*`；
        4) 必填参数：按 schema 范围采样（lr 走对数均匀）；
        5) 可选参数：各以 50% 概率出现（整数值在范围内取整）。

    返回结构与 LLM 处方完全一致，因此可以走同一个执行器与同一套日志。
    """
    patterns = patterns or DEFAULT_PATTERNS
    n_ops = int(rng.integers(1, max_ops + 1))
    ops: list[dict] = []

    for _ in range(n_ops):
        name = str(rng.choice(sorted(OP_SPECS)))     # sorted：保证不同机器采样顺序一致
        spec = OP_SPECS[name]
        op: dict = {"op": name}

        # pattern：GN 操作必须落在有归一化的块上
        if name == "gn_gain_rescale":
            pattern = str(rng.choice(GN_PATTERNS))
        else:
            pattern = str(rng.choice(patterns))
        op["pattern"] = pattern

        # 必填参数
        for key in spec["required"]:
            if key == "pattern":
                continue
            r = spec["ranges"][key]
            if key in ("lr",):
                # 学习率跨数量级：先在对数区间采指数，再还原
                op[key] = float(10 ** _uniform_in(rng, (-4, -2, True, True)))
            else:
                op[key] = _uniform_in(rng, r)

        # 可选参数：一半概率带上（主要是 finetune_steps，让"有/无康复"都能出现）
        for key in spec["optional"]:
            r = spec["ranges"].get(key)
            if r is None:
                continue
            if rng.random() < 0.5:
                op[key] = int(rng.integers(int(r[0]), int(r[1]) + 1))   # +1：上界取到

        ops.append(op)

    return {"round": int(round_idx), "operations": ops,
            "rationale": "random-baseline", "budget_note": ""}
