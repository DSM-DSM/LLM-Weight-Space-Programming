"""手术原语：SVD 低秩近似（svd_lowrank）。

用途
----
把一个卷积核"压到低秩"：W ≈ U_r Σ_r V_rᵀ，只保留前 r 个奇异方向。
这既是压缩，也是一个**压力测试** —— 如果压到一半秩性能几乎不变，
说明这一层本来就只靠少数方向工作（诊断里的"有效秩"就是它的预测量）。

两处容易忽略的细节
------------------
1. `rank_ratio = 1.0` 时不是恒等操作：
   SVD 重建会引入浮点误差（torch.allclose 级别，但**不是逐位相等**）。
   所以单元测试对它的断言用 allclose，而不是 `torch.equal`。
2. 重建用 `(u[:, :r] * s[:r]) @ vh[:r]`：
   注意是 `s[:r]` 广播到 `u[:, :r]` 的**列**上（乘在行方向），
   写成 `u @ diag(s) @ vh` 也行，但这样更省显存。
"""

from __future__ import annotations

from fnmatch import fnmatch

import torch
import torch.nn as nn


@torch.no_grad()
def svd_lowrank(model: nn.Module, pattern: str, rank_ratio: float) -> dict:
    """把作用域内 Conv2d / Linear 的权重做 SVD 低秩近似。

    参数：
        pattern:    fnmatch 通配（匹配**模块名**，不是参数名）
        rank_ratio: (0,1]，保留秩 = max(1, round(min(out, in·k·k) × rank_ratio))。

    返回：{"op", "pattern", "rank_ratio", "modules": [{module, shape, rank}]}

    为什么 rank 用 `min(mat.shape)` 而不是某一维：
        卷积核摊平后是 (C_out, C_in·k·k)，秩的上界就是这两个维度的较小者；
        用 min 才能保证 `rank_ratio=1.0` 时是"满秩重建"。
    """
    if not (0.0 < rank_ratio <= 1.0):
        raise ValueError(f"rank_ratio 须在 (0,1]，收到 {rank_ratio}")

    changed = []
    for name, m in model.named_modules():
        if not fnmatch(name, pattern):
            continue
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            w = m.weight.data
            # (C_out, C_in, k, k) -> (C_out, C_in*k*k)，才能做矩阵 SVD
            mat = w.reshape(w.shape[0], -1)
            rank = max(1, int(round(min(mat.shape) * rank_ratio)))

            # full_matrices=False：只要前 min(m,n) 个奇异向量，省时省显存
            u, s, vh = torch.linalg.svd(mat, full_matrices=False)
            approx = (u[:, :rank] * s[:rank]) @ vh[:rank]

            # 写回原形状并保持原 dtype（AMP 下权重可能是 fp16/bf16）
            m.weight.data = approx.reshape(w.shape).to(w.dtype)
            changed.append({"module": name, "shape": list(w.shape), "rank": rank})

    if not changed:
        # 匹配不到就报错（由执行层记 skipped），避免"处方写了却没生效"
        raise ValueError(f"pattern {pattern!r} 未匹配到任何 Conv2d/Linear")

    return {"op": "svd_lowrank", "pattern": pattern, "rank_ratio": rank_ratio, "modules": changed}
