"""手术原语：幅度剪枝（magnitude_prune）。

语义（与文献惯例一致，但两处细节是本项目的取舍）
------------------------------------------------
1. **只作用于 dim ≥ 2 的参数**：卷积核/线性权重是矩阵；bias 与 GroupNorm 增益是
   1 维向量，剪它们没有"稀疏化"的意义（把 GN 增益剪成 0 等于关掉整路通道的缩放，
   语义混乱），所以直接跳过。
2. **剪枝条数精确等于 `round(numel × sparsity)`**：
   不用"|w| < 阈值"的写法，因为它有两个致命歧义 ——
     (a) 全等初始化（例如 GN 增益全为 1）时，"最小值的阈值"会把整张量剪光；
     (b) 阈值落在并列值上时，剪掉的条数取决于浮点细节，不可复现。
   改用 `topk(largest=False)` 精确取 k 个索引后，"剪了多少"与配置严格一致，
   这条性质也写成了单元测试。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .registry import iter_matched_params


@torch.no_grad()
def magnitude_prune(model: nn.Module, pattern: str = "*", sparsity: float = 0.1,
                    scope_global: bool = False) -> dict:
    """把作用域内 |w| 最小的部分精确置零。

    参数：
        pattern:      fnmatch 通配（如 `'enc*'`、`'*.weight'`）
        sparsity:     剪枝比例，取值 [0, 1)；0 表示不动（单元测试用它验证逐位不变）
        scope_global: False = 每个参数张量各自剪 sparsity；
                      True  = 作用域内所有参数拼成一个大张量、统一取全局最小的 k 个

    返回执行报告：
        {"per_param": {参数名: {"pruned": k, "total": n}}, "pruned": 总剪枝数, "total": 总元素数}

    注意 `flat = p.reshape(-1)` 之后 `flat[m] = 0.0` 是**原地写**，
    改的是参数张量本身（reshape 视图共享存储），所以不需要再赋值回 p。
    """
    if not (0.0 <= sparsity < 1.0):
        raise ValueError(f"sparsity 须在 [0,1)，收到 {sparsity}")

    # 只有 dim>=2 的参数参与剪枝（bias / GN 增益不剪）
    items = [(n, p) for n, p in iter_matched_params(model, pattern) if p.dim() >= 2]
    if not items:
        raise ValueError(f"pattern {pattern!r} 未匹配到维度>=2 的参数")

    report = {"per_param": {}, "pruned": 0, "total": 0}

    def _zero_by_index(flat: torch.Tensor, idx: torch.Tensor) -> None:
        """按索引把扁平张量里的元素置零（原地）。"""
        flat[idx] = 0.0

    if scope_global:
        # ---- 全局剪枝：所有参数拼一起，取全局最小的 k_total 个 ----
        shapes = [(n, p, p.numel()) for n, p in items]
        total = sum(n_ for _, _, n_ in shapes)
        k_total = int(total * sparsity)

        # 拼成一个大向量。注意 mask 的设备必须与 flat_all 一致（GPU 上跑时容易忘）
        flat_all = torch.cat([p.detach().abs().reshape(-1) for _, p in items])
        mask_all = torch.zeros(total, dtype=torch.bool, device=flat_all.device)
        if k_total > 0:
            idx = torch.topk(flat_all, k_total, largest=False).indices
            mask_all[idx] = True

        # 再把全局 mask 按各参数的区间切回去，逐个原地置零
        offset = 0
        for name, p, n_ in shapes:
            m = mask_all[offset:offset + n_]
            flat = p.reshape(-1)
            flat[m] = 0.0
            zeros = int((flat == 0).sum())      # 仅供调试观察：含原本就是 0 的元素
            report["per_param"][name] = {"pruned": int(m.sum()), "total": n_}
            report["pruned"] += int(m.sum())
            report["total"] += n_
            offset += n_

    else:
        # ---- 逐参数剪枝：每个张量内部各剪 round(n*sparsity) 个 ----
        for name, p in items:
            n_ = p.numel()
            k = int(round(n_ * sparsity))       # 精确条数（不是阈值！）
            flat = p.reshape(-1)
            if k > 0:
                idx = torch.topk(p.detach().abs().reshape(-1), k, largest=False).indices
                _zero_by_index(flat, idx)
            report["per_param"][name] = {"pruned": k, "total": n_}
            report["pruned"] += k
            report["total"] += n_

    return report
