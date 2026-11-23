"""影像检查（诊断模块）：给"外科医生"看的结构化报告。

定位
----
闭环第一步。它回答两个问题：**这个模型哪里有病**、**该往哪个方向动刀**。
输出是一份纯 JSON 的"体检报告"，喂给 LLM 或规则医生。

三条设计原则
------------
1. **只有数值与结构，没有自由文本**：同一模型状态必然产出同一份报告，
   LLM 的输入可复现、可 diff（这是"把 LLM 当决策器"的前提）。
2. **不做判断，只做测量**：报告不写"建议剪 dec2"，只写 dec2 的有效秩是 2.4；
   判断留给医生（LLM / 规则 / 随机）。
3. **测量成本可控**：一批数据、一步反传，能在闭环里每轮都算一次。

七类信号（对应报告字段）
------------------------
    params.*.l2 / abs_q25..q75            权重范数分布
    modules.*.top_sv / effective_rank     奇异值谱与有效秩
    activation.*.dead_ratio_strict/_eps   死单元比例（两个阈值口径）
    activation.*.mean / per_channel_max   激活统计（两域各跑一次即可算漂移）
    grad_l2.*                             逐层梯度范数
    worst[]                               最差样本（逐样本 MSE）
    jitter_mean / jitter_max              帧间抖动

一个常见误解
------------
"激活漂移"（域 A vs 域 B）不是单独一个函数：本模块只算**给定一批数据**的统计，
漂移要调用方对两个域各调一次再比较。这样"测量"与"比较"分离，口径不在函数里藏着。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .ops.registry import owner_conv_of_relu


@torch.no_grad()
def weight_stats(model: nn.Module, pattern: str = "*", top_sv: int = 5) -> dict:
    """每个参数的 L2 范数与 |w| 分位数；每个 Conv2d/Linear 的 top 奇异值与有效秩。

    参数：
        pattern: 只统计名字匹配的参数/模块（默认全部）
        top_sv:  记录前多少个奇异值

    返回：
        {"params":  {参数名: {"l2", "abs_q25", "abs_q50", "abs_q75"}},
         "modules": {模块名: {"top_sv": [...], "effective_rank": ...}}}

    两个实现细节（都踩过坑）：
      - `torch.quantile` 的分位张量必须与输入**同设备**，否则 GPU 上报错；
      - 元素太少的张量（numel<=4）没有"分布"可言，用均值代替分位数。
    """
    import fnmatch

    out: dict = {"params": {}, "modules": {}}

    # ---- 逐参数：L2 范数 + |w| 的 25/50/75 分位 ----
    for name, p in model.named_parameters():
        if not fnmatch.fnmatch(name, pattern):
            continue
        flat = p.detach().abs().reshape(-1).float()
        q = torch.quantile(flat, torch.tensor([0.25, 0.5, 0.75],
                                              device=flat.device)) if p.numel() > 4 else None
        out["params"][name] = {
            "l2": float(p.detach().norm()),
            "abs_q25": float(q[0]) if q is not None else float(p.detach().abs().mean()),
            "abs_q50": float(q[1]) if q is not None else float(p.detach().abs().mean()),
            "abs_q75": float(q[2]) if q is not None else float(p.detach().abs().mean()),
        }

    # ---- 逐模块：奇异值谱 + 有效秩 ----
    for name, m in model.named_modules():
        if not fnmatch.fnmatch(name, pattern):
            continue
        if isinstance(m, (nn.Conv2d, nn.Linear)) and m.weight.dim() >= 2:
            # 卷积核 (C_out, C_in, k, k) 摊平成 (C_out, C_in*k*k) 才能做 SVD
            mat = m.weight.detach().reshape(m.weight.shape[0], -1).float()
            sv = torch.linalg.svdvals(mat)

            # 有效秩 = 参与度：全等奇异值 -> 等于秩；只有一个非零 -> 约等于 1。
            # 先除以 σ.max() 只为数值稳定（该比值本身与整体缩放无关）。
            eff_rank = float((sv / sv.max()).clamp_min(1e-12).pow(2).sum()
                             / (sv / sv.max()).clamp_min(1e-12).pow(4).sum()) if sv.numel() else 0.0
            out["modules"][name] = {
                "top_sv": [float(v) for v in sv[:top_sv]],
                "effective_rank": eff_rank,
            }

    return out


@torch.no_grad()
def collect_activation_stats(model: nn.Module, x: torch.Tensor) -> dict:
    """一批输入上每个 ReLU 的激活统计：均值、死通道率（两种阈值口径）、逐通道最大激活。

    返回 {"activation": {relu 名: {"mean", "per_channel_max",
                                   "dead_ratio_strict", "dead_ratio_eps"}}}。

    为什么用 hook 而不是改模型：诊断不该侵入模型结构，换模型也不用改诊断代码。

    为什么用"整批最大激活"而不是平均：平均会被偶发强激活拉高，
    把实际已死的通道误判为存活；判死语义应等价于"从未激活过"。

    为什么给两个 dead_ratio：
        _strict 用 1e-6（严格意义的"从未激活"）；
        _eps    用 1e-3（工程意义的"几乎没用"）。
    两个口径都给，医生可以按需要引用；reset_dead_units 自己按处方里的 eps 再判一次。
    """
    model.eval()
    store: dict[str, dict] = {}
    handles = []

    def make_hook(name: str):
        """为某个 ReLU 层生成 forward hook（闭包捕获该层名字，供报告按名索引）。"""
        def hook(_mod, _inp, out):
            """hook 本体：把这一层的激活统计写进外层 store。"""
            # (B,C,H,W)：每通道在整批样本 + 全空间上的最大激活
            ch_max = out.amax(dim=(0, 2, 3)) if out.dim() == 4 else out.amax(dim=0)
            store[name] = {
                "mean": float(out.mean()),
                "per_channel_max": [float(v) for v in ch_max],
            }
        return hook

    for name, m in model.named_modules():
        if isinstance(m, nn.ReLU):
            handles.append(m.register_forward_hook(make_hook(name)))
    try:
        model(x)
    finally:
        # 必须移除 hook：否则同一模块被重复注册，内存泄漏且统计翻倍
        for h in handles:
            h.remove()

    for info in store.values():
        ch_max = info["per_channel_max"]
        dead = sum(1 for v in ch_max if v < 1e-6)
        info["dead_ratio_strict"] = dead / max(1, len(ch_max))
        info["dead_ratio_eps"] = sum(1 for v in ch_max if v < 1e-3) / max(1, len(ch_max))
    return {"activation": store}


def grad_norms(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
               loss_fn=None) -> dict:
    """单步反传后每层参数的梯度 L2（"哪一层还想学"的信号）。

    用途：梯度接近 0 说明该层已饱和，动它收益小；梯度大说明它对新域敏感，
    改它风险也大。两者都是处方该参考的信息。

    实现注意：函数首尾都 `zero_grad`，保证"进来时干净、走时也干净"，
    不会把梯度泄漏给调用方（闭环里的康复步骤依赖干净的梯度状态）。
    """
    if loss_fn is None:
        loss_fn = nn.MSELoss()
    model.zero_grad(set_to_none=True)
    loss = loss_fn(model(x), y)
    loss.backward()
    out = {name: float(p.grad.norm()) for name, p in model.named_parameters()
           if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return {"grad_l2": out, "loss": float(loss.detach())}


@torch.no_grad()
def worst_samples(model: nn.Module, xs: torch.Tensor, ys: torch.Tensor, k: int = 8) -> dict:
    """按逐样本 MSE 挑出最差的 k 个（报告与 LLM 都能看到"重灾区"）。

    为什么只报索引与数值、不报图像：报告要是"可复现的纯数字"；
    把关键帧喂给多模态模型是设计里的消融开关，默认关闭。
    """
    errs = []
    for i in range(xs.shape[0]):
        pred = model(xs[i:i + 1])
        errs.append(float(torch.mean((pred - ys[i:i + 1]) ** 2)))
    order = sorted(range(len(errs)), key=lambda i: errs[i], reverse=True)[:k]
    return {"worst": [{"index": int(i), "mse": errs[i]} for i in order]}


@torch.no_grad()
def temporal_jitter(pred: torch.Tensor) -> dict:
    """预测帧间差分能量：伪影/抖动的粗指标。pred: (B,T,H,W)。

    注意这是对**预测**算的；要和真值的抖动量对比才有判读意义
    （抖动高但真值也高，说明是数据本身在快速变化）。
    """
    if pred.shape[1] < 2:
        return {"jitter_mean": 0.0}
    d = (pred[:, 1:] - pred[:, :-1]).abs()
    return {"jitter_mean": float(d.mean()), "jitter_max": float(d.max())}


def build_report(model: nn.Module, x: torch.Tensor, y: torch.Tensor | None = None) -> dict:
    """组装完整诊断报告（喂给医生的唯一入口）。

    有标签时额外算梯度/最差样本/抖动（需要真实目标）；无标签时只算权重与激活。
    返回的 dict 会先被压缩到 5 位小数，再写进 LLM 提示词。
    """
    report: dict = {}
    report.update(weight_stats(model))                     # 权重谱 + 奇异值
    report.update(collect_activation_stats(model, x))      # 激活 + 死通道
    if y is not None:
        report.update(grad_norms(model, x, y))             # 梯度（内部自行 zero_grad）
        report.update(worst_samples(model, x, y, k=min(8, x.shape[0])))
        report.update(temporal_jitter(model(x)))           # 帧间抖动
    return report
