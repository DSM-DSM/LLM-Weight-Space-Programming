"""评估指标：MSE / PSNR / SSIM（全部自实现，无第三方依赖）；LPIPS 可选。

约定
----
pred / target 取值 [0,1]，形状 (B,T,H,W) 或 (B,C,H,W)。
指标定义与"为什么本项目只用这三个"见站点背景页 `bg_metrics.html`。

三个实现要点（都有代价，别随手改）
----------------------------------
1. **PSNR 是 MSE 的单调变换**：`10·log10(1/MSE)`。它不提供独立信息，
   报告里并列只是为了与文献单位可比 —— 不要在文章里把它当"第二条证据"。
2. **SSIM 用 11×11 高斯窗（sigma=1.5）**：与原始论文一致；
   窗口必须 `groups=c` 逐通道卷积，否则会把不同通道的统计量混在一起。
3. **LPIPS 惰性导入**：默认不依赖 `lpips` 包（它还会拖 VGG 权重），
   只有调用 `lpips_score` 时才尝试导入并缓存模型。
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

_lpips_model = None  # 惰性缓存：第一次调用 lpips_score 时才加载


def mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """均方误差（对所有元素取平均，单位是像素值的平方）。"""
    return float(torch.mean((pred - target) ** 2).item())


def psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """峰值信噪比：10·log10(data_range² / MSE)。

    完全相同时 MSE=0，返回 +inf（而不是抛错）：闭环里 PSNR 只用于展示，
    不能让它把一次完美复现弄崩。
    """
    e = mse(pred, target)
    if e <= 0:
        return float("inf")
    return 10.0 * math.log10(data_range ** 2 / e)


def _gaussian_window(size: int = 11, sigma: float = 1.5, device=None) -> torch.Tensor:
    """生成 size×size 的归一化二维高斯窗（外积构造，列和/行和均为 1）。"""
    coords = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return torch.outer(g, g)


@torch.no_grad()
def ssim(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """标准 2D SSIM（11×11 高斯窗，sigma=1.5），逐帧计算后取总平均。

    公式（每个窗口）：
        SSIM = ((2μxμy + C1)(2σxy + C2)) / ((μx² + μy² + C1)(σx² + σy² + C2))
        C1 = (0.01·L)², C2 = (0.03·L)²

    实现上用一个卷积同时得到 μ、σ²、σxy：
        μ = W * x
        σx² = W * x² − μx²          （局部方差）
        σxy = W * (x·y) − μx·μy     （局部协方差）
    注意 `groups=c`：每个通道用自己的一份窗，不能跨通道混合。
    """
    if pred.shape != target.shape:
        raise ValueError(f"形状不一致: {tuple(pred.shape)} vs {tuple(target.shape)}")

    # 允许传 (T,H,W) 单样本单通道：补一个 batch 维
    if pred.dim() == 3:
        pred, target = pred.unsqueeze(0), target.unsqueeze(0)

    b, c, h, w = pred.shape
    device = pred.device
    window = _gaussian_window(device=device).expand(c, 1, 11, 11)   # (c,1,11,11)，逐通道卷积核

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    p = pred.float()      # 统一升到 fp32：AMP 下 fp16 的方差会掉精度
    t = target.float()

    if h < 11 or w < 11:
        raise ValueError(f"SSIM 要求空间尺寸 >= 11，收到 {h}x{w}")

    mu1 = F.conv2d(p, window, groups=c)
    mu2 = F.conv2d(t, window, groups=c)

    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2

    # 用 E[x²] − E[x]² 计算局部方差/协方差（比直接求方差省一次卷积）
    sigma1_sq = F.conv2d(p * p, window, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(t * t, window, groups=c) - mu2_sq
    sigma12 = F.conv2d(p * t, window, groups=c) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / \
               ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return float(ssim_map.mean().item())


def lpips_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    """可选感知指标；未安装 lpips 包时给出明确提示。

    注意输入范围：lpips 期望 (B,C,H,W) 且取值 [-1,1]，
    所以要把 [0,1] 映射成 `x*2−1`（少这一步会让数值完全失真）。
    本项目默认不算 LPIPS（见报告局限），这里保留接口以便复现他人工作。
    """
    global _lpips_model
    if _lpips_model is None:
        try:
            import lpips  # 可选依赖
        except ImportError as e:
            raise RuntimeError("LPIPS 需要 `pip install lpips`（可选依赖）") from e
        _lpips_model = lpips.LPIPS(net="alex")

    if pred.dim() == 3:
        pred, target = pred.unsqueeze(0), target.unsqueeze(0)

    # lpips 期望 (B,C,H,W) 且取值 [-1,1]
    d = _lpips_model(pred.float() * 2 - 1, target.float() * 2 - 1)
    return float(d.mean().item())


@torch.no_grad()
def evaluate_batch(pred: torch.Tensor, target: torch.Tensor) -> dict:
    """一次前向的指标汇总（LPIPS 单独按需调用，避免默认依赖）。

    这是闭环与评测脚本唯一的指标入口：所有实验数字都从这里出来，
    保证"同一个 pred 在任何脚本里算出同一个数"。
    """
    return {
        "mse": mse(pred, target),
        "psnr": psnr(pred, target),
        "ssim": ssim(pred, target),
    }
