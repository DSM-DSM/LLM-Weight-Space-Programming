"""MiniSimVP：精简版 SimVP 风格视频预测模型（本人独立实现）。

它是整个项目的"病人"。三个身份同时成立：

    1. 一个能用的视频预测模型（4 帧 → 8 帧，64×64 灰度）；
    2. 一个"可被手术"的对象（块命名规整、参数可定位）；
    3. 一个"能被诊断"的对象（GN 有逐通道增益，ReLU 有清晰的死单元语义）。

设计要点（每条都对应一个下游能力）
----------------------------------
- **时间维拼进通道**：输入 4 帧 → 输出 8 帧，主体是纯卷积 U-Net。
  代价是没有显式时序建模；收益是结构简单、训练快、便于定位参数。
- **块命名显式**：`stem/enc1/enc2/mid/dec1/dec2/head`，
  处方里写 `dec2*` 就能精确命中一层（`ops/registry.py` 按名匹配）。
- **归一化用 GroupNorm(8)**：它的 weight 是逐通道标量增益，
  正好是 `gn_gain_rescale` 的靶点；而且 GN 不依赖 batch 统计，小 batch 也稳。
- **激活用 ReLU**：死单元语义清晰（整批最大激活 < ε 即为死），
  对应 `reset_dead_units` 手术。

参数量（3×3 卷积、无 bias；每个 GN 额外 2×通道数 个参数）：

    base=32 → 382,216      base=48 → 856,712      base=96 → 3,413,768

与原始 SimVP 的差别：编码器块是单分支 3×3 卷积（原版是 Inception 风格多分支），
跳连只做两处拼接，归一化从 LayerNorm 换成 GroupNorm —— 后两者都是为"可手术"服务的。
详见站点背景页 `bg_simvp.html` 的逐层表与手算过程。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def conv_block(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    """Conv-GN-ReLU 基本块。

    子模块顺序是**硬约定**，诊断与手术都依赖它：
        index 0 = Conv2d（产生"死通道"的那一层）
        index 1 = GroupNorm(8)（其 weight 就是逐通道增益 γ）
        index 2 = ReLU（名字用于激活统计，如 'enc1.2'）

    改动这个顺序会同时破坏：
        · `registry.owner_conv_of_relu`（ReLU → 卷积的映射）
        · `reset_dead_units`（按 ReLU 的 channel 去重置卷积的 out_channels）
        · 诊断报告里 `activation` 的键名
    """
    return nn.Sequential(
        # bias=False：后面紧跟 GN，bias 会被归一化吸收，省参数
        nn.Conv2d(cin, cout, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(8, cout),          # 8 组：通道数恒为 8 的倍数（c/2c/4c 都满足）
        nn.ReLU(inplace=True),          # inplace 省显存；对诊断无影响（读的是输出）
    )


class MiniSimVP(nn.Module):
    """输入 (B, T_in, H, W)、输出 (B, T_out, H, W)，取值约 [0,1]（Sigmoid 头）。

    结构（base = c，输入 4 帧、输出 8 帧、64×64）：

        stem   Conv(4→c)      @64×64
        enc1   Conv(c→2c, s2)  @32×32
        enc2   Conv(2c→4c, s2) @16×16
        mid    Conv(4c→4c)     @16×16      ← 唯一"最深层"，感受野最大
        dec1   上采样×2 + 拼 enc1 → Conv(6c→2c) @32×32
        dec2   上采样×2 + 拼 stem  → Conv(3c→c) @64×64
        head   Conv(c→8) + Sigmoid

    跳连用 `nearest` 上采样 + 通道拼接（而不是加和）：拼接保留了两路信息，
    便于诊断区分"深层语义"和"浅层细节"各自的状态。
    """

    def __init__(self, in_frames: int = 4, out_frames: int = 8, base: int = 32):
        """建 7 个块；参数含义见类 docstring 的结构表。"""
        super().__init__()
        self.in_frames = in_frames
        self.out_frames = out_frames
        c = base

        self.stem = conv_block(in_frames, c)             # 64x64
        self.enc1 = conv_block(c, 2 * c, stride=2)       # 32x32（stride=2 下采样）
        self.enc2 = conv_block(2 * c, 4 * c, stride=2)   # 16x16
        self.mid = conv_block(4 * c, 4 * c)              # 16x16（不改变分辨率）
        # dec1 的输入通道是 4c（来自 mid）+ 2c（跳连 enc1）
        self.dec1 = conv_block(4 * c + 2 * c, 2 * c)     # 拼接跳连：mid(4c)+enc1(2c)
        # dec2 的输入通道是 2c（来自 dec1）+ c（跳连 stem）
        self.dec2 = conv_block(2 * c + c, c)             # 拼接跳连：dec1(2c)+stem(c)
        self.head = nn.Sequential(
            # 输出通道数 = 要预测的帧数；Sigmoid 把值压到 [0,1]（与数据归一化一致）
            nn.Conv2d(c, out_frames, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向：4 帧堆成 4 通道 → 编码 → 解码 → 输出 8 个通道即 8 帧。"""
        # x: (B, T_in, H, W)，灰度帧堆叠为通道
        if x.dim() != 4:
            raise ValueError(f"期望 4 维输入 (B,T,H,W)，收到 {tuple(x.shape)}")

        s = self.stem(x)                    # 浅层特征（供 dec2 跳连）
        e1 = self.enc1(s)                   # 中尺度（供 dec1 跳连）
        e2 = self.enc2(e1)                  # 最深层输入
        m = self.mid(e2)                    # 最深层

        # 上采样回到 32×32，与 enc1 拼接（跳连 1）
        u1 = F.interpolate(m, scale_factor=2, mode="nearest")
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        # 上采样回到 64×64，与 stem 拼接（跳连 2）
        u2 = F.interpolate(d1, scale_factor=2, mode="nearest")
        d2 = self.dec2(torch.cat([u2, s], dim=1))

        return self.head(d2)                # (B, T_out, H, W)

    def count_params(self) -> int:
        """本模型的可训练参数总量（等价于模块级 count_params）。"""
        return count_params(self)

    @classmethod
    def from_state_dict(cls, state: dict) -> "MiniSimVP":
        """从 state_dict 反推结构（信道数/帧数），避免配置与实际权重不一致。

        推断依据：
            stem.0.weight → (base, in_frames, 3, 3)   ⇒ base 与输入帧数
            head.0.weight → (out_frames, base, 3, 3)  ⇒ 输出帧数

        这个类方法是"权重优先"原则的体现：评测/诊断脚本只信权重本身，
        不相信配置文件里写的 base（两者曾经不一致过，导致加载报错）。
        """
        stem_w = state["stem.0.weight"]   # (base, in_frames, 3, 3)
        head_w = state["head.0.weight"]   # (out_frames, base, 3, 3)
        return cls(in_frames=stem_w.shape[1], out_frames=head_w.shape[0],
                   base=stem_w.shape[0])


def count_params(model: nn.Module) -> int:
    """可训练参数总量（用于报告与预算核算）。

    只统计 `requires_grad=True` 的参数：术后如果还有参数处于冻结状态，
    这里的数字会小于总参数 —— 这正是我们想要的语义（"当前能训多少"）。
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
