"""训练循环：域 A（双目标运动）与域 B（sprite 剧情）共用的训练/评测入口。

在本项目里的位置
----------------
    scripts/train_domain.py（命令行） → 本文件的 train_model()
    手术闭环里的"康复"步骤也复用这里的损失与评测函数。

两条重要的工程约定（都踩过坑，别改）
------------------------------------
1. **混合精度用 bf16**：fp16 autocast 必须配 GradScaler，否则梯度下溢，
   同一配置下 train loss 会卡在 0.025 左右下不去（bf16 可到 0.017）。
   代码里保留了 fp16 分支并自动启用 scaler，但默认走 bf16。
2. **数据口径统一为 12 帧（4 输入 + 8 目标）**：torchvision 的 MovingMNIST 只有
   10 帧，长度与域 B 不一致，只能作为兜底；正式实验用的是自研生成器的 12 帧数据。
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .eval.metrics import evaluate_batch
from .timing import sync_device
from .models import MiniSimVP, count_params


# ---------------------------------------------------------------------------
# 一、可复现性
# ---------------------------------------------------------------------------

def seed_all(seed: int) -> None:
    """固定 Python / NumPy / PyTorch（含 CUDA）随机种子，并做两项性能设置。

    为什么要在种子里顺手设 TF32 和 cudnn.benchmark：
      - 40 系（含本项目的 5090）之后 TF32 默认关闭，卷积训练会慢数十倍；
      - benchmark=True 让 cudnn 在固定输入尺寸下自动选最快算法，对反复跑同一形状
        的实验收益明显。
    两者都不改变数值语义上"应该"的结果，但会让"同种子是否逐位可复现"依赖硬件，
    所以报告里凡涉及多种子比较，都以"同一台机器上重复跑"为前提。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # 40 系之后 TF32 默认关闭，卷积训练会慢数十倍
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


# ---------------------------------------------------------------------------
# 二、数据载入（两个域统一成 (N,4,64,64) / (N,8,64,64)）
# ---------------------------------------------------------------------------

def load_sprite_npz(path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """把 sprite / 自研运动数据的 npz 切成 (输入 4 帧, 目标 8 帧)，float32 且归一化到 [0,1]。

    输入文件约定：`frames` 形状 (N, 12, 64, 64)、dtype uint8。
    这里顺手把"4/8 切分"写死，保证两个域用完全相同的口径（迁移才是唯一变量）。
    """
    frames = np.load(path)["frames"]  # (N,12,64,64) uint8
    x = torch.from_numpy(frames[:, :4].astype(np.float32) / 255.0)
    y = torch.from_numpy(frames[:, 4:12].astype(np.float32) / 255.0)
    return x, y


def load_movingmnist(root: str | Path = "data", download: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """torchvision MovingMNIST → 输入第 0~3 帧、目标第 4~11 帧（与 sprite 口径一致）。

    注意：torchvision 返回的是 torch.Tensor（uint8），不是 numpy 数组；
    不同版本返回维度可能是 (N,T,1,H,W) 或 (N,T,H,W)，所以要先 squeeze。
    这个函数只作兜底（它只有 10 帧），正式实验用自研生成器。
    """
    from torchvision.datasets import MovingMNIST  # 延迟导入：sprite 路线不需要 torchvision
    ds = MovingMNIST(root=str(root), download=download, split="train")
    data = ds.data if isinstance(ds.data, torch.Tensor) else torch.as_tensor(ds.data)
    data = data.to(torch.uint8)
    if data.dim() == 5:  # torchvision 版本差异：(N,T,1,H,W) -> (N,T,H,W)
        data = data.squeeze(2)
    x = data[:, :4].to(torch.float32).div_(255.0)
    y = data[:, 4:12].to(torch.float32).div_(255.0)
    return x, y


def apply_target_noise(y: torch.Tensor, sigma: float, seed: int = 0,
                       kind: str = "gauss") -> torch.Tensor:
    """给训练用的**目标帧**注入噪声，模拟"标注/采集有噪声"的受限场景。

    两种噪声的语义完全不同，报告里的两种场景就靠它们区分：

    kind="gauss"（密集噪声，本项目主用）：
        每个目标帧的**每个像素**都加 N(0, sigma²)，再截断到 [0,1]。
        这是"密集"污染：模型无处可躲，只能学得更保守。

    kind="drop"（稀疏错配）：
        以概率 sigma 把某条样本的某一帧**整帧替换成另一条样本的同位置帧**。
        这是"标注错配"：被换掉的帧是错的，但其余帧仍然干净，
        模型仍能从中获得有效梯度 —— 所以它不会触发"受限编辑的优势"。

    确定性：用独立的 `torch.Generator(seed)`，不污染全局随机状态，
    因此"同 sigma / 同 seed"必然得到同一批噪声数据。
    """
    if sigma <= 0:
        return y
    g = torch.Generator().manual_seed(seed)

    if kind == "gauss":
        return (y + torch.randn(y.shape, generator=g) * sigma).clamp(0.0, 1.0)

    if kind == "drop":
        n, t = y.shape[0], y.shape[1]
        mask = (torch.rand((n, t), generator=g) < sigma)          # 要破坏的帧
        perm = torch.randperm(n, generator=g)                      # 用别的样本的帧替换
        y2 = y.clone()
        y2[mask] = y[perm][mask]
        return y2

    raise ValueError(f"未知噪声类型：{kind}")


def make_loaders(cfg: dict) -> tuple[DataLoader, DataLoader, dict]:
    """按配置装载数据；返回 (train_loader, val_loader, meta)。

    两个域的读取路径不同：
      - sprite：`data.dir` 下的 sprite_train.npz / sprite_val.npz
      - movingmnist：优先自研 12 帧数据 `data/moving_proc/moving_{train,val}.npz`；
        没有才回退到 torchvision（10 帧，口径不同，仅兼容用）。

    验证集缺失时的兜底是"从训练集尾部切 5%"——这样即使没生成 val 文件，
    也能跑通流程，但**不会用于正式实验**（会污染训练集）。
    """
    domain = cfg["domain"]

    if domain == "sprite":
        d = Path(cfg["data"]["dir"])
        x, y = load_sprite_npz(d / "sprite_train.npz")
        val_path = d / "sprite_val.npz"
        if val_path.exists():
            xv, yv = load_sprite_npz(val_path)
        else:  # 兜底：从训练集尾部切 5%
            k = max(1, int(len(x) * 0.05))
            xv, yv = x[-k:], y[-k:]
            x, y = x[:-k], y[:-k]

    elif domain == "movingmnist":
        # 优先使用自研生成器产出的 12 帧数据（data/moving_proc/*.npz）
        d = Path(cfg["data"].get("root", "data/moving_proc"))
        train_path = d / "moving_train.npz"
        if train_path.exists():
            x, y = load_sprite_npz(train_path)
            val_path = d / "moving_val.npz"
            if val_path.exists():
                xv, yv = load_sprite_npz(val_path)
            else:
                k = max(1, int(len(x) * 0.05))
                xv, yv = x[-k:], y[-k:]
                x, y = x[:-k], y[:-k]
        else:  # 兜底：torchvision 版本（仅 10 帧，长度与域 B 口径不同，只做兼容）
            x, y = load_movingmnist(cfg["data"].get("root", "data"),
                                    cfg["data"].get("download", True))
            k = max(1, int(len(x) * 0.05))
            xv, yv = x[-k:], y[-k:]
            x, y = x[:-k], y[:-k]

    else:
        raise ValueError(f"未知 domain: {domain}")

    bs = cfg.get("batch_size", 16)
    train_loader = DataLoader(TensorDataset(x, y), batch_size=bs, shuffle=True)
    # 验证集不 shuffle：保证 worst_samples 的索引在不同轮次里指向同一条样本
    val_loader = DataLoader(TensorDataset(xv, yv), batch_size=bs, shuffle=False)
    meta = {"n_train": len(x), "n_val": len(xv)}
    return train_loader, val_loader, meta


# ---------------------------------------------------------------------------
# 三、评测与损失
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """按**样本数加权**平均的 MSE/PSNR/SSIM。

    为什么必须按 batch 大小加权：最后一个 batch 常常不满，
    直接对各 batch 的指标取算术平均会让小 batch 拥有过高权重。
    """
    model.eval()
    tot = {"mse": 0.0, "psnr": 0.0, "ssim": 0.0}
    n = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        m = evaluate_batch(model(xb), yb)
        b = xb.shape[0]
        for k in tot:
            tot[k] += m[k] * b
        n += b
    return {k: v / n for k, v in tot.items()}


def build_loss(kind: str = "mse"):
    """构造损失函数：mse / l1 / msel1（MSE+L1 混合，边缘更锐）。

    为什么需要 msel1：纯 MSE 对"平均化"的正梯度，预测容易糊；
    加一点 L1 会把中小误差继续往下压，边缘更清晰（直训域 B 时用这个）。
    注意：**报告里所有对比指标始终是纯 MSE/SSIM**，损失函数只影响训练，不影响度量。
    """
    kind = (kind or "mse").lower()
    if kind == "l1":
        return lambda pred, tgt: torch.nn.functional.l1_loss(pred, tgt)
    if kind == "msel1":
        def _f(pred, tgt):
            """MSE + 0.5·L1：保留 MSE 的稳定梯度，同时压小误差让边缘更锐。"""
            return (torch.nn.functional.mse_loss(pred, tgt)
                    + 0.5 * torch.nn.functional.l1_loss(pred, tgt))
        return _f
    if kind == "mse":
        return lambda pred, tgt: torch.nn.functional.mse_loss(pred, tgt)
    raise ValueError(f"未知 loss 类型: {kind}")


def _resolve_device(cfg: dict) -> torch.device:
    """device 配置：'auto' 有卡用卡，否则按指定值。"""
    dev = cfg.get("device", "auto")
    if dev == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(dev)


# ---------------------------------------------------------------------------
# 四、主训练循环
# ---------------------------------------------------------------------------

def train_model(cfg: dict) -> dict:
    """按配置训练并保存最优 checkpoint 与 history.jsonl。

    流程：固定种子 → 建数据/模型/优化器 → 逐轮训练+验证 → 记录 history →
    按 **val_mse 最小** 保存 best.pt。

    几个关键选择：
      - 优化器 AdamW + 余弦退火（T_max = 总轮数）：
        让学习率在训练末尾收敛到 0，避免最后几轮"抖一下"把最好的点冲掉；
      - AMP 用 bf16（见文件头说明），只有 fp16 才需要 GradScaler；
      - checkpoint 里存 `cfg` 与 `meta`：诊断/评测时能反查"这个权重是怎么来的"；
      - 每轮都 append 到 history.jsonl（而不是最后一次性写）：
        训练中断时已跑完的轮次不会丢。
    """
    seed_all(cfg.get("seed", 0))
    device = _resolve_device(cfg)

    train_loader, val_loader, meta = make_loaders(cfg)
    model = MiniSimVP(base=cfg.get("base", 32)).to(device)
    epochs = cfg.get("epochs", 3)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3),
                            weight_decay=cfg.get("weight_decay", 1e-4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = build_loss(cfg.get("loss", "mse"))

    # ---- 混合精度：默认 bf16；只有显式选 fp16 时才启用 GradScaler ----
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    # 用 bf16 而非 fp16：fp16 autocast 必须配 GradScaler，否则梯度下溢会让拟合明显变差
    # （实测同一配置 fp16 无 scaler 的 train loss 停在 0.025，bf16 可到 0.017）
    amp_dtype = torch.bfloat16 if cfg.get("amp_dtype", "bf16") == "bf16" else torch.float16
    use_scaler = use_amp and amp_dtype is torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = out_dir / "history.jsonl"
    best = {"val_mse": float("inf")}

    for ep in range(1, epochs + 1):
        # 计时前先等上一轮的 kernel 收尾：GPU 是异步下发的，不同步会把"下发时间"当耗时
        sync_device(device)
        t0 = time.time()
        model.train()
        losses = []

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            # autocast 包住前向与损失计算；反向由 scaler 决定是否缩放
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss = criterion(model(xb), yb)

            opt.zero_grad(set_to_none=True)     # set_to_none 比置 0 更省显存
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            losses.append(float(loss.detach()))

        sched.step()
        val = evaluate_loader(model, val_loader, device)

        sync_device(device)          # 本轮所有 kernel 跑完后再读表
        rec = {"epoch": ep, "train_loss": float(np.mean(losses)),
               "val_mse": val["mse"], "val_psnr": val["psnr"], "val_ssim": val["ssim"],
               "time_s": round(time.time() - t0, 2)}
        # 每轮追加落盘：训练中断时已完成的轮次不会丢
        with open(hist_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[epoch {ep}] train={rec['train_loss']:.5f} val_mse={rec['val_mse']:.5f} "
              f"val_ssim={rec['val_ssim']:.4f} ({rec['time_s']}s)")

        # 只在 val_mse 严格变好时保存（相等时不覆盖，保证"第一次达到最优"的权重留档）
        if val["mse"] < best["val_mse"]:
            best = {"val_mse": val["mse"], "epoch": ep}
            torch.save({"model_state": model.state_dict(), "cfg": cfg,
                        "epoch": ep, "val": val,
                        "meta": {"torch": torch.__version__, "params": count_params(model),
                                 "device": str(device), "n_train": meta["n_train"]}},
                       out_dir / "best.pt")

    summary = {"best": best, "out_dir": str(out_dir), "history": str(hist_path),
               "params": count_params(model), "meta": meta}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary
