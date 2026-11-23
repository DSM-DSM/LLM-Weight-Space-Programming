"""域 A 数据生成器：MovingMNIST 风格的"双数字块运动"序列（自研实现）。

为什么自己生成而不用 torchvision 的 MovingMNIST：
1. 本地 torchvision 版本每条序列只有 10 帧，而本项目统一口径是 12 帧（4 输入 + 8 目标）；
2. 自研生成器让域 A 与域 B 的接口完全一致，数据规模与运动多样性可控、可复现；
3. 数字块运动本就由 MNIST 数字 + 匀速反弹构成，重写生成器是标准做法。

输出：frames (N,12,64,64) uint8，与 sprite 数据同构（可直接用同一套 loader）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

H = W = 64
FRAMES = 12
PATCH = 28          # MNIST 数字块尺寸
SPEEDS = (-3, -2, -1, 1, 2, 3)


def _load_mnist_images(root: str | Path = "data/mnist_raw") -> np.ndarray:
    """取 MNIST 训练集图像 (60000,28,28) uint8（首次运行会下载约 11 MB）。"""
    from torchvision.datasets import MNIST  # 延迟导入
    ds = MNIST(root=str(root), train=True, download=True)
    return ds.data.numpy() if hasattr(ds.data, "numpy") else np.asarray(ds.data)


def generate(n: int = 10000, seed: int = 0, frames: int = FRAMES) -> np.ndarray:
    """生成 n 条双目标匀速运动序列。"""
    imgs = _load_mnist_images()
    rng = np.random.default_rng(seed)
    hw = H - PATCH
    out = np.zeros((n, frames, H, W), dtype=np.uint8)
    for i in range(n):
        ids = rng.integers(0, len(imgs), size=2)
        pos = rng.integers(0, hw + 1, size=(2, 2))          # (y, x)
        vel = rng.choice(SPEEDS, size=(2, 2)).astype(np.int16)
        for t in range(frames):
            canvas = out[i, t]
            for k in range(2):
                y, x = int(pos[k, 0]), int(pos[k, 1])
                patch = imgs[ids[k]]
                canvas[y:y + PATCH, x:x + PATCH] = np.maximum(
                    canvas[y:y + PATCH, x:x + PATCH], patch)
            if t < frames - 1:
                pos = pos + vel
                # 边界反弹：越界就把速度反号并夹回范围内
                for k in range(2):
                    for d in range(2):
                        if pos[k, d] < 0:
                            pos[k, d] = -pos[k, d]
                            vel[k, d] = -vel[k, d]
                        elif pos[k, d] > hw:
                            pos[k, d] = 2 * hw - pos[k, d]
                            vel[k, d] = -vel[k, d]
    return out


def save_split(out_dir: str | Path, seed: int = 0, n_train: int = 10000,
               n_val: int = 500, n_test: int = 500) -> dict:
    """分别用不同种子生成 train/val/test 并存成 npz（与 sprite 一致的命名）。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {}
    for split, n, off in (("train", n_train, 0), ("val", n_val, 1_000_000),
                          ("test", n_test, 2_000_000)):
        arr = generate(n, seed=seed + off)
        p = out_dir / f"moving_{split}.npz"
        np.savez_compressed(p, frames=arr)
        meta[split] = {"n": int(arr.shape[0]), "path": str(p)}
    (out_dir / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    return meta


def preview(out_dir: str | Path, split: str = "train", k: int = 3, scale: int = 3) -> Path:
    """导出前 k 条序列的 12 帧网格图，供质检。"""
    from PIL import Image

    out_dir = Path(out_dir)
    arr = np.load(out_dir / f"moving_{split}.npz")["frames"][:k]
    rows = [np.concatenate(list(seq), axis=1) for seq in arr]
    grid = np.concatenate(rows, axis=0)
    img = Image.fromarray(grid).resize((grid.shape[1] * scale, grid.shape[0] * scale),
                                       Image.NEAREST)
    p = out_dir / f"preview_{split}.png"
    img.save(p)
    return p
