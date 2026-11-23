"""计时辅助：在 GPU 上先同步再读表。

课程要求里明确提到"GPU 异步执行"这一条：`torch` 的 kernel 是异步下发的，
不 `synchronize()` 就 `time.time()`，测到的是"下发时间"而不是"算完的时间"。
在 CPU 上同步是空操作，所以这个函数可以无脑调用。
"""

from __future__ import annotations

import torch


def sync_device(device: torch.device | str | None) -> None:
    """若设备是 CUDA，则等待所有已下发的 kernel 完成；其余情况为空操作。

    参数：
        device: `torch.device` 或字符串（如 "cuda"、"cpu"），也接受 None（视为 CPU）
    """
    if device is None:
        return
    dev = device if isinstance(device, torch.device) else torch.device(str(device))
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
