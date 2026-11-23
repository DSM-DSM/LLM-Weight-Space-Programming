# -*- coding: utf-8 -*-
"""llm-surgery 环境探针：打印版本矩阵 + GPU 前反向冒烟（5a / 5b）。

用脚本文件而不是 python -c，是为了避开 PowerShell 传参时的双引号转义坑。
"""
import sys

print("[probe] python      :", sys.version.replace("\n", " "))
print("[probe] executable  :", sys.executable)
print("[probe] sys.prefix  :", sys.prefix)
print("[probe] user_site   :", end=" ")
import site  # noqa: E402

print(site.getusersitepackages())

# ---- 5a. 导入冒烟 ----
import torch  # noqa: E402
import torchvision  # noqa: E402
import numpy  # noqa: E402
import PIL  # noqa: E402
import matplotlib  # noqa: E402
import pypdf  # noqa: E402

print("[probe] torch       :", torch.__version__)
print("[probe] torchvision :", torchvision.__version__)
print("[probe] numpy       :", numpy.__version__)
print("[probe] pillow      :", PIL.__version__)
print("[probe] matplotlib  :", matplotlib.__version__)
print("[probe] pypdf       :", pypdf.__version__)
try:
    import pytest as _pytest

    print("[probe] pytest      :", _pytest.__version__)
except Exception as exc:  # pragma: no cover
    print("[probe] pytest      : NOT AVAILABLE", exc)
try:
    import lpips as _lpips

    print("[probe] lpips       :", getattr(_lpips, "__version__", "installed"))
except Exception as exc:  # pragma: no cover
    print("[probe] lpips       : not importable:", exc)
print("IMPORT_SMOKE_OK")

# ---- CUDA 报告 ----
print("[probe] torch.version.cuda        :", torch.version.cuda)
print("[probe] cudnn.version()           :", torch.backends.cudnn.version())
print("[probe] cuda.is_available()       :", torch.cuda.is_available())
print("[probe] cuda.device_count()       :", torch.cuda.device_count())
print("[probe] cuda.get_device_name(0)   :", torch.cuda.get_device_name(0))
print("[probe] cuda.get_device_capability(0):", torch.cuda.get_device_capability(0))
print("[probe] cuda.get_device_properties total_mem_GB:",
      round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2))
print("[probe] torch.version.git_version :", torch.version.git_version[:12] if torch.version.git_version else None)
print("[probe] torch.backends.cuda.matmul.allow_tf32:", torch.backends.cuda.matmul.allow_tf32)

# ---- 5b. 真 GPU 前反向 ----
dev = torch.device("cuda")
model = torch.nn.Conv2d(3, 8, 3).to(dev)
x = torch.randn(2, 3, 32, 32, device=dev)
out = model(x)
loss = out.mean()
loss.backward()
assert model.weight.grad is not None, "weight.grad is None -- backward did not reach the GPU weight"
torch.cuda.synchronize()
print("[probe] smoke_ok                  :", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print("[probe] out.shape                 :", tuple(out.shape))
print("[probe] weight.grad.abs().sum()   :", float(model.weight.grad.abs().sum()))
print("[probe] memory_allocated_bytes    :", torch.cuda.memory_allocated())
print("[probe] memory_reserved_bytes     :", torch.cuda.memory_reserved())
print("GPU_FWD_BWD_OK")
