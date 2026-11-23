"""本地环境变量加载：读取仓库根目录的 `.env.local`（每行 `KEY=VALUE`）。

为什么需要它
------------
DeepSeek 的 key 不能进 git（`.env.local` 已在 .gitignore），但每次跑实验前
手动 `set` 环境变量既容易忘、又会在新开的终端里丢失。这个模块负责"读文件 → 注入环境变量"。

三条约定
--------
1. **不覆盖已有变量**：如果 shell 里已经显式设了 `DEEPSEEK_MODEL`，文件里的值不生效。
   这样"临时覆盖"（`$env:DEEPSEEK_MODEL='...'; python ...`）永远优先于配置文件。
2. **解析尽量宽松**：忽略空行与 `#` 注释；值两端的单/双引号会被剥掉
   （Windows 下复制粘贴很容易带引号）。
3. **注入内容可回显**：返回本次真正注入的键值，便于排查"为什么没读到 key"。
   注意返回值里**包含密钥本身**，所以调用方绝不能把它打印到日志或写进报告。
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_local_env(path: str | Path | None = None) -> dict[str, str]:
    """加载 `.env.local`；返回本次实际注入的键值（不含覆盖已有变量的项）。

    参数：
        path: 可选，指定别的环境文件（默认仓库根 `.env.local`）

    返回：
        {键: 值}，只含"本来不存在、这次被注入"的变量。
        文件不存在时返回空 dict（不抛错：没有 key 时应当由调用方给出明确提示，
        而不是在 import 阶段就崩掉）。
    """
    p = Path(path) if path else ROOT / ".env.local"
    injected: dict[str, str] = {}

    if not p.exists():
        return injected

    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        # 跳过空行、注释、以及没有等号的脏行
        if not line or line.startswith("#") or "=" not in line:
            continue

        k, v = line.split("=", 1)                    # 只按第一个等号切，值里可以有 '='
        k, v = k.strip(), v.strip().strip('"').strip("'")

        if k and k not in os.environ:                # 环境变量优先，文件不覆盖
            os.environ[k] = v
            injected[k] = v

    return injected
