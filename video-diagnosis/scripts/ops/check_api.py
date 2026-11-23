"""DeepSeek API 连通性自检：验证密钥与模型名可用，不产生任何实验数据。

这个脚本干什么
--------------
先调 `load_local_env()` 把仓库根 `.env.local` 里的 `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL`
注入环境变量，打印一行"密钥是否加载成功、模型名是什么"的 JSON；然后向 DeepSeek
发一次**极小**的对话请求（只要求回 `{"ok": true}`），把回复与 `usage`（token 账本）打出来。

输入
----
- 环境变量 `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL`，或仓库根的 `.env.local`
  （文件里的键**不会**覆盖已存在的环境变量，见 neurosurg/env.py）；
- 不接受命令行参数。

输出
----
- stdout 一行 JSON：`key_loaded`（有 key）/ `from_env_local`（key 是否真来自文件而非 shell）/
  `model`（本次真正发出去的模型名）；
- 请求成功时再打 `reply:`（回复前 200 字符）与 `usage:`（token 用量）；
- 缺 key 时**不发请求**、直接非零退出，避免把"没配密钥"伪装成"网络失败"。

什么时候用
----------
在跑"LLM 当医生"的闭环（`run_surgery_loop.py` / `run_all_arms.py`）之前先跑一次。
闭环失败时最难查的是归因：是网络/密钥/模型名的问题，还是实验逻辑的问题？
本脚本只花一次几 token 的请求就能把前者排除掉；它不下载数据、不写权重、不碰 results/。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# WHY 手动改 sys.path：直接 `python scripts/ops/check_api.py` 时 sys.path[0] 是 scripts/ 而不是
# 仓库根，`import neurosurg` 会失败。这里先补上根目录，脚本才能"拷走就能跑"，
# 也就不用要求使用者先 `pip install -e .`。
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# WHY 复用私有的 _chat 而不是新写一个 client：自检的价值在于"走和正式闭环完全同一条
# 网络路径"（同样的温度、超时、退避重试）。另写一套轻量请求会把要验的东西漏掉。
# 两个 import 后面的 `# noqa: E402` 是给 linter 的说明：import 之所以不在文件顶部，
# 是因为必须先执行上面那行 sys.path 修改。
from neurosurg.doctor.deepseek_doctor import _chat  # noqa: E402
from neurosurg.env import load_local_env  # noqa: E402


def main() -> None:
    """加载密钥 → 打印配置摘要 → 发一次最小请求 → 打印回复与用量。"""
    # WHY 必须先 load 再读 os.environ：顺序反了就读不到 .env.local 里的 key，
    # 会把"文件在但没生效"误报成"没有密钥"。
    injected = load_local_env()
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    # 与 deepseek_doctor 的默认值保持一致：模型名缺失时按 deepseek-chat 计，
    # 这样打印出来的 model 就是真正会被用到的那个名字，而不是"未设置"。
    model = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
    # WHY 先打配置再发请求：万一请求卡死或抛异常，这行 JSON 已经在 stdout 里了，
    # 事后能判断当时用的到底是哪个模型、key 来自哪里。
    print(json.dumps({"key_loaded": bool(key),
                      "from_env_local": "DEEPSEEK_API_KEY" in injected,
                      "model": model}, ensure_ascii=False))
    if not key:
        # WHY 用 SystemExit 而不是 return：让命令行/CI 拿到非零退出码，
        # 失败不会被上一层脚本当成"成功但没输出"。
        raise SystemExit("缺少 DEEPSEEK_API_KEY（检查 .env.local）")
    # WHY 请求体做得这么小：这里只验"通不通"，不验"答得好不好"。
    # 小请求耗时与花费都可忽略，才能放心地在每次闭环前都跑一遍。
    content, usage = _chat(
        [{"role": "user", "content": "只回复一个 JSON：{\"ok\": true}"}], key, model)
    # WHY 截断到 200 字符：模型偶尔会无视指令长篇大论，截断保证自检输出始终是一屏内可读的。
    print("reply:", content.strip()[:200])
    print("usage:", json.dumps(usage, ensure_ascii=False))


if __name__ == "__main__":
    main()
