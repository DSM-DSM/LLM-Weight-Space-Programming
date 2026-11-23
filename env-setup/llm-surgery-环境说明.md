# llm-surgery conda 环境说明（Windows 本机实测）

> 交付时间：2026-11-16 10:05（Asia/Shanghai）
> 交付机器：俞锦越的拯救者（Windows，Anaconda 在 `D:\Anaconda`，conda 25.7.0，Windows PowerShell 5.1，本机无 pwsh）
> 环境绝对路径：`D:\Anaconda\envs\llm-surgery`
> 配套文件：`llm-surgery-pip-freeze.txt`（pip freeze 原始全量）、`logs\baseline.log`、`logs\conda-create.log`、`logs\conda-create-attempt1-invalid-channel.log`、`logs\pip-install.log`、`logs\verify-smoke.log`、`logs\acceptance-selfcheck.log`、`scripts\`（可重放的安装与验证脚本）

## 一、结论

`llm-surgery` 环境已在本机创建并实测通过：Python 3.13.18 + 官方 CUDA 版 PyTorch（`torch 2.14.1+cu130`、`torchvision 0.29.1+cu130`），`torch.cuda.is_available()` 为 `True`，GPU 为 `NVIDIA GeForce RTX 5090 Laptop GPU`、capability `(12, 0)`（sm_120），真 GPU 前向+反向成功（`weight.grad` 非空）；用该环境跑项目自带测试 `final-project/tests` 得到 **54 passed**（`54 passed, 1 warning in 2.47s`，退出码 0），`pip check` 为 `No broken requirements found.`（退出码 0）。全部结论均有命令原文与原始输出落在 `logs\` 下，可逐条复核。

## 二、版本矩阵（全部为本机实测值）

| 项目 | 实测值 | 获取命令（在该环境内执行） |
|:---:|:---:|:---:|
| Python | 3.13.18（Anaconda 打包，MSC v.1942 64 bit） | `& 'D:\Anaconda\envs\llm-surgery\python.exe' -VV` |
| torch | 2.14.1+cu130 | `python -c "import torch;print(torch.__version__)"` |
| torchvision | 0.29.1+cu130 | `python -c "import torchvision;print(torchvision.__version__)"` |
| CUDA（torch 编译目标） | 13.0 | `python -c "import torch;print(torch.version.cuda)"` |
| cuDNN | 92400（即 9.24.0） | `python -c "import torch;print(torch.backends.cudnn.version())"` |
| NVIDIA 驱动 | 621.01（KMD 621.01，CUDA UMD 13.5） | `nvidia-smi` |
| GPU 型号 | NVIDIA GeForce RTX 5090 Laptop GPU（24463 MiB） | `nvidia-smi`、`torch.cuda.get_device_name(0)` |
| GPU capability | (12, 0) 即 sm_120（Blackwell） | `python -c "import torch;print(torch.cuda.get_device_capability(0))"` |
| `torch.cuda.is_available()` | True | `python -c "import torch;print(torch.cuda.is_available())"` |
| `torch.cuda.device_count()` | 1 | `python -c "import torch;print(torch.cuda.device_count())"` |
| numpy | 2.5.4 | `python -c "import numpy;print(numpy.__version__)"` |
| pillow | 13.0.0 | `python -c "import PIL;print(PIL.__version__)"` |
| matplotlib | 3.11.2 | `python -c "import matplotlib;print(matplotlib.__version__)"` |
| pypdf | 7.1.0 | `python -c "import pypdf;print(pypdf.__version__)"` |
| pytest | 9.2.0 | `python -c "import pytest;print(pytest.__version__)"` |
| ipykernel | 7.4.0 | `python -c "import ipykernel;print(ipykernel.__version__)"` |
| lpips（可选依赖） | 0.1.4（已装，另带入 scipy 1.18.1、tqdm 4.70.1） | `python -c "import lpips;print(lpips.__version__)"` |
| transformers | 5.23.0 | `python -c "import transformers;print(transformers.__version__)"` |
| peft | 0.21.3 | `python -c "import peft;print(peft.__version__)"` |
| einops | 0.8.2 | `python -c "import einops;print(einops.__version__)"` |
| accelerate | 1.15.0 | `python -c "import accelerate;print(accelerate.__version__)"` |
| safetensors | 0.8.0 | `python -c "import safetensors;print(safetensors.__version__)"` |
| datasets | 5.2.0 | `python -c "import datasets;print(datasets.__version__)"` |
| tokenizers | 0.23.3 | `python -c "import tokenizers;print(tokenizers.__version__)"` |
| huggingface_hub | 2.4.0 | `python -c "import huggingface_hub;print(huggingface_hub.__version__)"` |
| sentencepiece | 0.2.3 | `python -c "import sentencepiece;print(sentencepiece.__version__)"` |
| protobuf | 7.36.2 | `python -c "from google.protobuf import __version__;print(__version__)"` |
| pyarrow（随 datasets 带入） | 26.0.1 | `python -c "import pyarrow;print(pyarrow.__version__)"` |
| pandas（随 datasets 带入） | 3.1.1 | `python -c "import pandas;print(pandas.__version__)"` |
| regex（随 transformers 带入） | 2026.11.15 | `python -c "import regex;print(regex.__version__)"` |
| PyYAML（随 transformers 带入） | 6.0.3 | `python -c "import yaml;print(yaml.__version__)"` |

> 上表「LLM 相关库」10 个包及其传递依赖为 2026-11-16 10:24 追加安装（批次 `env-llm-surgery-20261116`），torch / torchvision / numpy / pillow / matplotlib / pypdf 六项在追加前后逐字未变，见第八节偏离 10。全部版本均为本机实测值，原始输出见 `logs\llm-libs-install.log`。

> 说明：同一台机器的 base 环境为 torch 2.12.0+cu130 / Python 3.13.5；本环境从 cu130 索引装到的是当前最新的 `torch 2.14.1+cu130`（更新而非降级，CUDA 目标同为 13.0）。差异见第八节。

## 三、逐步安装命令原文（可直接复制重放）

```powershell
# 1) 创建环境。注意：必须带 --override-channels（原因见第八节偏离 1）。
#    原始命令 conda create -n llm-surgery python=3.13 -y 在本机会因 .condarc 里的非法 channel 报 404 失败。
& 'D:\Anaconda\Scripts\conda.exe' create -n llm-surgery python=3.13 -y --override-channels `
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main `
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r `
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/msys2

# 2) 升级该环境自己的 pip
& 'D:\Anaconda\envs\llm-surgery\python.exe' -m pip install -U pip

# 3) 安装 CUDA 版 PyTorch（首次即成功，未触发 cu128 / 默认 PyPI 回退）
& 'D:\Anaconda\envs\llm-surgery\python.exe' -m pip install torch torchvision `
    --index-url https://download.pytorch.org/whl/cu130

# 4) 安装其余第三方依赖
& 'D:\Anaconda\envs\llm-surgery\python.exe' -m pip install numpy pillow matplotlib pypdf pytest ipykernel

# 5) 可选依赖 lpips（项目里是惰性导入，装上更完整）
& 'D:\Anaconda\envs\llm-surgery\python.exe' -m pip install lpips

# 6) 补齐用户级 site-packages 遗留包声明的依赖，使 pip check 无冲突（原因见第八节偏离 4）
& 'D:\Anaconda\envs\llm-surgery\python.exe' -m pip install requests cryptography pyjwt

# 7) LLM 相关库（2026-11-16 10:24 追加安装，一次成功，未触发任何 torch/torchvision 变更；
#    先做 dry-run 核对解析计划，再正式安装，理由见第八节偏离 10）
& 'D:\Anaconda\envs\llm-surgery\python.exe' -m pip install --dry-run transformers peft einops accelerate safetensors datasets tokenizers huggingface_hub sentencepiece protobuf
& 'D:\Anaconda\envs\llm-surgery\python.exe' -m pip install transformers peft einops accelerate safetensors datasets tokenizers huggingface_hub sentencepiece protobuf
```

以上每一步的原始输出（含解析到的 wheel 文件名）见 `logs\pip-install.log`；第 7 步（LLM 库）的命令原文、dry-run 全文、安装全文、导入与功能冒烟、`pip check`、pytest 结果见 `logs\llm-libs-install.log`。

## 四、GPU 前反向冒烟实测输出摘录

命令（脚本文件方式，避免 PowerShell 传参吞引号）：

```powershell
& 'D:\Anaconda\envs\llm-surgery\python.exe' 'D:\博士课程\数据科学中的计算机技能Ⅰ\环境配置\scripts\probe_env.py'
```

原始输出摘录（全文见 `logs\verify-smoke.log` 第 8–44 行）：

```text
[probe] python      : 3.13.18 | packaged by Anaconda, Inc. | (main, Oct 27 2026, 00:53:21) [MSC v.1942 64 bit (AMD64)]
[probe] executable  : D:\Anaconda\envs\llm-surgery\python.exe
[probe] sys.prefix  : D:\Anaconda\envs\llm-surgery
[probe] torch       : 2.14.1+cu130
[probe] torchvision : 0.29.1+cu130
[probe] numpy       : 2.5.4
[probe] pillow      : 13.0.0
[probe] matplotlib  : 3.11.2
[probe] pypdf       : 7.1.0
[probe] pytest      : 9.2.0
[probe] lpips       : installed
IMPORT_SMOKE_OK
[probe] torch.version.cuda        : 13.0
[probe] cudnn.version()           : 92400
[probe] cuda.is_available()       : True
[probe] cuda.device_count()       : 1
[probe] cuda.get_device_name(0)   : NVIDIA GeForce RTX 5090 Laptop GPU
[probe] cuda.get_device_capability(0): (12, 0)
[probe] cuda.get_device_properties total_mem_GB: 23.86
[probe] smoke_ok                  : NVIDIA GeForce RTX 5090 Laptop GPU (12, 0)
[probe] out.shape                 : (2, 8, 30, 30)
[probe] weight.grad.abs().sum()   : 0.3720296025276184
[probe] memory_allocated_bytes    : 86016
[probe] memory_reserved_bytes     : 2097152
GPU_FWD_BWD_OK
```

冒烟内容：`torch.nn.Conv2d(3, 8, 3)` 与 `torch.randn(2, 3, 32, 32)` 都放到 `cuda`，`out.mean().backward()` 后断言 `model.weight.grad is not None` 通过，`torch.cuda.synchronize()` 后 `memory_allocated()` 为 86016 字节。

## 五、pytest 实测结果（项目自带测试）

```powershell
& 'D:\Anaconda\envs\llm-surgery\python.exe' -m pytest 'D:\博士课程\数据科学中的计算机技能Ⅰ\final-project\tests' -q
```

原始输出（原文见 `logs\verify-smoke.log` 第 46–64 行）：

```text
......................................................                   [100%]
============================== warnings summary ===============================
final-project/tests/test_ops.py::TestOps::test_reset_channels
  D:\博士课程\数据科学中的计算机技能Ⅰ\final-project\tests\test_ops.py:192: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
  Consider using tensor.detach() first. (Triggered internally at C:\actions-runner\_work\pytorch\pytorch\torch\csrc\autograd\generated\python_variable_methods.cpp:821.)
    self.assertEqual(float(conv.bias[0]), 0.0)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
54 passed, 1 warning in 2.47s
```

退出码 0；测试文件与项目源码一个字都没有改（`git status` 见 `logs\acceptance-selfcheck.log` 的 CHECK 9）。那条 warning 来自 `test_ops.py` 内部把 `requires_grad=True` 的张量转成 float 的写法，是上游测试自身行为，不影响通过。

## 六、pip freeze 摘要

| 包 | 版本 | 类别 |
|:---:|:---:|:---:|
| torch | 2.14.1+cu130 | 项目必需（CUDA 轮子） |
| torchvision | 0.29.1+cu130 | 项目必需（CUDA 轮子） |
| numpy | 2.5.4 | 项目必需 |
| pillow | 13.0.0 | 项目必需 |
| matplotlib | 3.11.2 | 项目必需 |
| pypdf | 7.1.0 | 项目必需 |
| lpips | 0.1.4 | 可选（含 scipy 1.18.1、tqdm 4.70.1） |
| pytest | 9.2.0 | 测试 |
| ipykernel | 7.4.0 | 交互 / Notebook |
| pip | 26.3 | 包管理 |
| requests / cryptography / PyJWT | 2.34.2 / 50.0.2 / 2.15.1 | 为 `pip check` 无冲突而补充（见第八节偏离 4） |

完整 `pip freeze` 共 **67** 个包，原始全量输出见 `llm-surgery-pip-freeze.txt`（1222 字节）。注意该文件里出现的 `azure-core / azure-identity / msal / msal-extensions` 四个包**不在本环境内**，来自用户级 site-packages，解释见第八节偏离 4。

> **2026-11-16 10:27 追加说明（LLM 库安装后）**：`llm-surgery-pip-freeze.txt` 已用该环境 `pip freeze` **重新生成并覆盖**，现为 **101 个包 / 1842 字节**；上面 67 个包的数字是 LLM 库追加前的历史值，保留原文以便对照。新增的 34 个包即 `transformers 5.23.0 / peft 0.21.3 / einops 0.8.2 / accelerate 1.15.0 / safetensors 0.8.0 / datasets 5.2.0 / tokenizers 0.23.3 / huggingface_hub 2.4.0 / sentencepiece 0.2.3 / protobuf 7.36.2` 及其依赖（pyarrow、pandas、regex、PyYAML、typer、pydantic、rich、click、hf-xet、httpx2、anyio、httpcore2、h11、truststore、dill、multiprocess、xxhash、markdown-it-py、mdurl、shellingham、annotated-doc、annotated-types、typing-inspection、pydantic-core 等）。`torch==2.14.1+cu130`、`torchvision==0.29.1+cu130` 两行在重生成后逐字未变。

## 七、如何使用

| 场景 | 做法 |
|:---:|:---:|
| 激活环境 | `conda activate llm-surgery`（激活后 `python`、`pip`、`pytest` 都指向本环境） |
| VS Code 解释器路径 | `D:\Anaconda\envs\llm-surgery\python.exe`（Ctrl+Shift+P → Python: Select Interpreter → 输入该路径） |
| 不激活直接调用 | `& 'D:\Anaconda\envs\llm-surgery\python.exe' -m pytest 'D:\博士课程\数据科学中的计算机技能Ⅰ\final-project\tests' -q` |
| 跑项目脚本 | `& 'D:\Anaconda\envs\llm-surgery\python.exe' final-project\scripts\<脚本名>.py` |
| 装新包 | `& 'D:\Anaconda\envs\llm-surgery\python.exe' -m pip install <包名>`（不要用 base 的 pip） |
| 注册成 Jupyter 内核 | `& 'D:\Anaconda\envs\llm-surgery\python.exe' -m ipykernel install --user --name llm-surgery --display-name "Python (llm-surgery)"` |
| 复核 pip freeze | `& 'D:\Anaconda\envs\llm-surgery\python.exe' -m pip freeze` |

## 八、已知限制与偏离

1. **`conda create` 原始命令在本机会失败（已绕开，`.condarc` 未改）。** `C:\Users\YJY\.condarc` 把两个 pip 源地址（`https://pypi.mirrors.ustc.edu.cn/simple/`、`https://mirrors.aliyun.com/pypi/simple/`）写进了 conda 的 `channels` 列表首位，conda 25.7.0 解析时报 `UnavailableInvalidChannel: HTTP 404 NOT FOUND for channel simple`（原始失败输出见 `logs\conda-create-attempt1-invalid-channel.log`）。工单禁止改 `.condarc`，因此改用命令行 `--override-channels -c <清华 main/r/msys2>` 绕过；conda 其余配置与 base 环境均未动。**建议后续单独修正 `.condarc`：把这两个 pip 源从 `channels` 里删掉，只留在 pip 自己的配置里。**
2. **Python 为 3.13.18，不是 base 的 3.13.5。** 同属 3.13 系列，未降级；清华 main 频道当前的 3.13 最新补丁即 3.13.18。
3. **torch 为 2.14.1+cu130，不是 base 的 2.12.0+cu130。** 工单要求 cu130 索引的 CUDA 轮子，该索引当前提供的最新 Windows cp313 轮子就是 2.14.1，属于更新而非降级；`requirements.txt` 只要求 `torch>=2.0`、`torchvision>=0.15`，满足。**未发生 cu128 回退，更没有退到默认 PyPI 的 CPU 轮子。**
4. **用户级 site-packages 渗入（已就地消解，未动共享目录）。** `C:\Users\YJY\AppData\Roaming\Python\Python313\site-packages` 里有历史遗留的 `azure-core 1.41.0 / azure-identity 1.25.3 / msal 1.37.0 / msal-extensions 1.3.1`，它们对任何 Python 3.13 解释器（含本环境）都可见，导致首次 `pip check` 报 5 条冲突（`requests`、`cryptography`、`pyjwt` 未安装）。解决方式是在**本环境内**补装 `requests cryptography pyjwt`，之后 `pip check` 输出 `No broken requirements found.`；没有删除、没有修改用户级目录（该目录不在本工单 scope 内）。副作用：`pip freeze` 会连带列出那 4 个 azure/msal 包名，但它们并未装进环境——`conda list -n llm-surgery` 可证（见 `logs\verify-smoke.log` 第 200–284 行）。
5. **PowerShell 5.1 引号坑（仅影响取证方式）。** 本机没有 pwsh，5.1 在把含双引号的长 `python -c` 字符串传给外部程序时会吞掉内层引号，导致 `NameError: name 'x' is not defined`。因此版本探针改写为 `scripts\probe_env.py` 脚本文件执行；`logs\pip-install.log` 末尾保留了两条失败原文并标注原因，随后附上权威输出，未据此改动任何结论。
6. **未改动 PATH。** pip 每次安装都提示 `The script ... is installed in 'D:\Anaconda\envs\llm-surgery\Scripts' which is not on PATH`——这是用 `python -m` 调用时的预期提示，按要求没有改系统 PATH；用 `conda activate llm-surgery` 或直接调用解释器都不受影响。
7. **测试有 1 条 warning**（`test_ops.py:192` 把 `requires_grad=True` 的标量转 float），属上游测试写法，未修改测试。
8. **下载窗口**：本次下载（torch / torchvision 的 cu130 轮子约 1.9 GB 加依赖）发生于 2026-11-16 09:52–10:03，落在允许窗口（09:00–13:00）内，未跨窗。
9. **lpips 已装成功**（`lpips 0.1.4`，连带 `scipy 1.18.1`、`tqdm 4.70.1`），不是"可选未装"。
10. **LLM 相关库为「只增不改」的追加安装：torch 保持 2.14.1+cu130 不降级；追加 LLM 库后项目 54 测试仍全过；pip freeze 已重生成。** 2026-11-16 10:24 在允许下载窗口（09:00–13:00）内，用**本环境自己的 pip**（`D:\Anaconda\envs\llm-surgery\python.exe -m pip`，非 base 的 pip）执行 `pip install transformers peft einops accelerate safetensors datasets tokenizers huggingface_hub sentencepiece protobuf`，退出码 0，`Successfully installed` 共 34 个包，**全程未出现 `Attempting uninstall` 行**。安装前先跑 `--dry-run` 核对解析计划：`Would install` 行只含新增包与它们的新依赖，**不含 torch / torchvision / numpy / pillow / matplotlib / pypdf**，因此按原命令直接安装，**没有启用 `--no-deps` 分装，也没有换保守版本组合**（即"未触发任何版本冲突"）。装完后逐项复核：torch 前/后 `2.14.1+cu130` / `2.14.1+cu130`，torchvision `0.29.1+cu130` / `0.29.1+cu130`，numpy `2.5.4` / `2.5.4`，pillow `13.0.0` / `13.0.0`，matplotlib `3.11.2` / `3.11.2`，pypdf `7.1.0` / `7.1.0`，六项全部逐字未变。`pip check` = `No broken requirements found.`（退出码 0，无需补包）。追加后项目测试 `final-project/tests` 仍为 **`54 passed, 1 warning in 1.92s`**（退出码 0，与追加前的 54 passed 一致；独立复跑另得 1.78s、1.67s，通过数始终 54）。`pip freeze` 已重生成（67 → 101 包，1222 → 1842 字节）。功能冒烟（**未下载任何模型权重**）：einops `rearrange('b c h w -> b (h w) c')` 得 `(2, 20, 3)` 且与 `permute+reshape` 参考实现逐元素相等、`reduce('b c h w -> b c','max')` 得 `(2, 3)` 且等于 `amax(dim=(2,3))`；peft 用 `LoraConfig(r=4, lora_alpha=8, target_modules=['proj'])` 包一个本地随机初始化的 `nn.Linear(8, 16)`，可训练参数 96 / 总参数 240，前向输出 `(2, 16)`，`disable_adapter()` 后与原 Linear 在 `atol=1e-6` 下等价；transformers 只做 import 与 `__version__` 打印，未调用 `from_pretrained`。原始输出见 `logs\llm-libs-install.log`。

## 九、环境磁盘占用

| 指标 | 实测值 |
|:---:|:---:|
| 环境目录 | `D:\Anaconda\envs\llm-surgery` |
| 占用 | 41451 个文件 / 3,718,596,583 字节 ≈ **3.46 GB** |
| D 盘当前剩余 | 37.41 GB（安装前 40.96 GB，本环境占用约 3.5 GB，pip 临时文件已自动清理） |
| base 环境 | 未改动（仍是 Python 3.13.5 / torch 2.12.0+cu130） |

## 十、复核入口（给独立复核人）

```powershell
& 'D:\Anaconda\Scripts\conda.exe' env list
& 'D:\Anaconda\envs\llm-surgery\python.exe' -c "import torch;print(torch.cuda.is_available(), torch.version.cuda, torch.__version__)"
& 'D:\Anaconda\envs\llm-surgery\python.exe' -m pytest 'D:\博士课程\数据科学中的计算机技能Ⅰ\final-project\tests' -q
& 'D:\Anaconda\envs\llm-surgery\python.exe' -m pip check
& 'D:\Anaconda\envs\llm-surgery\python.exe' -m pip freeze
```
