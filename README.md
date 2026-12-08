# LLM-Weight-Space-Programming

> 《数据科学中的计算机技能Ⅰ》期末大作业（2026 年秋）· 公开仓库

本项目研究一个具体问题：**不经过任何梯度计算，让大语言模型直接写出一个神经网络的权重**，这条路能走多远、瓶颈在哪里。主线实验在 MinAtar Breakout 上把分数从零前向的 2.030 分迭代到带前向预算的 349.288 分（统一 1,000 局口径）。仓库另外包含四个子项目：Atari ALE Breakout 上的迁移（breakout-atari）、小型视频预测模型的 LLM 神经外科（video-diagnosis）、高斯污染注入（gaussian-contamination）、CIFAR-10 上的权重手术（cifar-surgery）。

仓库地址：<https://github.com/DSM-DSM/LLM-Weight-Space-Programming>。代码定稿提交为 `7e65b36e166ba08bd6953a30a77a8b69653642bb`（2026-12-08）；此后的提交只改本 README，不涉及代码，`main` 分支最新提交见该仓库的提交历史页。仓库于 2026-11-23 创建，2026-11-24 首次推送至 GitHub。期末报告、演示 PDF 与提交压缩包的构成见第十一节。

## 一、成员及分工

| 姓名 | 学号 | 分工 |
|:---:|:---:|:---:|
| 俞锦越 | 2026001411 | 单人组队：全部实验设计、权重构造与诊断、代码实现、评测、报告与演示材料写作 |

课程原文要求两人一组，本人经任课教师许可按一人一组完成（2026-11-10 得到许可），组内无第二成员。五个子项目的实验、实现与写作均由本人承担；大语言模型的用途与验证方式见第六节。

## 二、依赖与版本

### 2.1 三套环境分别对应哪台机器、哪部分实验

仓库只保留三套实测环境，全部依赖以三份 pip freeze 原始文件为准，文件按机器分放在 `env-setup/llm-surgery/`、`env-setup/new5090/`、`env-setup/ruc5090/` 三个子目录下（每台机器一个 freeze 加一份环境说明），已做安全清洗（内网地址、用户名、非标准端口替换为占位符）。

| 环境名 | 机器 | 承担的实验 | freeze 文件 |
|:---:|:---:|:---:|:---:|
| llm-surgery | 本机（Windows，单卡 RTX 5090 Laptop，24 GB） | 开发机：单元测试、小规模训练、video-diagnosis 开发与冒烟、MinAtar 早期本地前向 | `env-setup/llm-surgery/llm-surgery-pip-freeze.txt`（101 行） |
| new5090 | 评估机（Linux，单卡 RTX 5090，32 GB） | 评测机：MinAtar 1,000 局权重评估、Atari ALE 评估、video-diagnosis 远端复现 | `env-setup/new5090/new5090-pip-freeze.txt`（109 行） |
| ruc5090 | 集群（RUC 超算 gpu-5090 分区，SLURM 调度） | 复现机：video-diagnosis 的 GPU 作业按 SLURM 提交复现 | `env-setup/ruc5090/ruc5090-pip-freeze.txt`（109 行） |

补充说明两点。其一，PPO 对照基线在另一台双 RTX 4090D 主机上训练（torch 2.12.1+cu130、Python 3.10.12），该机未留存 pip freeze，版本取自主项目报告的实验设置一节。其二，Atari 侧在评估机上用独立虚拟环境，与上表 new5090 的 llm-surgery 环境隔离，其版本单列在 2.3 节。

### 2.2 主要包的实测版本

| 包 | llm-surgery（本机） | new5090（评估机） | ruc5090（集群） |
|:---:|:---:|:---:|:---:|
| Python | 3.13.18 | 3.13.18 | 3.13.18 |
| torch | 2.14.1+cu130 | 2.14.1+cu130 | 2.11.0+cu128 |
| torchvision | 0.29.1+cu130 | 0.29.1+cu130 | 0.26.0+cu128 |
| CUDA（torch 编译目标） | 13.0 | 13.0 | 12.8 |
| cuDNN | 9.24.0 | 9.24.0 | 9.19.0.56 |
| numpy | 2.5.4 | 2.5.5 | 2.5.4 |
| pillow | 13.0.0 | 13.0.0 | 13.0.0 |
| matplotlib | 3.11.2 | 3.11.2 | 3.11.2 |
| pypdf | 7.1.0 | 7.1.0 | 7.1.0 |
| pytest | 9.2.0 | 9.2.0 | 9.2.0 |
| lpips | 0.1.4 | 0.1.4 | 0.1.4 |
| transformers | 5.23.0 | 5.23.0 | 5.23.0 |
| peft | 0.21.3 | 0.21.3 | 0.21.3 |
| einops | 0.8.2 | 0.8.2 | 0.8.2 |
| accelerate | 1.15.0 | 1.15.0 | 1.16.0 |
| safetensors | 0.8.0 | 0.8.0 | 0.8.0 |
| datasets | 5.2.0 | 5.2.0 | 5.2.0 |
| tokenizers | 0.23.3 | 0.23.3 | 0.23.3 |
| huggingface_hub | 2.4.0 | 2.4.0 | 2.4.0 |
| sentencepiece | 0.2.3 | 0.2.3 | 0.2.3 |
| protobuf | 7.36.2 | 7.36.2 | 7.36.2 |

三套环境在 Python 与 LLM 库层面等价，差别只在 torch 栈：集群的驱动上限是 CUDA 12.8，因此只能装 cu128 轮子，这是驱动决定的硬上限，不是选择。

### 2.3 MinAtar 与 Atari 侧的独立环境

| 用途 | 实测版本 | 所在机器 |
|:---:|:---:|:---:|
| MinAtar Breakout 评估 | minatar 1.0.15、numpy 2.2.6 | 评估机 |
| Atari ALE Breakout 评估 | gymnasium 1.4.0、ale-py 0.12.1、numpy 2.2.6、matplotlib 3.10.9、Python 3.10.12 | 评估机（独立虚拟环境，184 MB） |

Atari 的 ROM 由 ale-py 轮子内置（111 个 `.bin`，其中 breakout 一个 2048 字节），不需要额外下载 ROM。ALE 默认 `frameskip=4`、sticky 0.25；本项目的评测脚本沿用 ALE 默认的 `frameskip=4`，但把 sticky 显式改成 0.1（`repeat_action_probability=0.1`），让动作噪声与 MinAtar 侧可比，另外保留 sticky 0.25 的一组对照读数。

## 三、安装命令

### 3.1 主项目 breakout-minatar

```bash
# 1) 建虚拟环境（Windows 下激活命令为 .venv\Scripts\activate）
python -m venv .venv
source .venv/bin/activate

# 2) 升级包管理并装两个依赖
python -m pip install -U pip
python -m pip install "minatar==1.0.15" "numpy==2.2.6"
```

主项目不依赖 CUDA：权重是 `.npz` 里的普通浮点数组，前向是 numpy 矩阵乘法，CPU 即可跑满 1,000 局。

### 3.2 breakout-atari

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install "gymnasium==1.4.0" "ale-py==0.12.1" "numpy==2.2.6" "matplotlib==3.10.9"
```

装完不需要下 ROM；`gymnasium.register_envs(ale_py)` 之后即可 `gym.make("ALE/Breakout-v5", ...)`。

### 3.3 video-diagnosis

评测机与集群上的实际安装步骤（conda 建环境 + 官方 CUDA 索引装 torch + requirements）：

```bash
# 1) 建环境（Python 3.13）
conda create -n llm-surgery python=3.13 -y
conda activate llm-surgery

# 2) 升级该环境自己的 pip
python -m pip install -U pip

# 3) 装 CUDA 版 PyTorch（驱动只到 CUDA 12.8 的机器把索引换成 cu128）
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# 4) 装其余依赖
python -m pip install -r requirements.txt

# 5) 可选：LPIPS 感知指标（惰性导入，不装也能跑其余全部功能）
python -m pip install lpips
```

`requirements.txt` 只约束下界（`torch>=2.0`、`torchvision>=0.15`、`numpy>=1.24`、`pillow>=10.0`、`matplotlib>=3.8`、`pypdf>=4.0`），实测的三个版本组合见 2.2 节。DeepSeek 医生臂需要 API 凭据，由环境变量注入、不入库；没有凭据时该臂自动跳过，不影响其余四臂。

### 3.4 gaussian-contamination 与 cifar-surgery

```bash
# gaussian-contamination：只需要 torch 与 numpy
python -m pip install "torch>=2.0" "numpy>=1.24"

# cifar-surgery：额外需要 torchvision（CIFAR-10 与 ResNet18）
python -m pip install "torch>=2.0" "torchvision>=0.15" "numpy>=1.24"
```

## 四、测试与实验运行命令

### 4.1 各项目一条命令总表

| 项目 | 命令 | 说明 |
|:---:|:---:|:---:|
| breakout-minatar | `python code/eval_big.py data/weights/w128b_dsh.npz --game breakout --episodes 10` | 三层网络稳健评测：5 个 seed（1000–1004）× 10 局 = 50 局快速评测；`--episodes 200` 即标准 1,000 局口径 |
| breakout-minatar | `python code/baseline_random.py --episodes 50 --sticky 0.1 --seed 0` | 随机策略基线，50 局，输出 JSON 到标准输出 |
| breakout-minatar | `python code/eval_breakout_b.py data/weights/w128b_dsh.npz --episodes 50 --seed 0` | 单 seed 50 局的最小评测入口（三层网络通用） |
| breakout-minatar | `python code/eval_any.py data/weights/w128b_dsh.npz breakout --episodes 50` | 跨游戏对照入口，第二个位置参数是游戏名 |
| breakout-atari | `python code/atari_eval.py --policy random --episodes 50 --sticky 0.1 --out atari_rand50.json` | ALE 随机基线，50 局；`--sticky 0.25` 为 ALE 默认口径 |
| breakout-atari | `python code/atari_eval.py --weights data/route_a/atari_A_w128.npz --encoder atari_encode --episodes 50 --sticky 0.1 --out atari_w128_50.json` | 用 v1 编码器评测 A 路 128 单元权重 |
| video-diagnosis | `python -m unittest discover -s tests -t .` | 54 个单元测试（stdlib unittest），应全绿 |
| video-diagnosis | `python scripts/smoke_e2e.py` | 端到端冒烟：迷你数据 → 训练 → 手术闭环 → 短剧，末行为 `"smoke": "PASS"` |
| video-diagnosis | `python scripts/gen_sprite_data.py --out data/sprite` | 生成域 B 剧情数据（零版权，程序化 sprite） |
| video-diagnosis | `python scripts/train_domain.py --config configs/sprite/sprite_small.json` | 域 B 直接训练的上限参照（最小规模配置） |
| video-diagnosis | `python scripts/run_surgery_loop.py --config configs/surgery/surgery_random.json` | 随机处方闭环（不需要 API 凭据），可作为闭环的最小可运行示例 |
| video-diagnosis/v1 | `python code/v1_main.py prepare --root .` | V1 前置阶段：注入三种缺陷、生成盲诊断统计 |
| gaussian-contamination | `python code/s0_main.py --rhos 0.00 --seeds 42 --steps 400 --no-llm` | 单档污染强度的最小复现（`--no-llm` 只跑非语言模型臂） |
| gaussian-contamination | `python code/align_check.py` | 对齐自检：核对结果表与原始记录的口径 |
| cifar-surgery | `python code/s1_main.py --phase base` | 基础阶段（多档比例 × 多个种子的权重手术网格） |
| cifar-surgery | `python code/validate_s1.py` | 结果表校验；`--final` 为定稿校验 |

命令中的脚本名与参数名逐一取自源码里的 argparse 定义，没有臆造。权重文件随仓库交付，但重组后不再与脚本同目录，所以表中一律写相对项目根的路径。两处与"查找机制"有关的细节决定路径该怎么写，值得单说明：其一，`eval_big.py` 的位置参数是一个 **glob 模式**（源码里 `glob.glob(a.pattern)`），相对**当前工作目录**解析，因此必须写 `data/weights/w128b_dsh.npz`；写成裸文件名 `w128b_dsh.npz` 时匹配到 0 个文件，脚本不报错、只写出一份空结果。其二，`atari_eval.py` 的 `--encoder atari_encode` 传的是**模块名**，脚本自己把 `code/encoder/` 插进 `sys.path`，所以编码器归入子目录后这一项照旧可用，只需把 `--weights` 指向 `data/route_a/atari_A_w128.npz`。

### 4.2 可运行的小规模示例（三步，合计几分钟）

主项目 50 局快速评测：

```bash
cd breakout-minatar
python code/eval_big.py data/weights/w128b_dsh.npz --game breakout --episodes 10
```

预期输出形如 `w128b_dsh  breakout  mean=...  ci95=[..., ...]  per_seed=[...]`，同时在当前目录写出 `big_results.json`。这条命令走的就是标准评测路径（5 seed × 10 局，seed 1000–1004、softmax 采样、sticky 0.1、单局 10,000 步上限），把 `--episodes` 改成 200 就得到第八节结果表里 128 单元那一格的 1,000 局口径。

video-diagnosis 用最小配置跑通训练：

```bash
cd video-diagnosis
python scripts/gen_sprite_data.py --out data/sprite
python scripts/train_domain.py --config configs/sprite/sprite_small.json
```

`sprite_small.json` 的配置是 3 epoch、batch 16、学习率 1e-3、seed 0、`device: auto`、输出到 `checkpoints/sprite_seed0`，属于"域 B 直接训练的上限参照"，不涉及任何手术与语言模型调用。

Atari 侧最小运行：

```bash
cd breakout-atari
python code/atari_eval.py --policy random --episodes 50 --sticky 0.1 --out atari_rand50.json
```

实测环境推进约 0.195 毫秒/步、随机策略局均约 186 步，50 局在 CPU 上不到 5 秒。

## 五、外部复用声明

本节区分"本人实现"与"复用部分"，逐项给出许可与出处。

| 类别 | 内容 | 许可与出处 |
|:---:|:---:|:---:|
| 复用（环境库） | MinAtar 的 Breakout 环境实现；`code/env/minatar_breakout.py` 是 MinAtar Breakout 的逐行等价副本，供本地前向使用 | MIT，Kenny Young 与 Tian Tian，MinAtar 2019 |
| 复用（Atari 环境） | gymnasium 1.4.0 与 ale-py 0.12.1 提供 `ALE/Breakout-v5`，ROM 由 ale-py 轮子内置 | MIT / GPL-2.0（ALE 本体），Farama Foundation |
| 复用（思路与对照） | 原博客《Sparks of Weight-Space Programming》的思路与全部实验日志：https://rikiyat.github.io/blog/weight-space-programming/ 与 https://github.com/RikiyaT/lm_understand-logs | 仅作思路来源与对照，未复用其代码与权重 |
| 复用（模板） | 演示页模板复用本人站点 ruc-yjy.site | 本人所有 |
| 复用（数据） | torchvision 提供的 MNIST 原始图像，作为域 A 双目标运动序列的素材 | BSD-3-Clause |
| 复用（工具） | ffmpeg（短剧拼接与转码）；DeepSeek API（作为研究对象，不生成代码） | LGPL / 商业 API |
| 复用（设计思想） | SimVP / OpenSTL 的视频预测模型设计思想；Surgical Fine-Tuning、Task Arithmetic、幅度剪枝、BitFit、ROME/MEMIT 的文献锚点 | 仅参考思想与文献，代码为独立实现的精简版 |
| 本人实现 | 600 维六通道语义编码器、四类构造（乘积项、相位例外、方向墙修正、硬合取）与全部权重数值、Atari 编码器 v1/v2 与 RAM 真值校验、MiniSimVP、两个域的数据生成器、手术操作库与康复范围投影、诊断模块、处方 Schema 与闭环编排、评测与汇总脚本、短剧管线、全部实验脚本与图表 | 本仓库 |

关于 517.4 的口径红线：博客的 517.4 分是**零前向**口径（模型不看任何一局结果、一次写完权重），本项目零前向的最好成绩是 2.030 分，只有它的 0.39%；本项目的高分（119.176 / 323.166 / 349.288）全部来自**带前向预算**的设定（允许在环境里跑若干局再改）。两种设定不是同一件事，**不得混比**。本项目的 600 维编码器与全部权重均为本人实现，与博客的原版布局不同，任何对比只能读作"布局相似条件下的复刻"。

## 六、AI 使用声明

本节覆盖整个项目，按课程要求单列。

工具：DeepSeek Harness 平台，模型为 GLM 与 DeepSeek 系；主线实验中写出权重数值的是 DeepSeek 系模型，所有调用记录与会话存档在工作区内可追溯。

主要用途分三类。第一类是权重构造迭代与诊断：模型阅读每轮前向回传的十项反馈（平均分、步数分布、动作频率、球相对挡板位置时的动作分布、掉球列、挡板停留、落点误差分档、触顶统计等），写出诊断并给出下一轮的权重数组或构造改动。第二类是手术方案生成：video-diagnosis 的 doctor 模块把诊断报告与历史指标交给模型，由它在封闭操作库内输出受 Schema 硬校验的处方 JSON，处方由确定性代码执行，不生成可执行代码。第三类是实验脚本与页面工程：评测脚本、前向驱动、汇总脚本、演示页与报告排版由 AI 辅助编写。

验证方式四种。其一，独立评测脚本逐位对拍：同一份权重的两遍评测逐局分数完全相等，独立进程复跑同一 seed 的结果逐位相同。其二，RAM 真值校验：Atari 编码器输出的挡板列与球坐标逐帧对齐 ALE 的 RAM 真值，挡板格号 100.0000%、可见帧球坐标 100.0000%，不可见帧单独统计并列出占比。其三，双端 MD5：远端与本地文件逐个比对一致后才入账。其四，噪声带判定：每一轮按当轮分数水平现场估计 95% 噪声带，落在带内的改动一律视为不可分辨、不接受为提升。

所有结果数字都能在工作区的 JSON 与 Markdown 交付件中逐条追溯，本人能解释核心代码与每一处结论的来源。

## 七、仓库结构

```
LLM-Weight-Space-Programming/
├── README.md
├── LICENSE
├── .gitignore
├── breakout-minatar/          主项目：MinAtar Breakout 上的权重直写
│   ├── code/                  入口脚本留根：评测入口、前向驱动、演示页生成器
│   │   ├── weights/           权重构造、诊断、复核脚本（按容量档各一组）
│   │   ├── eval/              评测脚本
│   │   ├── probe/             反馈探针与编码器探针
│   │   ├── baseline/          随机策略与手工控制律基线
│   │   ├── b1/                B1 系列（从零构造）脚本
│   │   ├── env/               MinAtar Breakout 逐行等价副本与六通道编码器
│   │   └── archive/           废弃脚本的本地 .bak 备份（被 ignore，不入库）
│   ├── scripts/               运行入口与批量脚本：check / slides / weights 三组
│   ├── data/                  权重 npz（data/weights/）、阶段快照、逐轮 round_data
│   ├── results/               评测 JSON 与轮次台账，根上留演示页要读的 w32b_rounds.json 与初始任务书
│   │   ├── probe/  weights/  eval/  baseline/     四类结果按来源分组
│   ├── docs/                  design / eval / forward_log / probe / baseline / receipts
│   ├── slides/                演示页 HTML、导出的 PDF（make_slides_pdf.py）与模板；生成器已过时
│   ├── figs/                  图件
│   └── README.md
├── breakout-atari/            Atari ALE Breakout：编码器 v1/v2、A 路与 A+ 路
│   ├── code/                  入口 atari_eval.py 与 atari_validate_ram.py 留根
│   │   └── probe/  encoder/  route_a/  v2/  aim/  b1/  六方向脚本分组
│   ├── data/                  同六方向：RAM 真值校验、B1 规格、各组权重与实验数据
│   ├── results/               同六方向：评测 JSON 与轮次台账
│   ├── docs/                  aim / b1 / route_a / v2 四方向的说明与结论
│   └── README.md
├── video-diagnosis/           小型视频预测模型的 LLM 神经外科
│   ├── configs/               四组：sprite / surgery / movingmnist / ablation（full_finetune.json 留根）
│   ├── scripts/               七组：train / eval / data / experiments / report / audit / ops
│   │                          四个入口脚本（smoke_e2e、gen_sprite_data、train_domain、run_surgery_loop）留根
│   ├── results/               exp1 / threshold / regimes / small / ablation / surgery / parallel / summary
│   │   └── legacy_fp16/       AMP 修复前的废弃实验读数（改组时并入 results/ 之下）
│   ├── docs/  report/  slides/  demo/  tests/     文档、报告与图、演示材料、54 个单元测试
│   └── v1/                    V1 诊断流水线（注入三种缺陷 + 盲诊断 + 修复验证）
├── gaussian-contamination/    高斯污染注入：337 个权重的小网络，可修性边界
├── cifar-surgery/             CIFAR-10 / ResNet18 上的权重手术
├── env-setup/                 三套 pip freeze 与环境说明（已清洗）
│   ├── llm-surgery/  new5090/  ruc5090/           每台机器一个子目录：freeze + 环境说明
│   └── scripts/               装环境与验收脚本（01-install / 02-verify / 03-acceptance / probe_env）
├── report/                    期末报告源码：report.tex、reference.bib、latexmkrc、figures/；产物在 out/（不入库）
├── docs/inventory/            资产盘点报告
└── _migration/                迁移清单与 MD5 核对记录（不入 git）
```

管理方式是两层分组：项目一层按"哪个子课题"分（minatar / atari / video / 污染 / CIFAR / 环境），项目内一层按"这批文件是干什么的"分——`code / scripts / data / results / docs / slides / figs` 各占一个目录，入口脚本留在 `code/` 与 `scripts/` 的根上（读的人不必先猜它躺在哪个子目录），其余脚本与结果再按实验方向（weights、eval、probe、route_a、v2、aim、b1 等）分下去。这样做的目的是让"读代码的人"和"看结果的人"不必共用一套命名约定，也让新增一个实验方向时只需新建一个同名子目录，而不是在一个平铺目录里继续加前缀。

数据与权重政策：`data/` 下的大数据（MNIST、MovingMNIST、sprite 的原始与预处理 npz）不入 git，获取与预处理命令见各项目 `data/README.md`；**`.pt` 检查点一律不入 git**（共 339 个、约 1.48 GB，首次推送时使打包体积达 935 MB，且与本政策原本写的「不小于 10 MB 的写下载或重建说明」一致，故统一按重建处理：各 `configs/*.json` 可复现对应检查点，命令行见各项目 README）。权重 `.npz` 体积很小（主线四个容量档在 160 KB 到 755 KB 之间），全部入库。`_migration/` 只记录迁移过程，不入 git。

## 八、主要结果与口径

统一评测口径：5 个 seed × 200 局 = 1,000 局、`env.reset(seed=1000+k)`、动作从 softmax 采样、sticky 0.1、单局 10,000 步上限。所有比较必须在这套口径下做。

| 方法 | 参数量 | 经验量 | 分数（1,000 局） | 95% 置信区间 |
|:---:|:---:|:---:|:---:|:---:|
| 随机策略 | — | 0 | 0.512 | [0.466, 0.558] |
| 手工 PD 控制律 | 1,634 | 人设计 | 11.040 | [10.313, 11.767] |
| 零前向直写（600 维，最好） | 20,486 | 0 | 2.030 | — |
| PPO 400 维 1 亿步（best-of-3） | 14,119 | 1 亿步 | 21.378 | — |
| 直写 32 单元 × 50 次前向 | 20,486 | 10,000 局 | 119.176 | [110.716, 127.636] |
| 直写 96 单元 × 50 次前向 | 67,590 | 10,000 局 | 323.166 | [307.315, 339.017] |
| 直写 128 单元 × 50 次前向 | 94,214 | 10,000 局 | 349.288 | [332.448, 366.128] |
| 博客 Astra（他人成果，零前向） | 20,486 | 0 | 517.4 | — |

结论数字的可验算算式（全部由上表原始值直接算）：

- 本项目最好成绩相对本项目的 PPO 最好成绩：349.288 ÷ 21.378 = 16.34 倍。
- 本项目最好成绩相对随机策略：349.288 − 0.512 = +348.776，即 349.288 ÷ 0.512 = 682.20 倍。
- 128 单元相对 96 单元：349.288 − 323.166 = +26.122；但把 5 个 seed 当独立块按 t(4) 给区间时两者重叠，因此取保守读法——两者在同一水平带，不宣称 128 更强。
- 与博客的定位关系（口径不同，只作定位不比大小）：349.288 ÷ 517.4 = 67.5%；零前向口径下 2.030 ÷ 517.4 = 0.39%。

Atari ALE Breakout 侧（同一套 5 seed × 200 局口径，sticky 0.1）：

| 方法 | 分数（1,000 局） | 95% 置信区间 |
|:---:|:---:|:---:|
| 随机策略 | 1.1500 | [1.0780, 1.2220] |
| 编码器 v1 + 折返镜像族 + 读数斜率修正（w32 与 w128 同一张函数） | 69.6450 | [68.0201, 71.2699] |

算式：69.6450 − 1.1500 = +68.4950；换到 ALE 默认的 sticky 0.25 口径，随机基线 1.2890、最好 41.4770，41.4770 − 1.2890 = +40.1880。

未落盘的数字（建库当日晚间仍在跑的瞄准类与 B1 类实验）一律标注"未落盘"，不在本表出现，也不以推测值代替。

## 九、诚实声明

仓库建立晚于开发开始：主项目与两个前置实验的开发自 2026 年 10 月下旬起，video-diagnosis 的 v0 版本于 2026-11-09 夜落地，而本仓库到 2026-11-23 才创建。因此 git 历史是按模块补提交的，提交时间反映的是整理入库的时点，不是当年的开发时点。

具体做法：按模块（项目）分批提交，提交信息写清该批次的来源目录与文件范围；不修改任何提交的 author date，不使用 `--date` 之类的参数伪造时间，不做时间旅行式的拆提交。每个项目的原始实验记录（`results/` 下的 JSON、JSONL、CSV 与 Markdown）按原样入库，作为"数字出自哪里"的证据链。

同理，报告与演示材料里出现的每一次分数跃迁都对应一条能说清话的机制改动，而不是调参试出来的；失败与回滚的记录同样保留（消融表里的负结果没有删除）。

## 十、许可

代码以 MIT 许可发布，全文见 `LICENSE`。复用的第三方组件遵循各自许可（见第五节）。

## 十一、期末报告与提交包

期末报告共 8 页（含参考资料），源码在 `report/`：`report.tex`（ctexart + XeLaTeX）、`reference.bib`（biblatex，第一条即原始博客）、`latexmkrc` 与 `figures/`（7 张图，来源与数据出处见 `report/figures/README.md`）。编译只需在 `report/` 目录运行 `latexmk`，中间产物与 `report.pdf` 全部写入 `report/out/`（不入库）。报告第 3 节按逐轮记录拆解 w128b 会话第 0→1 轮与第 1→3 轮的"读数、诊断、改动"，第 4 节给出三种投毒方法、DeepSeek 的盲诊断推理链与修复代码；表中的数字均取自 `results/` 与 `data/` 下的原始记录，并附逐步算式。

演示 PDF 为 `breakout-minatar/slides/SLIDES_weight_space_breakout.pdf`，21 页（封面、4 个幕头、16 页正文），由 `python breakout-minatar/slides/make_slides_pdf.py` 从演示页 HTML 逐节导出（需要 `playwright`、`pymupdf` 与本机 Edge）。

提交压缩包 `final-2026001411.zip`（顶层目录 `final-2026001411/`）的构成如下。

|:---:|:---:|
|:---:|:---:|
| 组成 | 说明 |
| 代码与记录 | 定稿提交 `7e65b36` 的全部 git 跟踪文件，再按下表剔除三类中间数据与一份旧备份；剔除项不含任何代码 |
| 新增两件 | 顶层 `report.pdf`（`report/out/report.pdf` 的副本）与 `slides.pdf`（上述演示 PDF 的副本） |
| 剔除：逐轮权重快照 | `breakout-minatar/data/w*_round_data/*.npz` 与 `data/w32b_round_weights/*.npz`，294 个文件、141.0 MB |
| 剔除：逐局原始记录 | `breakout-minatar/data/w64b_round_data/*_record.json`，50 个文件、31.1 MB |
| 剔除：旧备份 | `breakout-minatar/slides/SLIDES_backup_20261123.pdf`，6.2 MB，已被新导出的 PDF 取代 |

剔除的三类都是可重建的中间数据或旧备份。同目录的参数、预算与前向摘要 JSON（`*_params_round*.json`、`*_budget_round*.json`、`*_forward.json`、`*_build.json`）与逐轮日志全部保留，逐轮权重可由它们配合各容量档的 `code/weights/w*_build.py` 重建（w128b 的重建已核对 md5 与快照一致），逐局记录可由 `w*_forward.py --round k` 重跑得到。仓库本身（GitHub 与 `git archive`）仍完整包含这些文件。
