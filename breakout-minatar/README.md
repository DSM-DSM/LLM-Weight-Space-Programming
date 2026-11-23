# breakout-minatar — 让语言模型直接写 MinAtar Breakout 的网络权重

**一句话问题**：不经过梯度、不经过反向传播，让 LLM 直接读权重、直接写权重，能在这个游戏上打到多少分；与「博客给的 517.4 分」这条零反馈路线差在哪里、用什么补。

> 本目录由 `新方向\s7_weightgen` 只读复制而来（源目录原地保留作存档），文件按类别归位、文件名一律不改。源目录里 `atari_*` 开头的实验产物已单独归入 `breakout-atari\`。

## 目录

|:---|:---|
| 路径 | 内容 |
|:---|:---|
| `code/` | 核心实现：`encode6.py` 六通道语义编码、`minatar_breakout.py` 环境逐行复刻、`w*_build.py` 各容量档构建、`w*_forward.py` 前向预算迭代、`eval_breakout.py` 评测、`s7_*.py` 各消融臂 |
| `scripts/` | 一次性工具与修复脚本（源文件名以 `_` 开头者） |
| `data/weights/` | 各档最终权重 `*.npz`（`w32b_dsh.npz`、`w96b_dsh.npz`、`w128b_dsh.npz` 等） |
| `data/w*_round_data/` | 50 轮逐轮前向记录（每轮一个 npz/json） |
| `data/calls/` | LLM 调用原始记录（`*.jsonl` + `*.meta.json`） |
| `data/breakout_weights/`、`data/stage_snap/` | 手工扫描权重与分阶段快照 |
| `results/` | 评测输出：`eval_*.json` / `eval_*.md`、`*_rounds.json`、`s7_*.csv` 消融与预算表、`w*_diag/` 逐轮诊断 |
| `slides/` | 演示页全套：`SLIDES_weight_space_breakout.html`、`SLIDES_src_template.html`、`slide_tpl.html`、`rucsite.html`、`theme_pack.js`、`demo_breakout.gif`、`ruc_beamer_templates/` |
| `figs/` | 论文图与作图脚本（`fig_*.png`、`make_*.py`） |
| `docs/` | 报告与设计文档，总报告为 `REPORT_weight_space_breakout.md` |

## 入口命令

```powershell
# 评测一份权重（1,000 局 = 5 种子 × 200 局，动作 softmax 采样，sticky 0.1）
python code/eval_breakout.py data/weights/w128b_dsh.npz --episodes 200 --seed 0

# 前向预算迭代：跑第 k 轮、汇总成 rounds、只查看已消耗的前向次数
python code/w128b_forward.py --round k --diag results/w128b_diag/w128b_roundk_diag.json
python code/w128b_forward.py --assemble
python code/w128b_forward.py --ledger

# 重建演示页（HTML 由 build_slides.py 生成，输出到 slides/）
python code/build_slides.py
```

## 结果表（1,000 局口径，sticky 0.1）

|:---|:---:|:---:|:---:|
| 策略 | 参数量 | 经验预算 | 1,000 局得分 |
|:---|:---:|:---:|:---:|
| 随机策略 | — | 0 | 0.512 |
| 手工 PD 控制律 | 1,634 | 人设计 | 11.040 |
| PPO 400 维，seed 2（最好） | 14,119 | 1 亿步 | 21.378 |
| LLM 直写 32 单元 × 50 前向 | 20,486 | 10,000 局 | 119.176 |
| LLM 直写 96 单元 × 50 前向 | 67,590 | 10,000 局 | 323.166 |
| LLM 直写 128 单元 × 50 前向 | 94,214 | 10,000 局 | 349.288 |
| 博客 Astra 零前向（他人结果） | 20,486 | 0 | 517.4 |

数字来源：`docs/REPORT_weight_space_breakout.md`（每个数都能在该报告表格里逐行找到）。

算式（全部从表中原始值直接相减）：

- 128 单元 349.288 − PPO 1 亿步 21.378 = **+327.910**
- 96 单元 323.166 − PPO 1 亿步 21.378 = **+301.788**
- 32 单元 119.176 − 手工 PD 11.040 = **+108.136**
- 128 单元 349.288 − 博客 Astra 零前向 517.4 = **−168.112**

**注意口径**：本项目最高分全部来自「给 50 次前向预算」的设定；博客 517.4 是零反馈（写完不许看结果）。两者前向预算不同，**不能直接读作谁更强**，只能并列陈述。

## 已知限制

- 600 维输入是本项目自研的 `code/env/encode6.py` 六通道语义编码（player / danger / reward / projectile / trail / gauge），**不是 MinAtar 原生 400 维四通道**；因此与 517.4 的对比只能读作「布局相似条件下的复刻」。
- `data/calls/s7_feedback_01_BROKEN_3v8.jsonl` 是源目录里已标记为损坏的调用记录，按原名原样保留，未清洗。
- 50 轮 × 200 局 = 10,000 局经验，与 PPO 每臂 1 亿步差四个数量级；两者的墙钟与算力不可换算比较。
