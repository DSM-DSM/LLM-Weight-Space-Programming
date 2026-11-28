# breakout-minatar — 让语言模型直接写 MinAtar Breakout 的网络权重

**一句话问题**：不经过梯度、不经过反向传播，让 LLM 直接读权重、直接写权重，能在这个游戏上打到多少分；与「博客给的 517.4 分」这条零反馈路线差在哪里、用什么补。

> 本目录由 `新方向\s7_weightgen` 只读复制而来（源目录原地保留作存档），文件按类别归位、文件名一律不改。源目录里 `atari_*` 开头的实验产物已单独归入 `breakout-atari\`。

## 目录

|:---|:---|
| 路径 | 内容 |
|:---|:---|
| `code/` | 核心实现，按方向分子目录：`b1/`（B1 路）、`baseline/`（手工 PD 与随机基线）、`env/`（`encode6.py` 六通道语义编码、`minatar_breakout.py` 环境逐行复刻）、`eval/`（`eval_breakout.py` 等评测与重测入口）、`probe/`（`s7_*.py` 各消融臂与调用记录）、`weights/`（`w*_build.py` 各容量档构建、`w*_forward.py` 前向预算迭代）；入口脚本（`w128b_forward.py`、`eval_any.py`、`baseline_random.py` 等）、演示页生成器与形状自检留 `code/` 根，历史备份在 `code/archive/` |
| `scripts/` | 一次性工具脚本，按用途分 `weights/`（w 系列构建/补丁/收尾）、`check/`（编号与重建校验、独立复核）、`slides/`（演示页验收）|
| `data/weights/` | 各档最终权重 `*.npz`（`w32b_dsh.npz`、`w96b_dsh.npz`、`w128b_dsh.npz` 等） |
| `data/w*_round_data/` | 50 轮逐轮前向记录（每轮一个 npz/json） |
| `data/calls/` | LLM 调用原始记录（`*.jsonl` + `*.meta.json`） |
| `data/breakout_weights/`、`data/stage_snap/` | 手工扫描权重与分阶段快照 |
| `results/` | 评测与实验产出，按方向分 `probe/`（`s7_*` 消融与零前向探针、`r01–r03`、`dump*`）、`weights/`（`w*_rounds/bilinear/forward_budget`、`w96b_*` 交付自检、`bn_*`/`diag_k4_*` 诊断、`w*_diag/` 逐轮诊断子目录）、`eval/`（`eval_*.json` 成品评测、`retest_results.json`）、`baseline/`（`ppo_600_wide.json`）；`w32b_rounds.json` 与 `w32b_initial_task.md` 因演示页生成器按 `results/` 根读取而留原位 |
| `slides/` | 演示页全套：`SLIDES_weight_space_breakout.html`、`SLIDES_src_template.html`、`slide_tpl.html`、`rucsite.html`、`theme_pack.js`、`demo_breakout.gif`、`ruc_beamer_templates/` |
| `figs/` | 论文图与作图脚本（`fig_*.png`、`make_*.py`） |
| `docs/` | 报告与设计文档：总报告 `REPORT_weight_space_breakout.md` 与汇报稿 `breakout_report_20261119.md` 留根；分析分 `design/`（`DESIGN_*.md`）、`eval/`（`eval_*.md`、`w96b_report.md`）、`forward_log/`（`*_forward_log.md`、`*_stage_log.md`）、`receipts/`（收据类）、`probe/`（`s7_mnist_pairs.md`）、`baseline/`（`ppo_600_wide.md`） |

## 入口命令

```powershell
# 评测一份权重（1,000 局 = 5 种子 × 200 局，动作 softmax 采样，sticky 0.1）
python code/eval_breakout.py data/weights/w128b_dsh.npz --episodes 200 --seed 0

# 前向预算迭代：跑第 k 轮、汇总成 rounds、只查看已消耗的前向次数
python code/w128b_forward.py --round k --diag results/weights/w128b_diag/w128b_roundk_diag.json
python code/w128b_forward.py --assemble
python code/w128b_forward.py --ledger

# 演示页（slides/SLIDES_weight_space_breakout.html）自 2026-11-24 起以手改版为准，
# 由人工维护，**不要再跑 code/build_slides.py 覆盖它**（该生成器为历史版本，已过时）。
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
