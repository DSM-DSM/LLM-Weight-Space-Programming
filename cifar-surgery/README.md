# cifar-surgery — 把玩具上的权重手术搬到 CIFAR-10 与真实模型上

**一句话问题**：`gaussian-contamination` 里那套「LLM 读权重 → 诊断污染 → 无数据手术」在 CIFAR-10 + ResNet-18 / 小 CNN 上还成不成立；如果不成，是「知道方向能修、LLM 不知道方向」还是「3% 编辑粒度本身不够」。

> 本目录由 `新方向\s1_cifar` 只读复制而来（源目录原地保留）。

## 目录

|:---|:---|
| 路径 | 内容 |
|:---|:---|
| `code/s1_main.py` | 主实验：base → llm → finalize 三段，逐行落 CSV |
| `code/s1_llm.py` | LLM 诊断与处方 |
| `code/build_report.py` | 从 CSV 重出 `docs/s1_report.md` |
| `code/validate_s1.py` | 终检（`--final`） |
| `code/recompute_a10.py`、`code/rho000_extra.py` | A10 重算与 ρ=0.00 补跑 |
| `code/run_s1.sh` | 远端启动脚本（先查显存空闲与在跑进程，再按 phase 依次执行） |
| `data/llm_calls/` | 两个模型 × 10 格 × 归档历史（`history/`）的原始调用记录 |
| `results/results_s1.csv` | 逐行主结果（312 行 = 任务 × 模型 × ρ × arm × seed） |
| `results/feasibility_s1.csv`、`results/dual_ceiling.csv`、`results/edit_budget.json`、`results/experiment_queue.csv` | 可行性、双上限、编辑预算、实验队列 |
| `results/incidents/` | 事故记录（`a10_diagnostic.json` 与两份修前结果快照） |
| `results/rho000_extra/` | ρ=0.00 的补充格与逐格结果 |
| `docs/s1_report.md`、`docs/dual_ceiling_report.md` | 总报告与双上限报告 |
| `results/md5_remote.txt` | 远端 CIFAR 包 MD5（`c58f30108f718f92721af3b95e74349a`） |

## 入口命令

```bash
# 三段（脚本先检查 GPU 空闲显存与在跑进程，再依次跑）
bash code/run_s1.sh

# 等价展开
python code/s1_main.py --phase base --resume
python code/s1_main.py --phase llm --resume
python code/s1_main.py --phase finalize
python code/validate_s1.py --final

# 重出报告
python code/build_report.py
```

## 结果表（`docs/s1_report.md` 汇总段，逐格 Δ 的合计与均值）

|:---|:---:|:---:|:---:|:---|
| 对比 | 逐格 Δ 合计 | 格数 | 均值 | 算式 |
|:---|:---:|:---:|:---:|:---|
| A5 − A1，kimi-k3.1-pro | −0.320600 | 10 | −0.032060 | −0.320600 / 10 = −0.032060（−3.21pp） |
| A5 − A1，deepseek-v4.1-flash | +0.250900 | 10 | +0.025090 | 0.250900 / 10 = +0.025090（+2.51pp） |
| A10 − A1（oracle 方向，3% 且仅限目标层） | −0.956700 | 24 | −0.039862 | −0.956700 / 24 = −0.039862（−3.99pp） |

逐格原始值示例（T1 = 猫对 8 个非猫非狗类、狗错标为猫；主指标 acc_hard；同报告 §2 表）：

|:---:|:---:|:---:|:---:|:---:|:---:|
| 任务 | 模型 | ρ | seed | A0′（干净） | A1（污染） |
|:---:|:---:|:---:|:---:|:---:|:---:|
| T1 | resnet18 | 0.00 | 42 | 0.7789 | 0.7695 |
| T1 | resnet18 | 0.00 | 43 | 0.7633 | 0.7637 |
| T1 | resnet18 | 0.00 | 44 | 0.7581 | 0.7499 |

算式（从原始逐行值）：

- T1/resnet18/ρ=0.00/seed42 的 headroom：A0′ − A1 = 0.7789 − 0.7695 = **0.0094**，报告标 `NO_HEADROOM`（<0.01 不开刀）。
- kimi 的 A5−A1 均值 −0.032060 意味着 **LLM 手术在 CIFAR 上平均是负收益**；它与 A3（干净样本微调）逐格相比 1/10 格更好，与全部五个 A7（随机处方）逐格相比 3/10 格更好。
- deepseek 的 A5−A1 均值 +0.025090 为正，但同样只胜过两档 A3 中的 2/10 格、五个 A7 中的 5/10 格——**接近随机水平**。
- A10（已知方向、3% 预算）均值 −3.99pp，说明**即使方向给对，3% 编辑粒度也不足以修复**；这条才是「粒度不够」的直接证据，而不是「LLM 不知道方向」。

## 已知限制

- 每格只有 3 个 seed（42/43/44），均值不配方差；报告 §2 先给逐 seed 原值，均值只用于二级比较。
- `results/results_s1.csv` 312 行里 ResNet 与 cnn_small 混排，读表请先按 `task × model` 过滤，未过滤的「总均值」会混淆两个模型。
- `results/incidents/` 保留了两次修前快照（A10 模板修、BN 修），事故与修正过程见 `docs/s1_report.md`；这两份快照不是当前结果，禁止混用。
