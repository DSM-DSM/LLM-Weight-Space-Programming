# breakout-atari — Atari 上的权重直写：编码器、A 路、A+、瞄准与 B1

**一句话问题**：Breakout 在真实 Atari 上状态更复杂（210×160 像素、RAM 可读），「可读编码器 + 手写构造 + LLM 写权重」这条路线还能不能拿到显著高于随机的分数，瓶颈是编码器还是构造。

> 本目录由 `新方向\s7_weightgen` 里 `atari_*` 开头的全部产物与 `code\atari_*` 只读复制而来，源目录原地保留。**这些文件在迁移当时仍在被两个实验工单写入**，本目录是 2026-11-23 13:30 的快照；源目录里的同批文件仍在继续更新。

## 目录

各目录下按研究方向分同名子目录（`aim` / `b1` / `encoder` / `probe` / `route_a` / `v2`），与 `code/` 的分组一一对应；某方向在某目录没有文件时不建空目录。

|:---:|:---:|
| 路径 | 内容 |
|:---:|:---:|
| `code/` | 入口 `atari_eval.py`（1,000 局评测）、`atari_validate_ram.py`（逐帧对 RAM 校验）留在根；脚本按方向分在 `code/encoder/`（`atari_encode.py` v1 六通道、`atari_encode_v2.py` 加像素级球速 vx/vy）、`code/route_a/`（`atari_A_build*.py` / `atari_A_round*.py` / `atari_A_summary*.py`）、`code/v2/`、`code/aim/`、`code/b1/`、`code/probe/` |
| `data/` | 各档权重快照按方向分组：`route_a/`（`atari_A_*.npz` 8 份）、`v2/`（5 份）、`aim/`（2 份）、`b1/`（1 份）；另有 `b1_specs/`（B1 每轮权重规格 `r01..r50.json` + 帧图）、`ram_validation/`（RAM 校验的帧图与 npz） |
| `results/` | 全部评测与诊断 JSON 按方向分组：`route_a/`（24 份，含 A+ 移植的 `atari_aplus_diag.json`）、`v2/`（16）、`aim/`（11）、`probe/`（8：`atari_probe*.json`、`atari_env_setup.json`、`atari_work_diag.json`、`atari_lategame_dynamics.json`）、`b1/`（6，含 50 轮台账 `rounds_log.json`）、`encoder/`（2） |
| `docs/` | 摘要与反馈报告按方向分组：`route_a/`（7：`atari_A_summary*.md`、`atari_A_w*_report.md`、`atari_A_w*_feedback100.md`、`atari_A_w32_p2_notes.md`）、`aim/`、`v2/`、`b1/` 各 1 份 |

## 入口命令

```powershell
# 评测一份 Atari 权重（1,000 局 = 5 组 × 200 局，env.reset(seed=1000+k)）
python code/atari_eval.py --weights data/route_a/atari_A_w128.npz --encoder atari_encode `
    --episodes 1000 --sticky 0.1 --out results/eval_A_w128_s010.json

# 随机基线（同 sticky 口径）
python code/atari_eval.py --policy random --episodes 1000 --sticky 0.25 --out results/random_s025.json

# 逐帧校验编码器（对 RAM）
python code/atari_validate_ram.py
```

## 结果表（v1 编码器，1,000 局）

|:---:|:---:|:---:|:---:|:---:|
| 容量档 | sticky 0.1 得分 | 随机 0.1 = 1.1500 | 算式 | sticky 0.25 得分 |
|:---:|:---:|:---:|:---:|:---:|
| w32 | 49.2260 | 1.1500 | 49.2260 − 1.1500 = +48.0760 | 32.4210 |
| w64 | 56.7930 | 1.1500 | 56.7930 − 1.1500 = +55.6430 | 41.2620 |
| w96 | 56.7930 | 1.1500 | 56.7930 − 1.1500 = +55.6430 | 41.2620 |
| w128 | 56.7930 | 1.1500 | 56.7930 − 1.1500 = +55.6430 | 41.2620 |

数字来源：`docs/route_a/atari_A_summary.md` §0 与 §1 表格（原始值可在 `results/route_a/atari_A_w*_eval_sticky*.json` 里 Ctrl+F 找到）。

- 100 轮后（A 路 w32 / w128 两档，sticky 0.1）：**69.6450**，见 `docs/route_a/atari_A_summary100.md`；原始值在 `results/route_a/atari_A_w128_eval100_sticky010.json` 的 `"mean": 69.645`。
- 与 v1 的 56.7930 相比：69.6450 − 56.7930 = **+12.8520**（`docs/route_a/atari_A_w128_report.md`）。
- v2 编码器（像素级 vx/vy）在 sticky 0.1 下并未超过 v1：w32 47.8340（v1 49.2260，差 **−1.3920**），w64/w96/w128 47.1240（v1 56.7930，差 **−9.6690**），见 `docs/v2/atari_v2_summary.md` §0。

## 已知限制

- 本目录是「复制当下快照」，`atari_B1_*`、`atari_aim_*`、`atari_lategame_dynamics.json` 等仍在被实验写入，数值以源目录为准；本仓库不做任何回写。
- 评测口径固定为 5 组 × 200 局 = 1,000 局、sticky 0.1 / 0.25 两档；换口径的数字不能与本表直接比。
