# video-diagnosis — 让模型自己诊断自己：视频预测模型的权重手术与康复

**一句话问题**：视频预测模型（MovingMNIST→sprite 域迁移）坏掉之后，「先诊断病因、再按处方做无数据权重手术、最后门控回滚」这套流程，比拼预算相同的规则处方或随机处方更管用吗。

> 本目录由 `final-project`（独立 git 仓库）只读复制而来：**只复制文件内容，`final-project\.git\` 一律未复制**；源目录原地保留。源仓库的 `README.md` 按原名存于 `docs\README.md`，`requirements.txt`、`.gitignore` 在项目根。

## 目录

|:---|:---|
| 路径 | 内容 |
|:---|:---|
| `code/neurosurg/` | 主包：`train.py` 训练、`diagnostics.py` 诊断、`doctor/` 医生模块、`schema.py` 配置校验、`models/`、`ops/`、`eval/`、`data/` |
| `configs/` | 实验配置：域迁移预训练（`movingmnist_*`、`sprite_*`）与手术/消融 A1–A4（含 seed1/seed2 复本） |
| `data/` | 数据：`sprite/`、`moving_proc/`（预处理 npz）、`movingmnist/`（原始 npy）、`mnist_raw/`；获取与预处理见 `data/README.md` |
| `checkpoints/` | 8 个训练好的 `best.pt` + `history.jsonl`；`_legacy_fp16/` 为 fp16 旧产物 |
| `results/` | 主结果（`*.jsonl` 逐轮、`*_best.pt`、`exp1/`、`regimes/`、`small/`、`threshold/`、`parallel_*`） |
| `results/legacy_fp16/` | fp16 时期基线记录（B1/B2/B3/Ours 同构目录） |
| `report/` | `report.md` / `report.pdf`、`summary.csv`、`tables.md`、`figs/`、`figs_mid/` |
| `slides/` | `slides.pdf` / `slides.md`、`cheat_card.pdf`、`notes.md`、`REHEARSAL.md` |
| `scripts/` | 40+ 脚本：数据生成、训练、手术闭环、汇总、审计、出图、出 PDF |
| `tests/` | 54 个单元测试 |
| `docs/` | `reproduce.md`、`code_guide.md`、`parallel.md`、`submission_record.md` 等 |
| `demo/` | 演示素材（`drama/` 短剧帧） |
| `dist/` | 打包产物（提交 zip 与三个 txt；`final-project.bundle` 含完整 git 历史，按 `.git` 同性质未入库） |

## 入口命令（均为源仓库文档中的真实命令）

```powershell
pip install -r requirements.txt

# 自检三件套
python -m unittest discover -s tests -t .        # 54 个测试，末行应为 OK
python scripts/smoke_e2e.py                      # 端到端冒烟，末行 "smoke": "PASS"
python scripts/audit/audit_all.py --quiet              # 十二道闸一次跑完

# 数据（首次会经 torchvision 下载 MNIST 原始图到 data/mnist_raw）
python scripts/gen_sprite_data.py --out data/sprite --seed 0 --n-train 2000
python scripts/data/gen_moving_data.py --out data/moving_proc --n-train 10000

# 训练与手术
python scripts/train_domain.py --config configs/movingmnist/movingmnist_pretrain.json
python scripts/run_surgery_loop.py --config configs/surgery/surgery_random.json    # 无需 API key
python scripts/run_surgery_loop.py --config configs/surgery/surgery_deepseek.json  # 需 API key
python scripts/train/run_all_arms.py --ckpt checkpoints/movingmnist_seed0/best.pt `
    --data data/sprite/sprite_train.npz --val data/sprite/sprite_val.npz `
    --out results/exp1 --seeds 0 1 2 --budget 400

# 从随包结果重算表格（不训练）
python scripts/eval/aggregate.py --root results --out report
```

## 结果表（`report/summary.csv` 原文，n = 该臂的 run 数）

|:---|:---:|:---:|:---:|:---:|
| 臂 | n | mse_mean | mse_std | ssim_mean |
|:---|:---:|:---:|:---:|:---:|
| B1 全量微调 | 3 | 0.009096 | 1e-06 | 0.7481 |
| B2 规则处方 | 8 | 0.016410 | 0.0 | 0.4354 |
| B3 随机处方 | 8 | 0.012788 | 0.001995 | 0.5020 |
| Ours（LLM 手术） | 8 | 0.015259 | 0.001609 | 0.4897 |
| A1 无诊断 | 3 | 0.014040 | 0.002159 | 0.5540 |
| A2 按SSIM选 | 3 | 0.013377 | 0.000700 | 0.5645 |
| A3 无康复 | 3 | 0.016970 | 0.0 | 0.4436 |
| A4 无回滚门控 | 3 | 0.013803 | 0.000458 | 0.5396 |
| A5 克制提示词(v2) | 3 | 0.013330 | 0.000390 | 0.5623 |

算式（直接从表中原始值相减，mse 越小越好、ssim 越大越好）：

- Ours − B3（随机处方）：0.015259 − 0.012788 = **+0.002471**（mse 更高）；ssim 0.4897 − 0.5020 = **−0.0123**。
- Ours − B2（规则处方）：0.015259 − 0.016410 = **−0.001151**（mse 更低）；ssim 0.4897 − 0.4354 = **+0.0543**。
- B1 全量微调 − Ours：0.009096 − 0.015259 = **−0.006163**；ssim 0.7481 − 0.4897 = **+0.2584**。

表里能直接读到的三件事，不做超出表格的推断：

1. **有监督全量微调（B1）仍是最好的**：mse 0.009096、ssim 0.7481，两项都领先其余各臂。
2. **本表的 Ours 没有超过随机处方（B3）**：mse 0.015259 vs 0.012788（差 +0.002471），ssim 0.4897 vs 0.5020（差 −0.0123）；Ours 优于规则处方（B2），但差值 −0.001151 小于 Ours 自身标准差 0.001609，不宜读作稳健优势。
3. **消融臂里 A1（无诊断）、A2（按 SSIM 选）、A4（无回滚门控）、A5（克制提示词）的 mse 都低于 Ours**（0.014040 / 0.013377 / 0.013803 / 0.013330 对 0.015259），只有 A3（无康复）更差（0.016970）。即 `summary.csv` 这一版数据**不支持「三个部件都必要」的读法**；作者的解释与数据版本差异见 `report/report.md` 与 `docs/final_snapshot.md`。

## 已知限制

- `dist/final-project.bundle` 是 git bundle（含完整提交历史，等同 `.git`），按「绝不复制 .git」的口径未入库。
- `results/` 与 `results/legacy_fp16/` 里的 `*_best.pt` 共 43 个 ≥10MB 文件，逐个大小与「入库 / 写下载说明」标记见仓库根 `_migration/large_assets.csv`。
- 本仓库不含 git 元数据；如需提交请在本仓库内另做 `git init`（本单未做）。
