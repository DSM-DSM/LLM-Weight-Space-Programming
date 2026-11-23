# video-diagnosis\v1 — 三种权重损坏的无数据修复：LLM 处方 vs 随机 vs oracle

**一句话问题**：把同一个视频预测模型的权重按三种方式弄坏（GroupNorm 增益统一缩放、卷积核低秩截断、卷积核剪枝），让 LLM 只看权重统计做诊断并给出无数据修复，能不能把指标拉回接近原始水平，与随机同预算处方、oracle 上限分别差多少。

> 本目录由 `新方向\v1_video` 只读复制而来（源目录原地保留）。`MERGE_local_min.md` 在 `docs/`，`local_min/`（远端最小合并版）在 `data/local_min/`。

## 目录

|:---|:---|
| 路径 | 内容 |
|:---|:---|
| `code/` | `v1_core.py` 损坏注入与修复、`v1_main.py`（prepare / diagnose / finalize 三段）、`v1_api.py` LLM 调用、`v1_report.py` 出表、`verify_v1.py`/`independent_metric_check.py` 独立复核、`upstream/` 被诊断模型的原始代码 |
| `data/states/` | 损坏与修复后的权重 `*.pt`（`damaged_*`、`repaired_*_V0/V1_llm/V2_random/V3_oracle`） |
| `data/weight_stats/` | 诊断输入：`original.json`、`current_*.json`、`architecture_source.json` |
| `data/llm_calls/` | 两个模型的原始 API 调用记录（kimi-k3.1-pro、deepseek-v4.1-flash） |
| `data/prompts/` | 三种损坏各自的提示词（`gn_scale.txt`、`lowrank.txt`、`prune.txt`） |
| `data/local_min/` | 远端最小合并版的全套结果 |
| `demo/` | 修复前后 GIF 与对照（`*_before.gif`、`*_after_llm.gif` 等） |
| `results/` | `v1_results.csv`（逐行原始指标）、`diagnosis_accuracy.csv`（诊断逐条判定）、`metrics_*.json`、`injection_records.json`、`repair_metadata.json`、`md5_manifest.csv` |
| `docs/` | `v1_report.md` 总报告、`MERGE_local_min.md` 合并说明 |

## 入口命令

```bash
# 三段可断点执行：prepare（注入损坏）→ diagnose（LLM 诊断+修复）→ finalize（评测+复核）
bash code/run_v1.sh prepare
bash code/run_v1.sh diagnose
bash code/run_v1.sh finalize

# 或分开调用（--root 默认是本项目根）
python code/v1_main.py prepare  --root .
python code/v1_main.py diagnose --root .
python code/v1_main.py finalize --root .
python code/verify_v1.py --root .
```

注意：`code/run_v1.sh` 里的 `ROOT`、`PY` 是远端机路径（`/data2/work/docshift/v1_video`、`/data2/envs/llm-surgery/bin/python`），在本机跑请改用注释里的 `--root` 方式。

## 结果表（`results/v1_results.csv` 原始值，ssim_after，单次评测 seed=0）

|:---|:---:|:---:|:---:|:---:|:---:|
| 损坏类型 | V0 不修复 | V1_llm（kimi-k3.1-pro） | V1_llm（deepseek-v4.1-flash） | V2 随机同预算 | V3 oracle 上限 |
|:---|:---:|:---:|:---:|:---:|:---:|
| `gn_scale`（GN 增益 ×0.1） | 0.2515 | 0.9229 | 0.9229 | 0.2515 | 0.9229 |
| `lowrank`（mid.0 秩 192→29） | 0.9209 | 0.9191 | 0.9191 | 0.9204 | 0.9229 |
| `prune`（enc2.0 置零 50%） | 0.9227 | 0.9214 | 0.9214 | 0.9225 | 0.9229 |

对应的 mse_after（同表逐行，越小越好）：

|:---|:---:|:---:|:---:|:---:|:---:|
| 损坏类型 | V0 | V1_llm（kimi） | V2 随机 | V3 oracle |
|:---|:---:|:---:|:---:|:---:|
| `gn_scale` | 0.040315 | 0.007581 | 0.040325 | 0.007581 |
| `lowrank` | 0.007596 | 0.007605 | 0.007598 | 0.007581 |
| `prune` | 0.007587 | 0.007741 | 0.007589 | 0.007581 |

算式（从上面两表原始值直接相减）：

- `gn_scale` 修复效果：ssim 0.9229 − 0.2515 = **+0.6714**；mse 0.007581 − 0.040315 = **−0.032734**。同一行里 V1 与 V3 完全相等（0.9229 / 0.007581），即这条损坏上**LLM 处方打到了 oracle 上限**。
- `lowrank`：ssim 0.9191 − 0.9209（相对 V0） = **−0.0018**；mse 0.007605 − 0.007596 = **+0.000009**，即修复**没有变好**，仍在 V0 附近。
- `prune`：ssim 0.9214 − 0.9227 = **−0.0013**；mse 0.007741 − 0.007587 = **+0.000154**，同样**没有变好**。

诊断准确率（`results/diagnosis_accuracy.csv`，6 条 = 3 种损坏 × 2 个模型）：`type_correct` 与 `layer_correct` **6/6 全部命中**，conf ≥ 0.99；但「诊断对了」不等于「修得好」——`lowrank` / `prune` 两行的指标说明处方方向对、执行粒度不足。

## 已知限制

- 表格是单次评测（`v1_results.csv` 里 `seed` 列全为 0），**没有多种子方差**，不能读作稳健差异。
- `gn_scale` 的 V2 随机处方几乎没动指标（mse 0.040325 vs V0 0.040315，ssim 同为 0.2515），说明这条损坏对随机编辑不敏感，不能作为「LLM 更聪明」的独立证据。
- 源目录的 `run_v1.log`、`acceptance.log` 等 `*.log` 按迁移口径不入库，运行记录以 `data/local_min/` 内的同名文件与 `results/` 的 JSON 为准。
