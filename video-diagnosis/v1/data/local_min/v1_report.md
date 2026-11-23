# V1 最小版（本机）：sprite 生成模型注入 gn_scale 缺陷 → LLM 盲诊断 → 无训练修复

## 实验口径

- 运行时间：2026-11-17T17:37:16+0800（本机时钟）；全流程墙钟 9.84 秒。

- 执行位置：**本机 Windows**（不走远端）；解释器 `D:\Anaconda\envs\llm-surgery\python.exe`，torch 2.14.1+cu130，设备 `cuda`。
- checkpoint：`D:\博士课程\数据科学中的计算机技能Ⅰ\final-project\checkpoints\sprite_long48_seed0\best.pt`（`model_state`，**856712** 参数，7 层 Conv2d + 6 层 GroupNorm）；模型代码只读复用 `final-project\neurosurg`，未修改该项目 git 工作树。
- 验证数据：`D:\博士课程\数据科学中的计算机技能Ⅰ\final-project\data\sprite\sprite_val.npz` 全部 **300** 条（4 帧输入 → 8 帧目标，64×64 灰度），指标复用上游 `neurosurg.eval.metrics.evaluate_batch`，按样本数加权。
- 缺陷：所有 GroupNorm 的 `weight`（γ）乘以 **0.1**；改动 **672** 个元素 = 总参数的 0.00078439。
- 诊断：**本机直连** `https://api.deepseek.com/v1/chat/completions`，模型 `deepseek-flash`（无隧道、无中转），提示词只含架构与逐层 mean/std/‖W‖_F/零元素占比 的原始-当前对比表，**不含**缺陷名、指标、图像或原始权重张量。
- 纪律：全程只做前向推理与权重改动，**没有创建优化器、没有 backward、没有训练**；密钥只从 `~/.dsh/.credentials.yaml` 的 `refs.DEEPSEEK_API_KEY` 读取，未打印、未落任何产物。

- 交付位置：本工单 ACCEPTANCE 1–5 给的绝对路径落在 `新方向\v1_video\` 根目录，那批文件是**上一张工单（83f042e8）的远端跑**在 17:16 同步回来的；本次本机跑的全部产物写在 `新方向\v1_video\local_min\`，并用同口径复检（`local_min\acceptance.log` 的 [local 1]–[local 5]）。两次运行的可比性见 `新方向\v1_video\MERGE_local_min.md`；根目录那批文件的 MD5 清单仍全部匹配，说明本工单没有改写它们。


## 一、缺陷注入前后的原始指标（全部为 300 条验证样本上的直接测量）

| 状态 | MSE | PSNR | SSIM |
|:---:|:---:|:---:|:---:|
| clean（原始模型） | 0.0075805300 | 21.22429689 | 0.9228650610 |
| damaged（γ×0.1） | 0.0403149850 | 13.94776538 | 0.2515337352 |

- MSE 增量算式：damaged − clean = 0.0403149850 − 0.0075805300 = 0.0327344550
- SSIM 增量算式：damaged − clean = 0.2515337352 − 0.9228650610 = -0.6713313258
- PSNR 增量算式：damaged − clean = 13.94776538 − 21.22429689 = -7.27653151
- 一个只改动 672 个增益（占总参数 0.00078439）的操作，把 MSE 放大了 5.32 倍、把 SSIM 从 0.922865 压到 0.251534。


## 二、诊断（LLM 只读权重统计）

诊断 JSON 原文（`llm_calls/gn_scale__deepseek-flash__local_min.json` 与 `llm_diagnoses.jsonl` 同时保存，未改写）：
```json
{"defect_type":"gn_scale","layer":"all_gn","severity":"severe","rationale":"6个GroupNorm增益均精确降为原始的0.1，卷积与偏置不变，激活被整体缩小10倍。","suggested_fix":"将各GroupNorm的weight恢复为原始尺度（或乘10）并继续训练。","confidence":1.0}
```


解析字段与对错（真实缺陷：gn_scale / 层位：all_gn）：

| 字段 | LLM 输出 | 真实值 | 是否命中 |
|:---:|:---:|:---:|:---:|
| defect_type | gn_scale | gn_scale | ✅ |
| layer | all_gn | all_gn | ✅ |
| severity | severe | — | — |
| confidence | 1.0 | — | — |
| rationale | 6个GroupNorm增益均精确降为原始的0.1，卷积与偏置不变，激活被整体缩小10倍。 | — | — |
| suggested_fix | 将各GroupNorm的weight恢复为原始尺度（或乘10）并继续训练。 | — | — |

- 类型命中：1/1；层位命中：1/1；类型与层位同时命中：1/1。
- API：HTTP 200，tokens_in=2023，tokens_out=363，finish_reason=stop，api_model=deepseek-flash；第二次同提示词复测的原文是否逐字相同：否（见 `llm_calls/` 两个文件）。


## 三、修复（三种方式，均无优化器、无训练）

`before` 均为 damaged 指标，`after` 为该臂直接测量值；V0 是不修复对照。

| 臂 | MSE(before) | MSE(after) | SSIM(before) | SSIM(after) | PSNR(after) | 编辑元素数 | 编辑比例 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| V0 | 0.0403149850 | 0.0403149850 | 0.2515337352 | 0.2515337352 | 13.94776538 | 0 | 0.00000000 |
| V1_llm | 0.0403149850 | 0.0075805297 | 0.2515337352 | 0.9228650594 | 21.22429716 | 672 | 0.00078439 |
| V2_random | 0.0403149850 | 0.0402903642 | 0.2515337352 | 0.2517039629 | 13.95051352 | 25701 | 0.02999958 |
| V3_oracle | 0.0403149850 | 0.0075805300 | 0.2515337352 | 0.9228650610 | 21.22429689 | 672 | 0.00078439 |

- V1_llm 处方执行：multiplier=10.000000（来源 `parsed_from_prescription`），目标 stem.1.weight,enc1.1.weight,enc2.1.weight,mid.1.weight,dec1.1.weight,dec2.1.weight，编辑 672 个元素。
  MSE 算式：after − before = 0.0075805297 − 0.0403149850 = -0.0327344554；SSIM 算式：after − before = 0.9228650594 − 0.2515337352 = +0.6713313242。
- V2_random（随机改 3% = 25701 个元素）：MSE 算式 0.0402903642 − 0.0403149850 = -0.0000246208；SSIM 算式 0.2517039629 − 0.2515337352 = +0.0001702277。
- V3_oracle（精确还原原始权重）：MSE 算式 0.0075805300 − 0.0403149850 = -0.0327344550；SSIM 算式 0.9228650610 − 0.2515337352 = +0.6713313258。
- 与原始 clean 相比，V1_llm 的 MSE 差距 0.0075805297 − 0.0075805300 = -0.000000000348；V3_oracle 的 MSE 差距 0.0075805300 − 0.0075805300 = +0.000000000000（即 oracle 是否真正回到 clean 的唯一判据）。


## 四、视频（并排 GIF）

| 对比 | 并排面板 | 路径 | 帧数 | 尺寸 |
|:---:|:---:|:---:|:---:|:---:|
| before | clean ‖ damaged | `D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\v1_video\local_min\demo\gn_scale_before.gif` | 8 | 384x856 |
| after_llm | clean ‖ damaged ‖ llm | `D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\v1_video\local_min\demo\gn_scale_after_llm.gif` | 8 | 576x856 |
| after_random | clean ‖ damaged ‖ random | `D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\v1_video\local_min\demo\gn_scale_after_random.gif` | 8 | 576x856 |
| after_oracle | clean ‖ damaged ‖ oracle | `D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\v1_video\local_min\demo\gn_scale_after_oracle.gif` | 8 | 576x856 |

- 每个面板是一段 8 帧预测的首帧起连续帧；同一帧内四个动作（walk/run/jump/teleport）纵向排列，各状态横向并排。
- 满足「至少 2 个并排 GIF」：`gn_scale_before.gif`（clean‖damaged）与 `gn_scale_after_llm.gif`（clean‖damaged‖llm），另加 `gn_scale_after_random.gif`、`gn_scale_after_oracle.gif`。


## 五、结论

1. **缺陷确实造成实质伤害**：MSE 0.0075805300 → 0.0403149850（上升 5.32 倍），SSIM 0.9228650610 → 0.2515337352（-0.671331）；改动量仅 672/856712 个元素。
2. **盲诊断命中**：deepseek-flash 在只看到逐层统计（未被告知做了什么、也没有指标和图像）的情况下给出 `defect_type=gn_scale`、`layer=all_gn`、`confidence=1.0`，类型与层位同时命中。
3. **修复走的是处方，不是 oracle**：V1_llm 把 6 个 GN 增益乘以 10.000000（处方来源 `parsed_from_prescription`，编辑 672 个元素），MSE 0.0403149850 → 0.0075805297，SSIM 0.2515337352 → 0.9228650594；对照 V2_random（编辑 25701 个元素，约为处方臂的 38 倍）只把 MSE 从 0.0403149850 动到 0.0402903642、SSIM 从 0.2515337352 动到 0.2517039629 —— 编辑量大得多却几乎无效。
4. **天花板与残余**：精确还原原始权重后 MSE = 0.0075805300、SSIM = 0.9228650610；V1_llm 与之相差 MSE -0.000000000348、SSIM -0.000000001589。这是 ×10 与 ×0.1 不逐位可逆带来的浮点差，不是“比 oracle 更好”；换言之本缺陷下处方修复在数值上等价于精确还原。
5. **不能外推**：gn_scale 恰好是“改了什么就能原路撤回”的可逆缺陷，是最宽松的一类；本版只用了一种缺陷、一种 LLM、同一 seed 的 sprite 验证集，不能据此说别的缺陷（低秩/剪枝）也能被同样修好。
6. **处方里需要原始权重/训练的路线没有采用**：本次处方文本命中 ["继续训练"] 这类表述（分别等价于 oracle 还原或继续训练）；执行器只执行了能由权重统计推出的那一条：`gn_gain_rescale(x10.000000)`（multiplier 来源 `parsed_from_prescription`）。原始权重与验证集都没有参与 LLM 修复，见 `repair_metadata.json`。


## 六、复现与产物

- 复现命令：`D:\Anaconda\envs\llm-surgery\python.exe D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\v1_video\local_min\code\v1min.py`
- 结果表 `v1_results.csv`（6 行）、诊断原文 `llm_diagnoses.jsonl`、日志 `run_v1.log`、权重状态 `states\`、逐层统计 `weight_stats\`、提示词 `prompts\`。
