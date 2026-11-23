# V1 视频生成模型线：注入缺陷 → LLM 诊断 → 无数据修复 → 并排视频

## 实验口径

本实验检验“障碍型可修”命题：从同一个已训练、正常的 sprite 生成模型分别注入三种已知缺陷，再让两种 LLM 只读架构和权重统计进行诊断。V1_llm 主臂使用 `kimi-k3.1-pro`，另保留 `V1_llm_deepseek` 作为第二个模型的完整修复结果。全过程没有优化器、反向传播、梯度下降或训练。最终结果不是三种缺陷全部修复成功，而是诊断 6/6、GN 修复正例与低秩/剪枝修复反例并存。

- 验证集：全部 300 条；输入 4 帧、目标 8 帧、64×64 灰度；指标复用上游 `evaluate_batch`，按样本数加权。
- 盲诊断输入：7 层 Conv2d、6 层 GroupNorm 的架构，以及 current/original 的逐参数 shape、mean、std、Frobenius、top-3 奇异值、零元素比例、数值秩和有效秩。LLM 没有收到验证图像、指标、缺陷名或受损位置。
- V1 修复：只使用损坏权重与原始统计。低秩采用无数据谱尾部修复，剪枝采用无数据 SVD 矩阵补全，GN 采用原始增益范数比例恢复。低秩和剪枝都不是逐值精确还原。
- 编辑预算：全模型 856712 个参数，低秩/剪枝主臂最多 25701 个元素（3%）；GN 实际只有 672 个增益。V2_random 与主 V1_llm 的实际编辑元素数完全相同。
- 资产路径说明：工单中的 `/data2/work/docshift/final-project` 实际不存在；本次只读使用 `/data2/work/final-project` 下同名 checkpoint、数据和代码，所有新产物写入独立目录，没有修改该项目的 git 工作树。

## 一、缺陷注入前后的原始指标

下表的 clean 是未损坏模型，damaged 是各缺陷注入后的模型；三种缺陷共享同一个 clean，因此 clean 列数值相同。

| 缺陷 | N | clean MSE | damaged MSE | clean PSNR | damaged PSNR | clean SSIM | damaged SSIM | 注入改动元素 | 注入改动比例 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| lowrank | 300 | 0.0075805300 | 0.0075958818 | 21.224297 | 21.215006 | 0.92286506 | 0.92085681 | 331776 | 0.38726667 |
| prune | 300 | 0.0075805300 | 0.0075867891 | 21.224297 | 21.221670 | 0.92286506 | 0.92271638 | 82944 | 0.09681667 |
| gn_scale | 300 | 0.0075805300 | 0.0403149850 | 21.224297 | 13.947765 | 0.92286506 | 0.25153374 | 672 | 0.00078439 |

- `lowrank` 的 MSE 增量算式：damaged − clean = 0.0075958818 − 0.0075805300 = 0.0000153518；SSIM 增量算式：damaged − clean = 0.92085681 − 0.92286506 = -0.00200825。
- `prune` 的 MSE 增量算式：damaged − clean = 0.0075867891 − 0.0075805300 = 0.0000062591；SSIM 增量算式：damaged − clean = 0.92271638 − 0.92286506 = -0.00014868。
- `gn_scale` 的 MSE 增量算式：damaged − clean = 0.0403149850 − 0.0075805300 = 0.0327344550；SSIM 增量算式：damaged − clean = 0.25153374 − 0.92286506 = -0.67133133。

## 二、LLM 诊断

六次诊断均保存原始文本于 `llm_diagnoses.jsonl` 的 `raw_text` 字段；`llm_calls/` 另存完整响应。下面的 parsed 字段只是便于计分，不回写原文。

| 真实缺陷 | 模型 | API | 预测类型 | 真实层 | 预测层 | 严重度 | 置信度 | 类型对 | 位置对 | 原始 rationale |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| lowrank | kimi-k3.1-pro | ok | lowrank | mid.0 | mid.0 | severe | 0.995 | 1 | 1 | 仅mid.0异常：秩192→29、有效秩3.015→2.074，F范数降18%、谱能损失约33%，前三奇异值几乎不变；零元素比例均为0，六个GN增益不变。 |
| lowrank | deepseek-v4.1-flash | ok | lowrank | mid.0 | mid.0 | moderate | 0.99 | 1 | 1 | 仅mid.0.weight变化：零比例0不变，top3奇异值几乎不变，数值秩192→29且Frobenius明显下降，符合SVD低秩截断。 |
| prune | kimi-k3.1-pro | ok | prune | enc2.0 | enc2.0 | moderate | 0.99 | 1 | 1 | 仅enc2.0.weight由无零值变为50%零值，谱能量仅损失约6%；其余卷积及六个GN增益统计全不变，符合中度小幅值剪枝。 |
| prune | deepseek-v4.1-flash | ok | prune | enc2.0 | enc2.0 | moderate | 0.99 | 1 | 1 | 仅 enc2.0.weight 的 zero_fraction 从0变为0.5，Frobenius略降且秩保持，其他卷积与GN权重一致，符合小幅值条目置零。 |
| gn_scale | kimi-k3.1-pro | ok | gn_scale | all_gn | all_gn | severe | 0.999 | 1 | 1 | 所有卷积统计均不变且无新增零值；六个GroupNorm增益的均值、标准差和范数同步缩至原来的0.1倍，偏置不变，明确为全局统一缩放。 |
| gn_scale | deepseek-v4.1-flash | ok | gn_scale | all_gn | all_gn | severe | 1.0 | 1 | 1 | 六个GroupNorm权重均值与标准差均恰为original的0.1倍，所有卷积权重统计完全一致，故为统一缩放增益。 |

诊断准确率原始计数：类型正确 6/6；受损层正确 6/6；类型与层同时正确 6/6。对应比例分别为 1.0000、1.0000、1.0000。低置信度或 unknown 共 0 次，均保留且未人工改答。

API 原始记录：HTTP 200 共 6 行，非 200 共 0 行；逐次重试和 token 数见 `api_calls.csv`。Kimi 使用 `/v1/responses`、temperature=1、reasoning.effort=max；DeepSeek 使用指定模型 `deepseek-v4.1-flash` 和 `/v1/chat/completions`。

## 三、修复结果

`before` 均为该缺陷的 damaged 指标，`after` 为对应臂的指标；每行都是 300 条验证集上的原始测量，而非相对恢复率。

| 缺陷 | 臂 | seed | MSE before | MSE after | PSNR after | SSIM after | edit_frac |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| lowrank | V0 | 0 | 0.0075958818 | 0.0075958818 | 21.215006 | 0.92085681 | 0.00000000 |
| lowrank | V1_llm | 0 | 0.0075958818 | 0.0076048361 | 21.211031 | 0.91913052 | 0.02999958 |
| lowrank | V2_random | 0 | 0.0075958818 | 0.0075978494 | 21.213655 | 0.92037879 | 0.02999958 |
| lowrank | V3_oracle | 0 | 0.0075958818 | 0.0075805300 | 21.224297 | 0.92286506 | 0.38726667 |
| lowrank | V1_llm_deepseek | 0 | 0.0075958818 | 0.0076048361 | 21.211031 | 0.91913052 | 0.02999958 |
| prune | V0 | 0 | 0.0075867891 | 0.0075867891 | 21.221670 | 0.92271638 | 0.00000000 |
| prune | V1_llm | 0 | 0.0075867891 | 0.0077405781 | 21.132370 | 0.92137541 | 0.02999958 |
| prune | V2_random | 0 | 0.0075867891 | 0.0075886522 | 21.220292 | 0.92249465 | 0.02999958 |
| prune | V3_oracle | 0 | 0.0075867891 | 0.0075805300 | 21.224297 | 0.92286506 | 0.09681667 |
| prune | V1_llm_deepseek | 0 | 0.0075867891 | 0.0077405781 | 21.132370 | 0.92137541 | 0.02999958 |
| gn_scale | V0 | 0 | 0.0403149850 | 0.0403149850 | 13.947765 | 0.25153374 | 0.00000000 |
| gn_scale | V1_llm | 0 | 0.0403149850 | 0.0075805304 | 21.224297 | 0.92286505 | 0.00078439 |
| gn_scale | V2_random | 0 | 0.0403149850 | 0.0403246334 | 13.946720 | 0.25149417 | 0.00078439 |
| gn_scale | V3_oracle | 0 | 0.0403149850 | 0.0075805300 | 21.224297 | 0.92286506 | 0.00078439 |
| gn_scale | V1_llm_deepseek | 0 | 0.0403149850 | 0.0075805304 | 21.224297 | 0.92286505 | 0.00078439 |

### 主 V1_llm 相对随机与 oracle 的算式

- `lowrank` 优于随机的 MSE 差：V2_random − V1_llm = 0.0075978494 − 0.0076048361 = -0.0000069867（正数表示 LLM 更低）；SSIM 差：V1_llm − V2_random = 0.91913052 − 0.92037879 = -0.00124826（正数表示 LLM 更高）。
  - MSE 恢复率算式：(0.0075958818 − 0.0076048361) / (0.0075958818 − 0.0075805300) = -0.583278；SSIM 恢复率算式：(0.91913052 − 0.92085681) / (0.92286506 − 0.92085681) = -0.859599。分母由 V3_oracle 的 clean 天花板确定。
  - oracle 校验：V3_oracle MSE = 0.0075805300，clean MSE = 0.0075805300；V3_oracle SSIM = 0.92286506，clean SSIM = 0.92286506。
- `prune` 优于随机的 MSE 差：V2_random − V1_llm = 0.0075886522 − 0.0077405781 = -0.0001519259（正数表示 LLM 更低）；SSIM 差：V1_llm − V2_random = 0.92137541 − 0.92249465 = -0.00111924（正数表示 LLM 更高）。
  - MSE 恢复率算式：(0.0075867891 − 0.0077405781) / (0.0075867891 − 0.0075805300) = -24.570527；SSIM 恢复率算式：(0.92137541 − 0.92271638) / (0.92286506 − 0.92271638) = -9.019280。分母由 V3_oracle 的 clean 天花板确定。
  - oracle 校验：V3_oracle MSE = 0.0075805300，clean MSE = 0.0075805300；V3_oracle SSIM = 0.92286506，clean SSIM = 0.92286506。
- `gn_scale` 优于随机的 MSE 差：V2_random − V1_llm = 0.0403246334 − 0.0075805304 = 0.0327441030（正数表示 LLM 更低）；SSIM 差：V1_llm − V2_random = 0.92286505 − 0.25149417 = 0.67137088（正数表示 LLM 更高）。
  - MSE 恢复率算式：(0.0403149850 − 0.0075805304) / (0.0403149850 − 0.0075805300) = 1.000000；SSIM 恢复率算式：(0.92286505 − 0.25153374) / (0.92286506 − 0.25153374) = 1.000000。分母由 V3_oracle 的 clean 天花板确定。
  - oracle 校验：V3_oracle MSE = 0.0075805300，clean MSE = 0.0075805300；V3_oracle SSIM = 0.92286506，clean SSIM = 0.92286506。

本实验每个缺陷只有一个预先固定的 seed=0，因此“优于随机”只指上述原始指标在数值上更好；没有多种子方差与显著性检验，不能据此声称统计显著。

## 四、并排 GIF 视频

每个主动图均为 8 帧，纵向四行依次是 walk、run、jump、teleport。`before` 为 clean/damaged 两列；after 图为 clean/damaged/repaired 三列。`demo/clips/` 另保存每个动作、每个状态的独立 8 帧 GIF，共 72 个。

| 缺陷 | 对照 | 本机报告相对链接 | 帧数 |
|:---:|:---:|:---:|:---:|
| lowrank | before | [lowrank_before.gif](../demo/lowrank_before.gif) | 8 |
| lowrank | after_llm | [lowrank_after_llm.gif](../demo/lowrank_after_llm.gif) | 8 |
| lowrank | after_llm_deepseek | [lowrank_after_llm_deepseek.gif](../demo/lowrank_after_llm_deepseek.gif) | 8 |
| lowrank | after_random | [lowrank_after_random.gif](../demo/lowrank_after_random.gif) | 8 |
| lowrank | after_oracle | [lowrank_after_oracle.gif](../demo/lowrank_after_oracle.gif) | 8 |
| prune | before | [prune_before.gif](../demo/prune_before.gif) | 8 |
| prune | after_llm | [prune_after_llm.gif](../demo/prune_after_llm.gif) | 8 |
| prune | after_llm_deepseek | [prune_after_llm_deepseek.gif](../demo/prune_after_llm_deepseek.gif) | 8 |
| prune | after_random | [prune_after_random.gif](../demo/prune_after_random.gif) | 8 |
| prune | after_oracle | [prune_after_oracle.gif](../demo/prune_after_oracle.gif) | 8 |
| gn_scale | before | [gn_scale_before.gif](../demo/gn_scale_before.gif) | 8 |
| gn_scale | after_llm | [gn_scale_after_llm.gif](../demo/gn_scale_after_llm.gif) | 8 |
| gn_scale | after_llm_deepseek | [gn_scale_after_llm_deepseek.gif](../demo/gn_scale_after_llm_deepseek.gif) | 8 |
| gn_scale | after_random | [gn_scale_after_random.gif](../demo/gn_scale_after_random.gif) | 8 |
| gn_scale | after_oracle | [gn_scale_after_oracle.gif](../demo/gn_scale_after_oracle.gif) | 8 |

四动作固定条件种子：walk=3、run=7、jump=11、teleport=13；每个模型状态看到完全相同的四帧输入。逐文件路径见 `demo/video_manifest.csv`。

## 五、失败、限制与结论

### 失败与限制

- API 与协议失败：无；但最终以 `api_calls.csv` 的全部原始行为准。
- JSON 原文缺失或 API 错误导致的跳过：0 次。
- 规定强度的低秩/剪枝平均损伤较轻：lowrank 的 MSE 增量为 0.0000153518，prune 为 0.0000062591，而 gn_scale 为 0.0327344550。因此前两者恢复率的分母很小，微小波动不能被包装成稳定修复，视频中的视觉差异也可能弱于 GN。
- `lowrank` 的 V1_llm 修复失败：MSE 从 V0/damaged 的 0.0075958818 升到 0.0076048361，增量为 0.0000089544；SSIM 从 0.92085681 变为 0.91913052。与同预算随机臂相比，MSE 差 V1_llm − V2_random = 0.0000069867；因此该臂既没有恢复，也没有优于随机。DeepSeek 给出相同类型与位置，采用同一确定性映射，数值相同。
- `prune` 的 V1_llm 修复失败：MSE 从 V0/damaged 的 0.0075867891 升到 0.0077405781，增量为 0.0001537890；SSIM 从 0.92271638 变为 0.92137541。与同预算随机臂相比，MSE 差 V1_llm − V2_random = 0.0001519259；因此该臂既没有恢复，也没有优于随机。DeepSeek 给出相同类型与位置，采用同一确定性映射，数值相同。
- 低秩截断丢失的奇异向量、剪枝置零的原始数值无法由统计唯一确定，因此 V1 的两类修复是有审计边界的近似方法；V3_oracle 才能精确恢复。GN 的均匀缩放则可由原始增益范数近精确逆转。
- 单 checkpoint、单评估种子、单一 300 条验证集是本 V1 的范围；没有做跨种子显著性推断，也没有把 val 指标提供给 LLM。

### 结论

在六次盲诊断中，缺陷类型答对 6 次，类型与位置同时答对 6 次。主 V1_llm 在 1/3 个缺陷上的 MSE 数值低于同预算随机臂；精确原始指标、恢复率算式和反例均已在上文列出。该结果直接检验“已有正常模型被权重操作破坏后，LLM 能否读权重定位并支持修复”，不等同于证明 LLM 能无中生有提升一个原本缺乏能力的模型。

全部原始权重、逐次 API 原文、评估 CSV、代码和 GIF 均随本目录交付；完整精度以 CSV/JSON 为准，报告表格仅为可读性格式化。
