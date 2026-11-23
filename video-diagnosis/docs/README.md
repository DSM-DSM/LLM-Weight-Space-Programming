# NeuroSurg-Video：LLM 神经外科 × 小型视频预测模型 × 短剧 Demo

《数据科学中的计算机技能Ⅰ》期末大作业（2026 秋，独做）。

**一句话**：让强 LLM（DeepSeek）当"神经外科医生"，读取小型视频预测模型的体检报告（权重谱/激活死通道/梯度），在**封闭操作库**内开出结构化处方（JSON），由确定性代码在受限预算下完成参数级"手术"，把模型从域 A（双目标运动序列）适配到域 B（自研 sprite 剧情数据集）；最后用模型自回归生成短剧。

**核心结论（详见 `report/report.pdf`）**：手术不是"更聪明的微调"，而是**更保守的微调**。当微调样本充足时全量微调明显最优（域 B MSE 0.009096，是零样本 0.016967 的 54%（降低 46%））；但"样本极少 + 步数很多"会让它**灾难性遗忘**——源域 SSIM 从 0.7545 掉到 **0.0695**，目标域也同时变差，而受限编辑几乎无损（0.7038）。二维扫描（样本数 × 步数）把边界钉成形状而非比值：干净数据下只有 n≤16 且步数≥1200 才崩（n=16/1200 为 +13%），n≥64 时 3000 步仍是大增益（−26%～−46%）；噪声（σ≥0.25）与更大模型会把门槛推低（n=16 只需 400 步就 +16%）。把全量微调的学习率压到 1e-5 也只能缓解、不能消除。

## 交付物

| 文件 | 内容 |
|:---:|:---|
| `report/report.pdf` | 报告正文（8 页，含图与表） |
| `slides/slides.pdf` | 课堂展示 slides（23 页，Beamer 16:9） |
| `slides/notes.md` | 13:30 讲稿（16 段逐段时长 + 预判问答） |
| `demo/drama/final/` | 短剧 GIF/MP4（参考版 / 术前 / 术后）与关键帧拼图 |
| `results/` | 全部实验逐轮原始记录（JSONL，可离线复核）；`results/summary/forgetting.csv` 为遗忘度测量 |
| `report/summary.md`、`results/regimes/summary.md` | 主实验/消融/场景网格汇总表 |

## 目录结构

```
neurosurg/                 自研核心包
  data/sprite_drama.py       域 B 剧情数据生成器（零版权）
  data/mnist_motion.py       域 A 双目标运动数据生成器
  models/minisimvp.py        MiniSimVP（U-Net，块命名 stem/enc1/enc2/mid/dec1/dec2/head）
  ops/                       手术原语 + 处方执行 + 康复范围投影
  diagnostics.py             体检报告：权重谱 / 死通道 / 梯度 / 时序抖动
  schema.py                  处方 JSON 硬校验（无第三方依赖）
  doctor/                    random_doctor / rule_doctor / deepseek_doctor / gn_only
  eval/metrics.py            MSE / PSNR / SSIM
  train.py                   训练循环（bf16 AMP + TF32 + 可选损失）
scripts/                   命令行入口（数据、训练、闭环、场景网格、出表出图、复现、打包自检）
configs/                   单实验配置（JSON）
tests/                     54 个单元测试（stdlib unittest）
results/                   实验原始记录（JSONL）与遗忘度 CSV
demo/drama/                短剧剧本与成片
report/, slides/           报告与展示材料（md + pdf）
docs/reproduce.md          复现与实验环境说明
docs/submission_record.md  提交当天的命令顺序与通过标准（照做即可）
docs/final_snapshot.md     终态快照：十二道闸与元数据的本版实测输出
docs/code_guide.md         代码导读（先读哪个文件、注释约定、如何自证"只改注释"）
docs/parallel.md           并行执行器与 GPU 同步计时（含实测加速比）
```

> 每个核心模块都带**详细中文注释**（职责、硬约定、踩过的坑）。统计覆盖率用
> `python scripts/report/report_doc_coverage.py`；补注释后用
> `python scripts/audit/check_comment_only_change.py` 可证明"一行可执行代码都没变"（AST 等价）。

## 快速开始

```powershell
pip install -r requirements.txt
python -m unittest discover -s tests -t .        # 54 个测试，应全绿
python scripts/smoke_e2e.py                      # 端到端冒烟，末行为 "smoke": "PASS"
python scripts/audit/audit_all.py --quiet              # 十二道闸一次跑完（汇总表 + 退出码）
python scripts/ops/verify_submission.py              # 提交前 17 项自检（含解压提交包跑测试）
python scripts/ops/verify_submission.py --no-zip-run # 快速版（跳过解压验证）
```

> 只想快速验收、不训练：`docs/reproduce.md` 第 0 节给了三条命令（测试 / 冒烟 / 从随包结果重算表格）。

```powershell
# 数据与实验
python scripts/gen_sprite_data.py --out data/sprite                        # 域 B 数据
python scripts/data/gen_moving_data.py --out data/moving_proc --n-train 10000   # 域 A 数据
python scripts/train_domain.py --config configs/movingmnist/movingmnist_pretrain.json  # 域 A 预训练（bf16）
python scripts/run_surgery_loop.py --config configs/surgery/surgery_random.json    # 无需 key 的闭环
python scripts/train/run_parallel.py --tasks results/parallel/parallel_tasks.json --workers 4 --out results/parallel/parallel_bench.csv

# 重建与交付
python scripts/report/build_pdfs.py                     # 统一重建三个 PDF（含标题/作者等元数据）
python scripts/ops/email_draft.py --write            # 生成提交邮件文本（附件名/大小/MD5 现算）
python scripts/ops/rehearsal_timer.py                # 课堂彩排逐段计时（讲稿是提示式，只能实测）
```

十二道闸也可以单独跑（`audit_all.py` 就是依次调用它们）：

```powershell
python scripts/audit/audit_report_tables.py            # 报告表格三列 vs 汇总
python scripts/audit/audit_report_prose.py             # 报告正文数字 vs 原始结果
python scripts/audit/audit_cross_documents.py          # 报告/slides/讲稿/邮件 同一事实是否同一数值
python scripts/audit/audit_slides_numbers.py           # 讲稿数字是否都能在报告里找到
python scripts/audit/audit_table_pages.py              # 报告 11 张表是否跨页
python scripts/audit/audit_widows.py                   # 报告孤行/寡行
python scripts/audit/audit_doc_links.py                # 文档里的路径引用是否真实存在
python scripts/audit/audit_doc_flags.py                # 文档里教的命令行参数是否真被脚本接受
python scripts/audit/audit_cross_refs.py               # 报告章节交叉引用是否指向真实小节
python scripts/audit/audit_raw_tables.py               # 八张手抄表 145 格从原始数据重算
python scripts/audit/audit_requirements.py --strict    # requirements.txt 是否覆盖全部 import
python scripts/report/build_pdfs.py --check             # 三个 PDF 的页数与元数据
```

## 实验一览

| 组 | 内容 | 命令 |
|:---:|:---|:---|
| 主实验 | B0/B1/B2/B3/Ours 四臂 × 8 种子 | `python scripts/train/run_all_arms.py ...` |
| 消融 | A1 去诊断 / A2 按 SSIM 选 / A3 无康复 / A4 无回滚 / A5 克制提示词 | `configs/ablate_*.json` |
| 场景网格 | G1–G4、H1–H3、C 扫参、N1–N2、S1–S2（预注册） | `python scripts/experiments/run_regimes.py --build --run all` |
| 遗忘度 | 适配后回测域 A | 见 `docs/reproduce.md` 3.10 节 |
| 公平性 | B1 学习率对照（1e-4 / 3e-5 / 1e-5） | `results/regimes/cfg/H2_B1lr*` |
| 汇总 | 主表 + 消融 + 场景 | `python scripts/eval/aggregate.py --root results --out report` |

## 环境说明

- Python 3.13 / torch 2.12+cu130（RTX 5090 Laptop，Blackwell）；CPU 也可跑通（`device: cpu`）。
- 安装 GPU 版：`pip install --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple "torch==2.12.0+cu130" "torchvision==0.27.0+cu130"`。
- 训练默认用 **bf16 AMP**（`amp_dtype`）：fp16 autocast 必须配 GradScaler，否则梯度下溢会让拟合显著变差（本项目踩过，见报告 6.6）。
- DeepSeek 医生默认用 **`deepseek-flash`**（DeepSeek-V4.1-Flash）；可用 `DEEPSEEK_MODEL` 覆盖。需要 `DEEPSEEK_API_KEY`（写在仓库根的 `.env.local`，该文件不入库）；没有 key 时 Ours 臂自动跳过。
- 模型敏感性：同一闭环 3 种子，flash 均值 0.01479 vs 旧 `deepseek-chat` 0.01498（见 `results/summary/model_sensitivity.csv`）。
- **本机现行可跑环境（2026-11-16 实测）**：conda 环境 `llm-surgery`，解释器绝对路径 `D:\Anaconda\envs\llm-surgery\python.exe`；Python 3.13.18 / torch 2.14.1+cu130 / torchvision 0.29.1+cu130 / CUDA 13.0 / cuDNN 9.24.0 / NVIDIA 驱动 621.01（RTX 5090 Laptop，Blackwell sm_120）。
- 口径说明：上面第一条（Python 3.13 / torch 2.12+cu130）是**出数时**的环境，报告里的表格数字都是在 torch 2.12.0+cu130 下产出的，未重算；在 2.14.1+cu130 下同一套 54 个测试也全过（`54 passed`），即 2.12 与 2.14 两版都能跑，`torch>=2.0` 的依赖声明不变。

## 复用与本人实现声明

| 类别 | 内容 |
|:---:|:---|
| 复用（开源） | torchvision 的 MNIST 原始图像（域 A 生成素材）；ffmpeg（短剧拼接）；模型设计思想参考 SimVP 系（OpenSTL），代码为独立实现的精简版 |
| 复用（API） | DeepSeek：仅作**研究对象**——在封闭操作库内输出结构化处方，不生成可执行代码 |
| 本人实现 | 两个域的数据生成器；MiniSimVP；手术原语与康复范围投影；诊断模块；处方 Schema 与闭环编排；场景网格与全部实验脚本；短剧管线 |

## AI 工具使用声明（按课程要求）

- **研究对象用途**：DeepSeek API 作为"外科医生"，输入诊断报告与历史指标，输出受 `neurosurg/schema.py` 硬校验的处方 JSON；处方由确定性代码执行，历史全部存档可重放。
- **编程助手用途**：开发过程使用 AI 编程助手辅助编码与调试；核心逻辑（手术操作库、Schema、康复范围）均有单元测试覆盖，实验结论由脚本可复现。
- 验证方式：`python -m unittest discover -s tests -t .`（54 个测试全绿）；`results/**.jsonl` 记录逐轮处方与指标，可离线复核。

## 两个关键工程机制

- **康复范围**：康复微调只训练"本轮操作真正改到的参数"（破坏性操作放宽到其所在基本块），避免"轻量编辑"悄悄退化成全量微调。
- **回滚门控**：术后指标若不优于当前最佳快照则回滚，原始指标与 `reverted` 标志全部落盘，便于审计；所有对照臂同等待遇。
- 每轮步数受 `steps_per_round` 与剩余总预算双重约束，保证各臂预算口径一致。

## 关键实验教训（已写入报告 §6.6）

1. **康复范围泄漏**：早期按 `fnmatch` 对整个 pattern 解冻，导致"只调归一化增益"实际训练了全部参数，曾让"GN 轻量臂最优"与"去掉诊断更好"两个错误结论成立；改成"只训练操作真正改到的参数"后两者消失。
2. **AMP 缺 GradScaler**：`train_domain` 用 fp16 autocast 却没配 scaler，梯度下溢使域 A 预训练只有 SSIM 0.12；改成 bf16 后达 0.7545，全部实验已重做。
