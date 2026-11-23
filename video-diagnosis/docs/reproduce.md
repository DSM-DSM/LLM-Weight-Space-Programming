# 复现与实验记录说明

本文件记录**如何从零复现全部结果**，以及课程要求的实验环境信息。

## 0. 拿到包先做的三件事（约 1 分钟，不需要 GPU）

```powershell
python -m unittest discover -s tests -t .            # 54 个测试，末行应为 OK
python scripts/smoke_e2e.py                          # 多行 JSON，最后一行的 "smoke" 应为 "PASS"
python scripts/eval/aggregate.py --root results --out report   # 从随包结果重算表格，无需训练
python scripts/report/build_pdfs.py                             # 重建报告/slides/速查卡（写入 PDF 元数据）
```

这三条覆盖了"代码能跑、流水线能通、结果能重算"。要重新训练见第 2 节。

> 2026-11-11 实测：把提交包解压到空目录后按上面三条走，测试 54 个全过、冒烟末行 PASS、
> 汇总脚本从 `results/` 重算出的表与报告一致；`--stage sprite_data --n-train 64` 也能在无 GPU 下跑通。
> 另：解压副本里跑 `python scripts/audit/audit_all.py --quiet` 也是 12 道闸全过——
> 数字/版面/文档/依赖四类检查都不依赖开发目录。


## 1. 环境

| 项 | 值 |
|:---:|:---|
| 操作系统 | Windows 11 |
| Python | 3.13.5（Anaconda） |
| 深度学习框架 | PyTorch 2.12.0+cu130、torchvision 0.27.0+cu130 |
| GPU | NVIDIA RTX 5090 Laptop，24 GB（Blackwell，sm_120） |
| 驱动 | 621.01（CUDA UMD 13.5） |
| 其他 | numpy 2.1.3、pillow 12.2.0、matplotlib 3.10.0、pandoc 3.8.3 + TeXLive 2025（出 PDF） |
| 并行设置 | 单机单卡；DataLoader 单进程；训练开 AMP 与 TF32 |
| 随机种子 | 主实验 0/1/2（手术臂扩到 0–7），H2/H3 扩到 0–4；数据生成与训练各自固定种子 |

**本机现行环境（2026-11-16 实测，不改上表）**：上表是**出数时**的实测记录，保持原值不变；同一台机器上现在实际能跑的是另一个环境，两者都可复现：

- conda 环境 `llm-surgery`，解释器绝对路径 `D:\Anaconda\envs\llm-surgery\python.exe`（等价于 `conda activate llm-surgery`）；
- Python 3.13.18 / torch 2.14.1+cu130 / torchvision 0.29.1+cu130 / CUDA 13.0 / cuDNN 9.24.0 / NVIDIA 驱动 621.01 / GPU RTX 5090 Laptop（sm_120）；
- 与上表的关系：报告里的表格数字仍是在 2.12.0+cu130 下产出的，未重算；在 2.14.1+cu130 下同一套 54 个测试全过（`54 passed`），`requirements.txt` 的 `torch>=2.0` 对两版都成立。

> **验收不需要 GPU**：第 0 节三条命令与三道数字审计只用 CPU；只有「重新训练 / 复现手术闭环」
> 才需要 CUDA。也就是说，拿到包的人只装 `pip install -r requirements.txt` 就能验证结论不是编的。

安装（GPU 版必须走 cu130 索引，默认 PyPI 在 Windows 上不含 CUDA 轮子）：

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cu130 `
    --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple `
    "torch==2.12.0+cu130" "torchvision==0.27.0+cu130"
```

装本机现行版本（2.14.1）时，上面的 pin 保持原样不动，另用下面这一行（同样走 cu130 索引，只换 pin 版本）：

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cu130 `
    --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple `
    "torch==2.14.1+cu130" "torchvision==0.29.1+cu130"
```

## 2. 一条命令跑通主流程

```powershell
python scripts/train/reproduce.py --stage all --seeds 0 1 2
```

阶段：`sprite_data`（域 B 数据）→ `pretrain_a`（域 A 预训练）→ `arms`（B1/B2/B3/Ours）→ `report_assets`（出表出图）。日志落在 `runs/<时间戳>/`，汇总写入 `summary.json`。

## 3. 分步命令

```powershell
# 3.1 两个域的数据
python scripts/gen_sprite_data.py --out data/sprite --seed 0 --n-train 2000
python scripts/data/gen_moving_data.py --out data/moving_proc --n-train 10000

# 3.2 域 A 预训练（base=48）与大模型（base=96，供场景网格 G3/H3/N2 用）
python scripts/train_domain.py --config configs/movingmnist/movingmnist_pretrain.json
python scripts/train_domain.py --config configs/movingmnist/movingmnist_big.json

# 3.3 域 B 直训（上限参照）
python scripts/train_domain.py --config configs/sprite/sprite_mid.json

# 3.4 手术闭环
python scripts/run_surgery_loop.py --config configs/surgery/surgery_random.json      # B3，无需 key
python scripts/run_surgery_loop.py --config configs/surgery/surgery_deepseek.json    # Ours，需 key

# 3.5 主实验四臂 × 多种子 + 汇总
python scripts/train/run_all_arms.py --ckpt checkpoints/movingmnist_seed0/best.pt `
    --data data/sprite/sprite_train.npz --val data/sprite/sprite_val.npz `
    --out results/exp1 --seeds 0 1 2
python scripts/eval/aggregate.py --root results --out report

# 3.6 预注册场景网格（G/H/C/N 共 150 份配置）
python scripts/experiments/run_regimes.py --build
python scripts/experiments/run_regimes.py --run all --seeds 0 1 2
python scripts/experiments/run_regimes.py --summary

# 3.7 出图
python scripts/report/make_figures.py --baseline checkpoints/movingmnist_seed0/best.pt `
    --surgery results/exp1/Ours_seed0_best.pt --reference checkpoints/sprite_mid_seed0/best.pt `
    --data data/sprite/sprite_val.npz --out report/figs
python scripts/report/make_regime_figures.py --out report/figs

# 3.8 短剧（参考版 / 术前 / 术后）
python scripts/report/make_drama.py --ckpt checkpoints/sprite_mid_seed0/best.pt --out demo/drama/out --tag demo_best
python scripts/report/make_drama.py --ckpt checkpoints/movingmnist_seed0/best.pt --out demo/drama/out --tag pre_surgery
python scripts/report/make_drama.py --ckpt results/exp1/Ours_seed0_best.pt --out demo/drama/out --tag post_surgery

# 3.9 报告与 slides 的 PDF
pandoc report/report.md -o report/report.pdf --pdf-engine=xelatex `
  -V mainfont="Microsoft YaHei" -V CJKmainfont="Microsoft YaHei" `
  -V geometry:margin=2.2cm -V fontsize=10pt -V colorlinks=true --resource-path=report
pandoc slides/slides.md -o slides/slides.pdf -t beamer --pdf-engine=xelatex `
  -V mainfont="Microsoft YaHei" -V CJKmainfont="Microsoft YaHei" `
  -V aspectratio=169 -V fontsize=10pt -V theme=Madrid -V colortheme=beaver `
  -V navigation=empty --resource-path=.
```

### 3.10 遗忘度（适配后回测源域）

```powershell
python scripts/eval/eval_ckpt.py --ckpt checkpoints/movingmnist_seed0/best.pt --data data/moving_proc/moving_val.npz
python scripts/eval/eval_ckpt.py --ckpt results/regimes/ckpt_H2_1200.pt  --data data/moving_proc/moving_val.npz
python scripts/eval/eval_ckpt.py --ckpt results/regimes/ckpt_S2_3000.pt  --data data/moving_proc/moving_val.npz
python scripts/eval/eval_ckpt.py --ckpt results/regimes/H2_Ours_s0_best.pt --data data/moving_proc/moving_val.npz
python scripts/report/make_forgetting_figure.py --out report/figs/forgetting.png
```

测量值汇总在 `results/summary/forgetting.csv`；`ckpt_H2_1200.pt` / `ckpt_S2_3000.pt` 是 `run_full_finetune.py` 在对应预算下产出的 `B1_final.pt` 的副本（该脚本每次运行都会覆盖同名文件，故先复制再评估）。

### 3.11 阈值二维扫描（样本数 × 步数）

```powershell
python scripts/experiments/run_threshold_scan.py --seeds 0 1     # 生成 results/threshold/scan.csv
python scripts/report/make_threshold_figure.py              # 生成 report/figs/threshold.png
```

24 个格子 × 2 种子 = 48 次全量微调（干净数据、base 48、lr 1e-4），约 8 分钟。判读方式：相对零样本 MSE 变化为正 = 比不适配更差。

## 4. 密钥与配置

- `DEEPSEEK_API_KEY` 从仓库根 `.env.local` 读取（已加入 `.gitignore`，不入库）。没有 key 时 Ours 臂自动跳过，其余臂照常运行。
- 配置都在 `configs/*.json` 与 `results/regimes/cfg/*.json`，字段含义见 `comment` 与脚本 docstring。

## 5. 产物位置

| 路径 | 内容 |
|:---:|:---|
| `results/*.jsonl`、`results/exp1/*.jsonl` | 主实验与消融的逐轮原始记录（处方/指标/token/回滚标志/训练参数量） |
| `results/regimes/*.jsonl` | 预注册场景网格逐轮记录 |
| `results/regimes/cfg/` | 场景网格配置（150 份） |
| `report/report.pdf` | 报告（8 页） |
| `slides/slides.pdf` | 展示材料（23 页） |
| `report/summary.md`、`report/tables.md`、`results/regimes/summary.md` | 自动生成的汇总表 |
| `report/figs/` | 定性对比、交叉点曲线、场景对照条形图 |
| `checkpoints/<配置名>/` | `best.pt` + `history.jsonl`（逐 epoch） |
| `demo/drama/final/` | 短剧 GIF/MP4 与关键帧拼图（入库）；`demo/drama/out/` 为生成目录（不入库） |
| `results/threshold/scan.csv`、`report/figs/threshold.png` | 步数×样本二维扫描与阈值地图 |
| `scripts/audit/audit_report_tables.py` | 报告表格数字 vs 汇总脚本的自动审计（verify_submission 会调用） |
| `scripts/audit/audit_slides_numbers.py` | 讲稿数字 vs 报告的自动审计（防讲稿与报告漂移） |
| `dist/Final-*.zip` | 提交包（白名单打包，含数据生成器、报告/幻灯片、短剧成片） |
| `dist/final-project.bundle` | 单文件 git 仓库（含完整提交历史） |

## 6. 实验记录纪律

- 逐轮处方与术后指标**只追加不覆盖**；回滚轮次保留原始指标 `raw_metrics` 与 `reverted` 标志。
- 所有对照臂共用同一份微调子集（前 N 条）、同一验证集、同一预算口径（`finetune_budget` 单点控制）。
- 康复范围 = 本轮操作真正改到的参数（破坏性操作放宽到所在基本块），日志里记录 `trained_params/total_params` 便于核查。
- 公平性检查（B1 学习率对照、步数对齐）配置见 `results/regimes/cfg/H*_B1lr*`。
- 验收：`python -m unittest discover -s tests -t .` 全绿（54 个），`python scripts/smoke_e2e.py` 的**最后一行**为 `{"smoke": "PASS", ...}`。

## 7. 提交前自检（`scripts/ops/verify_submission.py`）

一条命令跑 17 项检查，输出 Markdown 表 + JSON；只按 ❌ 决定退出码（⚠️ 不阻断）：

另有四道数字闸：`audit_report_tables.py`（表格三列）、`audit_report_prose.py`（正文小数）、
`audit_cross_documents.py`：按「事实台账 + 必现清单」核对
报告 / slides / 讲稿 / 邮件里的同一组关键数字是否同一数值（真值取自 `report/summary.md`）。


```powershell
python scripts/ops/verify_submission.py              # 完整（含解压提交包，约 30 秒）
python scripts/ops/verify_submission.py --no-zip-run # 快速（跳过解压验证）
```

> 适用范围：这条检查要在**开发副本**（有 `dist/` 的那个目录）里跑。
> 如果你手里只有解压出来的提交包，用第 0 节的三条命令验收即可，不必跑本脚本。

最后两项 **提交包可运行 / bundle 可克隆** 分别把 `dist/Final-*.zip` 解压到临时目录、把 `dist/*.bundle` 克隆到临时目录，在**副本里**跑：
导入（`from neurosurg.ops import apply_prescription`、`from neurosurg.data import sprite_drama`）
→ 54 个单元测试 → 端到端冒烟。它还会比对 zip 时间与最新提交，提示"包落后于代码"。

为什么要有这一项（2026-11-10 的教训）：仓库里 13 项全绿、冒烟也过，但打包脚本
按 `_` 前缀过滤时把 `__init__.py` 一起排掉了，解压后 import 直接失败。
**要验的是成品包，不是工作区** —— 这条与"`.gitignore` 的 `data/` 误伤源文件"是同一类问题：
仓库看起来干净，缺的是别人的机器上能不能跑。


