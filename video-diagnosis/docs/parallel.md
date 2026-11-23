# 并行实验与计时口径

课程要求里有"并行计算"与"GPU 异步执行处理"两条，这里记录本项目怎么落地、以及实测数字。

## 1. 为什么这个项目天然适合并行

实验之间**完全独立**：不同种子、不同场景、不同对照臂，各自是一段"训练 → 评估 → 落盘"。
串行跑 162 个场景网格配置要几十分钟，并行能把墙钟压到 1/M 量级。

## 2. 实现（`scripts/train/run_parallel.py`）

| 决定 | 理由 |
|:---:|:---|
| 用**进程**而非线程 | PyTorch 训练是 CPU/GPU 混合负载，GIL 让线程版几乎无收益 |
| 每个任务一个**子进程** | 任务内部会建 CUDA 上下文；进程隔离让某个任务 OOM/异常不拖垮调度器 |
| 启动前检查输出路径**不重复** | 并行写同一个 JSONL 会交错损坏，这是最容易犯的错 |
| 墙钟口径统一 | 串行基准与并行都测"第一个任务启动到最后一个结束"，加速比才对得上等待时间 |

用法：

```powershell
python scripts/train/run_parallel.py --tasks results/parallel/parallel_tasks.json --workers 4 `
    --out results/parallel/parallel_bench.csv --sequential-baseline
```

任务清单是 JSON（`list[list[str]]`，每项一条命令的 argv）；也可用多个 `--cmd "..."` 直接给。

## 3. 实测（本机 RTX 5090 Laptop / 4 任务 / 每个任务 2 轮闭环 ≈ 8–11 秒）

| 并发数 | 墙钟 | 加速比 | 并行效率 | 各任务耗时之和 |
|:---:|:---:|:---:|:---:|:---:|
| 1（串行基准） | 34.35 s | 1.00× | — | 33.83 s |
| 2 | 17.13 s | **2.00×** | 100% | 33.83 s |
| 4 | 11.52 s | **2.98×** | 74.5% | 44.11 s |

两点如实说明：

- **4 并发达不到 4×**：每个子进程有 2–3 秒固定开销（导入 torch、建 CUDA 上下文、加载检查点），
  而这批任务本身只有 8–11 秒，固定开销占比就上去了；
- **"各任务耗时之和"从 33.8 s 涨到 44.1 s**：4 个进程抢 CPU 时每个任务都会变慢。
  这是真实的资源竞争，不是测量误差——所以"加速比"要用墙钟算，不能用"总 CPU 时间"算。

复现：`results/parallel/parallel_tasks.json`（任务清单）、`results/parallel_bench*.csv`（逐任务耗时）。

## 4. 计时口径修正：GPU 异步

`torch` 的 kernel 是**异步下发**的：不 `synchronize()` 就读表，测到的是"下发时间"而不是"算完时间"。
本项目原先三处计时（`train.py` 每轮、`run_surgery_loop.py` 每轮、`run_full_finetune.py` 每评估点）
都没同步，现已统一改为先 `neurosurg.timing.sync_device(device)` 再读表。

改动的性质：**只影响 `wall_s` 字段，不影响任何指标**（实测同一配置改前 3.35 s、改后 3.42 s，
因为本机瓶颈在 CPU 侧；但在纯 GPU 负载上不同步会明显低估）。

## 5. 与课程要求的对应

| 课程要求 | 本项目 |
|:---|:---|
| 并行计算 | `scripts/train/run_parallel.py`（进程级并发）+ 实测 2.00×/2.98× 加速比 |
| GPU 异步执行处理 | `neurosurg/timing.py` 的 `sync_device`，三处计时点统一同步后再读表 |
| 计时可复现 | 串行/并行同一口径；`results/parallel_bench*.csv` 保留逐任务耗时 |
