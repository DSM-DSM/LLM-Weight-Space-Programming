"""并行实验执行器：把 N 个独立实验按 M 个进程并发跑，并给出墙钟加速比。

为什么需要它
------------
课程要求里"并行计算"是一条明示的技术点，而本项目天然是**易并行**的：
不同种子、不同场景、不同臂之间完全独立，只是各自要跑一段训练。
串行跑 162 个网格配置要几十分钟；按进程并行能把墙钟压到 1/M 量级。

设计要点（都是踩过的坑）
------------------------
1. **用进程而不是线程**：PyTorch 训练是 CPU/GPU 混合负载，GIL 会让线程版几乎没收益。
2. **每个任务独立子进程**：任务内部还会再开 CUDA 上下文；用 `subprocess` 隔离最稳，
   某个任务 OOM/异常也不会拖垮整个调度器。
3. **任务之间不许共享输出文件**：并行写同一个 JSONL 会交错损坏，调用方必须给每个任务
   不同的 `out`。本脚本在启动前做一次重复输出路径检查。
4. **计时口径**：串行基准与并行都测"从第一个任务启动到最后一个任务结束"的墙钟，
   这样加速比才对得上人眼看到的等待时间。

用法
----
    # 从 JSON 任务清单读（每项是一条命令的 argv 列表）
    python scripts/train/run_parallel.py --tasks results/parallel/parallel_tasks.json --workers 4 \
        --out results/parallel/parallel_bench.csv

    # 或直接给多条命令
    python scripts/train/run_parallel.py --workers 2 --cmd "python scripts/x.py --config a.json" ...
"""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _run_one(cmd: list[str]) -> dict:
    """在子进程里跑一条命令，返回退出码、耗时与输出尾部（用于失败定位）。"""
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    dt = time.perf_counter() - t0
    tail = (proc.stdout or proc.stderr or "").strip().splitlines()[-3:]
    return {"cmd": " ".join(cmd), "returncode": proc.returncode,
            "seconds": round(dt, 2), "tail": " / ".join(tail)}


def _out_of(cmd: list[str]) -> str | None:
    """从命令行里抠出 --out 的值（若有），用于"并行写同一文件"检查。"""
    for i, tok in enumerate(cmd):
        if tok == "--out" and i + 1 < len(cmd):
            return cmd[i + 1]
    return None


def main() -> None:
    """解析参数，按并发数把任务派发给进程池并汇总墙钟；串行时逐个串行执行。"""
    ap = argparse.ArgumentParser(description="并行实验执行器")
    ap.add_argument("--tasks", help="JSON 任务清单（list[list[str]]）")
    ap.add_argument("--cmd", action="append", default=[],
                    help="直接给命令字符串（可多次）；与 --tasks 二选一")
    ap.add_argument("--workers", type=int, default=2, help="并发进程数")
    ap.add_argument("--out", default="results/parallel/parallel_bench.csv", help="结果 CSV 路径")
    ap.add_argument("--sequential-baseline", action="store_true",
                    help="同一批任务再串行跑一遍，用于算加速比（耗时翻倍，慎用）")
    args = ap.parse_args()

    if args.tasks:
        raw = json.loads(Path(args.tasks).read_text(encoding="utf-8-sig"))
        tasks = [t if isinstance(t, list) else shlex.split(t) for t in raw]
    else:
        tasks = [shlex.split(c) for c in args.cmd]
    if not tasks:
        raise SystemExit("没有任务：请给 --tasks 或 --cmd")

    # 任务之间不许写同一个输出文件（并行写会交错损坏）
    outs = [o for o in (_out_of(t) for t in tasks) if o]
    dup = {o for o in outs if outs.count(o) > 1}
    if dup:
        raise SystemExit(f"有任务共享输出路径，会互相覆盖：{sorted(dup)}")

    # ---- 并行执行 ----
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_run_one, tasks))
    wall_par = time.perf_counter() - t0

    # ---- 可选：串行基准 ----
    wall_seq = None
    if args.sequential_baseline:
        t1 = time.perf_counter()
        for t in tasks:
            _run_one(t)
        wall_seq = time.perf_counter() - t1

    # ---- 落盘 ----
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "seconds", "returncode", "cmd"])
        for i, r in enumerate(results):
            w.writerow([i, r["seconds"], r["returncode"], r["cmd"]])

    failed = [r for r in results if r["returncode"] != 0]
    summary = {
        "tasks": len(tasks),
        "workers": args.workers,
        "wall_parallel_s": round(wall_par, 2),
        "sum_task_s": round(sum(r["seconds"] for r in results), 2),
        "wall_sequential_s": round(wall_seq, 2) if wall_seq else None,
        "speedup": round(wall_seq / wall_par, 2) if wall_seq else None,
        "failed": len(failed),
        "out": str(out_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if failed:
        for r in failed[:3]:
            print(f"[失败] {r['cmd']} → {r['tail']}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
