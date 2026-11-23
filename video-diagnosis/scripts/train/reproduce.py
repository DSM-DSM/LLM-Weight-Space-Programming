"""一键复现流水线：数据 → 域 A 预训练 → 对照臂 → 报表资产，逐阶段计时并落日志。

这个脚本干什么
--------------
把各阶段用子进程串起来执行，每个阶段一条日志、一个耗时、一个成败标记：

1. `sprite_data`：`gen_sprite_data.py` 生成域 B 数据（默认只要 2000 条，见下方 WHY）；
2. `pretrain_a`：`train_domain.py` 用配置文件在域 A 上预训练；
3. `arms`：`run_all_arms.py` 跑全部对照臂（域 B 适配 + 手术闭环）；
4. `report_assets`：`make_tables.py` 出表、`make_figures.py` 出图。

课程要求"他人能一条命令跑通"，所以这里刻意不做并行、不做增量：一步失败就停下并保留现场。

输入
----
- `--stage`：`all`（默认，四个阶段按序全跑）或任一阶段名单独跑；
- `--seeds`：对照臂的随机种子列表（默认 `[0]`）；
- `--ckpt` / `--pretrain-config` / `--surgery-config`：各阶段要用的权重与配置路径；
- `--n-train`：域 B 训练集条数（默认 2000）。

输出
----
- `runs/<YYYYmmdd_HHMMSS>/`：本次复现的现场目录，内含
  `sprite_data.log`、`pretrain_a.log`、`arms.log`、`tables.log`、`figures.log` 与 `summary.json`；
- 数据/权重/表格/图写到各阶段自己的既定路径（`data/`、`results/`、`report/`），以便后续脚本照旧读取；
- stdout：每个阶段的头部命令、尾部 5 行输出、成败与耗时，最后是完整 summary JSON；
- 退出码：0 = 全部阶段成功，1 = 任一阶段失败。

什么时候用
----------
- 交付/答辩前验证"别人拿到这份仓库能不能一条命令跑通"，以及测一遍端到端耗时；
- 只想重跑其中一环时用 `--stage <名字>`，**不要**重跑 all（会覆盖结果目录与报告资产）。
  真正的论文主结果由 `run_all_arms.py` / `run_regimes.py` 分工产出，本脚本的 `--n-train`
  默认值低于它们，只适合做流程验证，不适合当作结果复现。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# WHY 用当前解释器：复现脚本调子进程时必须和"我在哪个 python 里跑"一致，
# 写死 "python" 会在有多个 conda 环境的机器上悄悄换成一个没装依赖的解释器。
PY = sys.executable


def run(name: str, cmd: list[str], log_dir: Path) -> dict:
    """跑一个阶段：命令回显 → 全量输出落日志 → 尾部 5 行回显 → 返回成败与耗时。

    Args:
        name: 阶段名，同时是日志文件名（`<name>.log`）。
        cmd: 完整命令行（第一个元素是解释器路径）。
        log_dir: 本次复现的现场目录。

    Returns:
        `{"stage", "ok", "seconds", "log"}`。
    """
    t0 = time.time()
    log = log_dir / f"{name}.log"
    print(f"\n=== [{name}] {' '.join(cmd[1:])} ===")
    with open(log, "w", encoding="utf-8") as f:
        # WHY 先把命令行写进日志头：日志必须能单独回答"这条日志是拿什么命令、什么参数跑出来的"。
        # 缺了它，几个月后看到一份 arms.log 根本不知道当时用的是哪个 ckpt、哪些 seed。
        f.write(f"$ {' '.join(cmd)}\n\n")
        # WHY 在起子进程之前 flush：这些阶段可能跑几十分钟，进程被强杀或断电时
        # 缓冲区里的内容会全丢；先落盘至少能证明"命令已经启动过"。
        f.flush()
        # WHY stderr 合并进 stdout（stderr=STDOUT）：真实失败常常只出现在 stderr 的 traceback 里，
        # 分两路存会导致日志的"最后一行"不一定是退出时刻最后说的话，读日志的人就会找错方向。
        # WHY 捕获而不是让它直接打到终端：需要同时做到"全文落盘"和"只回显尾部"，
        # 而几万行训练输出会把上一阶段的结论直接冲掉，终端就没法看了。
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)
        f.write(proc.stdout or "")
    # WHY 只回显最后 5 行：成败结论（"全部臂完成"/"Traceback..."）都在尾部；
    # 全量回显会让一次复现的控制台长得读不动，而明细已经完整存在日志里了。
    tail = (proc.stdout or "").strip().splitlines()[-5:]
    for ln in tail:
        print("   ", ln)
    # WHY 以退出码而不是"输出里有没有 ERROR 字样"判成败：退出码是子进程自己给的结论，
    # 用关键字匹配会把"日志里正常提及 error 字段"误判成失败。
    ok = proc.returncode == 0
    print(f"=== [{name}] {'OK' if ok else 'FAILED'} ({time.time() - t0:.1f}s) 日志: {log}")
    return {"stage": name, "ok": ok, "seconds": round(time.time() - t0, 1), "log": str(log)}


def main() -> None:
    """建现场目录 → 按序跑阶段 → 写 summary.json → 按总体成败退出。"""
    ap = argparse.ArgumentParser(description="一键复现流水线")
    # WHY 用 choices 限定阶段名：拼错的 stage 让 argparse 当场拒绝，
    # 否则会"什么都没跑、却返回 0"，看起来像复现成功了。
    ap.add_argument("--stage", default="all",
                    choices=["all", "sprite_data", "pretrain_a", "arms", "report_assets"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--ckpt", default="checkpoints/movingmnist_seed0/best.pt")
    ap.add_argument("--pretrain-config", default="configs/movingmnist/movingmnist_pretrain.json")
    ap.add_argument("--surgery-config", default="configs/surgery/surgery_deepseek.json")
    # WHY 这里的默认值（2000）故意小于 gen_sprite_data.py 的默认值（10000）：
    # 一键复现的默认必须能在普通机器上跑完，"别人一条命令跑通"是这个脚本存在的全部理由。
    # 代价是它产出的不是报告主结果的规模——所以文档里要写清"这是流程验证，不是结果复现"。
    ap.add_argument("--n-train", type=int, default=2000)
    args = ap.parse_args()

    # WHY 现场目录带时间戳、精确到秒：各阶段产物都写在固定路径（data/、results/、report/），
    # 若日志也写固定名，第二次复现就会覆盖掉第一次的证据。时间戳目录把每次运行隔离开。
    # WHY 精确到秒而不是分钟：同一分钟内起两次会撞出同名目录，第二次的日志直接覆盖第一次。
    run_dir = ROOT / "runs" / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    # WHY 这个顺序是硬的，不能调：arms 需要域 B 数据（步骤 1）与域 A 预训练权重（步骤 2），
    # report_assets 又需要 arms 产出的 results 与权重。顺序错了不是"慢一点"，而是直接读不到文件。
    stages = ["sprite_data", "pretrain_a", "arms", "report_assets"] if args.stage == "all" else [args.stage]
    results: list[dict] = []

    if "sprite_data" in stages:
        results.append(run("sprite_data", [PY, "scripts/gen_sprite_data.py", "--out", "data/sprite",
                                          "--n-train", str(args.n_train)], run_dir))
    if "pretrain_a" in stages:
        results.append(run("pretrain_a", [PY, "scripts/train_domain.py",
                                          "--config", args.pretrain_config], run_dir))
    if "arms" in stages:
        # WHY 把预算写死成 400 步：这是"流程能否跑通"的最短预算，不是实验预算。
        # 复现验证不该花掉与主实验同等的时间。
        results.append(run("arms", [PY, "scripts/train/run_all_arms.py", "--ckpt", args.ckpt,
                                    "--data", "data/sprite/sprite_train.npz",
                                    "--val", "data/sprite/sprite_val.npz",
                                    "--out", "results/exp1", "--budget", "400",
                                    "--seeds", *map(str, args.seeds)], run_dir))
    if "report_assets" in stages:
        # WHY 出表与出图分成两条记录而不是合成一个 "report_assets"：这两步失败原因完全不同
        #（表读 results/*.jsonl，图读 results/ + 权重），分开记才能一眼看出断在哪一半，
        # 而不是得到一个糊在一起的 FAILED。
        results.append(run("tables", [PY, "scripts/report/make_tables.py",
                                      "--results", "results", "--out", "report/tables.md"], run_dir))
        results.append(run("figures", [PY, "scripts/report/make_figures.py",
                                       "--baseline", args.ckpt,
                                       "--surgery", "results/exp1/best_surgery_deepseek.pt",
                                       "--data", "data/sprite/sprite_val.npz",
                                       "--out", "report/figs"], run_dir))

    # WHY 把 summary 落进现场目录，而不只是打到 stdout：
    # 失败之后通常只剩这个目录可看（终端早就刷没了）；summary.json 是"这次跑了哪几个阶段、
    # 各自几秒、日志在哪"的索引，也是唯一能对上 summary 与日志时间线的东西。
    summary = {"run_dir": str(run_dir), "stages": results,
               "all_ok": all(r["ok"] for r in results)}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    # WHY 用非零退出码收尾：这个脚本要么被"他人"跑，要么被 CI/验收命令跑，
    # 两种场景都需要一个机器可判定的成败信号，而不是靠人读 summary 里那串 true/false。
    raise SystemExit(0 if summary["all_ok"] else 1)


if __name__ == "__main__":
    main()
