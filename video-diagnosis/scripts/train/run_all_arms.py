"""一键跑齐核心对照臂（B1 全量微调 / B3 随机处方 / Ours DeepSeek）并汇总成表。

B0（零样本迁移）由任一手术闭环 JSONL 的第 0 轮 baseline 行给出：
同一 checkpoint、同一验证集，评估确定性可复现。

用法：
    python scripts/train/run_all_arms.py --ckpt checkpoints/movingmnist_seed0/best.pt \
        --data data/sprite/sprite_train.npz --val data/sprite/sprite_val.npz \
        --out results/exp1 --seeds 0 1 2 --budget 400

为什么要写成一个脚本，而不是手工依次敲三条命令
----------------------------------------------
对比实验最怕"各臂条件悄悄不同"：预算改了一位、种子换了、数据子集取了另一段，
结果就不可比了，而且从日志上根本看不出来。这里把"公共条件"（ckpt/data/val/budget/
device/seed）一次性写进每份配置，臂与臂之间**只有臂本身不同**，公平性因此是代码保证的，
不是操作纪律保证的。

两条关键的失败策略
------------------
1. 单臂失败不中断（见 _run）：实验矩阵的价值在于"跑完能对比"，一个臂崩了不该让后面的
   臂也跟着消失，失败会如实记进 runs 并在最后打印；
2. Ours 缺 API key 时明确打印"跳过"而不是静默少一臂：否则报告里会出现
   "对照臂数量对不上"这种没人能解释的差异。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 先算出仓库根再插入 sys.path：下面要用 ROOT 拼子脚本路径、设子进程 cwd，
# 所以"根目录"必须是一个绝对路径，不能依赖当前工作目录
sys.path.insert(0, str(ROOT))

from neurosurg.env import load_local_env  # noqa: E402


def _run(script: str, cfg_path: Path) -> bool:
    """在当前环境跑一个臂；失败只记录不中断（实验矩阵要跑完）。

    两处刻意的写法：
    - 用 sys.executable 而不是写死 "python"：子进程必须用**当前解释器**，
      否则可能落到另一个环境（缺 torch/缺 key）上，故障现象会非常难归因；
    - cwd=ROOT：子脚本里的相对路径（configs/、data/、results/）因此总是相对仓库根，
      与在哪个目录启动本脚本无关。

    返回布尔而不抛异常，是"失败继续"策略的落点：调用方拿它记一笔就往下走。
    """
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / script),
                           "--config", str(cfg_path)], cwd=str(ROOT))
    return proc.returncode == 0


def _final_entry(lines: list[dict], prefix: str) -> dict | None:
    """取某臂 JSONL 里最后一条有效评估点（B1 按 step，手术闭环按 round）。

    为什么要分两套排序键：B1 是"训练循环按步推进"，日志里每一步都可能有 step；
    手术闭环是"每轮下一张处方再康复"，用 round 计数。两类日志没有共同的序号，
    硬用一个键会让其中一类取到错误的行（例如手术日志的 step 是轮内局部计数）。

    返回 None 表示这份日志没有任何有效评估点，调用方据此跳过该 run。
    """
    key = "step" if prefix == "B1" else "round"
    cands = [ln for ln in lines if ln.get(key) is not None and "metrics" in ln]
    if not cands:
        return None
    return max(cands, key=lambda ln: ln.get(key, -1))


def main() -> None:
    """命令行入口：按 种子 × 臂 跑完整矩阵，再汇总成 summary.md / summary.csv。"""
    ap = argparse.ArgumentParser(description="一键跑核心对照臂")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", default="results/exp1")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--budget", type=int, default=400)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    # 必须在下面对 arms 的判断之前执行：load_local_env 把 .env.local 里的密钥注入
    # os.environ，顺序反了会导致"明明配了 key 却被当成没配"而静默跳过 Ours 臂
    load_local_env()  # 读取 .env.local（如 DEEPSEEK_API_KEY）

    out = Path(args.out)
    cfg_dir = out / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict] = []

    # 规则/随机处方不需要 LLM，任何环境都能跑；Ours 依赖 DEEPSEEK_API_KEY，
    # 缺 key 时显式打印跳过——静默少一臂会让报告里的臂数对不上且无从追溯
    arms = ["B1", "B2", "B3"]
    if os.environ.get("DEEPSEEK_API_KEY"):
        arms.append("Ours")
    else:
        print("[跳过 Ours] 未设置 DEEPSEEK_API_KEY")

    # 外层种子、内层臂：同一个种子的各臂连续跑完，中途被打断时"补哪个种子"一目了然；
    # 也让 (arm, seed) 的组合顺序固定，产出的文件名与顺序都可预期
    for seed in args.seeds:
        for arm in arms:
            tag = f"{arm}_seed{seed}"
            # 公共字段先统一写好，臂特有字段在下面的分支里 update：
            # 这样"除了臂本身，实验条件完全相同"是代码结构保证的，而不是靠人抄对
            cfg = {
                "seed": seed, "device": args.device, "ckpt": args.ckpt,
                "data": args.data, "val_data": args.val,
                "out": str(out / f"{tag}.jsonl"),
            }
            if arm == "B1":
                # B1 只微调一个固定子集（finetune_n=512），并按步数给预算；
                # 步数才是与其他臂共同的那把尺子，epoch 数不可比
                cfg.update({"arm": "B1", "budget_steps": args.budget, "steps_per_eval": 50,
                            "finetune_n": 512, "batch_size": 16, "lr": 1e-4})
                script = "run_full_finetune.py"
            elif arm == "B3":
                # 手术闭环：budget 被均分成 rounds 份（此处 5 轮），每轮康复 steps_per_round 步。
                # 整除取整意味着预算不是 5 的倍数时会略少几步——宁可少跑，也绝不超预算，
                # 否则"同预算"这个前提就破了
                cfg.update({"doctor": "random", "rounds": 5, "budget_steps": args.budget,
                            "steps_per_round": args.budget // 5, "finetune_n": 512})
                script = "run_surgery_loop.py"
            elif arm == "B2":
                # 与 B3 只差 doctor（rule vs random）：这一对是"处方有信息 vs 处方无信息"的对照
                cfg.update({"doctor": "rule", "rounds": 5, "budget_steps": args.budget,
                            "steps_per_round": args.budget // 5, "finetune_n": 512})
                script = "run_surgery_loop.py"
            else:
                # 主方法：由 LLM 医生读诊断后开处方
                cfg.update({"doctor": "deepseek", "rounds": 5, "budget_steps": args.budget,
                            "steps_per_round": args.budget // 5, "finetune_n": 512})
                script = "run_surgery_loop.py"
            # 先落盘再执行：连失败的臂也留下配置，事后能精确复原"当时到底传了什么"，
            # 而日志里通常只记结果不记全量超参
            cfg_path = cfg_dir / f"{tag}.json"
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\n=== 运行 {tag} ===")
            ok = _run(script, cfg_path)
            # 无论成败都记一笔：runs 是"这次跑了什么"的完整台账，不是"成功了什么"
            runs.append({"arm": arm, "seed": seed, "ok": ok,
                         "jsonl": str(out / f"{tag}.jsonl")})
            if not ok:
                print(f"!! {tag} 失败（已记录，继续下一臂）")

    # 汇总
    rows: list[dict] = []
    b0 = None
    for run in runs:
        p = Path(run["jsonl"])
        if not p.exists():
            # 失败/被杀的臂不会有 jsonl：跳过产出行，但 runs 里已经如实记了 ok=False
            continue
        lines = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        # B0 只取一次（第一份带 baseline 行的日志）：所有臂用的是同一个 ckpt 和同一份
        # 验证集，评估又是确定性的，所以"零样本成绩"在各臂之间本来就完全相等
        if b0 is None:
            b0 = next((ln for ln in lines if ln.get("event") == "baseline"), None)
        fin = _final_entry(lines, run["arm"])
        if fin is None:
            # 日志存在但没有有效评估点（进程刚写完 baseline 就死了）：同样跳过这一行
            continue
        m = fin["metrics"]
        # 逐 run 先落 6/4 位小数：报告与表格引用的是这两个值，先统一舍入避免各处位数不一
        rows.append({"arm": run["arm"], "seed": run["seed"],
                     "mse": round(m["mse"], 6), "psnr": round(m["psnr"], 4),
                     "ssim": round(m["ssim"], 4)})
    if b0 is not None:
        m = b0["metrics"]
        # B0 插到最前面：它是"没做任何迁移"的参照点，表格读起来应当先见基线再见各臂，
        # seed 记 "-" 表示它不是"某一颗种子的结果"，汇总时会被排除在 mean±std 之外
        rows.insert(0, {"arm": "B0", "seed": "-", "mse": round(m["mse"], 6),
                        "psnr": round(m["psnr"], 4), "ssim": round(m["ssim"], 4)})

    if rows:
        csv_path = out / "summary.csv"
        # utf-8-sig（带 BOM）：这份 CSV 是给人用 Excel 双击打开的，BOM 让中文表头不乱码
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["arm", "seed", "mse", "psnr", "ssim"])
            w.writeheader()
            w.writerows(rows)
        # Markdown 里先出逐 run 原始表（可核对），再出按臂的 mean±std（可引用）：
        # 只给汇总值的话，读者无法判断某个均值是不是被一颗异常种子带偏的
        md_lines = ["| arm | seed | mse | psnr | ssim |", "|:---:|:---:|:---:|:---:|:---:|"]
        for r in rows:
            md_lines.append(f"| {r['arm']} | {r['seed']} | {r['mse']} | {r['psnr']} | {r['ssim']} |")
        # 每臂 mean±std（原始值见上表，可自行验算）
        # 局内导入：只有走到汇总这一步才需要统计，免得脚本启动时的导入链变长
        import statistics as st
        for arm in {r["arm"] for r in rows}:
            # 排除 seed="-" 的 B0 行：它不是重复实验，参与 stdev 会凭空造出一个"离散度"
            vals = [r for r in rows if r["arm"] == arm and r["seed"] != "-"]
            if len(vals) >= 2:
                md_lines.append(
                    f"| {arm} 汇总 | n={len(vals)} | " +
                    f"{st.mean(v['mse'] for v in vals):.6f}±{st.stdev(v['mse'] for v in vals):.6f} | "
                    f"{st.mean(v['psnr'] for v in vals):.4f}±{st.stdev(v['psnr'] for v in vals):.4f} | "
                    f"{st.mean(v['ssim'] for v in vals):.4f}±{st.stdev(v['ssim'] for v in vals):.4f} |")
        (out / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print("\n" + "\n".join(md_lines))
    # 最后再打一份机器可读的 JSON：runs 里带 ok 标记，便于事后核对"哪一臂没跑成"
    print(json.dumps({"runs": runs, "summary": str(out / "summary.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
