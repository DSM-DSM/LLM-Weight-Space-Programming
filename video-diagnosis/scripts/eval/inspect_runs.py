"""实验日志摘要：把 `results/**.jsonl` 的逐轮记录压成"一眼能看懂"的紧凑表。

这个脚本干什么
--------------
读环路写下的 JSONL（每行一个事件：先是 `event=baseline` 的 r0 基线，之后每轮一行），
打印每个文件的逐轮小表（处方原语、康复步数、MSE/SSIM、参与训练的参数量占比、是否回滚），
最后汇总成一张 Markdown 表（基线 MSE / 末轮 MSE / 末轮 SSIM）。

输入
----
- 位置参数：一个或多个路径或 shell 通配（可含 `*`），例如
  `results/exp1/*.jsonl results/ablation/ablate_A1_no_diag.jsonl`；
- `--quiet`：只出最后那张 Markdown 汇总表，不逐轮打印。

输出
----
- stdout：逐轮小表 + 末尾的 Markdown 汇总表（可直接粘进 `report/summary.md`）；
- 不写任何文件、不改日志（这是只读的复盘工具）。

什么时候用
----------
- 跑完一批实验后，用它在终端里横向对比各臂/各样子的收敛与回滚情况；
- 报告数字对不上时，用它把"哪一轮、哪个处方、涨还是跌"逐行钉出来，
  再决定要不要去翻 `trained_params` 与 `tokens`（本项目人工审读已耗时不菲，先看这张表更省事）；
- 聊天里贴 `REVERT` 记录之前也先跑它，确认回滚发生的时间点。
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


def digest(path: Path, quiet: bool = False) -> dict:
    """解析一个 JSONL 日志，打印逐轮小表，并返回该文件的基线/末轮指标。

    Args:
        path: 一个 `*.jsonl` 实验日志。
        quiet: 为真时跳过逐轮打印，只算返回值（批量扫描几十个文件时用）。

    Returns:
        `{"file", "base_mse", "final_mse", "final_ssim"}`；
        没有基线事件时 `base_mse` 为 None（而不是 0，避免汇总表画出假数字）。
    """
    # WHY 先 splitlines 再过滤空行：JSONL 末尾常带一个空行，json.loads("") 会直接抛异常。
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    # WHY 用 next(..., None) 找基线：基线是环路写的第一条事件，但也容忍它缺失
    # （早期日志或中途截断的文件），缺了就只出逐轮部分，不整份放弃。
    base = next((ln for ln in lines if ln.get("event") == "baseline"), None)
    # WHY 过滤条件是"有 round 且有 metrics"：不按 event 名过滤，是因为除了基线那条，
    # 其余行本来就没有 event 字段。副作用是基线行（它带 round=0）也会被收进来，
    # 所以表格里 r0 会出现两次——上面一行是明确的"基线"，下面那行是空处方的空转。
    # 这是刻意容忍的：宁可多一行，也不要因为日志格式微调就整份文件读不出来。
    rows = [ln for ln in lines if "round" in ln and ln.get("metrics")]
    if not quiet:
        print(f"\n=== {path.name} ===")
        if base:
            m = base["metrics"]
            # WHY 固定 6 位小数：MSE 的量级是 1e-2 ~ 1e-3，位数少了看不出手术前后 ~1% 的差别。
            print(f"  r0  基线            mse {m['mse']:.6f}  ssim {m['ssim']:.4f}")
        for ln in rows:
            rx = ln.get("prescription", {})
            # WHY 把 op 名缩写（去掉 select_/magnitude_ 前缀与 _dead_units/_rescale 后缀）：
            # "selective_reset_dead_units+magnitude_rescale" 这种全名会把整张表挤爆；
            # 去掉修饰词后剩下的正是"动了什么手术"这个信息本身。
            ops = "+".join(o["op"].replace("_dead_units", "").replace("_rescale", "")
                           .replace("magnitude_", "").replace("selective_", "") for o in rx.get("operations", []))
            m = ln["metrics"]
            # WHY 同时打印 metrics 与 raw：metrics 是**门控后**的数（不优于历史最佳就回滚到快照），
            # raw_metrics 才是本轮真正测到的。只看 metrics 会把"这轮其实崩了但被回滚救回"读成"没变化"。
            # `.get("raw_metrics", m)` 是为了兼容没写过这个字段的老日志。
            raw = ln.get("raw_metrics", m)
            tp = ln.get("trained_params", 0)
            # WHY 兜底 1：老日志缺 total_params 时用 1 兜底，把这一列变成 0.0% 而不是除零崩掉整份扫描。
            tot = ln.get("total_params", 1) or 1
            print(f"  r{ln['round']}  {ops:<34} steps {ln.get('finetune_steps', 0):>3}  "
                  f"mse {m['mse']:.6f} (raw {raw['mse']:.6f})  ssim {m['ssim']:.4f}  "
                  f"trained {tp / tot * 100:5.1f}%  {'REVERT' if ln.get('reverted') else ''}")
    # WHY 取最后一行而不是"最好的一轮"：汇总表要回答的是"这个实验最终交出什么模型"，
    # 而门控保证最后一轮一定不比历史最佳差，所以末轮就是最终交付的权重。
    fin = rows[-1]["metrics"] if rows else (base["metrics"] if base else {})
    return {"file": path.name,
            "base_mse": base["metrics"]["mse"] if base else None,
            "final_mse": fin.get("mse"), "final_ssim": fin.get("ssim")}


def main() -> None:
    """展开通配 → 逐个 digest → 打印 Markdown 汇总表。"""
    ap = argparse.ArgumentParser(description="实验日志摘要")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    files: list[Path] = []
    for pat in args.paths:
        # WHY 自己展开通配而不是依赖 shell：Windows 的 PowerShell 不会展开 `*.jsonl`，
        # 会把星号原样递进来。用 glob 展开才能让"Linux bash / Windows PowerShell"跑出同样结果。
        files.extend(Path(p) for p in glob.glob(pat))
    if not files:
        # WHY 显式报错退出：通配写错时静默输出空表，最容易被误读成"实验根本没产出结果"。
        raise SystemExit("没有匹配的文件")
    # WHY set 去重：`results/exp1/*.jsonl results/exp1/Ours*.jsonl` 这类重叠参数会把同一文件列两次。
    # WHY 再 sorted：输出顺序稳定，两次运行的汇总表才能逐行 diff。
    rows = [digest(p, args.quiet) for p in sorted(set(files))]
    # WHY 输出 Markdown 而不是对齐的纯文本：这张表是要贴进 report/summary.md 与复现文档的，
    # 直接复制即可渲染，省掉一次手工排版（手工转录出过错）。
    print("\n| 文件 | 基线 MSE | 末轮 MSE | 末轮 SSIM |")
    print("|:---:|:---:|:---:|:---:|")
    for r in rows:
        # WHY 跳过 base_mse 为 None 的文件：没有基线的日志无法算"涨跌"，
        # 硬填 0 会让人误以为基线是全零的完美模型。
        if r["base_mse"] is None:
            continue
        print(f"| {r['file']} | {r['base_mse']:.6f} | {r['final_mse']:.6f} | {r['final_ssim']:.4f} |")


if __name__ == "__main__":
    main()
