"""二维阈值扫描：固定干净数据，扫「微调样本数 × 预算步数」，看全量微调相对零样本的退化。

用途：把"步/样本 ≈ 25"这条经验界从 16 个场景反推，升级成真实二维地图。

为什么非要做这张二维图
----------------------
"步/样本 ≈ 25"是从已有 16 个场景里反推出来的**比值**，属于事后拟合：它把
两个独立维度（有多少条可适应样本、跑多少步）压成一个数，于是回答不了
"样本数固定、把步数加倍会怎样"这类问题。报告 5.4b 的结论是"边界是样本量
× 步数，不是比值"——要坐实这句话，就必须在 (n, steps) 平面上逐格实跑，
而不是拿比值去外推。

两个让这张图"干净"的设计
------------------------
1. **固定干净数据**（sigma=0、noise_kind=gauss）：本图只想看预算与样本量，
   噪声开着会让"退化"同时混进两个原因（过适应 vs 记住噪声），无法归因；
2. **每格只评测一次**（steps_per_eval = 预算步数）：扫描关心的是"预算用完
   时落在哪"，中间点不值钱，少一次评测就省一次整验证集前向。

成本与执行方式
--------------
6 个样本档 × 4 个步数档 × 种子数（默认 2）= 48 个独立子进程。
每个配置都起独立进程而不是在一个进程里复用模型：这样某一格崩了不会带崩
整张图，也不会让 CUDA 上下文/显存碎片在 48 次训练之间累积。

用法：
    python scripts/experiments/run_threshold_scan.py --seeds 0 1
    python scripts/experiments/run_threshold_scan.py --skip-run     # 只重算 CSV（改过汇总口径时）
    python scripts/report/make_threshold_figure.py --csv results/threshold/scan.csv --out report/figs/threshold.png
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 子进程必须用同一个解释器：换成裸 "python" 会在 venv/conda 里跑到另一个环境，
# 依赖版本不同则结果不可比（run_full_finetune.py 的做法一致）。
PY = sys.executable
# 结果目录写死而不做成参数：下游 make_threshold_figure.py 的默认路径就是这里，
# "扫描结果只有一处出处"才能保证图与表永远对得上。
OUT = ROOT / "results" / "threshold"

# 样本档：8/16 是"极少样本"端（H1/H2 场景就在这一带），256 已经接近主实验的 512；
# 再往下加档信息量很小，再往上则与主实验区重叠。
SAMPLES = [8, 16, 32, 64, 128, 256]
# 步数档：100 是"几乎没动"，400 是主实验预算，1200/3000 对应"长预算过适应"（H 系列）。
# 近似等比间隔，画到对数横轴上大致等距。
STEPS = [100, 400, 1200, 3000]


def build_cfg(n: int, steps: int, seed: int) -> dict:
    """拼一格扫描的配置：只让 (n, steps, seed) 变化，其余一律钉死。

    与正式臂（configs/full_finetune.json）的差别有意限于三处，都是为扫描服务：
      - arm 固定 "B1"：本图只衡量全量微调——退化发生在它身上；
      - finetune_n / budget_steps 由扫描网格给；
      - steps_per_eval = budget_steps：只在预算终点评测一次（见文件头）。

    ckpt / data / val_data / lr / batch_size 都与主实验一致：这里只要换掉其中
    任何一个，扫描出来的"边界"就不能再和报告里的其它数字放在一起读。
    """
    return {
        # 只跑对照臂：手术臂在小样本下几乎不动，两条臂都扫等于把成本翻倍而
        # 信息量增加很少（要的是"全量微调从哪一格开始变差"）。
        "arm": "B1", "seed": seed, "device": "auto",
        # 域 A 预训练权重（base48）。固定同一个权重：不同起点会让各格之间不可比。
        "ckpt": "checkpoints/movingmnist_seed0/best.pt",
        # 域 B 数据（sprite）。注意下游用 x[:finetune_n] 取**前 n 条**而不是随机抽样：
        # 随机抽样会把"样本数"和"抽到了哪些样本"两个变量混在一起，且不同 n 之间
        # 不再是嵌套关系（n=16 的集合不是 n=32 的子集），曲线会出现非单调抖动。
        "data": "data/sprite/sprite_train.npz",
        "val_data": "data/sprite/sprite_val.npz",
        "finetune_n": n,
        # 噪声关掉（见文件头"干净数据"）。noise_kind 仍然显式写出来：下游按它
        # 选择噪声实现，虽然缺省值相同，写出来省得读者以为这里漏了参数。
        "train_noise_sigma": 0.0,
        "noise_kind": "gauss",
        # 预算按**步数**记账（不是 epoch），这是全项目共用的尺子。
        "budget_steps": steps,
        # 只在预算终点评测一次：扫描只关心末点，省掉一批中间评测。
        "steps_per_eval": steps,
        "lr": 1e-4,
        # 文件名与 (n, steps, seed) 一一对应：它是 final_metrics() 与 CSV 汇总的
        # 唯一凭据。改命名会让已有结果"消失"（找不到文件就当没跑过，静默跳过）。
        "out": f"results/threshold/B1_n{n}_s{steps}_seed{seed}.jsonl",
    }


def final_metrics(path: Path) -> dict | None:
    """从一条 JSONL 里取"预算用完那一刻"的指标；文件缺失或没写完则返回 None。

    两个判断的理由：
      - `path.exists()`：扫描是逐格子进程跑的，中断后必然有格子没有文件；
        这种情况要跳过而不是报错（断点续跑是常态）；
      - `r.get("step") is not None and "metrics" in r`：每条日志第一行是只带
        params 的 step=0 记录，没有 metrics 键，直接 max() 会 KeyError。
    取 step 最大的一条：日志按 step 追加，末条就是预算终点。
    """
    if not path.exists():
        return None
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cand = [r for r in rows if r.get("step") is not None and "metrics" in r]
    if not cand:
        return None
    return max(cand, key=lambda r: r["step"])["metrics"]


def main() -> None:
    """扫描全部格子，再把结果汇总成 scan.csv。

    两段是解耦的（--skip-run 只重算后一段）：改汇总口径（比如多导出一列）时
    不必重跑 48 次训练；结果目录被谁手改过之后，也能重新生成一份可审计的 CSV。
    """
    ap = argparse.ArgumentParser(description="步数×样本二维扫描")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--skip-run", action="store_true")
    args = ap.parse_args()
    # 配置与日志放在同一棵目录下（results/threshold/cfg/*.json）：
    # "结果 + 复现它的配置"能一起归档、一起交作业。先建目录，避免跑完第一格
    # 才发现目录不存在（那等于白跑）。
    (OUT / "cfg").mkdir(parents=True, exist_ok=True)

    if not args.skip_run:
        for n in SAMPLES:
            for steps in STEPS:
                for seed in args.seeds:
                    cfg = build_cfg(n, steps, seed)
                    cfg_path = OUT / "cfg" / f"B1_n{n}_s{steps}_seed{seed}.json"
                    # 配置先落盘再跑：跑完之后每个 jsonl 都能找到一一对应的 json，
                    # 复现不需要重建参数。
                    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
                    print(f"=== n={n} steps={steps} seed={seed} ===", flush=True)
                    # stdout 丢进 DEVNULL：48 格 × 每格几十行日志会把终端淹没，
                    # 真正要看的只有最后的 CSV；stderr 并进 stdout 一起丢掉，
                    # 免得某些库的进度条把控制台搅乱。
                    # 这里**不检查 returncode**：某一格失败应当体现为 CSV 里少一行
                    # （见 final_metrics 返回 None），而不是中断整张扫描——
                    # 中断会让人只拿到"前几格恰好跑通"的部分结果。
                    subprocess.run([PY, "scripts/train/run_full_finetune.py", "--config", str(cfg_path)],
                                   cwd=str(ROOT), stdout=subprocess.DEVNULL,
                                   stderr=subprocess.STDOUT)

    # 汇总成 CSV
    # 列名固定：make_threshold_figure.py 按 samples/steps/mse 读；
    # steps_per_sample 是派生列，方便直接对照"步/样本 ≈ 25"这条经验界。
    rows = ["samples,steps,steps_per_sample,seed,mse,ssim"]
    for n in SAMPLES:
        for steps in STEPS:
            for seed in args.seeds:
                m = final_metrics(OUT / f"B1_n{n}_s{steps}_seed{seed}.jsonl")
                # 缺格不补 0：补 0 会让图上出现"MSE=0 的完美预测"，属于最坏的一种
                # 假象；宁可缺行，让图留出空位、让人一眼看到哪几格没跑。
                if m:
                    # 指标保留 6/4 位与报告、aggregate、audit 的口径一致；
                    # 比值保留 2 位只是排版（25.00 这种对齐好看）。
                    rows.append(f"{n},{steps},{steps / n:.2f},{seed},{m['mse']:.6f},{m['ssim']:.4f}")
    (OUT / "scan.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    # 打印行数而不是内容：批量跑完时最需要的是"这次到底落了几格"，
    # 与预期的 6×4×种子数 一比就知道有没有缺。
    print(f"\n写出 {OUT / 'scan.csv'}（{len(rows) - 1} 行）")


if __name__ == "__main__":
    main()
