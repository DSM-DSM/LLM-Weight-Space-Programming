"""预注册实验网格：在哪些场景下"结构化手术"能赢过全量微调？

## 先立的假设（运行前写定，避免事后挑选）

手术的本质是**隐式正则 + 更小的有效步长**（只改一部分参数、康复步数受限），
而全量微调是它的超集，训练损失只会更低。因此手术若要在**验证集**上赢，
只能赢在"过适应会伤泛化"的场景：

- H1：可用适应数据极少且带噪 → 全量微调容易记住噪声，手术的低容量编辑更稳；
- H2：模型容量大而预算小 → 全量微调在欠拟合与不稳之间，手术的局部编辑更稳；
- H3：干净数据 + 充足预算 → 预测全量微调占优（主实验已证实）。

"预注册"在这里的具体含义：这张网格（场景、预算、臂、种子数）写在**跑之前**，
之后不许因为"某个场景不显著"就删掉或加赛。报告里的每一条场景结论，
都可以追到 REGIMES 里的一行配置。

## 网格（每格 3 个种子）

| 场景 | 微调样本 | 目标噪声 σ | 模型 base | 预算步数 |
|:---:|:---:|:---:|:---:|:---:|
| G0 基准 | 512 | 0.00 | 48 | 400 |
| G1 稀缺带噪 | 32 | 0.10 | 48 | 400 |
| G2 极小带噪 | 16 | 0.15 | 48 | 400 |
| G3 大模型 | 512 | 0.00 | 96 | 400 |
| G4 短预算 | 512 | 0.00 | 48 | 40 |

每格四臂：B1 全量微调、GN 轻量基线、B3 随机处方、Ours（LLM 手术）。

## 追加的四组补充网格（都是为了检验"赢在过适应"这一解释）

| 组 | 变化的量 | 要回答的问题 |
|:---:|:---|:---|
| H1-H3 | 极少数据 / 强噪声 + 长预算 | 主动制造过适应，手术还能不能守住 |
| C10-C35 | 噪声强度 0.10→0.35（n 与预算固定） | 胜负有交叉点吗？在哪个 σ |
| N1-N2 | `noise_kind=drop`（整帧错配） | 优势是"抗密集噪声"还是任何噪声都行 |
| S1-S2 | 同一 σ=0.25，预算 400 vs 3000 | 预算长短会改变胜负吗 |

C/N/S 三组的配置里只写了 `arms: ["B1", "Ours"]`：它们是为回答单个问题追加的，
四臂全跑会把成本翻倍。build_configs / run_regime / summary 三处都读同一个
`g.get("arms", list(ARMS))`，"哪些臂要跑"只在一处声明，三处自动一致。

## 记账与判读约定

- 所有臂共用同一把尺子：**步数预算**（`budget_steps`），不是 epoch；
- 每格默认 3 个种子，summary() 只输出均值±标准差，**不做显著性检验**：
  n=3 做检验没有统计意义，报告里也明确只作描述统计；
- 单格失败不中断整张网格（run_regime 只记 ok=False）：预注册网格的价值在于
  "整张表都在"，中途退出会诱导"跑到显著就停"这种选择性报告。

## 三个子命令

    --build   只生成配置（可以先人工审阅预注册内容，再决定跑不跑）
    --run     按场景跑（先自动补齐种子配置，再逐臂起子进程；结束后自动汇总）
    --summary 只汇总（不重跑，改汇总逻辑时用）

用法：
    python scripts/experiments/run_regimes.py --build                 # 只生成配置
    python scripts/experiments/run_regimes.py --run G1 --seeds 0 1 2  # 跑某场景
    python scripts/experiments/run_regimes.py --summary               # 汇总成表
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 子进程用同一个解释器（否则 venv/conda 串环境，结果不可比）。
PY = sys.executable
OUT = ROOT / "results" / "regimes"

# 这张表就是"预注册"本身：改了这里的数字再跑，等于换了一个实验，
# 报告里的场景结论需要重读。每格的 label 会被 summary.md 直接当行名引用，
# 所以 label 的措辞也要稳定（audit_report_tables.py 从行首解析 G1/H2 这类 id）。
REGIMES = {
    "G0": {"finetune_n": 512, "train_noise_sigma": 0.00, "base": 48, "budget": 400,
           "ckpt": "checkpoints/movingmnist_seed0/best.pt", "label": "G0 基准"},
    "G1": {"finetune_n": 32, "train_noise_sigma": 0.10, "base": 48, "budget": 400,
           "ckpt": "checkpoints/movingmnist_seed0/best.pt", "label": "G1 稀缺带噪"},
    "G2": {"finetune_n": 16, "train_noise_sigma": 0.15, "base": 48, "budget": 400,
           "ckpt": "checkpoints/movingmnist_seed0/best.pt", "label": "G2 极小带噪"},
    "G3": {"finetune_n": 512, "train_noise_sigma": 0.00, "base": 96, "budget": 400,
           "ckpt": "checkpoints/movingmnist96_seed0/best.pt", "label": "G3 大模型"},
    "G4": {"finetune_n": 512, "train_noise_sigma": 0.00, "base": 48, "budget": 40,
           "ckpt": "checkpoints/movingmnist_seed0/best.pt", "label": "G4 短预算"},
    # ---- 过适应场景（假设：数据极少/噪声很大 + 预算很大时，全量微调过拟合，受限更新占优）----
    # 这三格的共同点是"该学的学完了还在继续跑"，正是全量微调最脆弱的地方。
    "H1": {"finetune_n": 8, "train_noise_sigma": 0.00, "base": 48, "budget": 2000,
           "ckpt": "checkpoints/movingmnist_seed0/best.pt", "label": "H1 极少数据长预算"},
    "H2": {"finetune_n": 16, "train_noise_sigma": 0.25, "base": 48, "budget": 1200,
           "ckpt": "checkpoints/movingmnist_seed0/best.pt", "label": "H2 强噪声长预算"},
    "H3": {"finetune_n": 64, "train_noise_sigma": 0.40, "base": 96, "budget": 1200,
           "ckpt": "checkpoints/movingmnist96_seed0/best.pt", "label": "H3 大模型强噪声"},
    # ---- 交叉点扫描：固定 n=16 / 预算 1200，只改噪声强度（只跑 B1 与 Ours，控制成本）----
    # 除 σ 以外与 H2 完全同条件，所以 H2（σ=0.25）也能并到同一条 σ 轴上一起画。
    "C10": {"finetune_n": 16, "train_noise_sigma": 0.10, "base": 48, "budget": 1200,
            "ckpt": "checkpoints/movingmnist_seed0/best.pt", "label": "C σ=0.10", "arms": ["B1", "Ours"]},
    "C15": {"finetune_n": 16, "train_noise_sigma": 0.15, "base": 48, "budget": 1200,
            "ckpt": "checkpoints/movingmnist_seed0/best.pt", "label": "C σ=0.15", "arms": ["B1", "Ours"]},
    "C20": {"finetune_n": 16, "train_noise_sigma": 0.20, "base": 48, "budget": 1200,
            "ckpt": "checkpoints/movingmnist_seed0/best.pt", "label": "C σ=0.20", "arms": ["B1", "Ours"]},
    "C30": {"finetune_n": 16, "train_noise_sigma": 0.30, "base": 48, "budget": 1200,
            "ckpt": "checkpoints/movingmnist_seed0/best.pt", "label": "C σ=0.30", "arms": ["B1", "Ours"]},
    "C35": {"finetune_n": 16, "train_noise_sigma": 0.35, "base": 48, "budget": 1200,
            "ckpt": "checkpoints/movingmnist_seed0/best.pt", "label": "C σ=0.35", "arms": ["B1", "Ours"]},
    # ---- 更真实的噪声：按比例把目标帧替换成别的样本的帧（标注错配）----
    # 用同一个 sigma 字段控制"被换掉的比例"，语义由 noise_kind 决定（见 train.apply_target_noise）。
    "N1": {"finetune_n": 16, "train_noise_sigma": 0.30, "noise_kind": "drop", "base": 48,
           "budget": 1200, "ckpt": "checkpoints/movingmnist_seed0/best.pt",
           "label": "N1 帧错配 30%"},
    "N2": {"finetune_n": 64, "train_noise_sigma": 0.50, "noise_kind": "drop", "base": 96,
           "budget": 1200, "ckpt": "checkpoints/movingmnist96_seed0/best.pt",
           "label": "N2 大模型帧错配 50%"},
    # ---- 预算交互：同一噪声（σ=0.25）下，预算长短是否改变胜负 ----
    # S1 与 S2 除预算外完全相同，两格一比就能把"预算"这一个变量单独拎出来。
    "S1": {"finetune_n": 16, "train_noise_sigma": 0.25, "base": 48, "budget": 400,
           "ckpt": "checkpoints/movingmnist_seed0/best.pt",
           "label": "S1 σ=0.25 短预算400", "arms": ["B1", "Ours"]},
    "S2": {"finetune_n": 16, "train_noise_sigma": 0.25, "base": 48, "budget": 3000,
           "ckpt": "checkpoints/movingmnist_seed0/best.pt",
           "label": "S2 σ=0.25 长预算3000", "arms": ["B1", "Ours"]},
}

# 臂的展示名 -> 执行路径。full 走全量微调脚本，其余三种都走手术闭环
# （GN=只调归一化增益的轻量对照，random=随机处方对照，deepseek=LLM 医生）。
# 两条执行路径的日志格式统一（都有 metrics + round 或 step），所以下游
# final_metrics / summary 不需要按臂分支。
ARMS = {"B1": "full", "GN": "gn_only", "B3": "random", "Ours": "deepseek"}


def build_configs(seeds: tuple = (0, 1, 2)) -> list[Path]:
    """为每个场景 × 种子 × 臂写一份 JSON 配置，返回写出的路径列表（幂等）。

    幂等很重要：--run 里会先调一次 build_configs 补齐种子，重复执行只覆盖同名
    文件，不会产生重复实验，也不会漏格。
    """
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for gid, g in REGIMES.items():
        for seed in seeds:
            # 默认四臂；某组声明了 arms 就只跑那几条（C/N/S 组控成本）。
            for arm in g.get("arms", list(ARMS)):
                kind = ARMS[arm]
                tag = f"{gid}_{arm}_s{seed}"
                cfg = {
                    "seed": seed, "device": "auto", "ckpt": g["ckpt"],
                    "data": "data/sprite/sprite_train.npz",
                    "val_data": "data/sprite/sprite_val.npz",
                    "finetune_n": g["finetune_n"],
                    "train_noise_sigma": g["train_noise_sigma"],
                    # 只有 N 组写了 noise_kind，其余默认"密集高斯噪声"。
                    "noise_kind": g.get("noise_kind", "gauss"),
                    "budget_steps": g["budget"],
                    # 预算怎么切给"轮"：rounds=5 且每轮 budget//5 步，五轮康复步数
                    # 之和≈budget，与全量微调臂的总步数对齐；否则手术臂会因为
                    # "轮间重置"多花/少花预算而不可比。max(1, ...) 兜底 budget<5。
                    "steps_per_round": max(1, g["budget"] // 5),
                    "rounds": 5,
                    # 输出写**绝对路径**：子进程的 cwd 是 ROOT，但配置里的相对路径
                    # 一旦被别的 cwd 调用就会落到意外位置，绝对路径最稳。
                    "out": str(OUT / f"{tag}.jsonl"),
                }
                if kind == "full":
                    # B1 是单条训练循环：需要 lr 与"每多少步评测一次"，
                    # 按预算的 1/8 分点就能画出八点曲线。
                    cfg.update({"arm": "B1", "steps_per_eval": max(1, g["budget"] // 8),
                                "lr": 1e-4})
                    script = "run_full_finetune.py"
                else:
                    # 手术臂只需要告诉闭环"谁开处方"，其余由闭环自己决定。
                    cfg.update({"doctor": kind})
                    script = "run_surgery_loop.py"
                # 注：这里的 script 变量在函数内没有再用到——真正选脚本发生在
                # run_regime 里；保留它只为让两处分支读起来对称。
                p = OUT / "cfg" / f"{tag}.json"
                # cfg 目录常在"清结果"时被整个删掉，这里重建，避免写文件时
                # FileNotFoundError（否则会等到第一格才炸）。
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
                paths.append(p)
    return paths


def run_regime(gid: str, seeds: list[int]) -> list[dict]:
    """逐臂起子进程跑一个场景，返回每条臂是否成功（失败只记录，不抛出）。

    为什么失败不 raise：预注册网格的价值在于"整张表都在"。某一臂崩了就中断，
    会让**已跑完的格子也拿不到汇总**，还会诱使"只跑能跑通的"这种选择性报告。
    这里改为记下 ok=False——失败事实会体现在 summary 的 n 列（该格样本数变少），
    报告里也据此说明哪格缺数据。
    """
    results = []
    g = REGIMES[gid]
    for seed in seeds:
        for arm in g.get("arms", list(ARMS)):
            kind = ARMS[arm]
            tag = f"{gid}_{arm}_s{seed}"
            cfg_path = OUT / "cfg" / f"{tag}.json"
            log = OUT / f"{tag}.jsonl"
            # 先删旧日志再跑：final_metrics 取的是"最后一行"，如果沿用上次的文件，
            # 本次进程中途崩掉时，汇总就会把**上一次**的末轮数字当成这次的结果
            # （张冠李戴，而且看起来完全正常——这是最危险的一类静默错误）。
            if log.exists():
                log.unlink()
            script = "run_full_finetune.py" if kind == "full" else "run_surgery_loop.py"
            print(f"\n=== {tag} ===", flush=True)
            proc = subprocess.run([PY, str(ROOT / "scripts" / script), "--config",
                                   str(cfg_path)], cwd=str(ROOT),
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            ok = proc.returncode == 0
            # 只回显最后两行（通常就是最终指标/保存信息）：跑 all 时是
            # 13 个场景 × 3 种子 × 2~4 臂，全量输出会把终端刷爆；完整输出仍在 jsonl 里。
            tail = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()][-2:]
            for ln in tail:
                print("   ", ln, flush=True)
            # 只留 tag 与 ok：这一步的职责是"跑"，判读交给 summary()，
            # 两处各算一套指标迟早会不一致。
            results.append({"tag": tag, "ok": ok})
    return results


def final_metrics(path: Path) -> dict | None:
    """从一条臂的 JSONL 取末轮指标；文件缺失或没有可用行时返回 None。

    为什么 `round` 与 `step` 混着取：手术臂按"轮"记账（round），全量微调臂按
    "步"记账（step），两种日志共用本函数。`ln.get("round", ln.get("step", -1))`
    的意思是"有 round 就用 round，否则用 step，都没有记 -1"，让两种格式都能排序。
    """
    if not path.exists():
        return None
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    cand = [ln for ln in lines if "metrics" in ln and (ln.get("round") is not None
                                                      or ln.get("step") is not None)]
    if not cand:
        return None
    fin = max(cand, key=lambda ln: ln.get("round", ln.get("step", -1)))
    return fin["metrics"]


def baseline_metrics(gid: str) -> dict | None:
    """从任一含 baseline 行的日志里取零样本基线（同一 ckpt/验证集，确定性）。

    所以"借用别的臂的基线"是安全的：基线只取决于 ckpt 与验证集，与臂、种子无关。
    顺带这也间接验证了确定性——各条日志里的基线本应完全相同。
    """
    for arm in ARMS:
        for seed in (0, 1, 2):
            p = OUT / f"{gid}_{arm}_s{seed}.jsonl"
            if not p.exists():
                continue
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if rec.get("event") == "baseline":
                    return rec["metrics"]
                # 兼容没有 baseline 事件、但记了 step=0 评测行的日志。
                if rec.get("step") == 0 and "metrics" in rec:
                    return rec["metrics"]
    return None


def summary() -> None:
    """把 results/regimes/*.jsonl 汇总成 summary.md（报告 5.4 场景网格的数字来源）。

    输出格式被 audit_report_tables.py **直接解析**，因此列序不能改：
    数据行必须是 `| 场景 | 臂 | n | MSE±sd | SSIM±sd |`，
    零样本基线单独一张 `| 场景 | 基线 MSE | 基线 SSIM |` 表。
    改动这里必须同步报告与审计脚本，否则"报告数字可审计"那项自检会红。
    """
    rows = []
    for gid, g in REGIMES.items():
        for arm in ARMS:
            vals = []
            # 扫描该场景该臂的全部种子文件（不再硬编码种子数）
            # 硬编码 3 会把后来补的第 4 个种子悄悄漏掉，而表上看不出来。
            for p in sorted(OUT.glob(f"{gid}_{arm}_s*.jsonl")):
                m = final_metrics(p)
                if m:
                    vals.append(m)
            # 该臂在此场景没有结果（未跑/全失败）：不往表里加空行，
            # 加了会让审计脚本以为"这里有数据"。
            if not vals:
                continue
            mses = [v["mse"] for v in vals]
            ssims = [v["ssim"] for v in vals]
            # n=1 时 statistics.stdev 会抛 StatisticsError（样本标准差要求 ≥2 个点）；
            # 后补单个种子是常见操作，所以必须返回 0 而不是崩掉整张表。
            std = (lambda v: st.stdev(v) if len(v) > 1 else 0.0)
            # 行名用场景的**中文 label**：summary.md 是给人读的，报告正文也照抄
            # 这个 label（审计脚本再从行首解析出 G1/H2 这类 id）。
            rows.append({"regime": g["label"], "arm": arm, "n": len(vals),
                         "mse": st.mean(mses), "mse_sd": std(mses),
                         "ssim": st.mean(ssims), "ssim_sd": std(ssims)})
    if not rows:
        print("暂无结果")
        return
    print(f"\n{'场景':<14}{'臂':<8}{'n':<4}{'MSE':<20}{'SSIM':<16}")
    out = ["# 场景网格汇总（预注册）", ""]
    base_rows = []
    for gid, g in REGIMES.items():
        b = baseline_metrics(gid)
        if b:
            base_rows.append(f"| {g['label']} | {b['mse']:.6f} | {b['ssim']:.4f} |")
    if base_rows:
        # 零样本基线单独成节：同一 ckpt + 同一验证集下它是常量，
        # 混进"各臂结果"会让人误以为它是某一个臂的成绩。
        out += ["## 各场景零样本基线（适配前）", "",
                "| 场景 | 基线 MSE | 基线 SSIM |", "|:---:|:---:|:---:|"] + base_rows + [""]
    out += ["## 各臂结果", "",
            "| 场景 | 臂 | n | MSE | SSIM |", "|:---:|:---:|:---:|:---:|:---:|"]
    for r in rows:
        print(f"{r['regime']:<14}{r['arm']:<8}{r['n']:<4}"
              f"{r['mse']:.6f}±{r['mse_sd']:.6f}    {r['ssim']:.4f}±{r['ssim_sd']:.4f}")
        out.append(f"| {r['regime']} | {r['arm']} | {r['n']} | "
                   f"{r['mse']:.6f}±{r['mse_sd']:.6f} | {r['ssim']:.4f}±{r['ssim_sd']:.4f} |")
    # 每个场景里"手术是否赢过 B1"
    out += ["", "## 手术是否赢过全量微调（按 MSE 均值）", ""]
    for gid, g in REGIMES.items():
        sub = [r for r in rows if r["regime"] == g["label"]]
        b1 = next((r for r in sub if r["arm"] == "B1"), None)
        # 该场景没有 B1 结果（比如只跑了 C 组的某几格）就没有比较基准，跳过。
        if not b1:
            continue
        # 严格小于才算赢（浮点相等不算），避免"打平"被写成"胜出"。
        winners = [r["arm"] for r in sub if r["arm"] != "B1" and r["mse"] < b1["mse"]]
        out.append(f"- {g['label']}：B1 = {b1['mse']:.6f}；更优的手术臂："
                   f"{'、'.join(winners) if winners else '无'}")
    (OUT / "summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    # 每个场景一段判定句：报告 5.4 的结论就抄这里，避免手写时把"谁赢"记反。
    print(f"\n已写入 {OUT / 'summary.md'}")


def main() -> None:
    """子命令分发：--build / --run / --summary 可叠加，也可单独用。"""
    ap = argparse.ArgumentParser(description="预注册场景网格")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--run", default=None, help="场景 id，如 G1；all 表示全部")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.build:
        paths = build_configs()
        print(f"生成 {len(paths)} 份配置 -> {OUT / 'cfg'}")
    if args.run:
        # 先补齐配置再跑：--seeds 5 这种"事后补种子"的用法下，cfg 里可能还没有
        # 第 5 个种子的文件，直接跑会 FileNotFoundError。
        build_configs(tuple(args.seeds))  # 按需补齐种子配置
        # 默认只跑一个场景（长预算场景一次就要十几分钟）；all 才全跑。
        gids = list(REGIMES) if args.run == "all" else [args.run]
        for gid in gids:
            run_regime(gid, args.seeds)
    # 跑完自动汇总：否则每次都要手动第二步，很容易读到上一次的 summary.md。
    if args.summary or args.run:
        summary()


if __name__ == "__main__":
    main()
