"""场景网格出图：噪声-性能交叉点曲线 + 各场景对照条形图。

数据来源：results/regimes/*.jsonl（run_regimes.py 的产物）；本脚本只读数据、
只写两张 PNG，不产生任何新结果。

两张图各自只回答一句话
----------------------
- `crossover.png`：**B1 与 Ours 的交叉点在哪**。横轴噪声强度、纵轴验证 MSE，
  一条陡升一条基本平，交点 σ≈0.18–0.20 就是报告里"干净场景全量微调赢、
  强噪声场景受限编辑赢"这个条件性结论的量化依据；
- `regimes_bar.png`：**典型场景的三方对照**（零样本 / 全量微调 / 受限编辑），
  把"干净场景 B1 明显最优"与"强噪声场景 Ours 更稳"并排放，读者才能看出
  结论是有条件的，而不是"我们的方法全面更好"。

两条工程约定（都是踩过的坑）
----------------------------
1. `matplotlib.use("Agg")`：计划任务/服务器上没有显示环境，Agg 后端不弹窗、
   不需要 X server，出图直接落盘；
2. 显式设置中文字体：matplotlib 默认字体没有 CJK 字形，中文标题会变成一排
   方块（本项目出现过，图直接不能进报告）。

用法：
    python scripts/report/make_regime_figures.py --out report/figs
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import matplotlib
# 必须在 pyplot 之前定后端：pyplot 一旦被导入，后端就固定下来了。
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# 中文字体（否则标题/图例变方块）
# 按"Windows 自带 → 通用兜底"排列：微软雅黑/黑体优先，最后放 DejaVu Sans，
# 保证换一台没有中文字体的机器时只是警告，而不会直接崩掉。
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
# 负号默认用 Unicode 减号，缺字形时会变方块；关掉后改用 ASCII 减号。
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "results" / "regimes"

# 交叉点扫描：场景 id -> σ
# 为什么把 H2 放进这条 σ 轴：C 系列没有 σ=0.25 的一格，而 H2 恰好是
# (n=16, 预算 1200, σ=0.25)，与 C 系列完全同条件、只差 σ，所以可以直接并进
# 同一条曲线，不必为这一个点多跑一整组。
SIGMAS = {"C10": 0.10, "C15": 0.15, "C20": 0.20, "H2": 0.25, "C30": 0.30, "C35": 0.35}


def _finals(gid: str, arm: str) -> list[dict]:
    """取某场景某臂全部种子的**末轮指标**列表（顺序按文件名的种子号）。

    末轮取 max(round 或 step)：手术臂按轮记账、全量微调臂按步记账。
    未跑或全失败的场景没有文件，glob 自然返回空 → 调用方据此跳过该点。
    """
    out = []
    for p in sorted(REG.glob(f"{gid}_{arm}_s*.jsonl")):
        lines = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        cand = [ln for ln in lines if "metrics" in ln and (ln.get("round") is not None
                                                          or ln.get("step") is not None)]
        if cand:
            out.append(max(cand, key=lambda ln: ln.get("round", ln.get("step", -1)))["metrics"])
    return out


def crossover(out_dir: Path) -> str | None:
    """画噪声-性能交叉曲线；没有足够数据时返回 None（不产图，也不报错）。

    误差棒是**种子间的标准差**（n≤3）：只表示波动幅度，不做置信区间——
    样本这么少，画区间会给人虚假的精确感。
    """
    xs, b1, b1e, ou, oue = [], [], [], [], []
    # 按 σ 升序（而不是按字典顺序）：曲线必须按横轴单调排，C10/C15/C20/H2…
    # 这种字面顺序在 0.25 处会跳到 H2 上，看着像数据错乱。
    for gid, sig in sorted(SIGMAS.items(), key=lambda kv: kv[1]):
        m1 = _finals(gid, "B1")
        m2 = _finals(gid, "Ours")
        # 两条臂都跑完才画这个点：只有一条臂时跳过，而不是用 0 或 nan 补——
        # 补齐会让曲线出现"掉到地上"的假象。
        if not m1 or not m2:
            continue
        xs.append(sig)
        v1 = [m["mse"] for m in m1]
        v2 = [m["mse"] for m in m2]
        b1.append(st.mean(v1)); b1e.append(st.stdev(v1) if len(v1) > 1 else 0)
        ou.append(st.mean(v2)); oue.append(st.stdev(v2) if len(v2) > 1 else 0)
    if not xs:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    # 图例写中文"全量微调/受限编辑"，与报告正文的措辞一致：读者不用在两套命名
    # （B1/Ours vs 全量微调/受限编辑）之间做映射。
    ax.errorbar(xs, b1, yerr=b1e, marker="o", capsize=3, label="B1 全量微调")
    ax.errorbar(xs, ou, yerr=oue, marker="s", capsize=3, label="Ours 受限编辑")
    # 灰色带标的是报告里给出的交点区间 σ∈[0.17,0.21]：它不是拟合结果，而是
    # "相邻两点连线求交"后取整、再上下留一点缓冲得到的可读区间。
    ax.axvspan(0.17, 0.21, color="grey", alpha=0.18)
    # y 取 max(b1)*0.98：贴着图的顶部但不越界。这是经验值——数据量级变了以后
    # 标签可能压到曲线上，届时需要手调。
    ax.annotate("交点 σ≈0.18–0.20", xy=(0.19, max(b1) * 0.98), fontsize=9, ha="center")
    ax.set_xlabel("目标噪声强度 σ")
    ax.set_ylabel("验证 MSE（越低越好）")
    ax.set_title("噪声强度 vs 适应方式：全量微调线性恶化，受限编辑平坦")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = out_dir / "crossover.png"
    # dpi=170：报告按 A4 双栏排版，170 已足够清晰且文件不会太大（>300 会让 PDF 膨胀）。
    fig.savefig(p, dpi=170)
    # 关掉 figure 释放内存：main() 里会连续画两张，不关在批量出图时会堆积。
    plt.close(fig)
    return str(p)


def regime_bars(out_dir: Path) -> str | None:
    """干净场景 vs 强噪声场景的对照条形图。

    刻意挑"两干净 + 两带噪"：只有把"干净场景 B1 最优"与"强噪声 Ours 更稳"
    并排放在同一张图里，结论的**条件性**才是看得见的（否则容易被读成
    "某个方法全面更好"）。
    """
    cases = [("G3 大模型\n(干净)", "G3"), ("G1 稀缺带噪\nσ=0.10", "G1"),
             ("H2 强噪声\nσ=0.25", "H2"), ("H3 大模型强噪声\nσ=0.40", "H3")]
    labels, b1v, ouv, b0v = [], [], [], []
    for label, gid in cases:
        m1 = _finals(gid, "B1")
        m2 = _finals(gid, "Ours")
        if not m1 or not m2:
            continue
        # 两行中文标签：单行在 4 组中文下会互相挤压。
        labels.append(label)
        b1v.append(st.mean(m["mse"] for m in m1))
        ouv.append(st.mean(m["mse"] for m in m2))
        # 零样本基线取任意一条日志的 baseline
        # 零样本基线只取决于 ckpt 与验证集，与臂、种子无关，所以取哪个文件的都一样。
        # 注意这里只认 event=="baseline"（不回退到 step==0 的评测行），
        # 与 run_regimes.baseline_metrics 的回退顺序不同——两处别混用。
        base = None
        for p in sorted(REG.glob(f"{gid}_*.jsonl")):
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if rec.get("event") == "baseline":
                    base = rec["metrics"]["mse"]
                    break
            # 内层 break 只退出当前文件；拿到第一个基线就停（各日志的基线相同，
            # 没必要把该场景所有文件都扫一遍）。
            if base:
                break
        # 没有基线时柱高 NaN：matplotlib 会画成"空位"，比画 0 更诚实
        # （0 会被误读成"完美预测"）。
        b0v.append(base if base is not None else float("nan"))
    if not labels:
        return None
    # 延迟导入 numpy：只有画这张柱状图才需要（交叉曲线用的是纯 Python 列表）。
    import numpy as np
    x = np.arange(len(labels))
    # 三根柱并排：w=0.26 留一点缝，到 0.33 就贴在一起看不出分界了。
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.bar(x - w, b0v, w, label="B0 零样本")
    ax.bar(x, b1v, w, label="B1 全量微调")
    ax.bar(x + w, ouv, w, label="Ours 受限编辑")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("验证 MSE（越低越好）")
    ax.set_title("干净场景全量微调最优；强噪声场景受限编辑更稳")
    ax.legend(fontsize=9)
    # 只开 y 方向网格：柱状图看的是高度差，横线辅助读值，竖线只会添乱。
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = out_dir / "regimes_bar.png"
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return str(p)


def main() -> None:
    """建输出目录 → 画两张图 → 打印实际产出的文件路径。"""
    ap = argparse.ArgumentParser(description="场景网格出图")
    ap.add_argument("--out", default="report/figs")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    made = {"crossover": crossover(out), "regimes_bar": regime_bars(out)}
    # 过滤掉 None（缺数据的图不产文件），只打印真正落盘的路径：
    # 有路径输出就说明图真的写出来了，便于复现脚本/CI 里直接断言。
    print(json.dumps({k: v for k, v in made.items() if v}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
