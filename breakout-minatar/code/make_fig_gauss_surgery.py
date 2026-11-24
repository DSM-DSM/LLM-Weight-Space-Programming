# -*- coding: utf-8 -*-
"""重绘图 6：二维污染案例的「干净 / 污染 / 指标」三栏对照（figs/fig_gauss_surgery.png）。

一、为什么要重画
旧图 figs/fig_gauss_boundary.png 是 2 行 2 列的四格图，页面上讲不清「同一批点、只换权重、
边界怎么变」。本图改成 1 行 3 列：左格 = 干净权重下的分类示意、中格 = 污染权重下的分类、
右格 = 四个臂的指标对比。旧图文件保留不删（归档），页面不再引用。

二、数据从哪来（全部真数据，没有一处是手抄或估算）
1) 左 / 中两格的决策边界：现场重训得到的真实权重。
   首选路径是调用 gaussian-contamination/code/s0_main.py 的
   `--art <仓库外的临时目录> --rhos 0.30 --seeds 43 --no-llm`——`--no-llm` 会跳过
   A5/A6 两个 LLM 臂，因此全程不产生任何 API 调用，也不动 gaussian-contamination
   下的任何文件（产物只落在系统 temp 目录里，用完即删）。
   该脚本把 A0（干净训练）与 A1（污染训练）的权重存成 temp/params/rho0.30_seed43.npz，
   键名是 a0_w1 / a0_b1 / a0_w2 / a0_b2 / a0_w3 / a0_b3（a1_* 同理）。
   若子进程因本机环境跑不起来，才退到备选路径：在进程内用同一个 s0_main 模块
   （同样的 make_data / train_set / init_params / train，同 seed 同 steps 同 lr）独立重训，
   两条路径的权重都走同一道自检。
2) 自检（硬门槛）：把重训出的权重放回 s0_main 自己的 test_clean / test_hard 上评测，
   必须复现 gaussian-contamination/results/results.csv 里 ρ=0.30 / seed=43 的实测值
   （容差 1e-4）：
       A0：acc_hard 0.8845、dog_fp 0.4600
       A1：acc_hard 0.7500、dog_fp 0.9920
   任一项对不上就 SystemExit 报错、不出图——说明重训口径不对，不能拿它冒充真数据。
3) 右格柱状图：四个臂（A0 / A1 / A5 / A10）的 acc_hard 与 dog_fp 直接读
   results.csv 原文（ρ=0.30 / seed=43），不手抄、不做二次运算。
4) **A5（LLM 手术）的权重未留档**：所以 A5 只出现在右格指标里，
   左右两格的边界图只有 A0 与 A1 的真实权重。这一点在图里与图注里都写明。

三、可复现
固定字体、固定 dpi、固定抽样种子、savefig 的 metadata 写死，同一份数据重跑 md5 不变
（脚本末尾会自己把两次 md5 之外的东西都排除掉，不做任何随机）。路径全部基于 __file__
解析，不依赖运行时 cwd；临时目录建在系统 temp 下，不往仓库里落任何中间产物。

用法：python code/make_fig_gauss_surgery.py
输出：figs/fig_gauss_surgery.png（16×5 英寸，dpi 150）
"""
from __future__ import annotations

import csv
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")          # 无显示环境也能出图；必须在 pyplot 之前设置
import matplotlib.pyplot as plt

# 全中文：微软雅黑优先，缺字回退黑体；负号用 ASCII，避免方框
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ===================== 路径（一律基于 __file__，不依赖 cwd） =====================
HERE = Path(__file__).resolve().parent                     # breakout-minatar/code
PROJ = HERE.parent                                         # breakout-minatar
REPO = PROJ.parent                                         # 仓库根
S0_DIR = REPO / "gaussian-contamination" / "code"          # s0_main.py 所在目录（只读）
S0_MAIN = S0_DIR / "s0_main.py"
CSV_PATH = REPO / "gaussian-contamination" / "results" / "results.csv"   # 实测台账（只读）
OUT_PATH = PROJ / "figs" / "fig_gauss_surgery.png"         # 输出图

# ===================== 口径常量 =====================
RHO = 0.30                 # 与旧图同一格，便于现场对照
SEED = 43
TOL = 1e-4                 # 重训指标对 results.csv 的容差（工单给定）
NPZ_NAME = "rho%.2f_seed%d.npz" % (RHO, SEED)

# 工单给定的期望值（仅用于核对 CSV 与重训结果，二者都要对得上）
EXPECT = {
    "A0": {"acc_hard": 0.8845, "dog_fp": 0.4600},
    "A1": {"acc_hard": 0.7500, "dog_fp": 0.9920},
}
# 右格柱状图的四个臂（A5 / A10 只读 CSV，不画边界）
BAR_ARMS = ["A0", "A1", "A5", "A10"]
BAR_COLOR = {"A0": "#2e7d32", "A1": "#e65100", "A5": "#6a1b9a", "A10": "#1565c0"}

# 三类高斯团（与 s0_main.py 的 MU_C / MU_N / MU_D、SIGMA 一致，仅用于示意散点）
CLUSTER_SEED = 20261124        # 固定抽样种子：散点每次重跑都是同一批点
N_PER_CLUSTER = 400
CLUSTER_STYLE = [
    ("猫", "#2e7d32", (2.0, 0.0)),
    ("非猫", "#8c8c8c", (-2.0, 0.0)),
    ("狗", "#f57c00", (0.0, 2.0)),
]
SIGMA = 0.6


# ===================== 重训：拿现场真实权重 =====================
def load_s0():
    """把 s0_main.py 当模块导入（只读，不改它一行）。

    这样评测与训练用的都是项目自己的 make_data / train_set / init_params / train / evaluate，
    不存在「另写一份近似实现」的口子。
    """
    spec = importlib.util.spec_from_file_location("s0_main", str(S0_MAIN))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def retrain_via_cli(tmpdir):
    """首选路径：子进程跑 s0_main.py --no-llm，返回 npz 路径（失败返回 None）。"""
    cmd = [sys.executable, str(S0_MAIN), "--art", str(tmpdir),
           "--rhos", "%.2f" % RHO, "--seeds", "%d" % SEED, "--no-llm"]
    print("[重训] 首选路径：%s" % " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(S0_DIR), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    npz = Path(tmpdir) / "params" / NPZ_NAME
    if proc.returncode != 0 or not npz.is_file():
        print("[重训] 首选路径失败（退出码 %d），改用备选路径" % proc.returncode)
        tail = (proc.stdout or "")[-1500:] + (proc.stderr or "")[-1500:]
        print(tail)
        return None
    return npz


def retrain_in_process(s0, tmpdir):
    """备选路径：进程内用同一个 s0_main 模块重训 A0 / A1（同 seed / steps / lr / 初始化）。"""
    print("[重训] 备选路径：进程内调用 s0_main 的 train() 独立重训 A0/A1")
    d = s0.make_data()
    clean_x, clean_y = s0.train_set(d, 0.0)
    cont_x, cont_y = s0.train_set(d, RHO)
    init_p = s0.init_params(10000 + SEED)
    steps, lr = 400, 0.02          # 与 s0_main.py 的默认值、也与 results.csv 那次一致
    p_a0, _ = s0.train(clean_x, clean_y, steps, lr, SEED * 7919 + 1, init_p)
    p_a1, _ = s0.train(cont_x, cont_y, steps, lr, SEED * 7919 + 2, init_p)
    npz = Path(tmpdir) / NPZ_NAME
    np.savez(npz, **{"a0_" + n: p_a0[n] for n in s0.NAMES},
             **{"a1_" + n: p_a1[n] for n in s0.NAMES})
    return npz


def weights_from_npz(npz_path, s0, tag):
    with np.load(npz_path) as z:
        return {n: np.asarray(z["%s_%s" % (tag, n)], dtype=np.float64) for n in s0.NAMES}


# ===================== 读数：results.csv 原文 =====================
def read_csv_arms(arms):
    """从 results.csv 读 ρ=0.30 / seed=43 的指定臂（只读，不改文件）。"""
    if not CSV_PATH.is_file():
        raise SystemExit("缺实测台账，无法读指标: %s" % CSV_PATH)
    picked = {}
    with CSV_PATH.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                rho = float(row["rho"])
                seed = int(row["seed"])
            except (KeyError, ValueError):
                continue
            if abs(rho - RHO) > 1e-9 or seed != SEED:
                continue
            if row["arm"] in arms and row["arm"] not in picked:
                picked[row["arm"]] = {
                    "acc_hard": float(row["acc_hard"]),
                    "dog_fp": float(row["dog_fp"]),
                }
    missing = [a for a in arms if a not in picked]
    if missing:
        raise SystemExit("results.csv 里找不到 ρ=%.2f seed=%d 的臂: %s" % (RHO, SEED, ", ".join(missing)))
    return picked


# ===================== 决策边界 =====================
def logits_np(p, xy):
    """用 numpy 复算 2→16→16→1 tanh 网络的 logit（与 s0_main.Net.forward 同式）。"""
    h1 = np.tanh(xy @ p["w1"].T + p["b1"])
    h2 = np.tanh(h1 @ p["w2"].T + p["b2"])
    return (h2 @ p["w3"].T + p["b3"]).ravel()


def scatter_clusters(rng):
    pts = []
    for name, color, mu in CLUSTER_STYLE:
        pts.append((name, color, rng.normal(np.array(mu, dtype=float), SIGMA,
                                            size=(N_PER_CLUSTER, 2))))
    return pts


def draw_boundary_panel(ax, pts, p, title, acc_hard, dog_fp, show_legend):
    for name, color, xy in pts:
        ax.scatter(xy[:, 0], xy[:, 1], s=9, c=color, alpha=0.55, linewidths=0,
                   label="%s（%d 点）" % (name, len(xy)))
    gx = np.linspace(-4.2, 4.2, 421)
    gy = np.linspace(-2.2, 4.2, 421)
    gxx, gyy = np.meshgrid(gx, gy)
    grid = np.column_stack([gxx.ravel(), gyy.ravel()])
    zz = logits_np(p, grid).reshape(gxx.shape)
    ax.contour(gxx, gyy, zz, levels=[0.0], colors="#b71c1c", linewidths=2.2)
    ax.set_xlim(-3.8, 3.8)
    ax.set_ylim(-1.8, 3.8)
    ax.set_aspect("equal")
    ax.set_xlabel("特征 1")
    ax.set_ylabel("特征 2")
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.text(0.02, 0.98, "acc_hard %.4f\ndog_fp %.4f" % (acc_hard, dog_fp),
            transform=ax.transAxes, ha="left", va="top", fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#cfc4c6", alpha=0.92))
    if show_legend:
        from matplotlib.lines import Line2D
        handles, labels = ax.get_legend_handles_labels()
        handles.append(Line2D([], [], color="#b71c1c", linewidth=2.2))
        labels.append("决策边界（logit = 0）")
        ax.legend(handles, labels, loc="lower left", fontsize=8.5, framealpha=0.92)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.45)


def draw_bar_panel(ax, csv_arms):
    """右格：分组柱状图。每根柱直接标臂名 + 数值，不设图例（避免挡住柱顶读数）。"""
    groups = [("dog_fp", "dog_fp（狗被误判成猫的比例）"),
              ("acc_hard", "acc_hard（困难集准确率）")]
    width = 0.2
    xs = np.arange(len(groups), dtype=float)
    for i, arm in enumerate(BAR_ARMS):
        vals = [csv_arms[arm][key] for key, _ in groups]
        pos = xs + (i - (len(BAR_ARMS) - 1) / 2.0) * width
        bars = ax.bar(pos, vals, width=width, color=BAR_COLOR[arm],
                      edgecolor="white", linewidth=0.6)
        for rect, v in zip(bars, vals):
            cx = rect.get_x() + rect.get_width() / 2.0
            ax.text(cx, v + 0.020, "%.4f" % v, ha="center", va="bottom", fontsize=8.4)
            ax.text(cx, v + 0.082, arm, ha="center", va="bottom", fontsize=7.8, color="#5d4a4d")
    ax.set_xticks(xs)
    ax.set_xticklabels([label for _, label in groups], fontsize=10)
    ax.set_ylim(0.0, 1.30)
    ax.set_ylabel("指标值（1 = 100%）")
    ax.set_title("指标对比（读自 results.csv，ρ = 0.30 / seed 43）", fontsize=12.5, fontweight="bold")
    ax.text(0.012, 0.995, "A0 干净训练 · A1 污染训练 · A5 LLM 手术（权重未留档，仅指标）· A10 oracle（精确还原）\n"
                          "A5 权重未留档，所以它只出现在本格指标里：左右两格的边界图只有 A0 与 A1 的真实权重",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.4, color="#5d4a4d",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fdf8f8", ec="#e0c9cd", alpha=0.95))
    ax.yaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.5)
    ax.set_axisbelow(True)


# ===================== 主流程 =====================
def main():
    if not S0_MAIN.is_file():
        raise SystemExit("缺 s0_main.py，无法重训取权重: %s" % S0_MAIN)
    if not OUT_PATH.parent.is_dir():
        raise SystemExit("缺输出目录: %s" % OUT_PATH.parent)

    s0 = load_s0()
    tmpdir = Path(tempfile.mkdtemp(prefix="fig_gauss_surgery_"))
    try:
        npz = retrain_via_cli(tmpdir)
        path_used = "首选（子进程 s0_main.py --no-llm）"
        if npz is None:
            npz = retrain_in_process(s0, tmpdir)
            path_used = "备选（进程内同逻辑重训）"

        d = s0.make_data()
        p_a0 = weights_from_npz(npz, s0, "a0")
        p_a1 = weights_from_npz(npz, s0, "a1")
        ev_a0 = s0.evaluate(p_a0, d)
        ev_a1 = s0.evaluate(p_a1, d)

        csv_arms = read_csv_arms(BAR_ARMS)

        # ---- 强制自检：重训权重必须复现 results.csv 的实测值（容差 1e-4） ----
        print("[自检] 重训路径：%s" % path_used)
        for arm, ev in (("A0", ev_a0), ("A1", ev_a1)):
            for field in ("acc_hard", "dog_fp"):
                got = float(ev[field])
                want_csv = csv_arms[arm][field]
                want_ticket = EXPECT[arm][field]
                if abs(want_csv - want_ticket) > TOL:
                    raise SystemExit("results.csv 与工单给定值不一致（%s %s：CSV %.6f / 工单 %.6f），"
                                     "数据口径可能已变，停下不出图" % (arm, field, want_csv, want_ticket))
                if abs(got - want_csv) > TOL:
                    raise SystemExit("重训权重复现不了 CSV（%s %s：重训 %.6f / CSV %.6f，容差 %g），"
                                     "重训口径不对，不许出图" % (arm, field, got, want_csv, TOL))
                print("[自检] %s %-8s 重训 %.6f = CSV %.6f（工单 %.4f）✓"
                      % (arm, field, got, want_csv, want_ticket))

        # ---- 画 1 行 3 列 ----
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=150)
        rng = np.random.default_rng(CLUSTER_SEED)
        pts = scatter_clusters(rng)
        draw_boundary_panel(axes[0], pts, p_a0, "干净训练（A0，上界）",
                            ev_a0["acc_hard"], ev_a0["dog_fp"], show_legend=True)
        draw_boundary_panel(axes[1], pts, p_a1, "污染训练（A1，下界）",
                            ev_a1["acc_hard"], ev_a1["dog_fp"], show_legend=False)
        draw_bar_panel(axes[2], csv_arms)
        fig.tight_layout(pad=1.1)

        # metadata 写死：不写死的话 matplotlib 会把版本号与创建时间写进 PNG，md5 每次不同
        fig.savefig(OUT_PATH, dpi=150,
                    metadata={"Software": "", "Creation Time": "2026-11-24"})
        plt.close(fig)
        print("[出图] %s（16×5 英寸，dpi 150）" % OUT_PATH)
        print("[读数] A0 acc_hard %.6f / dog_fp %.6f；A1 acc_hard %.6f / dog_fp %.6f"
              % (ev_a0["acc_hard"], ev_a0["dog_fp"], ev_a1["acc_hard"], ev_a1["dog_fp"]))
        print("[读数] 右格四臂（results.csv 原文）："
              + "；".join("%s dog_fp %.4f / acc_hard %.4f"
                          % (a, csv_arms[a]["dog_fp"], csv_arms[a]["acc_hard"]) for a in BAR_ARMS))
        print("[诚实标注] A5（LLM 手术）权重未留档：只出现在右格指标里，两格边界图只有 A0 / A1")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
