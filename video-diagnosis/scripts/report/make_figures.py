"""生成报告/幻灯片用的图：术前-术后-真值对比帧、预算-效果曲线。

用法：
    python scripts/report/make_figures.py --baseline checkpoints/movingmnist_seed0/best.pt \
        --surgery results/exp1/best_surgery_deepseek.pt --data data/sprite/sprite_val.npz \
        --out report/figs

两类图各自回答一个问题
----------------------
1. 定性对比（qualitative_figs）：同一段输入，真值 / 术前 / 术后 / 域B直训各续写出什么。
   这是"手术确实改变了下游生成质量"最直观的证据，数字指标读不出画面是否塌掉；
2. 预算-效果曲线（curves）：横轴训练步数、纵轴验证指标，用来读"多少步之后收益饱和"，
   也用于解释 B1 的预算选择为什么是那个值。

设计取舍
--------
- 图里不写任何聚合计算：曲线直接画 JSONL 里的原始点，均值/标准差一律交给
  aggregate.py，避免同一份数字在两套代码里各算一遍然后对不上；
- 只有真值和预测两类内容，没有坐标轴修饰（像素序列本来就该看像素），
  所以不需要 matplotlib 也能出定性图——matplotlib 缺失只会少曲线，不影响主流程。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# 把仓库根塞进 sys.path：允许从任意 cwd 调用本脚本（报告流水线常在别处起进程），
# 这样 import neurosurg 不依赖 PYTHONPATH 是否被正确设置
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neurosurg.models import MiniSimVP  # noqa: E402
from neurosurg.train import load_sprite_npz  # noqa: E402


def _font(size: int):
    """优先用系统中文字体（PIL 默认字体不含 CJK，标签会变方块）。

    图里要写"零样本(术前)""真值"这类中文行名，所以字体不是可选项。
    逐个候选 try/except 而不是先探测文件是否存在：不同 Windows 版本的字体集合不同，
    直接尝试加载、失败（OSError）就换下一个最省事；全失败则退回 Pillow 内置位图字体，
    图会变难看，但不会因为缺字体而整条出图流程崩掉。
    """
    for name in ("msyh.ttc", "msyhl.ttc", "simhei.ttf", "simsun.ttc"):
        try:
            return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _grid(rows: list[tuple[str, torch.Tensor]], upscale: int, labels_w: int = 90) -> Image.Image:
    """rows: (行名, (T,64,64))；拼成带行标签的网格图。

    版式：左侧 labels_w 像素是行名栏，右边依次贴 T 个时间步。
    行名栏宽度写死 90 是因为行名是固定的几个中文串（"零样本(术前)"最长），
    量字宽反而更费事；upscale 只放大像素块，行高额外的 18px 留给"帧 1..T"提示行。
    """
    # 列数取第一行的帧数：本脚本所有行都对齐到 8 帧（真值切 [:8]、predict 输出 8 帧），
    # 因此量第一行就能确定画布宽度，不必逐行检查
    n = rows[0][1].shape[0]
    tile = 64 * upscale
    # 画布在循环前一次开好：逐帧 paste 到同一张图上，比拼多张再合并更省内存
    img = Image.new("RGB", (labels_w + n * tile, len(rows) * (tile + 18)), (12, 12, 12))
    d = ImageDraw.Draw(img)
    for r, (name, seq) in enumerate(rows):
        # 每行的 y 偏移：行高 = 图块高 + 18px（下面那行"帧 1..T"提示占掉的空隙）
        y0 = r * (tile + 18)
        # 行名竖直居中在图像块里（tile//2），避免眼睛要来回找行
        d.text((4, y0 + tile // 2), name, fill=(235, 235, 235), font=_font(13))
        for t in range(n):
            # 同样的 clamp + uint8：像素图放大必须用 NEAREST，插值会糊出灰色过渡带
            arr = (seq[t].clamp(0, 1).numpy() * 255).astype(np.uint8)
            im = Image.fromarray(arr).resize((tile, tile), Image.NEAREST).convert("RGB")
            img.paste(im, (labels_w + t * tile, y0))
        # 行尾提示：读者据此确认"从左到右就是 t=1..8"，不用去数格子
        d.text((labels_w + 4, y0 + tile + 2), f"帧 1..{n}", fill=(150, 150, 150), font=_font(11))
    return img


@torch.no_grad()
def predict(model: MiniSimVP, x: torch.Tensor) -> torch.Tensor:
    """单样本前向：输入 (4,64,64)，返回 (8,64,64) 的设备无关预测。

    unsqueeze(0) 是补 batch 维（模型要 (B,4,64,64)），[0] 再把它去掉；
    .cpu() 是因为后面要交给 PIL，而 PIL 不接受 CUDA 张量。
    no_grad 不只是省显存：它同时保证"同一样本、同一权重，画出来的图每次都一样"。
    """
    model.eval()
    return model(x.unsqueeze(0))[0].cpu()


def qualitative_figs(baseline_ckpt: str, surgery_ckpt: str | None, data_path: str,
                     out_dir: Path, upscale: int = 3, k: int = 3,
                     reference_ckpt: str | None = None) -> list[str]:
    """出定性对比图：每个样本一张 PNG，行 = 真值 / 术前 / 术后 / 参考臂。

    行数是可变的：baseline 必给，surgery 与 reference 只有在文件确实存在时才加行。
    这比"缺模型就报错"更适合报告阶段——先出术前对比，等手术 checkpoint 到位再补一行，
    不会因为少一个文件就一张图都出不来。

    返回生成的 PNG 路径列表，供 main() 打成 JSON 输出。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    # 统一口径的载入函数：x=(N,4,64,64)、y=(N,8,64,64)，float32 且已归一化到 [0,1]，
    # 与训练时完全一致，所以画出来的画面与训练/评测里看到的是同一份数据
    x, y = load_sprite_npz(data_path)

    def load(path: str):
        """按权重反推结构再装载：ckpt 只存 state_dict，不存结构超参。"""
        ck = torch.load(path, map_location="cpu", weights_only=False)
        # from_state_dict 只造结构、不装权重，必须紧接着 load_state_dict；
        # 这样"结构以权重为准"，不会出现配置里的 base/帧数与 ckpt 不符的加载错误
        m = MiniSimVP.from_state_dict(ck["model_state"])
        m.load_state_dict(ck["model_state"])
        return m

    # 第一行永远是术前模型：没有它，读者无法判断术后的变化是"变好"还是"仅仅变了"
    models = [("零样本(术前)", load(baseline_ckpt))]
    if surgery_ckpt and Path(surgery_ckpt).exists():
        models.append(("术后(手术)", load(surgery_ckpt)))
    if reference_ckpt and Path(reference_ckpt).exists():
        # 参考臂 = 直接在域B上训练（不是迁移过来的），用来看"迁移离它的上界还有多远"
        models.append(("域B直训(参考)", load(reference_ckpt)))
    paths = []
    # 只画前 k 个样本：定性图的价值在"典型",样本多了读者反而不看，
    # 也避免一次出几十张 PNG 把报告目录塞满
    for i in range(min(k, len(x))):
        # 真值放第一行：读者先看到"应该是这样"，再看下面各臂"续成了什么"
        # （y[i] 本身已是 8 帧，[:8] 只是把这个"行必须 8 帧"的约定写显式，与 predict 输出对齐）
        rows = [("真值", y[i][:8])] + [(name, predict(m, x[i])) for name, m in models]
        img = _grid(rows, upscale)
        p = out_dir / f"qual_{i + 1}.png"
        img.save(p)
        paths.append(str(p))
    return paths


def curves(results_dir: Path, out_dir: Path) -> list[str]:
    """绘制 B1 预算-效果曲线（只用 JSONL 原始点，画成朴素折线图）。

    每个 jsonl 出一张图（左 MSE、右 SSIM），不做跨种子平均：
    平均会掩盖"某个种子早停/发散"这类信息，而跨文件的聚合本来就有 aggregate.py 负责。
    上面的 docstring 说明里点明了"B1"：只有 B1 的日志按 step 记录，
    手术闭环日志按 round 记录、没有 step 字段，会被下面的过滤条件整体跳过。
    """
    # matplotlib 是可选依赖：训练环境不一定装，报告环境才装。
    # 写成 try/except 而不是硬 import，保证"没装 matplotlib 也能出定性图"
    try:
        import matplotlib
        # use("Agg") 必须在 import pyplot 之前：服务器/CI 上没有显示后端，
        # 用交互后端会在 savefig 时卡住或报错
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # 没装 matplotlib 就跳过，不影响主流程
        print(f"[curves] 跳过（matplotlib 不可用：{exc}）")
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in sorted(results_dir.glob("*.jsonl")):
        lines = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        # 只取带 step 且带 metrics 的行：这就是 B1 的"预算-效果"原始数据点，
        # 不做插值、不做平滑，图上看到的每个点都对应日志里真实写过的一行
        pts = [(ln["step"], ln["metrics"]) for ln in lines if ln.get("step") is not None and "metrics" in ln]
        if len(pts) < 2:
            # 一个点画不出趋势（也画不出折线），直接跳过这份日志
            continue
        steps = [s for s, _ in pts]
        # 两个子图而不是双 y 轴：MSE 与 SSIM 量纲和方向都不同，
        # 硬塞进一张图很容易被误读成"两条线相交就代表某个事件"
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        ax[0].plot(steps, [m["mse"] for _, m in pts], marker="o")
        ax[0].set_title("val MSE vs steps")
        ax[0].set_xlabel("steps")
        ax[1].plot(steps, [m["ssim"] for _, m in pts], marker="s", color="tab:orange")
        ax[1].set_title("val SSIM vs steps")
        ax[1].set_xlabel("steps")
        for a in ax:
            a.grid(alpha=0.3)
        fig.tight_layout()
        q = out_dir / f"curve_{p.stem}.png"
        # dpi=160：足够印刷/投影，又不至于像 300dpi 那样把 PNG 撑到几 MB
        fig.savefig(q, dpi=160)
        # 显式关掉 figure：批量出图时不 close 会一直累积，几十张之后内存明显上涨
        plt.close(fig)
        paths.append(str(q))
    return paths


def main() -> None:
    """命令行入口：出定性对比图 + 预算-效果曲线，把产物清单打成 JSON。"""
    ap = argparse.ArgumentParser(description="生成报告图表")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--surgery", default=None)
    # --reference 可选：域B 直接训练的上界参照，没有它也能出术前/术后两行
    ap.add_argument("--reference", default=None, help="域B 直训模型（上限参照）")
    ap.add_argument("--data", default="data/sprite/sprite_val.npz")
    # 2026-11-24 归类后 results 直下不再有 jsonl：消融臂日志在 results/ablation/，
    # 默认值跟着改；要画主实验曲线就显式传 --results results/exp1
    ap.add_argument("--results", default="results/ablation")
    ap.add_argument("--out", default="report/figs")
    ap.add_argument("--upscale", type=int, default=3)
    args = ap.parse_args()
    # 两类图共用一个输出目录：报告引用图时只需一个相对路径前缀
    out = Path(args.out)
    # 定性图先出：它不依赖 matplotlib，即使曲线环节因缺依赖被跳过，主产物也已经在磁盘上
    quals = qualitative_figs(args.baseline, args.surgery, args.data, out, args.upscale,
                             reference_ckpt=args.reference)
    crv = curves(Path(args.results), out)
    # 打成 JSON 而不是随便 print：调用方（报告流水线/人工核对）可以稳定地解析产物清单
    print(json.dumps({"qualitative": quals, "curves": crv}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
