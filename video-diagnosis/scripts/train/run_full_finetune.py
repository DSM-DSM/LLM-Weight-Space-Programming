"""B1 对照臂：全量微调（同预算下的"上界参照"）。

为什么要单独写一条臂
--------------------
本项目的核心问题是"受限编辑 vs 全量微调"，所以全量微调必须是**同条件**的：
同一份域 B 数据、同一个预算步数、同一套评测与日志格式。
如果 B1 换用常规训练脚本（按 epoch 训练），预算口径就不可比了。

三个与其他臂一致的地方（公平性的实现）
--------------------------------------
1. 数据：同样取 `x[:finetune_n]`（同一子集），同样可加目标噪声；
2. 预算：`budget_steps` 是**步数**而不是 epoch，与其他臂共享同一把尺子；
3. 日志：同样写 `{step, metrics, ...}` 的 JSONL，同样按验证集选最优 checkpoint。

用法：
    python scripts/train/run_full_finetune.py --config configs/full_finetune.json

产物与一个已知的坑
------------------
1. `cfg["out"]`（*.jsonl）：逐评估点追加的训练日志，aggregate.py 与 make_figures.py
   都从它读数据，所以格式必须与其他臂完全一致；
2. `B1_final.pt`：文件名**写死**在同级目录，跑第二次就会覆盖第一次。
   需要"某一预算点的权重"保留下来做别的事（例如遗忘度实验）时，必须跑完立刻复制成
   唯一文件名，否则那份权重会在下一轮实验里被静默吃掉。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neurosurg.eval.metrics import evaluate_batch
from neurosurg.models import MiniSimVP, count_params
from neurosurg.timing import sync_device
from neurosurg.train import (apply_target_noise, build_loss, load_sprite_npz,
                             seed_all)


@torch.no_grad()
def eval_tensors(model, xs, ys, device, batch_size=32) -> dict:
    """在给定张量上评测（按样本数加权，最后一个不满批不会权重过高）。

    为什么不能"各批指标求平均"：样本数不是 batch_size 的整数倍时，最后一批只有几个
    样本，它和满批的均值简单平均会等于给它一个满批的权重，指标被少数样本带偏。
    这里改成"每批指标 × 该批样本数"累加，最后除以总样本数 n，等价于逐样本平均。

    no_grad：评测不需要梯度，关掉可以显著省显存——不关的话中间激活会一路挂在计算图上，
    几百个验证样本就可能把卡吃满。model.eval() 与它配合：一齐把 Dropout/BN 切到推理态。
    """
    model.eval()
    tot = {"mse": 0.0, "psnr": 0.0, "ssim": 0.0}
    n = 0
    for i in range(0, len(xs), batch_size):
        m = evaluate_batch(model(xs[i:i + batch_size].to(device)), ys[i:i + batch_size].to(device))
        # 本批的真实样本数：只有最后一批会小于 batch_size（切片自动截断，不会越界）
        b = min(batch_size, len(xs) - i)
        for k in tot:
            tot[k] += m[k] * b
        n += b
    # 除以总样本数而不是批数：这一句就是"加权"的落点
    return {k: v / n for k, v in tot.items()}


def main() -> None:
    """命令行入口：读一份 JSON 配置，跑满 budget_steps 步全量微调并落盘日志。

    "只认 JSON 配置"是刻意的接口设计：run_all_arms.py 生成的每份 cfg 就是这个格式，
    于是"手工单跑一个臂"与"批量矩阵里的那个臂"走的是完全同一条代码路径，
    不存在两套参数解析逻辑导致的偏差。
    """
    ap = argparse.ArgumentParser(description="B1 全量微调臂")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    # utf-8-sig：配置若由 Windows 工具保存带 BOM 也能读
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))

    # 固定随机种子必须排在"建模型 / 取数据"之前：参数初始化和数据打乱都吃种子，
    # 晚设等于白设，会得到一个与配置里 seed 不符的初始化
    seed_all(cfg.get("seed", 0))

    # device 解析：auto → 有卡用卡；显式给值则照办（写错会直接报错，不静默降级）
    # "不静默降级"是刻意的：静默回退 CPU 会让人以为在用 GPU 跑，实际速度差几十倍，
    # 等到发现时已经浪费掉一整轮实验；这里宁可立刻抛错
    dev_cfg = cfg.get("device", "auto")
    device = torch.device("cuda" if (dev_cfg == "auto" and torch.cuda.is_available())
                          else (dev_cfg if dev_cfg != "auto" else "cpu"))

    # ---- 病人：结构从权重反推，避免配置与权重不一致 ----
    # weights_only=False：ckpt 里除了张量还有 cfg、arm、"final" 指标等普通 Python 对象，
    # 新版 torch 默认只允许安全类型，会直接拒绝加载；map_location="cpu" 是为了在没有卡的
    # 机器上也能打开（比如只读一下它的结构来做核对）
    ckpt = torch.load(cfg["ckpt"], map_location="cpu", weights_only=False)
    model = MiniSimVP.from_state_dict(ckpt["model_state"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    # 全量微调：所有参数都可训练（手术臂可能残留冻结状态，这里强制恢复）
    # 这一步排在建优化器之前完成：优化器创建时拿到的就是一份"全部可训练"的参数集合，
    # 不用再担心先建优化器、后放开冻结导致某些参数永远收不到梯度
    for p in model.parameters():
        p.requires_grad_(True)

    # ---- 数据：与手术臂同一子集、同一种噪声 ----
    x, y = load_sprite_npz(cfg["data"])
    # 取 min 是防御而不是装饰：数据比 finetune_n 少时 Python 切片不会报错，
    # 只会静默地少用样本——那会让"同子集同预算"的前提悄悄失效，所以把上限显式压住
    k = min(cfg.get("finetune_n", 512), len(x))
    xs, ys = x[:k], y[:k]
    # 噪声只加在**目标帧**上、输入保持干净：模拟的是"标注/采集有噪声"，
    # 而不是"输入被污染"。这两种语义在报告里是不同的场景，不能混着说
    ys = apply_target_noise(ys, float(cfg.get("train_noise_sigma", 0.0)), cfg.get("seed", 0), cfg.get("noise_kind", "gauss"))
    # 验证集不加噪声：评估必须对着干净的参考帧，
    # 否则"指标改善"可能只是噪声水平变了，而不是模型真的变好
    xv, yv = load_sprite_npz(cfg["val_data"])

    # 先建目录再开跑：跑到第 400 步才因为目录不存在而失败，等于白烧一次预算
    out_path = Path(cfg["out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- 预算与超参 ----
    budget = cfg.get("budget_steps", 400)         # 总步数（与其他臂同一口径）
    # 评估间隔同时决定两件事：曲线的点数，以及"最优 checkpoint"能被采样到的密度。
    # 太小浪费时间（评估本身要跑遍整个验证集），太大会跨过峰值、让曲线看起来"越训越差"
    eval_every = cfg.get("steps_per_eval", 50)    # 评估间隔：形成"预算-效果"曲线
    bs = cfg.get("batch_size", 16)
    lr = cfg.get("lr", 1e-4)

    # 全量微调用 AdamW（带解耦权重衰减）；手术臂的康复用 Adam（短程修补更稳）
    # 学习率与权重衰减都取自同一份 cfg，保证"换了优化器"是这里唯一的差异
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = build_loss(cfg.get("loss", "mse"))
    # n = 微调子集的样本数，相当于"一个 epoch 有多少条"：
    # 下面的索引映射靠它把连续的 step 折回数据集内部
    n = xs.shape[0]

    def log(rec: dict) -> None:
        """逐评估点追加 JSONL（只追加不覆盖，便于事后画曲线、审计）。

        这条"只追加"是双刃的：崩溃/中断之后可以接着写、不会丢历史，
        但**同一路径重跑会在旧记录后面继续追加**，于是同一实验出现两份数据。
        所以重跑一个臂之前要先删掉旧的 JSONL——聚合脚本按 max(step) 取末轮，
        分数不会错，但"逐种子原始值"表里会出现重复行。
        """
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---- 第 0 步：微调前基线 ----
    # 这一行同时充当两件事：预算-效果曲线的起点，以及"零样本迁移成绩"的来源
    # （aggregate.py 的 B0 就是从这里取的——同一 ckpt、同一验证集，评估确定性可复现）
    base = eval_tensors(model, xv, yv, device)
    log({"arm": "B1", "step": 0, "metrics": base, "params": count_params(model)})
    print(f"[B1 step 0] {base}")

    model.train()
    sync_device(device)            # 计时前同步（GPU 异步下发）
    t0 = time.time()

    for step in range(1, budget + 1):
        # 按步数循环（不是按 epoch）：保证预算精确、与其他臂可比
        # 用取模把连续的 step 折回子集内部：预算可能超过一个 epoch，%n 保证索引永远合法；
        # 顺序随 step 单调平移且**不重新洗牌**，所以复现只需要种子，不依赖运行时长
        i = ((step - 1) * bs) % n
        xb = xs[i:i + bs].to(device)
        yb = ys[i:i + bs].to(device)
        if xb.shape[0] < bs:                       # 尾部补满，保持批大小一致
            j = bs - xb.shape[0]
            xb = torch.cat([xb, xs[:j].to(device)])
            yb = torch.cat([yb, ys[:j].to(device)])

        loss = criterion(model(xb), yb)
        # set_to_none=True 比清零更快也更省内存（梯度张量直接被丢弃），
        # 显式写出来是为了不随 torch 版本默认值的调整而改变数值行为
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        # 固定步数评估一次：既给日志曲线，也让"最优 checkpoint"有足够的采样点
        # `or step == budget` 保证最后一步一定评估：预算不是 eval_every 的整数倍时，
        # 少了它曲线会在中途断掉，读图的人会以为训练提前结束了
        if step % eval_every == 0 or step == budget:
            metrics = eval_tensors(model, xv, yv, device)
            # 一并记 train_loss 与墙钟时间：前者用于判断"是在学还是在抖"，
            # 后者用于估算"预算翻倍要多久"；这两个字段都不参与指标，但排查时极其有用
            sync_device(device)    # 读表前同步：GPU 异步下发，不同步会低估耗时
            rec = {"arm": "B1", "step": step, "metrics": metrics,
                   "train_loss": float(loss.detach()),
                   "wall_s": round(time.time() - t0, 2)}
            log(rec)
            print(f"[B1 step {step}] mse={metrics['mse']:.5f} ssim={metrics['ssim']:.4f}")

    # 存最终权重：注意文件名固定为 B1_final.pt（同名会被覆盖），
    # 遗忘度实验需要它时应当"跑完立刻复制成唯一名字"
    # "final" 里顺手存一次当前评估结果：不加载权重、只看 ckpt 摘要就能知道它的分数
    torch.save({"model_state": model.state_dict(), "cfg": cfg, "arm": "B1",
                "final": eval_tensors(model, xv, yv, device)},
               out_path.parent / "B1_final.pt")

    print(json.dumps({"arm": "B1", "log": str(out_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
