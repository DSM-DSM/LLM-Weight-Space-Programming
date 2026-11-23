"""端到端冒烟示例（课程要求"可运行的小规模示例"）。

串起：sprite 数据生成 -> 迷你训练 -> 随机处方手术闭环 -> B1 全量微调臂 -> 短剧 demo。
全程 CPU、一分钟内完成，用于验证整条管线连通性（不是正式实验）。

为什么冒烟要串"全链"，而不是分别测模块
--------------------------------------
单元测试（tests/）只覆盖单个函数的契约，覆盖不到**装配层**——而本项目真正
翻过车的都是装配：配置键名与下游读的键不一致、手术日志字段改名后汇总脚本
读不到、checkpoint 里的 state_dict 结构与模型构造函数不匹配。这些问题只有
"从一个空目录开始跑一遍完整流程"才会暴露，所以本脚本是**改完代码后的第一道
回归闸门**：比跑正式实验便宜三个数量级，却能挡住绝大多数"提交时才发现"的错。

三条刻意的设计
--------------
1. **全程 CPU + 迷你数据**（128/32/8 条、1 epoch、40 步预算）：冒烟只判
   "能不能跑通"，不判"效果好不好"，所以把算力压到最低；
2. **所有产物落在临时目录**（tempfile.mkdtemp）：不污染仓库（避免被
   verify_submission.py 的"大文件未入库"判红），也不会覆盖正式结果；
3. **失败必须非零退出**：关键节点用 assert 而不是打印一句"没产出"就继续，
   冒烟最坏的形态是"明明坏了却输出一堆 PASS"。

用法：
    python scripts/smoke_e2e.py
    # 最后一行是 {"smoke": "PASS", ...} 的 JSON，便于 shell / CI 里 grep 断言
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from neurosurg.data import sprite_drama

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """按 5 个步骤跑完整条链路；任一步不产出交付物就抛断言。"""
    # 本进程要直接建模、采样处方，先定全局种子；B1 臂在子进程里，会自己
    # 走 seed_all，不受这里影响。固定种子让冒烟本身可复现（失败可重放）。
    torch.manual_seed(0)
    # 临时目录而不是 results/smoke：一次冒烟会产出一整套权重 + GIF（几十 MB），
    # 留在仓库里既脏又会撞上"单文件 ≤2MB"的提交检查。
    root = Path(tempfile.mkdtemp(prefix="neurosurg_smoke_"))
    data_dir = root / "sprite"
    # 步骤编号是刻意打的：冒烟失败时最有价值的信息就是"死在第几步"。
    print(f"[1/5] 生成 mini sprite 数据集 -> {data_dir}")
    # 128/32/8 是"能跑通的最小规模"：训练集必须多于一个 batch（16），
    # 验证集 32 条保证"末批不满"的分支（按样本数加权的平均）也被覆盖到。
    sprite_drama.save_split(data_dir, seed=0, n_train=128, n_val=32, n_test=8)
    # 顺手把样本拼图打出来：数据生成本身也有失败模式（全黑帧、全同帧），
    # 看一眼比查 assert 快（preview 只画图，不影响后续流程）。
    sprite_drama.preview(data_dir, "train", k=2)

    print("[2/5] 迷你训练（1 epoch, 128 样本）")
    # 延迟导入：把 import 放在真正要用的时候，第 1 步失败时就少背一堆依赖。
    from neurosurg import train as trainer
    # 与正式域 B 训练同一条代码路径（domain=sprite + loss=msel1），只是规模缩小；
    # epochs=1 保证 CPU 上几十秒结束。out_dir 必须给：train_model 会往里写
    # best.pt 与 history.jsonl，下面直接依赖这两个产物。
    cfg = {
        "domain": "sprite",
        "data": {"dir": str(data_dir)},
        "epochs": 1,
        "batch_size": 16,
        "lr": 1e-3,
        "loss": "msel1",
        "seed": 0,
        "device": "cpu",
        "out_dir": str(root / "ckpt"),
    }
    summary = trainer.train_model(cfg)
    best = Path(summary["out_dir"]) / "best.pt"
    # 断言而不是 if + 打印：见文件头第 3 条，冒烟失败必须以非零退出码表达。
    assert best.exists(), "训练未产出 best.pt"

    print("[3/5] 随机处方手术闭环（2 轮, 预算 40 步）")
    import numpy as np
    from neurosurg.diagnostics import build_report
    from neurosurg.doctor import random_doctor
    from neurosurg.models import MiniSimVP
    from neurosurg.ops import apply_prescription
    from neurosurg.ops.unfreeze import unfreeze_all

    # weights_only=False：checkpoint 里除了权重还存了 cfg/meta（普通 dict），
    # 新版 torch 的 weights_only=True 只允许张量与白名单类型，会直接拒绝加载。
    ckpt = torch.load(best, map_location="cpu", weights_only=False)
    # 先由权重反推结构（与 run_full_finetune.py 的"病人"做法一致），避免配置里的
    # base 与权重不一致导致 shape 对不上；from_state_dict 只建结构，所以下面还要
    # 再把权重真正灌进去一次。
    model = MiniSimVP.from_state_dict(ckpt["model_state"])
    model.load_state_dict(ckpt["model_state"])
    x, y = trainer.load_sprite_npz(data_dir / "sprite_train.npz")
    xv, yv = trainer.load_sprite_npz(data_dir / "sprite_val.npz")
    # 独立的 Generator 而不是全局 np.random：同种子可复现，也不被 torch/其它库
    # 的随机状态干扰（随机医生的接口本身就要求传 Generator）。
    rng = np.random.default_rng(0)
    # 按真实模型的孩子模块生成 pattern 列表（'encoder*' / 'head*' 等），
    # 等价于正式闭环的做法——硬编码块名会在模型结构改动后静默失效。
    patterns = [f"{n}*" for n, _ in model.named_children()]
    history = []
    for r in (1, 2):
        # 每轮手术前先把冻结状态清零：上一轮的 selective_unfreeze 会冻结其它块，
        # 若不复位，第二轮实际是在"上一轮裁剪过的可训练集合"上动刀，两轮不可比。
        unfreeze_all(model)
        # 诊断只看前 16 条训练样本：够暴露"梯度全 0 / 激活全死"这类问题，
        # 也让随机医生拿到模型结构信息（诊断本身不打分，不追求准确性）。
        diag = build_report(model, x[:16], y[:16])
        rx = random_doctor.sample_prescription(rng, r, patterns)
        apply_prescription(model, rx, diag)
        # 直接复用库里的加权平均评测，保证冒烟用的度量与正式实验同源；
        # 验证集只有 32 条，在循环里现建 DataLoader 的开销可以忽略，且不 shuffle
        # （与正式评测一致）。
        metric = trainer.evaluate_loader(
            model, torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(xv, yv), batch_size=16), torch.device("cpu"))
        # 把"这一轮做了什么操作 + 结果"留下来：最后与 PASS 一起打印，冒烟失败时
        # 这份 history 能立刻指出是哪一轮、哪种操作出的问题。
        history.append({"round": r, "ops": [o["op"] for o in rx["operations"]],
                        "mse": metric["mse"], "ssim": metric["ssim"]})
        # 循环末尾再复位一次：属于防御性写法——第 5 步会复用同一个模型做 rollout
        # （只做前向，本不受 requires_grad 影响），但保持"离开这段代码时模型是
        # 全参数可训练"的状态，能避免后来的人误读。
        unfreeze_all(model)
        print(f"  round {r}: ops={history[-1]['ops']} mse={metric['mse']:.5f} "
              f"ssim={metric['ssim']:.4f}")

    print("[4/5] B1 全量微调臂（40 步）")
    # 走**子进程**而不是 import main()：冒烟要验证的正是"正式脚本能被命令行
    # 调起"这件事（argparse、配置读取、相对路径解析都在里面），直接调用会绕过
    # 这些装配——而那正是最常坏的部分。
    b1_cfg = {
        "arm": "B1", "seed": 0, "device": "cpu", "ckpt": str(best),
        "data": str(data_dir / "sprite_train.npz"),
        "val_data": str(data_dir / "sprite_val.npz"),
        "budget_steps": 40, "steps_per_eval": 20, "finetune_n": 64,
        "batch_size": 16, "lr": 1e-3, "out": str(root / "B1.jsonl"),
    }
    b1_cfg_path = root / "b1.json"
    b1_cfg_path.write_text(json.dumps(b1_cfg, ensure_ascii=False), encoding="utf-8")
    # check=True：子进程失败必须让冒烟失败（与前面 assert 同理），不能被吞掉。
    # capture_output=False：让子进程的输出直接出现在终端，出问题时第一现场就在眼前。
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_full_finetune.py"),
                    "--config", str(b1_cfg_path)], check=True,
                   capture_output=False)
    assert (root / "B1.jsonl").exists(), "B1 未产出日志"

    print("[5/5] 短剧 demo（4 场景 × 8 帧）")
    # 延迟导入：make_drama 依赖 PIL/ffmpeg，只在最后一步才需要。
    from scripts.make_drama import build_drama
    # 4 个场景覆盖 4 种 motion（walk/run/jump/teleport），顺带验证 rollout 在不同
    # 动作下都不崩；每场景 8 帧让总帧数足够拼出 GIF；seed 各不相同，避免 4 个场景
    # 生成同一段画面。
    script = {"title": "smoke", "scenes": [
        {"caption": "A", "motion": "walk", "character": "hero", "bg": 1, "seed": 3, "frames": 8},
        {"caption": "B", "motion": "run", "character": "hero", "bg": 2, "seed": 7, "frames": 8},
        {"caption": "C", "motion": "jump", "character": "hero", "bg": 3, "seed": 11, "frames": 8},
        {"caption": "D", "motion": "teleport", "character": "hero", "bg": 0, "seed": 13, "frames": 8},
    ]}
    # upscale=4：模型输出是 64×64，放大后 GIF 在幻灯片上才看得见；
    # tag="smoke" 决定产物文件名（smoke.gif / smoke.mp4 / smoke_sheet.png）。
    meta = build_drama(model, script, torch.device("cpu"), root / "drama", upscale=4, tag="smoke")
    assert Path(meta["gif"]).exists(), "短剧 GIF 未产出"
    # 收尾打一行 JSON（含 PASS、手术 history、短剧产物路径、B1 日志与权重路径）：
    # 既是给人看的摘要，也是"冒烟确实走到了最后一步"的证据——中途崩掉就不会有这一行，
    # shell/CI 只要 grep '"smoke": "PASS"' 就能判定。
    print(json.dumps({"smoke": "PASS", "surgery": history, "drama": meta,
                      "b1_log": str(root / "B1.jsonl"), "ckpt": str(best)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
