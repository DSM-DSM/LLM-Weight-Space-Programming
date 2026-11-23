"""手术闭环编排：体检 → 开方 → 校验与执行 → 康复微调 → 评估与回滚 → 落盘。

为什么这个文件是"全项目最该读的一段代码"
----------------------------------------
它把方法里所有"说法"落成了可执行的预算与判定：

    · 预算口径统一：`budget_steps` 是**所有臂共享**的总步数上限，
      `steps_per_round` 从里面扣，任何人都不许超支；
    · 康复范围受限：只训练本轮操作**真正改到**的参数（破坏性操作放宽到基本块），
      否则"轻量编辑"会悄悄退化成全量微调；
    · 回滚门控一视同仁：B1 也是"按验证集取最优"，不存在只有手术臂能回滚。

各臂的差异全部收敛在 `doctor` 分支里（random / rule / gn_only / deepseek），
执行、康复、评估、回滚这四段代码对所有臂完全一致 —— 这是公平性的实现方式。

用法：
    python scripts/run_surgery_loop.py --config configs/surgery/surgery_random.json
    python scripts/run_surgery_loop.py --config configs/surgery/surgery_deepseek.json --rounds 5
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurosurg.diagnostics import build_report
from neurosurg.doctor import deepseek_doctor, random_doctor, rule_doctor
from neurosurg.eval.metrics import evaluate_batch
from neurosurg.models import MiniSimVP, count_params
from neurosurg.ops import apply_prescription
from neurosurg.ops.unfreeze import unfreeze_all, unfreeze_names
from neurosurg.schema import PrescriptionError, validate_prescription
from neurosurg.timing import sync_device
from neurosurg.train import (apply_target_noise, build_loss, load_sprite_npz,
                             seed_all)


# ---------------------------------------------------------------------------
# 一、日志与小工具
# ---------------------------------------------------------------------------

def _compact(obj, ndigits: int = 5):
    """把诊断/报告里的浮点统一取 5 位小数，控制喂给 LLM 的体积。

    递归处理 dict / list；非浮点原样返回。
    5 位小数的选择：模型指标本身在 1e-5 量级上稳定，再多位只是噪声，
    却会让提示词长度翻倍。
    """
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: _compact(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_compact(v, ndigits) for v in obj]
    return obj


def _safe_report(rep: dict) -> dict:
    """把执行报告投影成可 JSON 序列化的形式。

    两处必须清理：
      · `param_groups` 里是 torch 参数对象（不可序列化，而且会让日志巨大）；
      · `unfrozen` 是参数名列表，长且无用，压成一个计数即可。
    这个函数是踩过 `TypeError: Object of type Parameter is not JSON serializable` 之后加的。
    """
    out = {"round": rep.get("round"), "operations": []}
    for op in rep.get("operations", []):
        row = {k: v for k, v in op.items() if k != "param_groups"}
        if "unfrozen" in row:
            row["unfrozen_count"] = len(row.pop("unfrozen"))
        out["operations"].append(row)
    return out


# ---------------------------------------------------------------------------
# 二、康复微调与评估
# ---------------------------------------------------------------------------

def finetune_budget(model, xs, ys, param_groups, steps, device, batch_size=16,
                    criterion=None):
    """按步数预算做局部微调；批次不足时从头回补，保证**恰好** steps 步。

    为什么用"按步数循环"而不是"按 epoch 循环"：
        各臂的预算单位是步（400 / 1200 / 3000），必须精确可比；
        epoch 会随数据量与 batch 大小漂移，无法作为跨臂的公平单位。

    为什么优化器用 Adam 而不是 AdamW：
        康复是短程、局部、小步的修补，Adam 的自适应步长更稳；
        全量微调臂（run_full_finetune.py）才用 AdamW + weight_decay。

    批次回补：`i = (s * batch_size) % n`，当切片不足 batch_size 时用开头的数据补满，
        保证每一步看到的批大小一致（否则最后一步的梯度尺度会变）。
    """
    model.train()
    opt = torch.optim.Adam(param_groups)
    crit = criterion or (lambda pred, tgt: F.mse_loss(pred, tgt))

    n = xs.shape[0]
    losses = []
    for s in range(steps):
        i = (s * batch_size) % n
        xb = xs[i:i + batch_size].to(device)
        yb = ys[i:i + batch_size].to(device)

        if xb.shape[0] < batch_size:              # 尾部补满
            j = batch_size - xb.shape[0]
            xb = torch.cat([xb, xs[:j].to(device)])
            yb = torch.cat([yb, ys[:j].to(device)])

        loss = crit(model(xb), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return losses


@torch.no_grad()
def eval_tensors(model, xs, ys, device, batch_size=32) -> dict:
    """在给定张量上算 MSE/PSNR/SSIM（按样本数加权，最后一个不满批不会权重过高）。"""
    model.eval()
    tot = {"mse": 0.0, "psnr": 0.0, "ssim": 0.0}
    n = 0
    for i in range(0, len(xs), batch_size):
        m = evaluate_batch(model(xs[i:i + batch_size].to(device)), ys[i:i + batch_size].to(device))
        b = min(batch_size, len(xs) - i)
        for k in tot:
            tot[k] += m[k] * b
        n += b
    return {k: v / n for k, v in tot.items()}


# ---------------------------------------------------------------------------
# 三、主流程
# ---------------------------------------------------------------------------

def main() -> None:
    """命令行入口：读配置 → 装病人与数据 → 跑 N 轮闭环 → 打印最优。"""
    ap = argparse.ArgumentParser(description="神经外科手术闭环")
    ap.add_argument("--config", required=True)
    ap.add_argument("--doctor", choices=["random", "deepseek"], default=None,
                    help="覆盖配置里的医生类型")
    ap.add_argument("--rounds", type=int, default=None, help="覆盖配置里的轮数")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))  # utf-8-sig：兼容带 BOM 的配置
    doctor = args.doctor or cfg.get("doctor", "random")
    rounds = args.rounds or cfg.get("rounds", 5)

    seed_all(cfg.get("seed", 0))
    dev_cfg = cfg.get("device", "auto")
    if dev_cfg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(dev_cfg)

    # ---- 装载病人 ----
    # 用 from_state_dict 反推结构（in_frames / out_frames / base），避免配置与权重不一致
    ckpt = torch.load(cfg["ckpt"], map_location="cpu", weights_only=False)
    model = MiniSimVP.from_state_dict(ckpt["model_state"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    # ---- 装载域 B 数据 ----
    # 微调只用前 k 条（各臂用同一子集，保证公平）；验证集独立
    x, y = load_sprite_npz(cfg["data"])
    k = min(cfg.get("finetune_n", 512), len(x))
    xs, ys = x[:k], y[:k]
    # 可选：给目标帧加噪声（密集 gauss / 稀疏 drop），种子固定 → 数据可复现
    ys = apply_target_noise(ys, float(cfg.get("train_noise_sigma", 0.0)), cfg.get("seed", 0), cfg.get("noise_kind", "gauss"))
    xv, yv = load_sprite_npz(cfg["val_data"])

    out_path = Path(cfg["out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- 预算与作用域 ----
    budget = cfg.get("budget_steps", 400)             # 总步数上限（所有臂共享口径）
    steps_per_round = cfg.get("steps_per_round", 100)  # 每轮最多花多少步
    rng = np.random.default_rng(cfg.get("seed", 0))    # 随机医生的采样器（可复现）
    block_names = [n for n, _ in model.named_children()]   # stem/enc1/.../head
    patterns = [f"{n}*" for n in block_names]              # 供随机/规则医生挑作用域

    def log(rec: dict) -> None:
        """逐轮追加到 JSONL（只追加不覆盖，便于审计与重放）。"""
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---- 第 0 轮：零样本基线（B0）----
    base = eval_tensors(model, xv, yv, device)
    log({"round": 0, "doctor": doctor, "event": "baseline", "metrics": _compact(base),
         "ckpt": cfg["ckpt"], "budget_steps": budget,
         "params": count_params(model)})
    print(f"[baseline] {base}")

    history: list[dict] = []
    criterion = build_loss(cfg.get("loss", "mse"))

    # 选择判据：默认 MSE（越小越好）；SSIM/PSNR 为越大越好（A2 消融用它）
    select_metric = cfg.get("select_metric", "mse")
    bigger_better = select_metric in ("ssim", "psnr")

    best = {"round": 0, "metrics": dict(base)}
    best_state = {k2: v2.detach().clone() for k2, v2 in model.state_dict().items()}
    used = 0                       # 已花掉的康复步数（预算扣减的唯一账本）

    def _is_better(cand: dict, ref: dict) -> bool:
        """按 select_metric 判断候选是否优于当前最佳（越大越好/越小越好两种方向）。"""
        return cand[select_metric] > ref[select_metric] if bigger_better \
            else cand[select_metric] < ref[select_metric]

    for r in range(1, rounds + 1):
        sync_device(device)        # 计时前等 GPU 收尾（异步下发，不同步会低估耗时）
        t0 = time.time()
        unfreeze_all(model)        # 每轮开始先恢复全可训练，避免上一轮残留的冻结状态

        # ---- 1) 体检：固定用首批 16 条，保证同一模型状态得到同一份报告 ----
        diag = build_report(model, xs[:16].to(device), ys[:16].to(device))
        use_diag = cfg.get("use_diagnostics", True)      # A1 消融：False 时不喂诊断

        # ---- 2) 开方：各臂唯一的差异点 ----
        usage = {}
        if doctor == "random":
            rx = random_doctor.sample_prescription(rng, r, patterns)
        elif doctor == "gn_only":
            # 轻量基线：只调整归一化增益（手术库里最"保守"的一类编辑）
            rx = {"round": r, "rationale": "轻量基线：只做归一化增益调整",
                  "operations": [{"op": "gn_gain_rescale", "pattern": "*", "scale": 1.05,
                                  "finetune_steps": steps_per_round}]}
        elif doctor == "rule":
            if not use_diag:
                raise SystemExit("规则医生必须有诊断报告（A1 消融只对 LLM 臂有意义）")
            rx = rule_doctor.prescribe(_compact(diag), r)
        elif doctor == "deepseek":
            rx, usage = deepseek_doctor.prescribe(
                _compact(diag) if use_diag else {"note": "消融 A1：不给诊断报告"}, history, r,
                prompt_style=cfg.get("prompt_style", "v1"),
                budget_info={"budget_left": budget - used, "steps_per_round": steps_per_round,
                             "round": r, "rounds": rounds})
        else:
            raise SystemExit(f"未知 doctor：{doctor}（可选 random/rule/gn_only/deepseek）")

        # ---- 3) 执行手术 ----
        # 注意：A1 下同样不把诊断给执行层，于是 reset_dead_units 自然变成空操作
        apply_report = apply_prescription(model, rx, diag if use_diag else {})

        # ---- 4) 康复微调（预算严格受控）----
        #    a) 处方含 selective_unfreeze → 用它自己的参数组与步数；
        #    b) 否则若破坏性操作带 finetune_steps → 用"本轮真正改到的参数"做康复。
        unfreeze_op = next((o for o in rx["operations"] if o["op"] == "selective_unfreeze"), None)
        steps = 0
        losses: list[float] = []
        trained_params = 0          # 本轮实际参与训练的参数量（参数效率指标）
        total_params = sum(p.numel() for p in model.parameters())
        rehab_lr = cfg.get("rehab_lr", 1e-4)
        rehab_enabled = not cfg.get("disable_rehab", False)  # A3 消融：关掉康复

        if unfreeze_op is not None and rehab_enabled:
            want = int(unfreeze_op.get("steps", steps_per_round))
            steps = min(want, steps_per_round, budget - used)
            if steps > 0:
                # 从执行报告里取回 selective_unfreeze 生成的 param_groups
                groups = apply_report["operations"][
                    [o.get("op") for o in rx["operations"]].index("selective_unfreeze")]["param_groups"]
                trained_params = sum(pp.numel() for g in groups for pp in g["params"])
                losses = finetune_budget(model, xs, ys, groups, steps, device,
                                         criterion=criterion)
                used += steps
        else:
            # 取处方里最大的康复步数（多个破坏性操作时以最长的为准）
            want = max((int(o.get("finetune_steps", 0)) for o in rx["operations"]
                        if "finetune_steps" in o), default=0)
            steps = min(want, steps_per_round, budget - used) if (want > 0 and rehab_enabled) else 0
            if steps > 0:
                # 康复范围 = 本轮操作真正改到的参数（破坏性操作放宽到其所在基本块），
                # 否则"轻量编辑"会悄悄退化成全量微调
                touched = sorted({n for op_rep in apply_report["operations"]
                                  if not op_rep.get("skipped")
                                  for n in op_rep.get("rehab", [])})
                if not touched:
                    # 没有任何参数被改动 → 不做康复（否则等于凭空全量微调）
                    steps = 0
                    groups = []
                else:
                    groups = unfreeze_names(model, touched, rehab_lr)["param_groups"]
            if steps > 0:
                trained_params = sum(pp.numel() for g in groups for pp in g["params"])
                losses = finetune_budget(model, xs, ys, groups, steps, device,
                                         criterion=criterion)
                used += steps

        unfreeze_all(model)        # 康复结束立刻恢复全可训练，避免影响下一轮体检

        # ---- 5) 术后评估 + 回滚门控（所有臂同等待遇）----
        raw = eval_tensors(model, xv, yv, device)
        sync_device(device)        # 读表前同步，wall_s 才是真实墙钟
        wall = round(time.time() - t0, 2)
        reverted = False
        if cfg.get("revert_on_regression", True) and not _is_better(raw, best["metrics"]):
            # 不优于历史最佳 → 回滚到快照；注意日志里同时保留 raw 与回滚标志
            model.load_state_dict(best_state)
            metrics = dict(best["metrics"])
            reverted = True
        else:
            metrics = dict(raw)
            best = {"round": r, "metrics": dict(raw)}
            # clone() 很关键：直接存 state_dict 引用会被后续训练原地改掉
            best_state = {k2: v2.detach().clone() for k2, v2 in model.state_dict().items()}
            torch.save({"model_state": best_state, "surgery_cfg": cfg,
                        "round": r, "val": metrics, "doctor": doctor,
                        "select_metric": select_metric},
                       out_path.parent / f"{out_path.stem}_best.pt")

        rec = {"round": r, "doctor": doctor, "prescription": rx,
               "apply": _compact(_safe_report(apply_report)), "metrics": _compact(metrics),
               "raw_metrics": _compact(raw), "reverted": reverted,
               "finetune_steps": steps, "budget_used": used,
               "trained_params": trained_params, "total_params": total_params,
               "train_loss_last": round(losses[-1], 6) if losses else None,
               "tokens": usage, "wall_s": wall}
        log(rec)
        history.append({"round": r, "prescription": rx,
                        "metrics": {k2: round(v2, 5) for k2, v2 in metrics.items()},
                        "reverted": reverted})
        print(f"[round {r}] mse={metrics['mse']:.5f} ssim={metrics['ssim']:.4f} "
              f"steps={steps} reverted={reverted} wall={wall}s "
              f"ops={[o['op'] for o in rx['operations']]}")

    print(json.dumps({"best": best, "log": str(out_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
