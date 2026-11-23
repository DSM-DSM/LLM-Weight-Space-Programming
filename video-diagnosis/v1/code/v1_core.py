#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V1 视频生成模型线：缺陷注入、无数据修复、评估与 GIF。

本模块只允许前向推理与权重空间操作，不导入训练入口、不创建优化器，
也不调用 backward。LLM 修复函数只接收损坏权重和原始权重统计，不能读取
原始权重张量或验证集；精确原始权重仅由 V3_oracle 使用。
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

FINAL_PROJECT = Path("/data2/work/final-project")
sys.path.insert(0, str(FINAL_PROJECT))

from neurosurg.data import sprite_drama  # noqa: E402
from neurosurg.eval.metrics import evaluate_batch  # noqa: E402
from neurosurg.models import MiniSimVP  # noqa: E402
from neurosurg.ops.lowrank import svd_lowrank  # noqa: E402
from neurosurg.ops.prune import magnitude_prune  # noqa: E402
from neurosurg.ops.rescale import gn_gain_rescale  # noqa: E402

CKPT = FINAL_PROJECT / "checkpoints/sprite_long48_seed0/best.pt"
VAL_NPZ = FINAL_PROJECT / "data/sprite/sprite_val.npz"
DEFECTS = ("lowrank", "prune", "gn_scale")
MODELS = ("kimi-k3.1-pro", "deepseek-v4.1-flash")
MOTIONS = (("walk", 1, 3), ("run", 2, 7), ("jump", 3, 11), ("teleport", 0, 13))
TOTAL_PARAMS = 856_712
MAX_EDIT = int(round(TOTAL_PARAMS * 0.03))  # 25,701 个元素
SEED = 0
RESULT_COLS = [
    "defect", "arm", "seed", "mse_before", "psnr_before", "ssim_before",
    "mse_after", "psnr_after", "ssim_after", "edit_frac", "note",
]


def log(message: str) -> None:
    """所有关键步骤同时进入 stdout，由外层 tee 写入 run_v1.log。"""
    print(message, flush=True)


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_clean_checkpoint() -> dict:
    """只读加载课程已训练 checkpoint；不在原目录写任何文件。"""
    return torch.load(CKPT, map_location="cpu", weights_only=False)


def model_from_state(state: dict, device: torch.device | str = "cpu") -> MiniSimVP:
    model = MiniSimVP.from_state_dict(state)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def clone_state(state: dict) -> dict:
    return {name: tensor.detach().cpu().clone() for name, tensor in state.items()}


def parameter_stats(state: dict) -> dict:
    """生成只含权重数值的逐层报告；奇异值全部在 CPU 上计算。"""
    result = {}
    for name, tensor in state.items():
        value = tensor.detach().cpu().float()
        flat = value.reshape(-1)
        info = {
            "shape": list(value.shape),
            "numel": int(value.numel()),
            "mean": float(flat.mean()),
            "std_population": float(flat.std(unbiased=False)),
            "frobenius": float(flat.norm()),
            "zero_fraction": float((flat == 0).float().mean()),
            "singular_values_top3": None,
            "numerical_rank": None,
            "effective_rank": None,
        }
        if value.dim() >= 2:
            matrix = value.reshape(value.shape[0], -1)
            singular = torch.linalg.svdvals(matrix)
            info["singular_values_top3"] = [float(v) for v in singular[:3]]
            info["numerical_rank"] = int(torch.linalg.matrix_rank(matrix))
            if singular.numel() and float(singular.max()) > 0:
                scaled = (singular / singular.max()).clamp_min(1e-12)
                info["effective_rank"] = float(scaled.pow(2).sum() / scaled.pow(4).sum())
            else:
                info["effective_rank"] = 0.0
        result[name] = info
    return result


def architecture_description() -> dict:
    """提示词中的架构说明与真实 state_dict 一一对应。"""
    return {
        "task": "64x64 grayscale sprite motion generation: 4 input frames -> 8 future frames",
        "input_shape": "(N,4,64,64)",
        "output_shape": "(N,8,64,64)",
        "conv2d_count": 7,
        "groupnorm_count": 6,
        "blocks": [
            "stem: Conv2d(4,48,3x3) + GroupNorm(8,48) + ReLU @64x64",
            "enc1: Conv2d(48,96,3x3,stride2) + GroupNorm(8,96) + ReLU @32x32",
            "enc2: Conv2d(96,192,3x3,stride2) + GroupNorm(8,192) + ReLU @16x16",
            "mid: Conv2d(192,192,3x3) + GroupNorm(8,192) + ReLU @16x16",
            "dec1: Conv2d(288,96,3x3) + GroupNorm(8,96) + ReLU @32x32",
            "dec2: Conv2d(144,48,3x3) + GroupNorm(8,48) + ReLU @64x64",
            "head: Conv2d(48,8,3x3) + Sigmoid @64x64",
        ],
        "statistics_note": "std_population uses denominator N; singular values flatten Conv2d to (out,in*k*k); 1-D tensors have null spectral fields.",
    }


@torch.no_grad()
def inject_defects(root: Path) -> tuple[dict, dict]:
    """分别注入三种缺陷并保存 damaged_{defect}.pt。"""
    checkpoint = load_clean_checkpoint()
    clean_state = checkpoint["model_state"]
    total = sum(t.numel() for t in clean_state.values())
    assert total == TOTAL_PARAMS, (total, TOTAL_PARAMS)
    damaged_states = {}
    injection_records = {}
    for defect in DEFECTS:
        model = model_from_state(clean_state, "cpu")
        if defect == "lowrank":
            operation = svd_lowrank(model, "mid.0", rank_ratio=0.15)
        elif defect == "prune":
            operation = magnitude_prune(model, "enc2.0.weight", sparsity=0.50)
        else:
            operation = gn_gain_rescale(model, "*", scale=0.1)
        state = clone_state(model.state_dict())
        damaged_states[defect] = state
        changed = int(sum((state[n] != clean_state[n]).sum() for n in state))
        record = {"defect": defect, "operation": operation, "changed_elements": changed,
                  "changed_fraction": changed / TOTAL_PARAMS}
        injection_records[defect] = record
        out = copy.deepcopy(checkpoint)
        out["model_state"] = state
        out["v1_damage"] = record
        target = root / "states" / f"damaged_{defect}.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, target)
        log("injection " + json.dumps(record, ensure_ascii=False))
        log("checkpoint_saved defect=%s path=%s" % (defect, target))
    return damaged_states, injection_records


@torch.no_grad()
def evaluate_state(state: dict, x: torch.Tensor, y: torch.Tensor, device: torch.device,
                   batch_size: int = 32) -> dict:
    """复用上游 evaluate_batch，按样本数加权汇总 300 条验证样本。"""
    model = model_from_state(state, device)
    totals = {"mse": 0.0, "psnr": 0.0, "ssim": 0.0}
    count = 0
    for start in range(0, len(x), batch_size):
        xb = x[start:start + batch_size].to(device)
        yb = y[start:start + batch_size].to(device)
        metrics = evaluate_batch(model(xb), yb)
        batch_n = len(xb)
        for key in totals:
            totals[key] += float(metrics[key]) * batch_n
        count += batch_n
    assert count == 300, "本工单固定使用全部 300 条验证样本"
    return {key: value / count for key, value in totals.items()}


def load_val() -> tuple[torch.Tensor, torch.Tensor]:
    frames = np.load(VAL_NPZ)["frames"]
    assert frames.shape == (300, 12, 64, 64), frames.shape
    x = torch.from_numpy(frames[:, :4].astype(np.float32) / 255.0)
    y = torch.from_numpy(frames[:, 4:12].astype(np.float32) / 255.0)
    return x, y


def _target_names(state: dict, defect_type: str, layer: str) -> list[str]:
    """严格按 LLM 的 defect_type/layer 选择参数，不读取 ground truth。"""
    layer = layer.strip()
    if layer.endswith(".weight"):
        layer = layer[:-7]
    if defect_type == "gn_scale":
        if layer == "all_gn":
            return [name for name, tensor in state.items()
                    if name.endswith(".1.weight") and tensor.dim() == 1]
        # 若 LLM 把位置写成卷积块，则只修该块的 GN，而非替它改成正确答案。
        candidate = layer.rsplit(".", 1)[0] + ".1.weight"
        return [candidate] if candidate in state else []
    candidate = layer + ".weight"
    if candidate not in state or state[candidate].dim() < 2:
        return []
    return [candidate]


def _match_first_two_moments(filled: torch.Tensor, observed: torch.Tensor,
                             reference: dict) -> torch.Tensor:
    """仅调整补全位置，使全张量均值和二阶矩匹配原始统计。"""
    result = filled.clone()
    missing = ~observed
    if not missing.any():
        return result
    n = result.numel()
    observed_sum = float(result[observed].sum())
    desired_missing_mean = (n * reference["mean"] - observed_sum) / int(missing.sum())
    current = result[missing]
    zero_mean = current - current.mean()
    result[missing] = zero_mean + desired_missing_mean
    target_second = n * (reference["std_population"] ** 2 + reference["mean"] ** 2)
    observed_second = float(result[observed].pow(2).sum())
    mean_second = int(missing.sum()) * desired_missing_mean ** 2
    residual = max(0.0, target_second - observed_second - mean_second)
    centered_second = float(zero_mean.pow(2).sum())
    if centered_second > 0:
        scale = math.sqrt(residual / centered_second)
        result[missing] = desired_missing_mean + zero_mean * scale
    return result


def _lowrank_candidate(weight: torch.Tensor, reference: dict) -> tuple[torch.Tensor, dict]:
    """无数据谱修复：保留现有谱方向，并用残差能量外推被截断的尾部。

    原始 top-3/Frobenius 等统计可约束谱能量，但不能恢复丢失的奇异向量；
    因而这只是近似修复，绝不与 oracle 精确还原混为一谈。
    """
    shape = weight.shape
    matrix = weight.float().reshape(shape[0], -1)
    u, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    threshold = float(singular.max()) * max(matrix.shape) * 1e-6
    rank = max(1, int((singular > threshold).sum()))
    rank = min(rank, len(singular) - 1) if len(singular) > 1 else 1
    kept = singular.clone()
    for index, value in enumerate(reference.get("singular_values_top3") or []):
        if index < len(kept):
            kept[index] = float(value)
    residual = max(0.0, reference["frobenius"] ** 2 - float(kept.pow(2).sum()))
    tail_n = len(singular) - rank
    meta = {"observed_rank": int((singular > threshold).sum()), "tail_n": tail_n,
            "residual_energy": residual}
    if tail_n > 0 and residual > 0:
        if rank > 1:
            ratios = kept[1:rank] / kept[:rank - 1].clamp_min(1e-12)
            decay = float(ratios[-min(8, len(ratios)):].median().clamp(0.05, 0.995))
        else:
            decay = 0.9
        raw = kept[rank - 1] * torch.pow(torch.tensor(decay), torch.arange(1, tail_n + 1).float())
        raw = raw.clamp_min(1e-12)
        tail = raw * math.sqrt(residual / float(raw.pow(2).sum()))
        # 单调约束下重新分配超出上一奇异值的能量。
        cap = float(kept[rank - 1])
        for _ in range(8):
            over = tail > cap
            if not over.any():
                break
            tail = tail.clamp(max=cap)
            remaining = max(0.0, residual - float(tail.pow(2).sum()))
            free = tail < cap - 1e-12
            if remaining <= 0 or not free.any():
                break
            free_energy = float(tail[free].pow(2).sum())
            tail[free] *= math.sqrt((free_energy + remaining) / max(1e-12, free_energy))
        repaired_s = torch.cat([kept[:rank], tail])
    else:
        repaired_s = kept
    candidate = (u[:, :len(repaired_s)] * repaired_s) @ vh[:len(repaired_s)]
    candidate = candidate.reshape(shape).to(weight.dtype)
    # 全局均值统计是允许使用的信息；只加常数，不读取原始张量。
    candidate = candidate + (reference["mean"] - float(candidate.mean()))
    meta["candidate_frobenius"] = float(candidate.norm())
    return candidate, meta


def _prune_candidate(weight: torch.Tensor, reference: dict) -> tuple[torch.Tensor, dict]:
    """无数据矩阵补全：观察到的非零权重保持不变，仅补全被剪位置。"""
    shape = weight.shape
    matrix = weight.float().reshape(shape[0], -1)
    observed = matrix != 0
    missing = ~observed
    if not missing.any():
        return weight.clone(), {"missing": 0, "iterations": 0}
    effective = reference.get("effective_rank") or 16.0
    rank = max(8, min(96, int(round(effective)), min(matrix.shape) - 1))
    filled = matrix.clone()
    filled[missing] = reference["mean"]
    iterations = 20
    for _ in range(iterations):
        u, singular, vh = torch.linalg.svd(filled, full_matrices=False)
        approximation = (u[:, :rank] * singular[:rank]) @ vh[:rank]
        filled[missing] = approximation[missing]
        filled[observed] = matrix[observed]
    filled = _match_first_two_moments(filled, observed, reference)
    candidate = filled.reshape(shape).to(weight.dtype)
    return candidate, {"missing": int(missing.sum()), "completion_rank": rank,
                       "iterations": iterations}


@torch.no_grad()
def llm_repair(damaged: dict, diagnosis: dict, original_stats: dict,
               seed: int = SEED) -> tuple[dict, dict]:
    """按诊断映射到统一的无数据近似修复，并施加 3% 全局编辑预算。"""
    del seed  # 两条修复算法均确定性；保留参数以显式记录实验种子。
    output = clone_state(damaged)
    defect_type = str(diagnosis.get("defect_type", "unknown"))
    layer = str(diagnosis.get("layer", "unknown"))
    confidence = float(diagnosis.get("confidence", 0.0) or 0.0)
    note = {"defect_type": defect_type, "layer": layer, "confidence": confidence,
            "budget": MAX_EDIT, "targets": [], "algorithm": "none", "edit_count": 0}
    if defect_type == "unknown" or layer == "unknown" or confidence < 0.3:
        note["algorithm"] = "no_op_low_confidence_or_unknown"
        return output, note
    targets = _target_names(output, defect_type, layer)
    note["targets"] = targets
    if not targets:
        note["algorithm"] = "no_op_invalid_target"
        return output, note

    candidates = {}
    details = {}
    for name in targets:
        reference = original_stats[name]
        if defect_type == "lowrank":
            candidate, detail = _lowrank_candidate(output[name], reference)
        elif defect_type == "prune":
            candidate, detail = _prune_candidate(output[name], reference)
        elif defect_type == "gn_scale":
            current_norm = float(output[name].float().norm())
            scale = reference["frobenius"] / current_norm if current_norm > 0 else 1.0
            candidate = output[name] * scale
            detail = {"gain_scale": scale}
        else:
            return output, {**note, "algorithm": "no_op_unsupported_defect"}
        candidates[name] = candidate
        details[name] = detail

    # 在目标参数的全量候选中只落实绝对变化最大的前 budget 个元素。
    deltas = torch.cat([(candidates[name] - output[name]).reshape(-1).abs() for name in targets])
    target_numel = int(deltas.numel())
    budget = min(MAX_EDIT, target_numel)
    if budget < target_numel:
        threshold = torch.topk(deltas, budget, largest=True).values[-1]
    else:
        threshold = torch.tensor(0.0)
    changed = 0
    for name in targets:
        delta = candidates[name] - output[name]
        mask = delta.abs() >= threshold
        # topk 阈值并列时仍精确限制预算；按扁平索引确定性截断。
        indices = torch.nonzero(mask.reshape(-1), as_tuple=False).reshape(-1)
        if len(indices) > budget - changed:
            order = torch.argsort(delta.reshape(-1).abs()[indices], descending=True)
            indices = indices[order[:budget - changed]]
        flat = output[name].reshape(-1)
        flat[indices] = candidates[name].reshape(-1)[indices]
        changed += int((flat != damaged[name].reshape(-1)).sum())
    note.update({"algorithm": "weight_only_" + defect_type, "details": details,
                 "edit_count": changed, "edit_frac": changed / TOTAL_PARAMS,
                 "target_numel": target_numel})
    return output, note


@torch.no_grad()
def random_repair(damaged: dict, edit_count: int, seed: int = SEED) -> tuple[dict, dict]:
    """随机控制：编辑数与主 LLM 臂相同，位置均匀随机，扰动为各张量 0.1 std。"""
    output = clone_state(damaged)
    generator = torch.Generator().manual_seed(seed)
    count = min(edit_count if edit_count > 0 else MAX_EDIT, TOTAL_PARAMS)
    selected = torch.randperm(TOTAL_PARAMS, generator=generator)[:count]
    offset = 0
    actual = 0
    for name, tensor in output.items():
        n = tensor.numel()
        local = selected[(selected >= offset) & (selected < offset + n)] - offset
        if len(local):
            flat = tensor.reshape(-1)
            std = float(flat.float().std(unbiased=False))
            sigma = max(0.01, 0.1 * std)
            noise = torch.randn(len(local), generator=generator, dtype=flat.dtype) * sigma
            flat[local] += noise
            actual += int((flat[local] != damaged[name].reshape(-1)[local]).sum())
        offset += n
    assert offset == TOTAL_PARAMS
    return output, {"algorithm": "uniform_random_position_0.1_tensor_std", "edit_count": actual,
                    "edit_frac": actual / TOTAL_PARAMS, "requested_edit_count": count, "seed": seed}


def count_edits(before: dict, after: dict) -> int:
    return int(sum((before[name] != after[name]).sum() for name in before))


def save_state_checkpoint(path: Path, state: dict, source: dict, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output = copy.deepcopy(source)
    output["model_state"] = clone_state(state)
    output["v1_repair"] = metadata
    torch.save(output, path)


def _font(size: int = 15):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _panel(frame: torch.Tensor, title: str, upscale: int = 3) -> Image.Image:
    array = (frame.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
    image = Image.fromarray(array).resize((64 * upscale, 64 * upscale), Image.Resampling.NEAREST).convert("RGB")
    canvas = Image.new("RGB", (image.width, image.height + 22), (12, 12, 12))
    canvas.paste(image, (0, 22))
    ImageDraw.Draw(canvas).text((4, 3), title, fill=(240, 240, 240), font=_font())
    return canvas


@torch.no_grad()
def predict_demo(state: dict, device: torch.device) -> dict:
    """对四个动作使用完全相同的 4 帧条件，直接生成 8 帧。"""
    model = model_from_state(state, device)
    predictions = {}
    for motion, bg, seed in MOTIONS:
        seed_frames = sprite_drama.make_seed(motion=motion, character="hero", bg_kind=bg, seed=seed, n=4)
        x = torch.from_numpy(seed_frames.astype(np.float32) / 255.0).unsqueeze(0).to(device)
        predictions[motion] = model(x)[0].cpu()
    return predictions


def _save_gif(path: Path, frames: list[Image.Image]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=125, loop=0, disposal=2)


@torch.no_grad()
def generate_videos(root: Path, clean: dict, state_groups: dict, device: torch.device) -> list[dict]:
    """生成每动作单独 GIF，以及四动作纵向排列的主并排 GIF。"""
    demo = root / "demo"
    demo.mkdir(parents=True, exist_ok=True)
    all_predictions = {}
    manifest = []
    for defect, states in state_groups.items():
        groups = {"clean": clean, **states}
        predictions = {label: predict_demo(state, device) for label, state in groups.items()}
        all_predictions[defect] = predictions
        for label, by_motion in predictions.items():
            for motion, _, _ in MOTIONS:
                frames = [_panel(frame, f"{motion} | {label}", upscale=2) for frame in by_motion[motion]]
                relative = Path("clips") / defect / f"{label}_{motion}.gif"
                _save_gif(demo / relative, frames)
                manifest.append({"defect": defect, "motion": motion, "state": label,
                                 "path": str(relative).replace("\\", "/"), "n_frames": 8})

        comparisons = {
            "before": ("clean", "damaged"),
            "after_llm": ("clean", "damaged", "llm"),
            "after_llm_deepseek": ("clean", "damaged", "llm_deepseek"),
            "after_random": ("clean", "damaged", "random"),
            "after_oracle": ("clean", "damaged", "oracle"),
        }
        for suffix, labels in comparisons.items():
            frames = []
            for frame_index in range(8):
                rows = []
                for motion, _, _ in MOTIONS:
                    panels = [_panel(predictions[label][motion][frame_index], f"{motion} | {label}")
                              for label in labels]
                    row = Image.new("RGB", (sum(p.width for p in panels), panels[0].height), (0, 0, 0))
                    x = 0
                    for panel in panels:
                        row.paste(panel, (x, 0))
                        x += panel.width
                    rows.append(row)
                combined = Image.new("RGB", (rows[0].width, sum(row.height for row in rows)), (0, 0, 0))
                y = 0
                for row in rows:
                    combined.paste(row, (0, y))
                    y += row.height
                frames.append(combined)
            path = demo / f"{defect}_{suffix}.gif"
            _save_gif(path, frames)
            if suffix == "after_llm":
                frames[4].save(demo / f"{defect}_contact.png")
            log("gif_saved defect=%s comparison=%s path=%s frames=8 size=%s" %
                (defect, suffix, path, frames[0].size))
    write_csv(demo / "video_manifest.csv", ["defect", "motion", "state", "path", "n_frames"], manifest)
    return manifest


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
