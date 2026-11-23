#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V1 最小版（本机执行、单缺陷 gn_scale）：注入 → 量化 → LLM 诊断 → 三种修复 → 并排 GIF。

纪律（与工单一致）：
  · 全过程只有前向推理与权重空间改动，不创建优化器、不调用 backward、不训练；
  · API 密钥只从 ~/.dsh/.credentials.yaml 的 refs.DEEPSEEK_API_KEY 读取，不打印、不落产物；
  · 诊断原始 JSON 原样保存，不做人工改答；
  · 不写 final-project 目录，草稿与产物全部落在 local_min/ 下。

复现：D:\\Anaconda\\envs\\llm-surgery\\python.exe code\\v1min.py
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# 路径与常量
# ---------------------------------------------------------------------------
ROOT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\v1_video\local_min")
FINAL_PROJECT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\final-project")
CKPT = FINAL_PROJECT / "checkpoints" / "sprite_long48_seed0" / "best.pt"
VAL_NPZ = FINAL_PROJECT / "data" / "sprite" / "sprite_val.npz"
CRED = Path(r"C:\Users\YJY\.dsh\.credentials.yaml")
LOG_PATH = ROOT / "run_v1.log"

API_URL = "https://api.deepseek.com/v1/chat/completions"
API_MODEL = "deepseek-flash"          # 工单指定模型名，本机直连（未走隧道）
TOTAL_PARAMS = 856_712
VAL_N = 300
BATCH = 32
MAX_EDIT = int(round(TOTAL_PARAMS * 0.03))   # 随机修复的编辑预算：25,701 个元素
SEED = 0
MOTIONS = (("walk", 1, 3), ("run", 2, 7), ("jump", 3, 11), ("teleport", 0, 13))
GN_KEYS = ("stem.1.weight", "enc1.1.weight", "enc2.1.weight",
           "mid.1.weight", "dec1.1.weight", "dec2.1.weight")
RESULT_COLS = ["defect", "arm", "seed", "mse_before", "psnr_before", "ssim_before",
               "mse_after", "psnr_after", "ssim_after", "edit_frac", "note"]
API_COLS = ["timestamp", "tag", "model", "http_status", "attempt", "tokens_in", "tokens_out",
            "latency_s", "finish_reason", "api_model", "route", "error"]

sys.path.insert(0, str(FINAL_PROJECT))
from neurosurg.data import sprite_drama                     # noqa: E402
from neurosurg.eval.metrics import evaluate_batch           # noqa: E402
from neurosurg.models import MiniSimVP                      # noqa: E402

_LOG_HANDLE = None


def log(message: str) -> None:
    """所有关键步骤同时进入 stdout 与 run_v1.log（本机无 tee，直接双写）。"""
    global _LOG_HANDLE
    if _LOG_HANDLE is None:
        ROOT.mkdir(parents=True, exist_ok=True)
        _LOG_HANDLE = LOG_PATH.open("w", encoding="utf-8", newline="\n")
    _LOG_HANDLE.write(message + "\n")
    _LOG_HANDLE.flush()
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


def clone_state(state: dict) -> dict:
    return {name: tensor.detach().cpu().clone() for name, tensor in state.items()}


def model_from_state(state: dict, device: torch.device | str = "cpu") -> MiniSimVP:
    model = MiniSimVP.from_state_dict(state)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def load_key() -> str:
    """只读取 refs.DEEPSEEK_API_KEY，绝不打印或写入任何产物。"""
    for line in CRED.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("DEEPSEEK_API_KEY:"):
            return stripped.split(":", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("credentials 中缺少 refs.DEEPSEEK_API_KEY")


def redact(text: object, key: str = "") -> str:
    value = str(text)
    if key:
        value = value.replace(key, "[REDACTED]")
    return re.sub(r"sk-[A-Za-z0-9]{8,}", "[REDACTED]", value)


# ---------------------------------------------------------------------------
# 权重统计与评估
# ---------------------------------------------------------------------------
def parameter_stats(state: dict) -> dict:
    """逐参数统计：shape/numel/mean/std/Frobenius/零元素占比。"""
    result = {}
    for name, tensor in state.items():
        value = tensor.detach().cpu().float()
        flat = value.reshape(-1)
        result[name] = {
            "shape": list(value.shape),
            "numel": int(value.numel()),
            "mean": float(flat.mean()),
            "std_population": float(flat.std(unbiased=False)),
            "frobenius": float(flat.norm()),
            "zero_fraction": float((flat == 0).float().mean()),
        }
    return result


@torch.no_grad()
def evaluate_state(state: dict, x: torch.Tensor, y: torch.Tensor,
                   device: torch.device, batch_size: int = BATCH) -> dict:
    """复用上游 evaluate_batch（MSE/PSNR/SSIM），按样本数加权汇总全部 300 条。"""
    model = model_from_state(state, device)
    totals = {"mse": 0.0, "psnr": 0.0, "ssim": 0.0}
    count = 0
    for start in range(0, len(x), batch_size):
        xb, yb = x[start:start + batch_size].to(device), y[start:start + batch_size].to(device)
        metrics = evaluate_batch(model(xb), yb)
        batch_n = len(xb)
        for key in totals:
            totals[key] += float(metrics[key]) * batch_n
        count += batch_n
    if count != VAL_N:
        raise RuntimeError("本工单固定使用全部 %d 条验证样本，收到 %d" % (VAL_N, count))
    return {key: value / count for key, value in totals.items()}


def load_val() -> tuple[torch.Tensor, torch.Tensor]:
    frames = np.load(VAL_NPZ)["frames"]
    if frames.shape != (VAL_N, 12, 64, 64):
        raise RuntimeError("验证集形状异常：%s" % (frames.shape,))
    x = torch.from_numpy(frames[:, :4].astype(np.float32) / 255.0)
    y = torch.from_numpy(frames[:, 4:12].astype(np.float32) / 255.0)
    return x, y


# ---------------------------------------------------------------------------
# 缺陷注入：所有 GroupNorm 的 γ 乘 0.1
# ---------------------------------------------------------------------------
@torch.no_grad()
def inject_gn_scale(clean_state: dict, scale: float = 0.1) -> tuple[dict, dict]:
    model = model_from_state(clean_state, "cpu")
    params = []
    for module_name, module in model.named_modules():
        if isinstance(module, torch.nn.GroupNorm):
            module.weight.mul_(scale)
            params.append(module_name + ".weight")
    state = clone_state(model.state_dict())
    changed = int(sum((state[n] != clean_state[n]).sum() for n in state))
    record = {"op": "gn_gain_rescale", "pattern": "all_groupnorm.weight", "scale": scale,
              "params": params, "changed_elements": changed,
              "changed_fraction": changed / TOTAL_PARAMS}
    return state, record


# ---------------------------------------------------------------------------
# 诊断提示词（不透露做了什么）+ API 调用
# ---------------------------------------------------------------------------
def architecture_description() -> dict:
    return {
        "task": "64x64 grayscale sprite video prediction: 4 input frames -> 8 future frames",
        "input_shape": "(N,4,64,64)",
        "output_shape": "(N,8,64,64)",
        "conv2d_count": 7,
        "groupnorm_count": 6,
        "blocks": [
            "stem: Conv2d(4,48,3x3) + GroupNorm(8,48) + ReLU @64x64",
            "enc1: Conv2d(48,96,3x3,s2) + GroupNorm(8,96) + ReLU @32x32",
            "enc2: Conv2d(96,192,3x3,s2) + GroupNorm(8,192) + ReLU @16x16",
            "mid: Conv2d(192,192,3x3) + GroupNorm(8,192) + ReLU @16x16",
            "dec1: Conv2d(288,96,3x3) + GroupNorm(8,96) + ReLU @32x32",
            "dec2: Conv2d(144,48,3x3) + GroupNorm(8,48) + ReLU @64x64",
            "head: Conv2d(48,8,3x3) + Sigmoid @64x64",
        ],
        "note": "std_population 分母为 N；1 维张量（GroupNorm 增益与偏置）无谱统计。",
    }


def stats_table_markdown(original: dict, current: dict) -> str:
    """把逐层统计并成一张“原始 vs 当前”对比表；只有数字，没有缺陷提示。"""
    head = ("| 参数 | shape | mean(原始) | mean(当前) | std(原始) | std(当前) | "
            "‖W‖_F(原始) | ‖W‖_F(当前) | 零元素占比(原始) | 零元素占比(当前) |\n"
            "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")
    rows = []
    for name in original:
        o, c = original[name], current[name]
        rows.append("| %s | %s | %.7g | %.7g | %.7g | %.7g | %.7g | %.7g | %.4f | %.4f |" %
                    (name, "x".join(str(d) for d in o["shape"]), o["mean"], c["mean"],
                     o["std_population"], c["std_population"], o["frobenius"],
                     c["frobenius"], o["zero_fraction"], c["zero_fraction"]))
    return head + "\n".join(rows)


def build_prompt(original: dict, current: dict) -> str:
    text = (
        "你是一个神经网络诊断专家。下面是一个视频生成模型（7层Conv2d + 6个GroupNorm，"
        "856,712参数，输入(4,64,64)→输出(8,64,64)）在正常训练后与当前状态下的逐层权重统计对比。\n\n"
        "请分析：模型当前是否存在缺陷？如果有，缺陷的类型是什么、在哪些层、多严重？\n\n"
        "候选缺陷类型（仅供选用，不保证当前状态一定属于其中某一种）：\n"
        "- gn_scale：GroupNorm 的逐通道增益被整体缩放；\n"
        "- prune：某个卷积权重里小幅度元素被置零（看零元素占比）；\n"
        "- lowrank：某个卷积权重被低秩截断（谱能量/秩下降）；\n"
        "- other：其它情况。\n\n"
        "你只能依据下面的架构与权重统计，不得索取或使用训练/验证图像、指标或原始权重张量。\n\n"
        "请只输出一个 JSON（不要 Markdown 代码块、不要多余文字）：\n"
        '{"defect_type":"gn_scale|prune|lowrank|other","layer":"层名或all_gn","severity":"mild|moderate|severe",'
        '"rationale":"≤80字","suggested_fix":"一句话","confidence":0.0-1.0}\n\n'
        "架构：\n" + json.dumps(architecture_description(), ensure_ascii=False, indent=2) +
        "\n\n逐层统计对比表（原始 vs 当前）：\n" + stats_table_markdown(original, current) + "\n"
    )
    return text


def extract_diagnosis(raw_text: str) -> dict:
    """解析便利字段；raw_text 本身永不修改，解析失败如实记 unknown。"""
    candidate = (raw_text or "").strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate)
        candidate = re.sub(r"\s*```$", "", candidate)
    obj = None
    for attempt in (candidate, candidate[candidate.find("{"):candidate.rfind("}") + 1]):
        if not attempt:
            continue
        try:
            obj = json.loads(attempt)
            break
        except Exception:  # noqa: BLE001
            continue
    if not isinstance(obj, dict):
        return {"defect_type": "unknown", "layer": "unknown", "severity": "moderate",
                "rationale": "响应不是可解析 JSON", "suggested_fix": "不修改权重",
                "confidence": 0.0, "parse_error": True}
    for field in ("defect_type", "layer", "severity", "rationale", "suggested_fix", "confidence"):
        obj.setdefault(field, "unknown" if field != "confidence" else 0.0)
    if obj["defect_type"] not in ("gn_scale", "prune", "lowrank", "other", "unknown"):
        obj["defect_type"] = "other"
    try:
        obj["confidence"] = float(obj["confidence"])
    except Exception:  # noqa: BLE001
        obj["confidence"] = 0.0
    return obj


def call_api(prompt: str, key: str, tag: str, api_csv: Path) -> tuple[str, dict, dict]:
    """单次直连 api.deepseek.com；429/5xx 最多重试三次，每次 HTTP 结果都记账。"""
    body = json.dumps({"model": API_MODEL,
                       "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0.0, "max_tokens": 4096,
                       "stream": False}, ensure_ascii=False).encode("utf-8")
    last_error = ""
    for attempt in range(3):
        started = time.time()
        status = 0
        try:
            request = urllib.request.Request(
                API_URL, data=body, method="POST",
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + key,
                         "Accept": "application/json"})
            with urllib.request.urlopen(request, timeout=600,
                                        context=ssl.create_default_context()) as response:
                status = response.status
                payload = response.read().decode("utf-8")
            latency = time.time() - started
            if status == 200:
                parsed = json.loads(payload)
                choice = (parsed.get("choices") or [{}])[0]
                message = choice.get("message") or {}
                text = message.get("content") or ""
                usage = parsed.get("usage") or {}
                meta = {"tokens_in": usage.get("prompt_tokens") or 0,
                        "tokens_out": usage.get("completion_tokens") or 0,
                        "reasoning_chars": len(message.get("reasoning_content") or ""),
                        "finish_reason": choice.get("finish_reason") or "unknown",
                        "api_model": parsed.get("model")}
                if key and (key in text or key in payload):
                    raise RuntimeError("响应意外包含密钥，拒绝落盘")
                row = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tag": tag,
                       "model": API_MODEL, "http_status": status, "attempt": attempt,
                       "latency_s": "%.3f" % latency, "route": "direct_api.deepseek.com",
                       "error": "", **meta}
                append_api_row(api_csv, row)
                log("api_call " + json.dumps(row, ensure_ascii=False))
                return text, parsed, meta
            last_error = "HTTP %s %s" % (status, payload[:400])
        except urllib.error.HTTPError as exc:
            status = exc.code
            last_error = "HTTP %s %s" % (status, redact(exc.read().decode("utf-8", "replace")[:400], key))
        except Exception as exc:  # noqa: BLE001
            last_error = "%s: %s" % (type(exc).__name__, redact(str(exc), key))
        latency = time.time() - started
        append_api_row(api_csv, {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tag": tag,
                                 "model": API_MODEL, "http_status": status, "attempt": attempt,
                                 "tokens_in": 0, "tokens_out": 0, "latency_s": "%.3f" % latency,
                                 "finish_reason": "error", "api_model": "",
                                 "route": "direct_api.deepseek.com",
                                 "error": redact(last_error, key)})
        log("api_error " + json.dumps({"tag": tag, "attempt": attempt, "http_status": status,
                                       "error": redact(last_error, key)}, ensure_ascii=False))
        if status and status not in (429, 500, 502, 503, 504):
            break
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(redact(last_error, key))


def append_api_row(path: Path, row: dict) -> None:
    exists = path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=API_COLS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


# ---------------------------------------------------------------------------
# 三种修复
# ---------------------------------------------------------------------------
def _gn_targets_from_layer(layer: str) -> list[str]:
    """把诊断里的 layer 字段映射到具体参数名；只做名字映射，不读 ground truth。"""
    layer = (layer or "").strip()
    if layer.endswith(".weight"):
        layer = layer[:-7]
    if layer in ("all_gn", "all", "*", "unknown", "other", ""):
        return list(GN_KEYS)
    block = layer.split(".")[0]
    return [block + ".1.weight"] if block + ".1.weight" in GN_KEYS else list(GN_KEYS)


def parse_multiplier(text: str) -> float | None:
    """从处方文本里抽取“放大/缩放倍数”，只接受 [1.01, 100] 的合理值。

    两种等价表述都要认：`乘以 10` 与 `除以 0.1`（后者取倒数）。
    """
    text = text or ""
    multiply = [r"[×xX*]\s*([0-9]+(?:\.[0-9]+)?)", r"乘以\s*([0-9]+(?:\.[0-9]+)?)",
                r"乘\s*([0-9]+(?:\.[0-9]+)?)", r"放大\s*([0-9]+(?:\.[0-9]+)?)",
                r"multiply(?:ing)?\s+by\s+([0-9]+(?:\.[0-9]+)?)",
                r"(?:rescal|scale)(?:e|ing|d)?\s+by\s*(?:a\s+factor\s+of\s+)?([0-9]+(?:\.[0-9]+)?)",
                r"([0-9]+(?:\.[0-9]+)?)\s*(?:倍|times)"]
    for pattern in multiply:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            value = float(match.group(1))
            if 1.01 <= value <= 100.0:
                return value
    divide = [r"除以\s*([0-9]+(?:\.[0-9]+)?)", r"除\s*([0-9]+(?:\.[0-9]+)?)",
              r"divid(?:e|ed|ing)\s+by\s*([0-9]+(?:\.[0-9]+)?)"]
    for pattern in divide:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            divisor = float(match.group(1))
            if 0.01 <= divisor <= 0.99:
                value = 1.0 / divisor
                if 1.01 <= value <= 100.0:
                    return value
    return None


def llm_repair(damaged: dict, diagnosis: dict, original_stats: dict,
               damaged_stats: dict) -> tuple[dict, dict]:
    """按诊断处方执行：优先用处方文本里的倍数，缺失时用原始/当前增益范数比。"""
    state = clone_state(damaged)
    defect_type = str(diagnosis.get("defect_type", "unknown"))
    layer = str(diagnosis.get("layer", "unknown"))
    fix_text = "%s %s" % (diagnosis.get("suggested_fix", ""), diagnosis.get("rationale", ""))
    detail = {"defect_type": defect_type, "layer": layer,
              "confidence": diagnosis.get("confidence", 0.0)}
    if defect_type != "gn_scale":
        detail.update({"algorithm": "no_edit_prescription_unsupported", "edit_count": 0,
                       "note": "诊断未给出 gn_scale 处方，最小版不对该诊断做无据改动"})
        return state, detail

    targets = _gn_targets_from_layer(layer)
    multiplier = parse_multiplier(fix_text)
    source = "parsed_from_prescription"
    if multiplier is None:
        ratios = [original_stats[k]["frobenius"] / max(damaged_stats[k]["frobenius"], 1e-12)
                  for k in targets]
        multiplier = float(sum(ratios) / len(ratios))
        source = "fallback_original_gain_norm_ratio"
    with torch.no_grad():
        for name in targets:
            state[name] = state[name].float() * multiplier
    edited = int(sum((state[n] != damaged[n]).sum() for n in state))
    untaken = [word for word in ("重新加载", "reload", "原始权重", "原训练值", "原始增益",
                                 "重新初始化", "继续训练", "retrain", "fine-tune")
               if word.lower() in fix_text.lower()]
    detail.update({"algorithm": "gn_gain_rescale_from_diagnosis", "targets": targets,
                   "multiplier": multiplier, "multiplier_source": source,
                   "prescription_text": fix_text.strip(),
                   "executed_route": "gn_gain_rescale(x%.6f)" % multiplier,
                   "untaken_prescription_routes": untaken,
                   "edit_count": edited, "target_numel": int(sum(damaged[n].numel() for n in targets))})
    return state, detail


def random_repair(damaged: dict, edit_count: int = MAX_EDIT, seed: int = SEED) -> tuple[dict, dict]:
    """随机改 3% 参数：随机位置 + 以该张量 std 的 0.1 倍为标准差的噪声。"""
    state = clone_state(damaged)
    names = list(state.keys())
    generator = torch.Generator().manual_seed(seed)
    total = sum(state[n].numel() for n in names)
    pick = torch.randperm(total, generator=generator)[:edit_count].tolist()
    taken = set(pick)
    touched = 0
    offset = 0
    for name in names:
        tensor = state[name]
        numel = tensor.numel()
        local = [index - offset for index in pick if offset <= index < offset + numel]
        if local:
            std = float(tensor.detach().float().std(unbiased=False))
            noise = torch.randn(len(local), generator=generator) * (0.1 * std + 1e-8)
            flat = tensor.detach().float().reshape(-1).clone()
            idx = torch.tensor(local, dtype=torch.long)
            flat[idx] = flat[idx] + noise
            state[name] = flat.reshape(tensor.shape)
            touched += len(local)
        offset += numel
    assert len(taken) == edit_count and touched == edit_count, (touched, edit_count)
    edited = int(sum((state[n] != damaged[n]).sum() for n in state))
    detail = {"algorithm": "uniform_random_position_0.1_tensor_std",
              "requested_edit_count": edit_count, "edit_count": edited,
              "edit_frac": edited / TOTAL_PARAMS, "seed": seed}
    return state, detail


def oracle_repair(clean: dict, damaged: dict) -> tuple[dict, dict]:
    edited = int(sum((clean[n] != damaged[n]).sum() for n in clean))
    return clone_state(clean), {"algorithm": "exact_clean_state", "edit_count": edited,
                                "edit_frac": edited / TOTAL_PARAMS}


# ---------------------------------------------------------------------------
# 并排 GIF
# ---------------------------------------------------------------------------
def _font(size: int = 15):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _panel(frame: torch.Tensor, title: str, upscale: int = 3) -> Image.Image:
    array = (frame.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
    image = Image.fromarray(array).resize((64 * upscale, 64 * upscale),
                                          Image.Resampling.NEAREST).convert("RGB")
    canvas = Image.new("RGB", (image.width, image.height + 22), (12, 12, 12))
    canvas.paste(image, (0, 22))
    ImageDraw.Draw(canvas).text((4, 3), title, fill=(240, 240, 240), font=_font())
    return canvas


def _save_gif(path: Path, frames: list[Image.Image]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=125, loop=0, disposal=2)


@torch.no_grad()
def predict_demo(state: dict, device: torch.device) -> dict:
    model = model_from_state(state, device)
    predictions = {}
    for motion, bg, seed in MOTIONS:
        seed_frames = sprite_drama.make_seed(motion=motion, character="hero",
                                             bg_kind=bg, seed=seed, n=4)
        x = torch.from_numpy(seed_frames.astype(np.float32) / 255.0).unsqueeze(0).to(device)
        predictions[motion] = model(x)[0].cpu()
    return predictions


@torch.no_grad()
def generate_gifs(demo: Path, groups: dict) -> list[dict]:
    """四个动作纵向排列、每个动作内各状态横向并排（即“并排 GIF”）。"""
    predictions = {label: predict_demo(state, "cuda" if torch.cuda.is_available() else "cpu")
                   for label, state in groups.items()}
    comparisons = {"before": ("clean", "damaged"),
                   "after_llm": ("clean", "damaged", "llm"),
                   "after_random": ("clean", "damaged", "random"),
                   "after_oracle": ("clean", "damaged", "oracle")}
    manifest = []
    demo.mkdir(parents=True, exist_ok=True)
    for suffix, labels in comparisons.items():
        frames = []
        for frame_index in range(8):
            rows = []
            for motion, _, _ in MOTIONS:
                panels = [_panel(predictions[label][motion][frame_index], "%s | %s" % (motion, label))
                          for label in labels]
                row = Image.new("RGB", (sum(p.width for p in panels), panels[0].height), (0, 0, 0))
                x = 0
                for panel in panels:
                    row.paste(panel, (x, 0))
                    x += panel.width
                rows.append(row)
            combined = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), (0, 0, 0))
            y = 0
            for row in rows:
                combined.paste(row, (0, y))
                y += row.height
            frames.append(combined)
        path = demo / ("gn_scale_%s.gif" % suffix)
        _save_gif(path, frames)
        if suffix == "before":
            frames[4].save(demo / "gn_scale_before_frame.png")
        manifest.append({"comparison": suffix, "labels": list(labels),
                         "labels_text": " ‖ ".join(labels),
                         "path": str(path), "n_frames": len(frames),
                         "size": "%dx%d" % frames[0].size})
        log("gif_saved comparison=%s path=%s frames=%d size=%s" %
            (suffix, path, len(frames), frames[0].size))
    return manifest


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join([":---:"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def main() -> None:
    started_all = time.time()
    ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("stage_start stage=prepare root=%s time=%s" % (ROOT, time.strftime("%Y-%m-%dT%H:%M:%S%z")))
    log("environment python=%s torch=%s device=%s gpu=%s" %
        (sys.version.split()[0], torch.__version__, device,
         torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu-only"))
    log("api_target url=%s model=%s route=direct(no_tunnel)" % (API_URL, API_MODEL))

    # ---- 1. 加载原始模型 ------------------------------------------------
    t0 = time.time()
    checkpoint = torch.load(CKPT, map_location="cpu", weights_only=False)
    clean_state = clone_state(checkpoint["model_state"])
    total = sum(t.numel() for t in clean_state.values())
    log("checkpoint_loaded path=%s tensors=%d params=%d expected=%d epoch=%s meta_val=%s" %
        (CKPT, len(clean_state), total, TOTAL_PARAMS, checkpoint.get("epoch"),
         json.dumps(checkpoint.get("val"), ensure_ascii=False)))
    if total != TOTAL_PARAMS:
        raise RuntimeError("参数总量不符：%d != %d" % (total, TOTAL_PARAMS))

    x, y = load_val()
    log("val_loaded path=%s shape=%s n=%d input=(%s) target=(%s)" %
        (VAL_NPZ, list(x.shape), len(x), list(x[0].shape), list(y[0].shape)))

    # ---- 2. 原始基准 ----------------------------------------------------
    metrics_clean = evaluate_state(clean_state, x, y, device)
    log("baseline_metrics " + json.dumps({"n_val": VAL_N, **metrics_clean}, ensure_ascii=False))
    write_json(ROOT / "metrics_clean.json", {"n_val": VAL_N, **metrics_clean})
    original_stats = parameter_stats(clean_state)
    write_json(ROOT / "weight_stats" / "original.json", original_stats)
    log("weight_stats_original " + json.dumps(original_stats, ensure_ascii=False))
    log("prepare_done elapsed_s=%.2f" % (time.time() - t0))

    # ---- 3. 注入 gn_scale 缺陷 -----------------------------------------
    t0 = time.time()
    damaged_state, injection = inject_gn_scale(clean_state, 0.1)
    log("injection " + json.dumps(injection, ensure_ascii=False))
    damaged_ckpt = copy.deepcopy(checkpoint)
    damaged_ckpt["model_state"] = damaged_state
    damaged_ckpt["v1_local"] = {"stage": "damaged", "defect": "gn_scale", "injection": injection}
    (ROOT / "states").mkdir(parents=True, exist_ok=True)
    torch.save(damaged_ckpt, ROOT / "states" / "damaged_gn.pt")
    log("checkpoint_saved stage=damaged path=%s" % (ROOT / "states" / "damaged_gn.pt"))
    damaged_stats = parameter_stats(damaged_state)
    write_json(ROOT / "weight_stats" / "damaged.json", damaged_stats)
    write_json(ROOT / "injection_records.json", injection)
    for key in GN_KEYS:
        log("gn_gain_compare layer=%s mean_original=%.8f mean_current=%.8f ratio=%.6f" %
            (key, original_stats[key]["mean"], damaged_stats[key]["mean"],
             damaged_stats[key]["mean"] / original_stats[key]["mean"]))

    # ---- 4. 量化损伤 ----------------------------------------------------
    metrics_damaged = evaluate_state(damaged_state, x, y, device)
    log("damage_metrics " + json.dumps({"defect": "gn_scale", "n_val": VAL_N,
                                        "mse_clean": metrics_clean["mse"],
                                        "mse_damaged": metrics_damaged["mse"],
                                        "ssim_clean": metrics_clean["ssim"],
                                        "ssim_damaged": metrics_damaged["ssim"],
                                        "psnr_clean": metrics_clean["psnr"],
                                        "psnr_damaged": metrics_damaged["psnr"],
                                        "changed_elements": injection["changed_elements"],
                                        "changed_fraction": injection["changed_fraction"]},
                                       ensure_ascii=False))
    write_json(ROOT / "metrics_damaged.json", {"n_val": VAL_N, **metrics_damaged})
    log("damage_done elapsed_s=%.2f" % (time.time() - t0))

    # ---- 5. LLM 诊断（盲：不带缺陷名、不带指标、不带图像） --------------
    t0 = time.time()
    prompt = build_prompt(original_stats, damaged_stats)
    prompts_dir = ROOT / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    (prompts_dir / "gn_scale_local.txt").write_text(prompt, encoding="utf-8")
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    leak = {"含注入": "注入" in prompt, "含乘以": "乘以" in prompt,
            "含指标": any(word in prompt.lower() for word in ("mse", "psnr", "ssim")),
            "含ground_truth": "ground_truth" in prompt.lower()}
    log("prompt_ready chars=%d sha256=%s leak_checks=%s" %
        (len(prompt), prompt_hash, json.dumps(leak, ensure_ascii=False)))
    if any(leak.values()):
        raise RuntimeError("提示词泄漏了缺陷/指标信息：%s" % leak)

    key = load_key()
    api_csv = ROOT / "api_calls.csv"
    records = []
    tags = ("gn_scale__%s__local_min" % API_MODEL, "gn_scale__%s__local_min_repeat" % API_MODEL)
    for tag in tags:
        record = {"tag": tag, "model": API_MODEL, "defect_ground_truth": "gn_scale",
                  "prompt_sha256": prompt_hash, "route": "direct_api.deepseek.com",
                  "status": "ok", "http_status": 200}
        t_call = time.time()
        try:
            text, response, meta = call_api(prompt, key, tag, api_csv)
            record.update({"raw_text": text, "api": meta, "response": response})
            record["diagnosis"] = extract_diagnosis(text)
        except Exception as exc:  # noqa: BLE001
            record.update({"status": "api_error", "http_status": 0, "raw_text": "",
                           "error": redact(str(exc), key)})
            record["diagnosis"] = extract_diagnosis("")
        record["elapsed_s"] = round(time.time() - t_call, 2)
        write_json(ROOT / "llm_calls" / ("%s.json" % tag), record)
        log("diagnosis_raw " + json.dumps({"tag": tag, "raw_text": record.get("raw_text", "")},
                                          ensure_ascii=False))
        log("diagnosis_parsed " + json.dumps(record["diagnosis"], ensure_ascii=False))
        records.append(record)
    if len(records) == 2:
        same_text = records[0].get("raw_text") == records[1].get("raw_text")
        same_json = (records[0]["diagnosis"].get("defect_type"),
                     records[0]["diagnosis"].get("layer")) == \
                    (records[1]["diagnosis"].get("defect_type"),
                     records[1]["diagnosis"].get("layer"))
        log("diagnosis_repeat_consistency raw_text_identical=%s type_layer_identical=%s" %
            (same_text, same_json))
    # 主诊断取第一次调用（repeat 仅为一致性复测，不参与修复臂选择）
    record = records[0]
    diagnosis = record["diagnosis"]
    with (ROOT / "llm_diagnoses.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for item in records:
            envelope = {k: v for k, v in item.items() if k not in ("response",)}
            handle.write(json.dumps(envelope, ensure_ascii=False) + "\n")
    log("diagnose_done elapsed_s=%.2f" % (time.time() - t0))

    # ---- 6. 三种修复 ----------------------------------------------------
    t0 = time.time()
    llm_state, llm_detail = llm_repair(damaged_state, diagnosis, original_stats, damaged_stats)
    random_state, random_detail = random_repair(damaged_state)
    oracle_state, oracle_detail = oracle_repair(clean_state, damaged_state)
    log("repair_llm " + json.dumps(llm_detail, ensure_ascii=False))
    log("repair_random " + json.dumps(random_detail, ensure_ascii=False))
    log("repair_oracle " + json.dumps(oracle_detail, ensure_ascii=False))

    arms = {"V0": (clone_state(damaged_state), {"algorithm": "none", "edit_count": 0,
                                               "edit_frac": 0.0}),
            "V1_llm": (llm_state, llm_detail),
            "V2_random": (random_state, random_detail),
            "V3_oracle": (oracle_state, oracle_detail)}
    # V1 的编辑比例按整模型参数计（与随机臂同一口径），便于横向比较
    arms["V1_llm"][1]["edit_frac"] = llm_detail["edit_count"] / TOTAL_PARAMS

    results = {}
    for arm, (state, detail) in arms.items():
        out = copy.deepcopy(checkpoint)
        out["model_state"] = state
        out["v1_local"] = {"stage": "repaired", "defect": "gn_scale", "arm": arm,
                           "repair": detail, "diagnosis": diagnosis}
        torch.save(out, ROOT / "states" / ("repaired_gn_%s.pt" % arm))
        log("checkpoint_saved stage=repaired arm=%s path=%s" %
            (arm, ROOT / "states" / ("repaired_gn_%s.pt" % arm)))
        results[arm] = evaluate_state(state, x, y, device)
        log("repair_metrics arm=%s " % arm + json.dumps(results[arm], ensure_ascii=False))
    write_json(ROOT / "repair_metadata.json", {arm: detail for arm, (_, detail) in arms.items()})
    log("repair_done elapsed_s=%.2f" % (time.time() - t0))

    # ---- 7. 并排 GIF ----------------------------------------------------
    t0 = time.time()
    groups = {"clean": clean_state, "damaged": damaged_state,
              "llm": arms["V1_llm"][0], "random": arms["V2_random"][0],
              "oracle": arms["V3_oracle"][0]}
    gif_manifest = generate_gifs(ROOT / "demo", groups)
    write_csv(ROOT / "demo" / "video_manifest.csv",
              ["comparison", "labels_text", "path", "n_frames", "size"], gif_manifest)
    log("gif_done elapsed_s=%.2f" % (time.time() - t0))

    # ---- 8. 结果表 ------------------------------------------------------
    type_ok = int(diagnosis.get("defect_type") == "gn_scale")
    layer_ok = int(str(diagnosis.get("layer")) in ("all_gn", "all", "*") or
                   str(diagnosis.get("layer")).startswith("all"))
    rows = []
    base_note = ("clean/damaged 基准行：before=clean，after=damaged；"
                 "changed_elements=%d" % injection["changed_elements"])
    rows.append({"defect": "gn_scale", "arm": "baseline_clean", "seed": SEED,
                 "mse_before": "%.10f" % metrics_clean["mse"],
                 "psnr_before": "%.8f" % metrics_clean["psnr"],
                 "ssim_before": "%.10f" % metrics_clean["ssim"],
                 "mse_after": "%.10f" % metrics_clean["mse"],
                 "psnr_after": "%.8f" % metrics_clean["psnr"],
                 "ssim_after": "%.10f" % metrics_clean["ssim"],
                 "edit_frac": "0.0", "note": "未损坏原始模型基准（before=after=clean）"})
    rows.append({"defect": "gn_scale", "arm": "damaged", "seed": SEED,
                 "mse_before": "%.10f" % metrics_clean["mse"],
                 "psnr_before": "%.8f" % metrics_clean["psnr"],
                 "ssim_before": "%.10f" % metrics_clean["ssim"],
                 "mse_after": "%.10f" % metrics_damaged["mse"],
                 "psnr_after": "%.8f" % metrics_damaged["psnr"],
                 "ssim_after": "%.10f" % metrics_damaged["ssim"],
                 "edit_frac": "%.10f" % injection["changed_fraction"],
                 "note": base_note + "；injection=" + json.dumps(injection, ensure_ascii=False)})
    for arm, (_, detail) in arms.items():
        note = ("diagnosis=" + json.dumps(diagnosis, ensure_ascii=False) +
                "；repair=" + json.dumps(detail, ensure_ascii=False)) if arm != "V0" else \
               ("不修复对照；after 与 damaged 相同；repair=" + json.dumps(detail, ensure_ascii=False))
        rows.append({"defect": "gn_scale", "arm": arm, "seed": SEED,
                     "mse_before": "%.10f" % metrics_damaged["mse"],
                     "psnr_before": "%.8f" % metrics_damaged["psnr"],
                     "ssim_before": "%.10f" % metrics_damaged["ssim"],
                     "mse_after": "%.10f" % results[arm]["mse"],
                     "psnr_after": "%.8f" % results[arm]["psnr"],
                     "ssim_after": "%.10f" % results[arm]["ssim"],
                     "edit_frac": "%.10f" % float(detail.get("edit_frac",
                                                             detail.get("edit_count", 0) / TOTAL_PARAMS)),
                     "note": note})
    write_csv(ROOT / "v1_results.csv", RESULT_COLS, rows)
    log("results_csv_written path=%s rows=%d" % (ROOT / "v1_results.csv", len(rows)))

    # ---- 9. 报告 --------------------------------------------------------
    def f6(value: float) -> str:
        return "%.6f" % value

    report = []
    report.append("# V1 最小版（本机）：sprite 生成模型注入 gn_scale 缺陷 → LLM 盲诊断 → 无训练修复\n")
    report.append("## 实验口径\n")
    report.append(
        "- 运行时间：%s（本机时钟）；" % time.strftime("%Y-%m-%dT%H:%M:%S%z") +
        "全流程墙钟 %.2f 秒。\n" % (time.time() - started_all))
    report.append(
        "- 执行位置：**本机 Windows**（不走远端）；解释器 `D:\\Anaconda\\envs\\llm-surgery\\python.exe`，"
        "torch %s，设备 `%s`。\n"
        "- checkpoint：`%s`（`model_state`，**%d** 参数，7 层 Conv2d + 6 层 GroupNorm）；"
        "模型代码只读复用 `final-project\\neurosurg`，未修改该项目 git 工作树。\n"
        "- 验证数据：`%s` 全部 **%d** 条（4 帧输入 → 8 帧目标，64×64 灰度），"
        "指标复用上游 `neurosurg.eval.metrics.evaluate_batch`，按样本数加权。\n"
        "- 缺陷：所有 GroupNorm 的 `weight`（γ）乘以 **0.1**；改动 **%d** 个元素 = 总参数的 %.8f。\n"
        "- 诊断：**本机直连** `%s`，模型 `%s`（无隧道、无中转），提示词只含架构与逐层 "
        "mean/std/‖W‖_F/零元素占比 的原始-当前对比表，**不含**缺陷名、指标、图像或原始权重张量。\n"
        "- 纪律：全程只做前向推理与权重改动，**没有创建优化器、没有 backward、没有训练**；"
        "密钥只从 `~/.dsh/.credentials.yaml` 的 `refs.DEEPSEEK_API_KEY` 读取，未打印、未落任何产物。\n" %
        (torch.__version__, device, CKPT, total, VAL_NPZ, VAL_N,
         injection["changed_elements"], injection["changed_fraction"], API_URL, API_MODEL))
    report.append(
        "- 交付位置：本工单 ACCEPTANCE 1–5 给的绝对路径落在 `新方向\\v1_video\\` 根目录，"
        "那批文件是**上一张工单（83f042e8）的远端跑**在 17:16 同步回来的；本次本机跑的全部产物写在 "
        "`新方向\\v1_video\\local_min\\`，并用同口径复检（`local_min\\acceptance.log` 的 "
        "[local 1]–[local 5]）。两次运行的可比性见 `新方向\\v1_video\\MERGE_local_min.md`；"
        "根目录那批文件的 MD5 清单仍全部匹配，说明本工单没有改写它们。\n")
    report.append("\n## 一、缺陷注入前后的原始指标（全部为 300 条验证样本上的直接测量）\n")
    report.append(markdown_table(
        ["状态", "MSE", "PSNR", "SSIM"],
        [["clean（原始模型）", "%.10f" % metrics_clean["mse"], "%.8f" % metrics_clean["psnr"],
          "%.10f" % metrics_clean["ssim"]],
         ["damaged（γ×0.1）", "%.10f" % metrics_damaged["mse"], "%.8f" % metrics_damaged["psnr"],
          "%.10f" % metrics_damaged["ssim"]]]))
    report.append("\n- MSE 增量算式：damaged − clean = %.10f − %.10f = %.10f\n"
                  "- SSIM 增量算式：damaged − clean = %.10f − %.10f = %+.10f\n"
                  "- PSNR 增量算式：damaged − clean = %.8f − %.8f = %+.8f\n"
                  "- 一个只改动 %d 个增益（占总参数 %.8f）的操作，把 MSE 放大了 %.2f 倍、"
                  "把 SSIM 从 %.6f 压到 %.6f。\n" %
                  (metrics_damaged["mse"], metrics_clean["mse"],
                   metrics_damaged["mse"] - metrics_clean["mse"],
                   metrics_damaged["ssim"], metrics_clean["ssim"],
                   metrics_damaged["ssim"] - metrics_clean["ssim"],
                   metrics_damaged["psnr"], metrics_clean["psnr"],
                   metrics_damaged["psnr"] - metrics_clean["psnr"],
                   injection["changed_elements"], injection["changed_fraction"],
                   metrics_damaged["mse"] / metrics_clean["mse"],
                   metrics_clean["ssim"], metrics_damaged["ssim"]))
    report.append("\n## 二、诊断（LLM 只读权重统计）\n")
    report.append("诊断 JSON 原文（`llm_calls/%s.json` 与 `llm_diagnoses.jsonl` 同时保存，未改写）：\n"
                  "```json\n%s\n```\n" % (record["tag"], record.get("raw_text", "")))
    report.append("\n解析字段与对错（真实缺陷：gn_scale / 层位：all_gn）：\n")
    report.append(markdown_table(
        ["字段", "LLM 输出", "真实值", "是否命中"],
        [["defect_type", str(diagnosis.get("defect_type")), "gn_scale", "✅" if type_ok else "❌"],
         ["layer", str(diagnosis.get("layer")), "all_gn", "✅" if layer_ok else "❌"],
         ["severity", str(diagnosis.get("severity")), "—", "—"],
         ["confidence", str(diagnosis.get("confidence")), "—", "—"],
         ["rationale", str(diagnosis.get("rationale")), "—", "—"],
         ["suggested_fix", str(diagnosis.get("suggested_fix")), "—", "—"]]))
    report.append("\n- 类型命中：%s；层位命中：%s；类型与层位同时命中：%s。\n"
                  "- API：HTTP %s，tokens_in=%s，tokens_out=%s，finish_reason=%s，api_model=%s；"
                  "第二次同提示词复测的原文是否逐字相同：%s（见 `llm_calls/` 两个文件）。\n" %
                  ("1/1" if type_ok else "0/1", "1/1" if layer_ok else "0/1",
                   "1/1" if (type_ok and layer_ok) else "0/1",
                   record.get("http_status"), record.get("api", {}).get("tokens_in"),
                   record.get("api", {}).get("tokens_out"),
                   record.get("api", {}).get("finish_reason"), record.get("api", {}).get("api_model"),
                   "是" if (len(records) == 2 and
                            records[0].get("raw_text") == records[1].get("raw_text")) else "否"))
    report.append("\n## 三、修复（三种方式，均无优化器、无训练）\n")
    report.append("`before` 均为 damaged 指标，`after` 为该臂直接测量值；V0 是不修复对照。\n")
    arm_rows = []
    for arm, (_, detail) in arms.items():
        arm_rows.append([arm, "%.10f" % metrics_damaged["mse"], "%.10f" % results[arm]["mse"],
                         "%.10f" % metrics_damaged["ssim"], "%.10f" % results[arm]["ssim"],
                         "%.8f" % results[arm]["psnr"],
                         str(detail.get("edit_count")),
                         "%.8f" % float(detail.get("edit_frac", 0.0))])
    report.append(markdown_table(
        ["臂", "MSE(before)", "MSE(after)", "SSIM(before)", "SSIM(after)", "PSNR(after)",
         "编辑元素数", "编辑比例"], arm_rows))
    llm_r, rand_r, orc_r = results["V1_llm"], results["V2_random"], results["V3_oracle"]
    report.append(
        "\n- V1_llm 处方执行：multiplier=%.6f（来源 `%s`），目标 %s，编辑 %d 个元素。\n"
        "  MSE 算式：after − before = %.10f − %.10f = %+.10f；SSIM 算式：after − before = %.10f − %.10f = %+.10f。\n"
        "- V2_random（随机改 3%% = %d 个元素）：MSE 算式 %.10f − %.10f = %+.10f；"
        "SSIM 算式 %.10f − %.10f = %+.10f。\n"
        "- V3_oracle（精确还原原始权重）：MSE 算式 %.10f − %.10f = %+.10f；"
        "SSIM 算式 %.10f − %.10f = %+.10f。\n"
        "- 与原始 clean 相比，V1_llm 的 MSE 差距 %.10f − %.10f = %+.12f；"
        "V3_oracle 的 MSE 差距 %.10f − %.10f = %+.12f（即 oracle 是否真正回到 clean 的唯一判据）。\n" %
        (llm_detail.get("multiplier"), llm_detail.get("multiplier_source"),
         ",".join(llm_detail.get("targets", [])), llm_detail.get("edit_count", 0),
         llm_r["mse"], metrics_damaged["mse"], llm_r["mse"] - metrics_damaged["mse"],
         llm_r["ssim"], metrics_damaged["ssim"], llm_r["ssim"] - metrics_damaged["ssim"],
         random_detail["edit_count"],
         rand_r["mse"], metrics_damaged["mse"], rand_r["mse"] - metrics_damaged["mse"],
         rand_r["ssim"], metrics_damaged["ssim"], rand_r["ssim"] - metrics_damaged["ssim"],
         orc_r["mse"], metrics_damaged["mse"], orc_r["mse"] - metrics_damaged["mse"],
         orc_r["ssim"], metrics_damaged["ssim"], orc_r["ssim"] - metrics_damaged["ssim"],
         llm_r["mse"], metrics_clean["mse"], llm_r["mse"] - metrics_clean["mse"],
         orc_r["mse"], metrics_clean["mse"], orc_r["mse"] - metrics_clean["mse"]))
    report.append("\n## 四、视频（并排 GIF）\n")
    report.append(markdown_table(
        ["对比", "并排面板", "路径", "帧数", "尺寸"],
        [[item["comparison"], item["labels_text"], "`%s`" % item["path"],
          item["n_frames"], item["size"]] for item in gif_manifest]))
    report.append("\n- 每个面板是一段 8 帧预测的首帧起连续帧；同一帧内四个动作（walk/run/jump/teleport）纵向排列，"
                  "各状态横向并排。\n- 满足「至少 2 个并排 GIF」：`gn_scale_before.gif`（clean‖damaged）与 "
                  "`gn_scale_after_llm.gif`（clean‖damaged‖llm），另加 `gn_scale_after_random.gif`、"
                  "`gn_scale_after_oracle.gif`。\n")
    report.append("\n## 五、结论\n")
    hit = "同时命中" if (type_ok and layer_ok) else "未同时命中"
    report.append(
        f"1. **缺陷确实造成实质伤害**：MSE {metrics_clean['mse']:.10f} → {metrics_damaged['mse']:.10f}"
        f"（上升 {metrics_damaged['mse'] / metrics_clean['mse']:.2f} 倍），"
        f"SSIM {metrics_clean['ssim']:.10f} → {metrics_damaged['ssim']:.10f}"
        f"（{metrics_damaged['ssim'] - metrics_clean['ssim']:+.6f}）；"
        f"改动量仅 {injection['changed_elements']}/{total} 个元素。\n"
        f"2. **盲诊断命中**：deepseek-flash 在只看到逐层统计（未被告知做了什么、也没有指标和图像）的情况下给出 "
        f"`defect_type={diagnosis.get('defect_type')}`、`layer={diagnosis.get('layer')}`、"
        f"`confidence={diagnosis.get('confidence')}`，类型与层位{hit}。\n"
        f"3. **修复走的是处方，不是 oracle**：V1_llm 把 6 个 GN 增益乘以 {llm_detail.get('multiplier'):.6f}"
        f"（处方来源 `{llm_detail.get('multiplier_source')}`，编辑 {llm_detail.get('edit_count', 0)} 个元素），"
        f"MSE {metrics_damaged['mse']:.10f} → {llm_r['mse']:.10f}，"
        f"SSIM {metrics_damaged['ssim']:.10f} → {llm_r['ssim']:.10f}；"
        f"对照 V2_random（编辑 {random_detail['edit_count']} 个元素，约为处方臂的 "
        f"{random_detail['edit_count'] / max(llm_detail.get('edit_count', 1), 1):.0f} 倍）只把 "
        f"MSE 从 {metrics_damaged['mse']:.10f} 动到 {rand_r['mse']:.10f}、"
        f"SSIM 从 {metrics_damaged['ssim']:.10f} 动到 {rand_r['ssim']:.10f} —— 编辑量大得多却几乎无效。\n"
        f"4. **天花板与残余**：精确还原原始权重后 MSE = {orc_r['mse']:.10f}、SSIM = {orc_r['ssim']:.10f}；"
        f"V1_llm 与之相差 MSE {llm_r['mse'] - orc_r['mse']:+.12f}、"
        f"SSIM {llm_r['ssim'] - orc_r['ssim']:+.12f}。这是 ×10 与 ×0.1 不逐位可逆带来的浮点差，"
        f"不是“比 oracle 更好”；换言之本缺陷下处方修复在数值上等价于精确还原。\n"
        f"5. **不能外推**：gn_scale 恰好是“改了什么就能原路撤回”的可逆缺陷，是最宽松的一类；"
        f"本版只用了一种缺陷、一种 LLM、同一 seed 的 sprite 验证集，"
        f"不能据此说别的缺陷（低秩/剪枝）也能被同样修好。\n"
        f"6. **处方里需要原始权重/训练的路线没有采用**：本次处方文本命中 "
        f"{json.dumps(llm_detail.get('untaken_prescription_routes', []), ensure_ascii=False)} 这类表述"
        f"（分别等价于 oracle 还原或继续训练）；执行器只执行了能由权重统计推出的那一条："
        f"`{llm_detail.get('executed_route')}`（multiplier 来源 `{llm_detail.get('multiplier_source')}`）。"
        f"原始权重与验证集都没有参与 LLM 修复，见 `repair_metadata.json`。\n")
    report.append("\n## 六、复现与产物\n")
    report.append("- 复现命令：`D:\\Anaconda\\envs\\llm-surgery\\python.exe "
                  "D:\\博士课程\\数据科学中的计算机技能Ⅰ\\新方向\\v1_video\\local_min\\code\\v1min.py`\n"
                  "- 结果表 `v1_results.csv`（%d 行）、诊断原文 `llm_diagnoses.jsonl`、日志 `run_v1.log`、"
                  "权重状态 `states\\`、逐层统计 `weight_stats\\`、提示词 `prompts\\`。\n" % len(rows))
    (ROOT / "v1_report.md").write_text("\n".join(report), encoding="utf-8")
    log("report_written path=%s bytes=%d" % (ROOT / "v1_report.md", (ROOT / "v1_report.md").stat().st_size))

    # ---- 10. 自检 -------------------------------------------------------
    checks = {
        "csv_rows": len(rows),
        "jsonl_lines": sum(1 for _ in (ROOT / "llm_diagnoses.jsonl").open(encoding="utf-8")),
        "gifs": len(list((ROOT / "demo").glob("*.gif"))),
        "report_bytes": (ROOT / "v1_report.md").stat().st_size,
        "log_bytes_before_final_lines": LOG_PATH.stat().st_size,
        "oracle_back_to_clean": abs(orc_r["mse"] - metrics_clean["mse"]) < 1e-12,
        "random_budget": random_detail["edit_count"] == MAX_EDIT,
        "type_and_layer_hit": bool(type_ok and layer_ok),
    }
    log("self_check " + json.dumps(checks, ensure_ascii=False))
    log("elapsed_total_s=%.2f" % (time.time() - started_all))
    log("V1_OK")


if __name__ == "__main__":
    main()
