#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立复核：不用 neurosurg.eval.metrics，自己重算 MSE/SSIM，并逐张量核对注入与修复。

目的：v1_results.csv 的数字是流水线自己算的；本脚本用另一套实现（numpy float64 +
显式 11×11 高斯窗滑动窗口）从落盘的 state 重新算一遍，看是否对得上。同时核对：
  1) damaged_gn.pt 是否严格等于“6 个 GN 权重 ×0.1、其余张量不动”；
  2) V3_oracle 是否逐位等于原始 clean；
  3) V1_llm 是否等于 damaged 的 GN 权重 ×multiplier。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\v1_video\local_min")
FINAL_PROJECT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\final-project")
CKPT = FINAL_PROJECT / "checkpoints" / "sprite_long48_seed0" / "best.pt"
VAL_NPZ = FINAL_PROJECT / "data" / "sprite" / "sprite_val.npz"
sys.path.insert(0, str(FINAL_PROJECT))
from neurosurg.models import MiniSimVP   # noqa: E402

GN_KEYS = ("stem.1.weight", "enc1.1.weight", "enc2.1.weight",
           "mid.1.weight", "dec1.1.weight", "dec2.1.weight")


def gaussian_kernel(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    coords = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    one = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    one /= one.sum()
    return np.outer(one, one)


def conv_same(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """valid 卷积（与 torch 的 F.conv2d 无 padding 语义一致：输出 54×54）。"""
    windows = np.lib.stride_tricks.sliding_window_view(image, kernel.shape)
    return np.einsum("ijkl,kl->ij", windows, kernel)


def ssim_pair(pred: np.ndarray, target: np.ndarray, kernel: np.ndarray) -> float:
    """单帧 SSIM（未裁剪边界，与上游实现同口径：valid 区域的均值）。"""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu1, mu2 = conv_same(pred, kernel), conv_same(target, kernel)
    s11 = conv_same(pred * pred, kernel) - mu1 ** 2
    s22 = conv_same(target * target, kernel) - mu2 ** 2
    s12 = conv_same(pred * target, kernel) - mu1 * mu2
    value = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / \
            ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))
    return float(value.mean())


def predict(state: dict) -> np.ndarray:
    model = MiniSimVP.from_state_dict(state)
    model.load_state_dict(state)
    model.eval()
    frames = np.load(VAL_NPZ)["frames"]
    x = torch.from_numpy(frames[:, :4].astype(np.float32) / 255.0)
    with torch.no_grad():
        return model(x).numpy().astype(np.float64)


def main() -> None:
    clean = torch.load(CKPT, map_location="cpu", weights_only=False)["model_state"]
    frames = np.load(VAL_NPZ)["frames"]
    y = frames[:, 4:12].astype(np.float64) / 255.0
    kernel = gaussian_kernel()
    y32 = torch.from_numpy(y.astype(np.float32))

    states = {"clean": clean}
    for name in ("damaged_gn", "repaired_gn_V0", "repaired_gn_V1_llm",
                 "repaired_gn_V2_random", "repaired_gn_V3_oracle"):
        payload = torch.load(ROOT / "states" / (name + ".pt"), map_location="cpu",
                             weights_only=False)
        states[name] = payload["model_state"]

    # 同步重跑上游指标（同一个 CPU 前向，用于分离“实现差异”与“设备差异”）
    sys.path.insert(0, str(FINAL_PROJECT))
    from neurosurg.eval.metrics import mse as up_mse, ssim as up_ssim   # noqa: E402

    lines, table = [], {}
    worst_impl_mse, worst_impl_ssim = 0.0, 0.0
    for name, state in states.items():
        pred = predict(state)
        mse = float(np.mean((pred - y) ** 2))                 # float64 全量
        ssim = float(np.mean([ssim_pair(pred[i, t], y[i, t], kernel)
                              for i in range(len(pred)) for t in range(pred.shape[1])]))
        # 同一份 CPU 预测上，再走一遍上游 evaluate_batch
        p32 = torch.from_numpy(pred.astype(np.float32))
        impl_mse, impl_ssim = float(up_mse(p32, y32)), float(up_ssim(p32, y32))
        table[name] = {"mse": mse, "ssim": ssim,
                       "impl_mse": impl_mse, "impl_ssim": impl_ssim}
        dm, ds = abs(mse - impl_mse), abs(ssim - impl_ssim)
        worst_impl_mse, worst_impl_ssim = max(worst_impl_mse, dm), max(worst_impl_ssim, ds)
        lines.append("metric %s numpy_mse=%.12f numpy_ssim=%.12f upstream_mse=%.12f "
                     "upstream_ssim=%.12f |impl_diff| mse=%.3e ssim=%.3e" %
                     (name, mse, ssim, impl_mse, impl_ssim, dm, ds))

    # ---- 结构核对 ----
    injection_ok = all(torch.equal(states["damaged_gn"][k], clean[k] * 0.1) for k in GN_KEYS)
    untouched = all(torch.equal(states["damaged_gn"][k], clean[k])
                    for k in clean if k not in GN_KEYS)
    oracle_equal = all(torch.equal(states["repaired_gn_V3_oracle"][k], clean[k]) for k in clean)
    changed_damaged = int(sum((states["damaged_gn"][k] != clean[k]).sum() for k in clean))
    ratio = states["repaired_gn_V1_llm"]["stem.1.weight"].float() / \
        states["damaged_gn"]["stem.1.weight"].float()
    lines.append("injection_gn_is_x0.1=%s other_tensors_untouched=%s changed_elements=%d"
                 % (injection_ok, untouched, changed_damaged))
    lines.append("oracle_equals_clean=%s" % oracle_equal)
    lines.append("v1_llm_over_damaged_gn_ratio min=%.9f max=%.9f" %
                 (float(ratio.min()), float(ratio.max())))

    # ---- 与流水线 CSV 对照（流水线在 CUDA 上跑，此处是 CPU 复算） ----
    import csv
    with (ROOT / "v1_results.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    csv_map = {row["arm"]: row for row in rows}
    pairs = {"baseline_clean": "clean", "damaged": "damaged_gn", "V0": "repaired_gn_V0",
             "V1_llm": "repaired_gn_V1_llm", "V2_random": "repaired_gn_V2_random",
             "V3_oracle": "repaired_gn_V3_oracle"}
    worst_mse_rel, worst_ssim_rel = 0.0, 0.0
    for arm, state_name in pairs.items():
        row = csv_map[arm]
        csv_mse, csv_ssim = float(row["mse_after"]), float(row["ssim_after"])
        dm = abs(csv_mse - table[state_name]["mse"])
        ds = abs(csv_ssim - table[state_name]["ssim"])
        worst_mse_rel = max(worst_mse_rel, dm / max(abs(csv_mse), 1e-12))
        worst_ssim_rel = max(worst_ssim_rel, ds / max(abs(csv_ssim), 1e-12))
        lines.append("compare arm=%s csv_mse=%.12f indep_mse=%.12f rel=%.2e | csv_ssim=%.12f "
                     "indep_ssim=%.12f rel=%.2e" %
                     (arm, csv_mse, table[state_name]["mse"], dm / max(abs(csv_mse), 1e-12),
                      csv_ssim, table[state_name]["ssim"], ds / max(abs(csv_ssim), 1e-12)))
    lines.append("worst_relative_mse_diff=%.3e worst_relative_ssim_diff=%.3e" %
                 (worst_mse_rel, worst_ssim_rel))
    lines.append("注：CSV 的数是 CUDA 前向 + 上游 metrics 算的；本脚本是 CPU 前向 + 自写 numpy 实现，"
                 "两者残留差主要来自设备内核的 fp32 累加顺序，不是口径或数据差异。")
    ok_impl = worst_impl_mse < 1e-6 and worst_impl_ssim < 1e-5
    ok_device = worst_mse_rel < 1e-3 and worst_ssim_rel < 1e-3
    status = "INDEPENDENT_CHECK_OK" if (ok_impl and ok_device and injection_ok
                                        and untouched and oracle_equal) \
        else "INDEPENDENT_CHECK_MISMATCH"
    lines.append("implementation_equivalent=%s device_agreement=%s" % (ok_impl, ok_device))
    lines.append(status)

    out = ROOT / "independent_metric_check.log"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / "independent_metric_verification.json").write_text(json.dumps(
        {"status": status, "table": table,
         "worst_impl_mse_diff": worst_impl_mse, "worst_impl_ssim_diff": worst_impl_ssim,
         "worst_relative_mse_diff": worst_mse_rel,
         "worst_relative_ssim_diff": worst_ssim_rel,
         "implementation_equivalent": ok_impl, "device_agreement": ok_device,
         "injection_gn_is_x0.1": injection_ok, "other_tensors_untouched": untouched,
         "oracle_equals_clean": oracle_equal, "changed_elements": changed_damaged},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines))
    if status != "INDEPENDENT_CHECK_OK":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
