#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""绕开 V1 评估封装，用上游 DataLoader/evaluate_loader 独立重算 CSV。"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, "/data2/work/final-project")
from neurosurg.models import MiniSimVP  # noqa: E402
from neurosurg.train import evaluate_loader, load_sprite_npz  # noqa: E402


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    x, y = load_sprite_npz("/data2/work/final-project/data/sprite/sprite_val.npz")
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=32, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with (root / "v1_results.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    max_diff = {"mse_before": 0.0, "psnr_before": 0.0, "ssim_before": 0.0,
                "mse_after": 0.0, "psnr_after": 0.0, "ssim_after": 0.0}
    checks = 0
    for row in rows:
        defect, arm = row["defect"], row["arm"]
        paths = {
            "before": root / "states" / f"damaged_{defect}.pt",
            "after": root / "states" / f"repaired_{defect}_{arm}.pt",
        }
        for side, path in paths.items():
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            model = MiniSimVP.from_state_dict(checkpoint["model_state"])
            model.load_state_dict(checkpoint["model_state"])
            model.to(device)
            measured = evaluate_loader(model, loader, device)
            for metric in ("mse", "psnr", "ssim"):
                key = f"{metric}_{side}"
                difference = abs(float(row[key]) - measured[metric])
                max_diff[key] = max(max_diff[key], difference)
                assert difference <= 1e-10, (defect, arm, key, row[key], measured[metric], difference)
            checks += 1
            print("INDEPENDENT_METRIC_OK defect=%s arm=%s side=%s mse=%.12g psnr=%.12g ssim=%.12g" %
                  (defect, arm, side, measured["mse"], measured["psnr"], measured["ssim"]), flush=True)
    result = {"status": "all_independent_metrics_matched", "evaluations": checks,
              "val_samples": len(x), "batch_size": 32, "max_abs_diff": max_diff,
              "method": "neurosurg.train.load_sprite_npz + evaluate_loader; no optimizer constructed"}
    (root / "independent_metric_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                                encoding="utf-8")
    print("INDEPENDENT_METRIC_CHECK_OK " + json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
