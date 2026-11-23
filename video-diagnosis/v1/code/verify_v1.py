#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V1 远端独立交付检查：不重新训练，只读产物与 checkpoint。"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import torch
from PIL import Image

from v1_core import DEFECTS, TOTAL_PARAMS, count_edits, load_clean_checkpoint


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def check_markdown_tables(text: str) -> int:
    """连续表块第二行必须是居中分隔行，未转义竖线数必须恒定。"""
    lines = text.splitlines()
    blocks, current = [], []
    for line in lines + [""]:
        if line.startswith("|"):
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    for block in blocks:
        assert len(block) >= 2, block
        assert re.fullmatch(r"\|(?::---:\|)+", block[1]), block[:2]
        counts = [len(re.findall(r"(?<!\\)\|", line)) for line in block]
        assert len(set(counts)) == 1, (counts, block)
    return len(blocks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()
    root = Path(args.root).resolve()
    required = ["v1_results.csv", "baseline_metrics.csv", "llm_diagnoses.jsonl", "diagnosis_accuracy.csv",
                "api_calls.csv", "v1_report.md", "run_v1.log", "repair_metadata.json"]
    for name in required:
        path = root / name
        assert path.is_file(), path
        assert path.stat().st_size > 0, path

    results = read_csv(root / "v1_results.csv")
    assert len(results) == 15, len(results)
    expected_columns = {"defect", "arm", "seed", "mse_before", "psnr_before", "ssim_before",
                        "mse_after", "psnr_after", "ssim_after", "edit_frac", "note"}
    assert set(results[0]) == expected_columns
    for defect in DEFECTS:
        rows = [row for row in results if row["defect"] == defect]
        assert {row["arm"] for row in rows} == {"V0", "V1_llm", "V1_llm_deepseek", "V2_random", "V3_oracle"}
        for row in rows:
            assert row["seed"] == "0"
            for key in ("mse_before", "psnr_before", "ssim_before", "mse_after", "psnr_after", "ssim_after"):
                assert float(row[key]) == float(row[key]) and abs(float(row[key])) != float("inf")

    with (root / "llm_diagnoses.jsonl").open(encoding="utf-8") as handle:
        diagnoses = [json.loads(line) for line in handle if line.strip()]
    assert len(diagnoses) == 6
    assert {(row["defect_ground_truth"], row["model"]) for row in diagnoses} == {
        (defect, model) for defect in DEFECTS for model in ("kimi-k3.1-pro", "deepseek-v4.1-flash")}
    for row in diagnoses:
        assert row["status"] == "ok", row
        assert row["raw_text"].strip(), row["tag"]
        assert "defect_type" in row["diagnosis"] and "rationale" in row["diagnosis"]
        raw_file = root / "llm_calls" / f"{row['tag']}.json"
        original = json.loads(raw_file.read_text(encoding="utf-8"))
        assert original["raw_text"] == row["raw_text"], "JSONL 原文与原始响应不一致"

    demo = root / "demo"
    for defect in DEFECTS:
        for suffix in ("before", "after_llm", "after_llm_deepseek", "after_random", "after_oracle"):
            path = demo / f"{defect}_{suffix}.gif"
            assert path.is_file(), path
            with Image.open(path) as image:
                assert image.n_frames == 8, (path, image.n_frames)
                image.seek(7)
                image.load()
    clips = list((demo / "clips").glob("*/*.gif"))
    assert len(clips) == 72, len(clips)
    for path in clips:
        with Image.open(path) as image:
            assert image.n_frames == 8, (path, image.n_frames)
    manifest = read_csv(demo / "video_manifest.csv")
    assert len(manifest) == 72

    clean = load_clean_checkpoint()["model_state"]
    for defect in DEFECTS:
        damaged_ckpt = torch.load(root / "states" / f"damaged_{defect}.pt", map_location="cpu", weights_only=False)
        damaged = damaged_ckpt["model_state"]
        oracle = torch.load(root / "states" / f"repaired_{defect}_V3_oracle.pt", map_location="cpu",
                            weights_only=False)["model_state"]
        v0 = torch.load(root / "states" / f"repaired_{defect}_V0.pt", map_location="cpu", weights_only=False)["model_state"]
        assert all(torch.equal(oracle[name], clean[name]) for name in clean)
        assert all(torch.equal(v0[name], damaged[name]) for name in damaged)
        llm = torch.load(root / "states" / f"repaired_{defect}_V1_llm.pt", map_location="cpu", weights_only=False)["model_state"]
        random = torch.load(root / "states" / f"repaired_{defect}_V2_random.pt", map_location="cpu", weights_only=False)["model_state"]
        llm_edits = count_edits(damaged, llm)
        random_edits = count_edits(damaged, random)
        assert llm_edits <= round(TOTAL_PARAMS * 0.03)
        if llm_edits:
            assert random_edits == llm_edits, (defect, llm_edits, random_edits)
        oracle_row = next(row for row in results if row["defect"] == defect and row["arm"] == "V3_oracle")
        clean_metrics = json.loads((root / "metrics_clean.json").read_text(encoding="utf-8"))
        assert abs(float(oracle_row["mse_after"]) - clean_metrics["mse"]) <= 1e-12
        assert abs(float(oracle_row["ssim_after"]) - clean_metrics["ssim"]) <= 1e-12

    report = (root / "v1_report.md").read_text(encoding="utf-8")
    assert len(report.encode("utf-8")) >= 2000
    for heading in ("诊断", "修复", "视频", "结论"):
        assert heading in report
    table_count = check_markdown_tables(report)
    assert table_count >= 4
    assert "\\boldsymbol" not in report

    log_path = root / "run_v1.log"
    assert log_path.stat().st_size >= 20_000, log_path.stat().st_size
    # 密钥扫描覆盖主要文本产物；真实配置密钥文件不在交付目录。
    for path in [root / name for name in required] + list((root / "llm_calls").glob("*.json")):
        if path.suffix.lower() in (".csv", ".json", ".jsonl", ".md", ".log"):
            text = path.read_text(encoding="utf-8", errors="replace")
            assert not re.search(r"sk-[A-Za-z0-9]{16,}", text), path

    summary = {"status": "remote_checks_passed", "result_rows": len(results), "diagnoses": len(diagnoses),
               "main_gifs": 15, "motion_clips": len(clips), "markdown_tables": table_count,
               "log_bytes": log_path.stat().st_size, "oracle_exact": True, "random_budget_matched": True}
    (root / "verification.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("verification_ok " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
