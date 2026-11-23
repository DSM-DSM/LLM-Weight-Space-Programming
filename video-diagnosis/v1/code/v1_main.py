#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V1 主流水线：prepare -> diagnose -> finalize。严禁训练与梯度下降。"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from v1_core import (
    CKPT, DEFECTS, MODELS, RESULT_COLS, SEED, TOTAL_PARAMS, clone_state, count_edits,
    evaluate_state, generate_videos, inject_defects, load_clean_checkpoint, load_val, log,
    llm_repair, model_from_state, parameter_stats, random_repair, save_state_checkpoint,
    write_csv, write_json,
)
from neurosurg.eval.metrics import evaluate_batch


def prepare(root: Path) -> None:
    """注入缺陷、生成盲诊断统计，并量化 clean/damaged 的 300 样本指标。"""
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    checkpoint = load_clean_checkpoint()
    clean = clone_state(checkpoint["model_state"])
    assert sum(p.numel() for p in clean.values()) == TOTAL_PARAMS
    original_stats = parameter_stats(clean)
    write_json(root / "weight_stats/original.json", original_stats)
    write_json(root / "weight_stats/architecture_source.json", {
        "checkpoint": str(CKPT), "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_val": checkpoint.get("val"), "checkpoint_meta": checkpoint.get("meta"),
        "note": "工单所写 /data2/work/docshift/final-project 不存在；实际只读资产位于 /data2/work/final-project。",
    })
    log("environment torch=%s device=%s checkpoint=%s params=%d val_samples=300" %
        (torch.__version__, device, CKPT, TOTAL_PARAMS))
    log("original_weight_stats=" + json.dumps(original_stats, ensure_ascii=False))

    damaged, injections = inject_defects(root)
    current_stats = {}
    for defect, state in damaged.items():
        current_stats[defect] = parameter_stats(state)
        write_json(root / f"weight_stats/current_{defect}.json", current_stats[defect])
        log("current_weight_stats defect=%s value=%s" %
            (defect, json.dumps(current_stats[defect], ensure_ascii=False)))

    x, y = load_val()
    # 正式评估前的小样本前向冒烟：只验证接口与有限数值，不用于任何模型选择。
    smoke_model = model_from_state(clean, device)
    smoke = evaluate_batch(smoke_model(x[:2].to(device)), y[:2].to(device))
    assert all(torch.isfinite(torch.tensor(float(value))) for value in smoke.values())
    log("forward_smoke n=2 metrics=" + json.dumps(smoke))
    del smoke_model

    clean_metrics = evaluate_state(clean, x, y, device)
    damaged_metrics = {}
    rows = []
    for defect in DEFECTS:
        metrics = evaluate_state(damaged[defect], x, y, device)
        damaged_metrics[defect] = metrics
        row = {"defect": defect, "n_val": 300,
               "mse_clean": clean_metrics["mse"], "psnr_clean": clean_metrics["psnr"],
               "ssim_clean": clean_metrics["ssim"], "mse_damaged": metrics["mse"],
               "psnr_damaged": metrics["psnr"], "ssim_damaged": metrics["ssim"],
               "changed_elements": injections[defect]["changed_elements"],
               "changed_fraction": injections[defect]["changed_fraction"]}
        rows.append(row)
        log("damage_metrics " + json.dumps(row, ensure_ascii=False))
        # 将真实评估值写回损坏 checkpoint 的独立字段，原始 val 字段仍保留备查。
        damaged_path = root / "states" / f"damaged_{defect}.pt"
        damaged_ckpt = torch.load(damaged_path, map_location="cpu", weights_only=False)
        damaged_ckpt["v1_damage"]["val_metrics_300"] = metrics
        torch.save(damaged_ckpt, damaged_path)
    columns = ["defect", "n_val", "mse_clean", "psnr_clean", "ssim_clean", "mse_damaged",
               "psnr_damaged", "ssim_damaged", "changed_elements", "changed_fraction"]
    write_csv(root / "baseline_metrics.csv", columns, rows)
    write_json(root / "metrics_clean.json", clean_metrics)
    write_json(root / "metrics_damaged.json", damaged_metrics)
    write_json(root / "injection_records.json", injections)
    recorded = checkpoint["val"]
    log("baseline_crosscheck recorded=" + json.dumps(recorded) + " recomputed=" + json.dumps(clean_metrics))
    log("prepare_done elapsed_s=%.3f" % (time.time() - started))


def finalize(root: Path) -> None:
    """按真实诊断修复、评估五类状态（含补充 DeepSeek 臂）并生成视频。"""
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_clean_checkpoint()
    clean = clone_state(checkpoint["model_state"])
    original_stats = json.loads((root / "weight_stats/original.json").read_text(encoding="utf-8"))
    clean_metrics = json.loads((root / "metrics_clean.json").read_text(encoding="utf-8"))
    damaged_metrics = json.loads((root / "metrics_damaged.json").read_text(encoding="utf-8"))
    x, y = load_val()
    with (root / "llm_diagnoses.jsonl").open(encoding="utf-8") as handle:
        envelopes = [json.loads(line) for line in handle if line.strip()]
    assert len(envelopes) == 6, len(envelopes)
    by_key = {(item["defect_ground_truth"], item["model"]): item for item in envelopes}
    result_rows = []
    diagnosis_rows = []
    repair_records = {}
    video_groups = {}

    for defect in DEFECTS:
        damaged_ckpt = torch.load(root / "states" / f"damaged_{defect}.pt", map_location="cpu",
                                  weights_only=False)
        damaged = clone_state(damaged_ckpt["model_state"])
        before = damaged_metrics[defect]
        primary = by_key[(defect, MODELS[0])]
        secondary = by_key[(defect, MODELS[1])]
        llm_state, primary_meta = llm_repair(damaged, primary["diagnosis"], original_stats, SEED)
        deepseek_state, secondary_meta = llm_repair(damaged, secondary["diagnosis"], original_stats, SEED)
        random_state, random_meta = random_repair(damaged, primary_meta["edit_count"], SEED)
        oracle_state = clone_state(clean)
        assert all(torch.equal(oracle_state[name], clean[name]) for name in clean)
        if primary_meta["edit_count"] > 0:
            assert random_meta["edit_count"] == primary_meta["edit_count"], (random_meta, primary_meta)

        states = {"damaged": damaged, "llm": llm_state, "llm_deepseek": deepseek_state,
                  "random": random_state, "oracle": oracle_state}
        video_groups[defect] = states
        arm_specs = [
            ("V0", damaged, {"algorithm": "none", "edit_count": 0},
             "不修复对照；after 与 damaged 相同"),
            ("V1_llm", llm_state, primary_meta,
             "主 LLM=kimi-k3.1-pro；诊断=" + json.dumps(primary["diagnosis"], ensure_ascii=False)),
            ("V1_llm_deepseek", deepseek_state, secondary_meta,
             "补充 LLM=deepseek-v4.1-flash；诊断=" + json.dumps(secondary["diagnosis"], ensure_ascii=False)),
            ("V2_random", random_state, random_meta,
             "与主 V1_llm 相同编辑元素数；随机位置；seed=0"),
            ("V3_oracle", oracle_state, {"algorithm": "exact_clean_state",
                                          "edit_count": count_edits(damaged, oracle_state)},
             "精确加载原始权重天花板；不参与 LLM 修复"),
        ]
        repair_records[defect] = {"kimi": primary_meta, "deepseek": secondary_meta,
                                  "random": random_meta}
        for arm, state, metadata, note in arm_specs:
            after = evaluate_state(state, x, y, device)
            edits = count_edits(damaged, state)
            row = {"defect": defect, "arm": arm, "seed": SEED,
                   "mse_before": before["mse"], "psnr_before": before["psnr"],
                   "ssim_before": before["ssim"], "mse_after": after["mse"],
                   "psnr_after": after["psnr"], "ssim_after": after["ssim"],
                   "edit_frac": edits / TOTAL_PARAMS,
                   "note": note + "；repair=" + json.dumps(metadata, ensure_ascii=False)}
            result_rows.append(row)
            log("repair_metrics " + json.dumps(row, ensure_ascii=False))
            save_state_checkpoint(root / "states" / f"repaired_{defect}_{arm}.pt", state,
                                  checkpoint, {"defect": defect, "arm": arm, **metadata,
                                               "val_metrics_300": after})
            if arm == "V3_oracle":
                assert all(abs(after[key] - clean_metrics[key]) <= 1e-12 for key in after), (after, clean_metrics)

        for model in MODELS:
            envelope = by_key[(defect, model)]
            diagnosis = envelope["diagnosis"]
            true_layer = {"lowrank": "mid.0", "prune": "enc2.0", "gn_scale": "all_gn"}[defect]
            type_correct = int(diagnosis.get("defect_type") == defect)
            layer_correct = int(diagnosis.get("layer") == true_layer)
            diagnosis_rows.append({
                "defect": defect, "model": model, "status": envelope["status"],
                "predicted_type": diagnosis.get("defect_type"), "true_layer": true_layer,
                "predicted_layer": diagnosis.get("layer"), "severity": diagnosis.get("severity"),
                "confidence": diagnosis.get("confidence"), "type_correct": type_correct,
                "layer_correct": layer_correct, "both_correct": int(type_correct and layer_correct),
                "rationale": diagnosis.get("rationale"), "suggested_fix": diagnosis.get("suggested_fix"),
                "api_model": (envelope.get("api") or {}).get("api_model"),
                "raw_record": f"llm_calls/{defect}__{model}.json",
            })

    write_csv(root / "v1_results.csv", RESULT_COLS, result_rows)
    diagnosis_cols = ["defect", "model", "status", "predicted_type", "true_layer", "predicted_layer",
                      "severity", "confidence", "type_correct", "layer_correct", "both_correct",
                      "rationale", "suggested_fix", "api_model", "raw_record"]
    write_csv(root / "diagnosis_accuracy.csv", diagnosis_cols, diagnosis_rows)
    write_json(root / "repair_metadata.json", repair_records)
    log("all_repair_metadata=" + json.dumps(repair_records, ensure_ascii=False))
    generate_videos(root, clean, video_groups, device)

    from v1_report import build_report
    build_report(root)
    write_json(root / "run_summary.json", {
        "seed": SEED, "n_val": 300, "n_diagnoses": len(diagnosis_rows),
        "n_result_rows": len(result_rows), "n_main_gifs": 15, "n_motion_clips": 72,
        "no_training": True, "no_backward": True, "llm_input": "architecture_and_weight_statistics_only",
        "elapsed_finalize_s": time.time() - started,
    })
    log("finalize_done elapsed_s=%.3f" % (time.time() - started))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "diagnose", "finalize"))
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    log("stage_start stage=%s root=%s time=%s" % (args.stage, root, time.strftime("%Y-%m-%dT%H:%M:%S%z")))
    if args.stage == "prepare":
        prepare(root)
    elif args.stage == "diagnose":
        from v1_api import run_diagnoses
        original = json.loads((root / "weight_stats/original.json").read_text(encoding="utf-8"))
        current = {defect: json.loads((root / f"weight_stats/current_{defect}.json").read_text(encoding="utf-8"))
                   for defect in DEFECTS}
        run_diagnoses(root, current, original)
    else:
        finalize(root)


if __name__ == "__main__":
    main()
