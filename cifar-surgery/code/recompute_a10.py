#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立重算 A10（修正 BN 模板），先写单独文件，--merge 时才替换主 CSV 的 A10 行。"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import torch

import s1_main as s1

ART = Path(__file__).resolve().parent.parent
OUT = ART / "a10_recomputed.csv"
COLS = ["task", "model", "rho", "seed", "acc_clean", "acc_hard", "dog_fp", "cat_recall",
        "dog_recall", "collateral", "corrupted_clean_recall", "edit_frac", "note"]


def compute():
    pending = json.load(open(ART / "pending_llm.json", encoding="utf-8"))
    data = s1.CifarData()
    device = torch.device("cuda")
    rows = []
    for i, cell in enumerate(pending, 1):
        ck0 = torch.load(cell["a0_ckpt"], map_location="cpu", weights_only=False)
        ck1 = torch.load(cell["a1_ckpt"], map_location="cpu", weights_only=False)
        m0 = s1.model_from_ckpt(ck0, device)
        m1 = s1.model_from_ckpt(ck1, device)
        p0, p1 = s1.params_cpu(m0), s1.params_cpu(m1)
        q, ef = s1.oracle_projection(p1, p0, cell["model"])
        mq = s1.load_params(s1.build_model(cell["model"]), q, device,
                            template_state=ck1["state_dict"]).eval()
        split = data.split(cell["task"], cell["rho"])
        met = s1.evaluate(mq, cell["task"], data, split["corrupted"], device)
        row = dict(task=cell["task"], model=cell["model"], rho="%.2f" % cell["rho"], seed=cell["seed"],
                   edit_frac=ef, note="oracle_top_abs_delta_within_A5_layers;budget=3pct;partial_projection;A1_BN_template_verified",
                   **met)
        rows.append(row)
        print("A10_INDEPENDENT %d/24 %s acc_clean=%.8f acc_hard=%.8f" %
              (i, cell["tag"], met["acc_clean"], met["acc_hard"]), flush=True)
        del m0, m1, mq, p0, p1, q
        torch.cuda.empty_cache()
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    # 与独立诊断同格核对，防止再次把默认 BN 的结果写进主表。
    diag_path = ART / "incidents" / "a10_diagnostic.json"
    if diag_path.exists():
        d = json.load(open(diag_path, encoding="utf-8"))
        r = next(x for x in rows if x["task"] == "T2" and x["model"] == "resnet18" and
                 float(x["rho"]) == 0 and int(x["seed"]) == 42)
        assert abs(r["acc_clean"] - d["sparse_eval"]["acc_clean"]) < 1e-8, (r["acc_clean"], d["sparse_eval"]["acc_clean"])
    print("A10_RECOMPUTE_OK rows=%d out=%s" % (len(rows), OUT), flush=True)


def merge():
    assert OUT.exists()
    rows = list(csv.DictReader(open(OUT, encoding="utf-8-sig")))
    assert len(rows) == 24
    archive = ART / "incidents" / "results_before_a10_template_fix.csv"
    shutil.copy2(ART / "results_s1.csv", archive)
    s1.LOG = s1.Log("a")
    s1.LOG("INCIDENT A10_callsite_missed_A1_template;independent_recompute=%s;archive=%s" % (OUT, archive))
    store = s1.ResultStore(True)
    for r in rows:
        met = {k: float(r[k]) if r[k] not in (None, "") else "" for k in
               ("acc_clean", "acc_hard", "dog_fp", "cat_recall", "dog_recall", "collateral", "corrupted_clean_recall")}
        store.add(s1.base_row(r["task"], r["model"], "A10", float(r["rho"]), int(r["seed"]), met,
                              edit_frac=float(r["edit_frac"]), note=r["note"]))
    s1.LOG("A10_MERGE_OK rows=%d" % len(rows))
    print("A10_MERGE_OK rows=24")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge()
    else:
        compute()
