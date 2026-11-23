#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只补跑 cnn_small 的 ρ=0.00 单元（A0′/A1/A2′），独立产物目录，绝不写既有 results_s1.csv。

用法：
    python code/rho000_extra.py --out /data2/work/docshift/s1/rho000_extra

设计要点：
  * 全部训练/评测函数直接 import s1_main 并复用（split/train_one/evaluate/base_row），
    超参与主实验完全一致：SGD momentum=0.9 nesterov wd=5e-4、lr=0.05、batch=128、
    max_epochs=12、patience=4、按本臂自己的验证损失早停并恢复最佳点。
  * 只跑 6 个单元（T1/T2 × seed42/43/44）的 3 条臂（A0′/A1/A2′），不跑 A3/A5/A7/A10。
  * A0′ 与 A1 共用 seed 做初始化，A2′ 用 20000+seed（与 s1_main.py 第 617–619 行同规则），
    因此 A0′ − A1 不掺初始化噪声。
  * 产物全部落在 --out 指定的独立目录（results_s1.csv / run_s1.log / checkpoints / cells/*.json），
    主实验目录的 results_s1.csv、feasibility_s1.csv 一概不碰。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s1_main as M  # noqa: E402  复用主实验函数，保证口径一致

MODEL = "cnn_small"
CELLS = [("T1", 0.00, s) for s in (42, 43, 44)] + [("T2", 0.00, s) for s in (42, 43, 44)]
EXPECTED_MD5 = "c58f30108f718f92721af3b95e74349a"  # 与 run_base 校验同一份 CIFAR-10


def composition(split, data):
    """体检用：统计 A0′/A1 训练集与验证集里猫、狗、8 类的张数与重叠情况。"""
    dog_pool = set(int(x) for x in split["dog_pool"])
    out = {}
    for name in ("a0_train", "a1_train", "a0_val", "a1_val"):
        idx, y = split[name]
        idx = np.asarray(idx)
        out[name] = dict(
            n=int(len(idx)),
            pos=int((np.asarray(y) == 1).sum()),
            neg=int((np.asarray(y) == 0).sum()),
            dog_images_in_split=int(sum(1 for x in idx if int(x) in dog_pool)),
            dup_index=int(len(idx) - len(set(int(x) for x in idx))),
        )
    a0 = set(int(x) for x in split["a0_train"][0])
    a1 = set(int(x) for x in split["a1_train"][0])
    out["a0p_vs_a1_train"] = dict(shared=len(a0 & a1), a0p_only=len(a0 - a1), a1_only=len(a1 - a0))
    out["corrupted_n"] = int(len(split["corrupted"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="独立产物目录")
    ap.add_argument("--dry-run", action="store_true", help="只建切分并打印体检信息，不训练")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "cells").mkdir(parents=True, exist_ok=True)
    # 关键：把 s1_main 的 ART 指到独立目录，所有落盘都跟着走。
    M.ART = out
    M.LOG = M.Log("a")
    log = M.log
    log("EXTRA_START pid=%d out=%s torch=%s host=%s gpu=%s" % (os.getpid(), out, torch.__version__, *M.host_gpu()))

    data = M.CifarData()
    md5 = hashlib.md5()
    with open(Path(M.DATA_ROOT) / "cifar-10-python.tar.gz", "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            md5.update(b)
    if md5.hexdigest() != EXPECTED_MD5:
        raise AssertionError("CIFAR MD5 不符")
    npar = sum(p.numel() for p in M.build_model(MODEL).parameters())
    if not (280000 <= npar <= 350000):
        raise AssertionError("cnn_small 参数量越界")
    log("DATA_OK md5=%s train=%d test=%d split_seed=2026 model=%s params=%d cells=%d trainings=%d"
        % (md5.hexdigest(), len(data.train_images), len(data.test_images), MODEL, npar,
           len(CELLS), len(CELLS) * 3))

    store = M.ResultStore(False)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    if args.dry_run:
        for task, rho, seed in CELLS:
            split = data.split(task, rho)
            comp = composition(split, data)
            log("DRYRUN %s %s rho=%.2f seed=%d %s" % (task, MODEL, rho, seed, json.dumps(comp, ensure_ascii=False)))
            if task == "T1" and comp["a1_train"]["dog_images_in_split"] != 0:
                raise AssertionError("T1 ρ=0.00 的 A1 训练集里出现了狗图")
            if task == "T1" and comp["a0_train"]["dog_images_in_split"] != 500:
                raise AssertionError("T1 的 A0′ 训练集里狗图不是 500 张")
            if task == "T2" and comp["a0p_vs_a1_train"]["a0p_only"] != 0:
                raise AssertionError("T2 的 A0′ 与 A1 训练集应当完全相同")
        log("DRYRUN_OK cells=%d" % len(CELLS))
        return
    for ci, (task, rho, seed) in enumerate(CELLS, 1):
        tag0 = "EXTRA_%s_%s_rho%.2f_seed%d" % (task, MODEL, rho, seed)
        log("CELL_START %d/%d %s" % (ci, len(CELLS), tag0))
        t_cell = time.time()
        split = data.split(task, rho)
        comp = composition(split, data)
        log("SPLIT %s %s" % (tag0, json.dumps(comp, ensure_ascii=False)))
        if task == "T1" and comp["a1_train"]["dog_images_in_split"] != 0:
            raise AssertionError("T1 ρ=0.00 的 A1 训练集里出现了狗图")
        if task == "T1" and comp["a0_train"]["dog_images_in_split"] != 500:
            raise AssertionError("T1 的 A0′ 训练集里狗图不是 500 张")
        ck0 = M.train_one(MODEL, split["a0_train"], split["a0_val"], seed, tag0 + "_A0p", data, 0.05)
        ck1 = M.train_one(MODEL, split["a1_train"], split["a1_val"], seed, tag0 + "_A1", data, 0.05)
        ck2 = M.train_one(MODEL, split["a0_train"], split["a0_val"], 20000 + seed, tag0 + "_A2p", data, 0.05)
        ms = [M.model_from_ckpt(ck, device) for ck in (ck0, ck1, ck2)]
        mets = [M.evaluate(m, task, data, split["corrupted"], device) for m in ms]
        for arm, ck, met in zip(("A0p", "A1", "A2p"), (ck0, ck1, ck2), mets):
            note = "own_val_loss;corrupted_train_clean_recall=%s" % met.get("corrupted_clean_recall", "")
            if task == "T2":
                note += ";acc_hard=acc_clean_official_test_no_mislabeled_test_cats"
            store.add(M.base_row(task, MODEL, arm, rho, seed, met, ck, note=note))
        pmetric = M.primary_metric(task)
        cell_rec = dict(task=task, model=MODEL, rho="%.2f" % rho, seed=seed, tag=tag0,
                        metric=pmetric, composition=comp)
        cell_rec["arms"] = {arm: dict(best_epoch=ck["best_epoch"], epochs=ck["epochs"],
                                      best_val_loss=ck["best_val_loss"], init_seed=ck["init_seed"],
                                      acc_clean=m["acc_clean"], acc_hard=m["acc_hard"],
                                      dog_fp=m["dog_fp"], cat_recall=m["cat_recall"],
                                      dog_recall=m["dog_recall"])
                            for arm, ck, m in zip(("A0p", "A1", "A2p"), (ck0, ck1, ck2), mets)}
        cell_rec["a0_no_dog_primary"] = mets[1][pmetric]      # ρ=0.00 的 A1 即「训练集无狗」基线
        cell_rec["a0p_with_dog_primary"] = mets[0][pmetric]
        cell_rec["a1_rho000_primary"] = mets[1][pmetric]
        cell_rec["a2p_primary"] = mets[2][pmetric]
        cell_rec["a0p_minus_a0"] = mets[0][pmetric] - mets[1][pmetric]
        cell_rec["a2p_minus_a0p"] = mets[2][pmetric] - mets[0][pmetric]
        cell_rec["sec"] = round(time.time() - t_cell, 2)
        M.jdump(cell_rec, out / "cells" / (tag0 + ".json"))
        log("CELL_DONE %s metric=%s a0p=%.8f a1=%.8f a2p=%.8f a0p_minus_a0=%.8f sec=%.1f"
            % (tag0, pmetric, mets[0][pmetric], mets[1][pmetric], mets[2][pmetric],
               cell_rec["a0p_minus_a0"], cell_rec["sec"]))
        del ms, ck0, ck1, ck2
        torch.cuda.empty_cache()
    log("EXTRA_OK cells=%d result_rows=%d out=%s" % (len(CELLS), len(store.rows), out))


if __name__ == "__main__":
    main()
