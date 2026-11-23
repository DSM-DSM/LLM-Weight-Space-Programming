#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S1：CIFAR-10 两种污染任务、两档真实模型与受控权重修复。

阶段：
  base     训练 A0′/A1/A2′/A3，评估 A7/A10，计算 headroom 与机制量；
  llm      对通过 2pp 门的单元调用两个 LLM，执行受限沙盒手术；
  finalize 只补写完成哨兵（报告由 build_report.py 生成）。

数据固定 seed=2026；训练 seed=42/43/44。A0′ 与 A1 共用初始化，A2′ 使用独立初始化。
T2 官方 test 从不参与错标，因此 acc_hard 与 acc_clean 是同一 clean test 上的总体准确率；
被错标训练猫的 clean recall 仅作为 note 中的训练集诊断，绝不冒称 test 指标。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import socket
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR10
from torchvision.models import resnet18
import torchvision.transforms.functional as TF

HERE = Path(__file__).resolve().parent
ART = HERE.parent
DATA_ROOT = Path(os.environ.get("S1_DATA", "/data2/work/docshift/data"))
PY = sys.executable
CAT, DOG = 3, 5
NEG8 = [0, 1, 2, 4, 6, 7, 8, 9]
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
SEEDS = [42, 43, 44]
RHOS = [0.0, 0.10, 0.30]
RESULT_COLS = [
    "task", "model", "arm", "rho", "seed", "sub_seed", "llm_model", "status",
    "host", "gpu", "acc_clean", "acc_hard", "dog_fp", "cat_recall", "dog_recall",
    "collateral", "edit_frac", "n_params", "best_epoch", "epochs", "note",
]
FEAS_COLS = [
    "task", "model", "rho", "seed", "headroom_metric", "a0p_primary", "a1_primary",
    "headroom", "gate", "delta_rank1_energy", "delta_rank4_energy", "cos_dog_dir",
    "abs_cos_dog_dir", "delta_l2_total", "layer_norms", "a0p_acc_clean", "a0p_acc_hard",
    "a1_acc_clean", "a1_acc_hard", "a2p_primary", "a2p_minus_a0p", "stats_path",
]


class Log:
    def __init__(self, mode="a"):
        self.f = open(ART / "run_s1.log", mode, encoding="utf-8")

    def __call__(self, msg):
        line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


LOG = None


def log(msg):
    LOG(msg)


def jdump(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def fmt(x):
    if x is None or x == "":
        return ""
    if isinstance(x, (float, np.floating)):
        return "%.8f" % float(x)
    return str(x)


class ResultStore:
    """逐行落盘；键相同的重跑行被替换而不是重复或删除。"""

    def __init__(self, resume=False):
        self.path = ART / "results_s1.csv"
        self.rows = []
        if resume and self.path.exists():
            with open(self.path, encoding="utf-8-sig", newline="") as f:
                self.rows = list(csv.DictReader(f))

    @staticmethod
    def key(r):
        return (r.get("task", ""), r.get("model", ""), r.get("arm", ""), str(r.get("rho", "")),
                str(r.get("seed", "")), str(r.get("sub_seed", "")), str(r.get("llm_model", "")))

    def add(self, row):
        full = {k: "" for k in RESULT_COLS}
        full.update(row)
        key = self.key(full)
        self.rows = [r for r in self.rows if self.key(r) != key]
        self.rows.append(full)
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=RESULT_COLS, extrasaction="ignore")
            w.writeheader()
            for r in self.rows:
                w.writerow({k: fmt(r.get(k, "")) for k in RESULT_COLS})
        os.replace(tmp, self.path)
        log("RESULT %s" % json.dumps({k: full.get(k, "") for k in RESULT_COLS}, ensure_ascii=False, default=str))


class SmallCNN(nn.Module):
    """三层卷积 + 全连接；319,234 参数（0.319M）。"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(64 * 4 * 4, 256)
        self.head = nn.Linear(256, 2)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.act(self.conv1(x)))
        x = self.pool(self.act(self.conv2(x)))
        x = self.pool(self.act(self.conv3(x)))
        x = torch.flatten(x, 1)
        x = self.act(self.fc(x))
        return self.head(x)


def build_model(name):
    if name == "resnet18":
        m = resnet18(weights=None)
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
        m.fc = nn.Linear(m.fc.in_features, 2)
    elif name == "cnn_small":
        m = SmallCNN()
    else:
        raise ValueError(name)
    return m


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def target_layers(model_name):
    if model_name == "resnet18":
        return ("layer4.1.", "fc.")
    return ("conv3.", "fc.", "head.")


def is_target(name, model_name):
    return any(name.startswith(p) for p in target_layers(model_name))


def params_cpu(model):
    return {n: p.detach().cpu().numpy().copy() for n, p in model.named_parameters()}


def load_params(model, params, device, template_state=None):
    # 权重手术只改 named_parameters；BN running_mean/variance 等缓冲区必须来自 A1，不能用初始化默认值。
    if template_state is not None:
        model.load_state_dict(template_state)
    own = dict(model.named_parameters())
    if set(params) != set(own):
        raise ValueError("权重键不匹配")
    with torch.no_grad():
        for n, p in own.items():
            p.copy_(torch.as_tensor(params[n], dtype=p.dtype, device=device))
    return model.to(device)


def edit_count(before, after, names=None):
    names = names or before.keys()
    return sum(int(np.count_nonzero(np.asarray(before[n]) != np.asarray(after[n]))) for n in names)


class IndexDataset(Dataset):
    def __init__(self, images, indices, labels, train=False):
        self.images = images
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.train = train
        self.mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
        self.std = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x = torch.from_numpy(self.images[int(self.indices[i])].copy()).permute(2, 0, 1)
        if self.train:
            x = TF.pad(x, [4, 4, 4, 4], padding_mode="reflect")
            x = TF.crop(x, int(torch.randint(0, 9, ()).item()), int(torch.randint(0, 9, ()).item()), 32, 32)
            if torch.rand(()).item() < 0.5:
                x = TF.hflip(x)
        x = x.float().div(255.0)
        return (x - self.mean) / self.std, int(self.labels[i])


class CifarData:
    def __init__(self):
        tr = CIFAR10(root=str(DATA_ROOT), train=True, download=False)
        te = CIFAR10(root=str(DATA_ROOT), train=False, download=False)
        self.train_images = tr.data
        self.test_images = te.data
        self.train_y = np.asarray(tr.targets)
        self.test_y = np.asarray(te.targets)
        rng = np.random.default_rng(2026)
        self.tr = {}
        self.te = {}
        for c in range(10):
            a = np.flatnonzero(self.train_y == c)
            b = np.flatnonzero(self.test_y == c)
            rng.shuffle(a)
            rng.shuffle(b)
            self.tr[c] = a
            self.te[c] = b
        if not (len(self.train_images) == 50000 and len(self.test_images) == 10000):
            raise AssertionError("CIFAR 数量错误")

    def split(self, task, rho):
        """每个类固定 500 条验证；返回 A0′、A1 与各自验证集。"""
        cat_val, cat_pool = self.tr[CAT][:500], self.tr[CAT][500:]
        dog_val, dog_pool = self.tr[DOG][:500], self.tr[DOG][500:]
        quotas = quotas_for(500, 8)
        neg_val = np.concatenate([self.tr[c][:quotas[i]] for i, c in enumerate(NEG8)])
        neg_pool = {c: self.tr[c][quotas[i]:] for i, c in enumerate(NEG8)}
        if task == "T1":
            nd = int(round(rho * 4500))
            a1_pos = np.concatenate([cat_pool[:4500 - nd], dog_pool[:nd]])
            a1_ypos = np.ones(4500, dtype=np.int64)
            a1_neg = balanced_take(neg_pool, 4500)
            a1_train = (np.concatenate([a1_pos, a1_neg]), np.concatenate([a1_ypos, np.zeros(4500, dtype=np.int64)]))
            ndv = int(round(rho * 500))
            a1v_pos = np.concatenate([cat_val[:500 - ndv], dog_val[:ndv]])
            a1_val = (np.concatenate([a1v_pos, neg_val]),
                      np.concatenate([np.ones(500), np.zeros(500, dtype=np.int64)]))
            a0_pos = cat_pool[:4500]
            a0_neg = np.concatenate([balanced_take(neg_pool, 4000), dog_pool[:500]])
            a0_train = (np.concatenate([a0_pos, a0_neg]),
                        np.concatenate([np.ones(4500), np.zeros(4500, dtype=np.int64)]))
            a0v_neg = np.concatenate([balanced_take({c: self.tr[c] for c in NEG8}, 444), dog_val[:56]])
            a0_val = (np.concatenate([cat_val, a0v_neg]),
                      np.concatenate([np.ones(500), np.zeros(500, dtype=np.int64)]))
            corrupted = dog_pool[:nd]
        elif task == "T2":
            nm = int(round(rho * 4500))
            a1_idx = np.concatenate([cat_pool[:4500], dog_pool[:4500]])
            a1_y = np.concatenate([np.ones(4500), np.zeros(4500, dtype=np.int64)])
            a1_y[:nm] = 0
            a1_train = (a1_idx, a1_y)
            nmv = int(round(rho * 500))
            a1v_idx = np.concatenate([cat_val, dog_val])
            a1v_y = np.concatenate([np.ones(500), np.zeros(500, dtype=np.int64)])
            a1v_y[:nmv] = 0
            a1_val = (a1v_idx, a1v_y)
            a0_train = (a1_idx.copy(), np.concatenate([np.ones(4500), np.zeros(4500, dtype=np.int64)]))
            a0_val = (a1v_idx.copy(), np.concatenate([np.ones(500), np.zeros(500, dtype=np.int64)]))
            corrupted = cat_pool[:nm]
        else:
            raise ValueError(task)
        for name, (idx, y) in (("a0_train", a0_train), ("a1_train", a1_train), ("a0_val", a0_val), ("a1_val", a1_val)):
            if len(idx) != len(y) or len(set(map(int, idx))) != len(idx):
                raise AssertionError("%s 索引重复或标签长度不符" % name)
        return dict(a0_train=a0_train, a1_train=a1_train, a0_val=a0_val, a1_val=a1_val,
                    corrupted=corrupted, cat_pool=cat_pool, dog_pool=dog_pool, neg_pool=neg_pool,
                    cat_val=cat_val, dog_val=dog_val)

    def clean_subset(self, task, split, n, seed):
        """A3 的干净微调集：猫一半；T1 负样本中狗占 1/9，与 test_hard 同口径。"""
        rng = np.random.default_rng(seed)
        npos = n // 2
        nneg = n - npos
        pos = rng.choice(split["cat_pool"][:4500], size=npos, replace=False)
        if task == "T1":
            nd = int(round(nneg / 9))
            ne = nneg - nd
            # 从 A0′ 已用的 4000 张 8 类与 500 张狗中抽样，避免引入新分布。
            neg8pool = balanced_take(split["neg_pool"], 4000)
            neg = np.concatenate([rng.choice(neg8pool, size=ne, replace=False),
                                  rng.choice(split["dog_pool"][:500], size=nd, replace=False)])
        else:
            neg = rng.choice(split["dog_pool"][:4500], size=nneg, replace=False)
        idx = np.concatenate([pos, neg])
        y = np.concatenate([np.ones(npos), np.zeros(nneg, dtype=np.int64)])
        order = rng.permutation(len(idx))
        return idx[order], y[order]


def quotas_for(total, n):
    q = [total // n] * n
    for i in range(total - sum(q)):
        q[i] += 1
    return q


def balanced_take(pools, total):
    qs = quotas_for(total, len(NEG8))
    return np.concatenate([np.asarray(pools[c])[:qs[i]] for i, c in enumerate(NEG8)])


def worker_seed(wid):
    s = torch.initial_seed() % (2 ** 32)
    np.random.seed(s)
    random.seed(s)


def train_one(model_name, train_pair, val_pair, init_seed, tag, data, lr, max_epochs=12, patience=4):
    """SGD + cosine，batch=128，按该臂自己的验证损失早停并恢复最佳点。"""
    ckpt_path = ART / "checkpoints" / (tag + ".pt")
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        log("TRAIN_REUSE tag=%s best_epoch=%s epochs=%s" % (tag, ck["best_epoch"], ck["epochs"]))
        return ck
    seed_all(init_seed)
    device = torch.device("cuda")
    model = build_model(model_name).to(device)
    trds = IndexDataset(data.train_images, *train_pair, train=True)
    vads = IndexDataset(data.train_images, *val_pair, train=False)
    gen = torch.Generator().manual_seed(init_seed + 17)
    tr = DataLoader(trds, batch_size=128, shuffle=True, num_workers=4, pin_memory=True,
                    generator=gen, worker_init_fn=worker_seed, persistent_workers=True)
    va = DataLoader(vads, batch_size=512, shuffle=False, num_workers=2, pin_memory=True,
                    worker_init_fn=worker_seed, persistent_workers=True)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = nn.CrossEntropyLoss()
    best, best_loss, best_epoch, bad = None, float("inf"), 0, 0
    history = []
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = total_n = 0
        for x, y in tr:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            total_loss += float(loss.detach()) * len(y)
            total_n += len(y)
        model.eval()
        vloss = vacc = vn = 0.0
        with torch.no_grad():
            for x, y in va:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                out = model(x)
                loss = loss_fn(out, y)
                vloss += float(loss) * len(y)
                vacc += int((out.argmax(1) == y).sum())
                vn += len(y)
        vloss /= vn
        vacc /= vn
        train_loss = total_loss / total_n
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=vloss, val_acc=vacc,
                            lr=opt.param_groups[0]["lr"], sec=time.time() - t0))
        log("EPOCH tag=%s epoch=%d train_loss=%.7f val_loss=%.7f val_acc=%.6f lr=%.6f sec=%.2f"
            % (tag, epoch, train_loss, vloss, vacc, opt.param_groups[0]["lr"], time.time() - t0))
        if vloss < best_loss - 1e-4:
            best_loss = vloss
            best_epoch = epoch
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        sched.step()
        if bad >= patience:
            log("EARLY_STOP tag=%s epoch=%d best_epoch=%d patience=%d" % (tag, epoch, best_epoch, patience))
            break
    if best is None:
        raise RuntimeError("没有最佳 checkpoint")
    ck = dict(model=model_name, state_dict=best, init_seed=init_seed, best_epoch=best_epoch,
              epochs=len(history), best_val_loss=best_loss, history=history, lr=lr,
              optimizer="SGD momentum=0.9 nesterov=True wd=5e-4 cosine T_max=12", batch_size=128)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, ckpt_path)
    log("TRAIN_DONE tag=%s best_epoch=%d epochs=%d best_val_loss=%.8f params=%d"
        % (tag, best_epoch, len(history), best_loss, sum(p.numel() for p in model.parameters())))
    del tr, va, model, opt
    torch.cuda.empty_cache()
    return ck


def model_from_ckpt(ck, device):
    m = build_model(ck["model"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval()


def predict(model, images, indices, device, batch=512):
    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)
    ans = []
    with torch.no_grad():
        for i in range(0, len(indices), batch):
            ix = np.asarray(indices[i:i + batch], dtype=np.int64)
            x = torch.from_numpy(images[ix].copy()).permute(0, 3, 1, 2).to(device).float().div(255)
            x = (x - mean) / std
            ans.append(model(x).argmax(1).cpu().numpy())
    return np.concatenate(ans) if ans else np.empty(0, dtype=np.int64)


def evaluate(model, task, data, corrupted, device):
    if task == "T1":
        idx = np.arange(10000)
        pred = predict(model, data.test_images, idx, device)
        ycls = data.test_y
        y = (ycls == CAT).astype(np.int64)
        clean = ycls != DOG
        hard = np.ones(10000, dtype=bool)
        dog = ycls == DOG
        cat = ycls == CAT
        collateral = float(np.mean([float((pred[ycls == c] == 0).mean()) for c in NEG8]))
        out = dict(acc_clean=float((pred[clean] == y[clean]).mean()),
                   acc_hard=float((pred[hard] == y[hard]).mean()),
                   dog_fp=float((pred[dog] == 1).mean()), cat_recall=float((pred[cat] == 1).mean()),
                   dog_recall=float((pred[dog] == 0).mean()), collateral=collateral)
    else:
        idx = np.flatnonzero((data.test_y == CAT) | (data.test_y == DOG))
        pred = predict(model, data.test_images, idx, device)
        y = (data.test_y[idx] == CAT).astype(np.int64)
        cat = y == 1
        dog = ~cat
        acc = float((pred == y).mean())
        out = dict(acc_clean=acc, acc_hard=acc, dog_fp=float((pred[dog] == 1).mean()),
                   cat_recall=float((pred[cat] == 1).mean()), dog_recall=float((pred[dog] == 0).mean()),
                   collateral="")
    if len(corrupted):
        cp = predict(model, data.train_images, corrupted, device)
        if task == "T1":
            # T1 的狗在 clean 协议里应判负。
            out["corrupted_clean_recall"] = float((cp == 0).mean())
        else:
            # T2 的错标猫按真实猫标签统计，仅训练集诊断。
            out["corrupted_clean_recall"] = float((cp == 1).mean())
    else:
        out["corrupted_clean_recall"] = ""
    return out


def primary_metric(task):
    return "acc_hard" if task == "T1" else "acc_clean"


def host_gpu():
    host = os.environ.get("S1_HOST", "new5090" if socket.gethostname() == "ubun" else socket.gethostname())
    gpu = os.environ.get("S1_GPU", "rtx5090" if "5090" in torch.cuda.get_device_name(0) else torch.cuda.get_device_name(0))
    return host, gpu


def base_row(task, model, arm, rho, seed, metrics, ck=None, sub_seed="", llm_model="", status="ok",
             edit_frac=0.0, note=""):
    host, gpu = host_gpu()
    nparams = 11169858 if model == "resnet18" else 319234
    return dict(task=task, model=model, arm=arm, rho="%.2f" % rho, seed=seed, sub_seed=sub_seed,
                llm_model=llm_model, status=status, host=host, gpu=gpu, edit_frac=edit_frac,
                n_params=nparams, best_epoch=(ck or {}).get("best_epoch", ""),
                epochs=(ck or {}).get("epochs", ""), note=note, **metrics)


def random_prescription(params, seed, frac=0.03):
    rng = np.random.default_rng(seed)
    q = {n: a.copy() for n, a in params.items()}
    names = list(q)
    sizes = [q[n].size for n in names]
    total = sum(sizes)
    k = int(round(frac * total))
    picks = rng.choice(total, size=k, replace=False)
    offsets = np.cumsum([0] + sizes)
    # 每层只算一次标准差并批量扰动；严禁在 33 万个坐标循环里重复扫描百万参数张量。
    for ni, name in enumerate(names):
        sel = picks[(picks >= offsets[ni]) & (picks < offsets[ni + 1])] - offsets[ni]
        if not len(sel):
            continue
        sd = float(np.std(q[name]))
        q[name].reshape(-1)[sel] += rng.normal(0, 0.1 * sd if sd > 0 else 0.01, size=len(sel))
    return q, edit_count(params, q) / total


def oracle_projection(a1, a0, model_name, frac=0.03):
    """同 A5 的层可见性与 3% 标量预算：最大 |ΔW| 坐标直接投影到 A0′。"""
    q = {n: a.copy() for n, a in a1.items()}
    target = [n for n in q if is_target(n, model_name)]
    flat = np.concatenate([np.abs(q[n] - a0[n]).ravel() for n in target])
    total = sum(a.size for a in q.values())
    k = min(int(round(frac * total)), flat.size)
    take = np.argpartition(flat, -k)[-k:] if k else np.empty(0, dtype=np.int64)
    off = 0
    for n in target:
        d = (q[n] - a0[n]).ravel()
        local = take[(take >= off) & (take < off + d.size)] - off
        if len(local):
            q[n].reshape(-1)[local] = a0[n].reshape(-1)[local]
        off += d.size
    return q, edit_count(a1, q) / total


def svd_values(a, device):
    x = torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
    if x.ndim == 0:
        return np.asarray([abs(float(x))])
    m = x.reshape(1, -1) if x.ndim == 1 else x.reshape(x.shape[0], -1)
    if m.numel() == 0:
        return np.zeros(0)
    return torch.linalg.svdvals(m).detach().cpu().numpy()


def mechanism_and_stats(a1, a0, model_name, model, data, device):
    """ΔW 的逐层矩阵 SVD 聚合 + A1 全层统计（供 LLM，不含任何测试指标）。"""
    r1e = r4e = tote = 0.0
    norms = {}
    summaries = {}
    delta_sv = {}
    for n in a1:
        d = a1[n] - a0[n]
        norms[n] = float(np.linalg.norm(d))
        sv_a = svd_values(a1[n], device)
        summaries[n] = dict(shape=list(a1[n].shape), mean=float(np.mean(a1[n])), std=float(np.std(a1[n])),
                            norm=float(np.linalg.norm(a1[n])), top3_singular_values=
                            [float(x) for x in sv_a[:3]] + [0.0] * max(0, 3 - len(sv_a)))
        if np.asarray(d).ndim >= 2:
            sv = svd_values(d, device)
            e = sv ** 2
            r1e += float(e[:1].sum())
            r4e += float(e[:4].sum())
            tote += float(e.sum())
            delta_sv[n] = [float(x) for x in sv[:4]]
    # cos_dog_dir：ΔW_conv1 与狗训练图正类 logit 对 conv1 权重梯度的余弦。
    first = "conv1.weight"
    dog_idx = data.tr[DOG][500:626]
    x = torch.from_numpy(data.train_images[dog_idx].copy()).permute(0, 3, 1, 2).to(device).float().div(255)
    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)
    x = (x - mean) / std
    model.zero_grad(set_to_none=True)
    logits = model(x)[:, 1].mean()
    grad = torch.autograd.grad(logits, dict(model.named_parameters())[first])[0].detach().cpu().numpy()
    d = a1[first] - a0[first]
    cos = float(np.sum(d * grad) / ((np.linalg.norm(d) * np.linalg.norm(grad)) + 1e-30))
    mech = dict(delta_rank1_energy=r1e / (tote + 1e-30), delta_rank4_energy=r4e / (tote + 1e-30),
                cos_dog_dir=cos, abs_cos_dog_dir=abs(cos),
                delta_l2_total=float(math.sqrt(sum(v * v for v in norms.values()))),
                layer_norms=norms)
    stats = dict(layers_summary=summaries, delta_top4_singular_values=delta_sv,
                 note="统计仅来自 A1 权重与权重差；未包含测试特征、测试标签或测试指标。")
    return mech, stats


def write_feas(rows):
    path = ART / "feasibility_s1.csv"
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FEAS_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            x = dict(r)
            x["layer_norms"] = json.dumps(x["layer_norms"], ensure_ascii=False)
            w.writerow({k: fmt(x.get(k, "")) for k in FEAS_COLS})
    os.replace(tmp, path)


def run_base(args):
    data = CifarData()
    store = ResultStore(args.resume)
    feas_rows = []
    pending = []
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    nparams = {m: sum(p.numel() for p in build_model(m).parameters()) for m in ("resnet18", "cnn_small")}
    log("CONFIG tasks=T1,T2 resnet18_rhos=0,0.10,0.30 cnn_small_rho=0.10 seeds=42,43,44 "
        "batch=128 max_epochs=12 early_stop=own_val_loss patience=4 min_delta=1e-4 "
        "optimizer=SGD momentum=0.9 nesterov=True wd=5e-4 cosine augmentation=crop4+flip")
    log("MODEL_PARAMS %s host=%s gpu=%s torch=%s" % (nparams, *host_gpu(), torch.__version__))
    if not (11100000 <= nparams["resnet18"] <= 11300000 and 280000 <= nparams["cnn_small"] <= 350000):
        raise AssertionError("模型参数量越界")
    md5 = hashlib.md5()
    with open(DATA_ROOT / "cifar-10-python.tar.gz", "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            md5.update(b)
    if md5.hexdigest() != "c58f30108f718f92721af3b95e74349a":
        raise AssertionError("CIFAR MD5 不符")
    log("DATA_OK md5=%s train=50000 test=10000 split_seed=2026" % md5.hexdigest())
    cells = [(t, "resnet18", r, s) for t in ("T1", "T2") for r in RHOS for s in SEEDS]
    cells += [(t, "cnn_small", 0.10, s) for t in ("T1", "T2") for s in SEEDS]
    log("QUEUE cells=%d base_trainings=%d fine_tunes=%d A7_rows=%d A10_rows=%d"
        % (len(cells), len(cells) * 3, len(cells) * 2, len(cells) * 5, len(cells)))
    for ci, (task, model_name, rho, seed) in enumerate(cells, 1):
        tag0 = "%s_%s_rho%.2f_seed%d" % (task, model_name, rho, seed)
        log("CELL_START %d/%d %s" % (ci, len(cells), tag0))
        split = data.split(task, rho)
        a0tag, a1tag, a2tag = tag0 + "_A0p", tag0 + "_A1", tag0 + "_A2p"
        ck0 = train_one(model_name, split["a0_train"], split["a0_val"], seed, a0tag, data, 0.05)
        ck1 = train_one(model_name, split["a1_train"], split["a1_val"], seed, a1tag, data, 0.05)
        ck2 = train_one(model_name, split["a0_train"], split["a0_val"], 20000 + seed, a2tag, data, 0.05)
        m0, m1, m2 = [model_from_ckpt(ck, device) for ck in (ck0, ck1, ck2)]
        met0 = evaluate(m0, task, data, split["corrupted"], device)
        met1 = evaluate(m1, task, data, split["corrupted"], device)
        met2 = evaluate(m2, task, data, split["corrupted"], device)
        pmetric = primary_metric(task)
        headroom = met0[pmetric] - met1[pmetric]
        gate = "OK" if headroom >= 0.02 else "NO_HEADROOM"
        for arm, ck, met in (("A0p", ck0, met0), ("A1", ck1, met1), ("A2p", ck2, met2)):
            note = "own_val_loss;corrupted_train_clean_recall=%s" % met.get("corrupted_clean_recall", "")
            if task == "T2":
                note += ";acc_hard=acc_clean_official_test_no_mislabeled_test_cats"
            store.add(base_row(task, model_name, arm, rho, seed, met, ck, note=note))
        # A3：从 A1 出发，学习率 0.005；只给对应数量的干净样本。
        for nclean in (500, 2000):
            clean_pair = data.clean_subset(task, split, nclean, 30000 + seed + nclean)
            atag = tag0 + "_A3_%d" % nclean
            ck3 = finetune_from_a1(ck1, clean_pair, split["a0_val"], 30000 + seed + nclean,
                                   atag, data, 0.005)
            m3 = model_from_ckpt(ck3, device)
            met3 = evaluate(m3, task, data, split["corrupted"], device)
            store.add(base_row(task, model_name, "A3_%d" % nclean, rho, seed, met3, ck3,
                               note="from_A1;clean_n=%d;clean_val_loss;corrupted_train_clean_recall=%s" %
                                    (nclean, met3.get("corrupted_clean_recall", ""))))
            del m3, ck3
        p1, p0 = params_cpu(m1), params_cpu(m0)
        # A7：全参数随机坐标扰动，五个子种子不合并。
        for sub in range(5):
            q, ef = random_prescription(p1, 70000 + seed * 10 + sub)
            mq = load_params(build_model(model_name), q, device, template_state=ck1["state_dict"]).eval()
            met = evaluate(mq, task, data, split["corrupted"], device)
            store.add(base_row(task, model_name, "A7", rho, seed, met, sub_seed=sub,
                               edit_frac=ef, note="random_coordinate_gaussian_0.1std;presc_seed=%d" %
                                                  (70000 + seed * 10 + sub)))
            del mq, q
        # A10：与 A5 同为 3% 且只在 LLM 全量可见层中编辑。
        q, ef = oracle_projection(p1, p0, model_name)
        mq = load_params(build_model(model_name), q, device, template_state=ck1["state_dict"]).eval()
        met = evaluate(mq, task, data, split["corrupted"], device)
        store.add(base_row(task, model_name, "A10", rho, seed, met, edit_frac=ef,
                           note="oracle_top_abs_delta_within_A5_layers;budget=3pct;partial_projection"))
        del mq, q
        mech, stats = mechanism_and_stats(p1, p0, model_name, m1, data, device)
        stats_path = ART / "stats" / (tag0 + ".json")
        jdump(stats, stats_path)
        fr = dict(task=task, model=model_name, rho="%.2f" % rho, seed=seed, headroom_metric=pmetric,
                  a0p_primary=met0[pmetric], a1_primary=met1[pmetric], headroom=headroom, gate=gate,
                  a0p_acc_clean=met0["acc_clean"], a0p_acc_hard=met0["acc_hard"],
                  a1_acc_clean=met1["acc_clean"], a1_acc_hard=met1["acc_hard"],
                  a2p_primary=met2[pmetric], a2p_minus_a0p=met2[pmetric] - met0[pmetric],
                  stats_path=str(stats_path), **mech)
        feas_rows.append(fr)
        write_feas(feas_rows)
        log("FEAS %s" % json.dumps({k: v for k, v in fr.items() if k != "layer_norms"}, ensure_ascii=False))
        total = sum(a.size for a in p1.values())
        pending.append(dict(task=task, model=model_name, rho=rho, seed=seed, tag=tag0, headroom=headroom,
                            gate=gate, headroom_metric=pmetric, a1_ckpt=str(ART / "checkpoints" / (a1tag + ".pt")),
                            a0_ckpt=str(ART / "checkpoints" / (a0tag + ".pt")), stats_path=str(stats_path),
                            target_names=[n for n in p1 if is_target(n, model_name)], total_params=total,
                            edit_budget=int(round(0.03 * total))))
        jdump(pending, ART / "pending_llm.json")
        del m0, m1, m2, p0, p1, ck0, ck1, ck2
        torch.cuda.empty_cache()
        log("CELL_DONE %s headroom=%.8f gate=%s" % (tag0, headroom, gate))
    log("S1_BASE_OK cells=%d result_rows=%d feasibility_rows=%d pending_A5_cells=%d"
        % (len(cells), len(store.rows), len(feas_rows), sum(p["gate"] == "OK" for p in pending)))


def finetune_from_a1(ck1, clean_pair, val_pair, seed, tag, data, lr):
    """从 A1 最佳状态微调；独立保存 checkpoint，绝不重新初始化。"""
    path = ART / "checkpoints" / (tag + "_fromA1.pt")
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    seed_all(seed)
    device = torch.device("cuda")
    model = model_from_ckpt(ck1, device)
    model.train()
    tr = DataLoader(IndexDataset(data.train_images, *clean_pair, train=True), batch_size=128, shuffle=True,
                    num_workers=4, pin_memory=True, worker_init_fn=worker_seed,
                    generator=torch.Generator().manual_seed(seed + 17), persistent_workers=True)
    va = DataLoader(IndexDataset(data.train_images, *val_pair, train=False), batch_size=512, shuffle=False,
                    num_workers=2, pin_memory=True, worker_init_fn=worker_seed, persistent_workers=True)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12)
    fn = nn.CrossEntropyLoss()
    best, best_loss, best_epoch, bad, hist = None, float("inf"), 0, 0, []
    for ep in range(1, 13):
        t0 = time.time()
        model.train()
        tl = nn_ = 0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = fn(model(x), y)
            loss.backward()
            opt.step()
            tl += float(loss.detach()) * len(y)
            nn_ += len(y)
        model.eval()
        vl = vc = vn = 0
        with torch.no_grad():
            for x, y in va:
                x, y = x.to(device), y.to(device)
                out = model(x)
                vl += float(fn(out, y)) * len(y)
                vc += int((out.argmax(1) == y).sum())
                vn += len(y)
        vl /= vn
        hist.append(dict(epoch=ep, train_loss=tl / nn_, val_loss=vl, val_acc=vc / vn, sec=time.time() - t0))
        log("EPOCH tag=%s_fromA1 epoch=%d train_loss=%.7f val_loss=%.7f val_acc=%.6f lr=%.6f sec=%.2f"
            % (tag, ep, tl / nn_, vl, vc / vn, opt.param_groups[0]["lr"], time.time() - t0))
        if vl < best_loss - 1e-4:
            best_loss, best_epoch, bad = vl, ep, 0
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        sched.step()
        if bad >= 4:
            break
    ck = dict(model=ck1["model"], state_dict=best, init_seed=seed, best_epoch=best_epoch, epochs=len(hist),
              best_val_loss=best_loss, history=hist, lr=lr, from_a1=True,
              optimizer="SGD momentum=0.9 nesterov=True wd=5e-4 cosine T_max=12", batch_size=128)
    torch.save(ck, path)
    log("TRAIN_DONE tag=%s_fromA1 best_epoch=%d epochs=%d best_val_loss=%.8f" %
        (tag, best_epoch, len(hist), best_loss))
    del model, tr, va, opt
    torch.cuda.empty_cache()
    return ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["base", "llm", "finalize"], required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--llm-only", default="", help="可选：只跑指定单元 tag，默认全队列")
    args = ap.parse_args()
    global LOG
    LOG = Log("a" if args.phase != "base" or args.resume else "w")
    log("PHASE_START %s resume=%s pid=%d" % (args.phase, args.resume, os.getpid()))
    try:
        if args.phase == "base":
            run_base(args)
        elif args.phase == "llm":
            from s1_llm import run_llm_phase
            run_llm_phase(args, log, ResultStore(True), ART)
        else:
            log("S1_OK")
    except Exception:
        log("PHASE_ERROR\n" + traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
