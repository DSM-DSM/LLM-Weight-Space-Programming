#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段二补充：MNIST 数字对 3v8 与 6v9 的权重直写实验。

协议与 code/probe/s7_mnist.py 完全一致，唯一的差别是两个任务换成 3 对 8、6 对 9：
  - 数据加载、7x7 降采样（4x4 块均值）、N_TEST=2000（每类均分）
  - 三条基线（全零随机权重 / 最近类均值 LDA / 逻辑回归 lr=0.5 iters=1500）
  - 三个信息条件 C1 只给类别名 / C2 只给平均图 / C3 两者都给
  - 每条件重复 2 次
  - 提示词模板、浮点数解析、只调偏置的阈值校准，全部照抄原脚本
  - 逻辑回归超参：lr=0.5、iters=1500、无隐层（7x7=49 维直接线性分类器）

与 0 对 1 唯一的区别：任务标签列表。数字对在原脚本里本就是参数化的
（tasks 列表 + np.isin 标签筛选），因此这里只改 tasks 与输出文件名，
不改任何训练/提示词/解析逻辑，保证三对可直接并表比较。

输出：s7_mnist_pairs.csv（表头与 s7_mnist.csv 完全一致）
"""
from __future__ import annotations

import csv
import json
import re
import ssl
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen")
LOG = ROOT / "run_s7_mnist_pairs.log"
DATA = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\final-project\data\mnist_raw\MNIST\raw")
sys.path.insert(0, str(Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s3_obstacle") / "code"))

URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"
SIDE = 7          # 28 / 4 = 7，降采样后边长
DIM = SIDE * SIDE
N_TEST = 2000
REPEAT = 2


def log(msg):
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")
    print(msg, flush=True)


def read_idx(path):
    raw = Path(path).read_bytes()
    ndim = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw[4 + 4 * ndim:], dtype=np.uint8).reshape(dims)


def downsample(X, k=4):
    n, h, w = X.shape
    return X.reshape(n, h // k, k, w // k, k).mean(axis=(2, 4))


def call_llm(prompt, tag):
    import s3_main as M
    key = M.read_key("DEEPSEEK_API_KEY")
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 8192, "temperature": 0.0, "stream": False,
            "thinking": {"type": "disabled"}}
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    t0 = time.time()
    try:
        req = urllib.request.Request(
            URL, data=raw, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + key, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=180,
                                    context=ssl.create_default_context()) as r:
            p = json.loads(r.read().decode("utf-8"))
        ch = (p.get("choices") or [{}])[0]
        txt = ((ch.get("message") or {}).get("content") or "")
        log("  %-16s %5.1fs finish=%s 正文=%d字" %
            (tag, time.time() - t0, ch.get("finish_reason"), len(txt)))
        return txt
    except Exception as exc:                                    # noqa: BLE001
        log("  %-16s 失败 %s: %s" % (tag, type(exc).__name__, str(exc)[:90]))
        return ""


def grab_floats(txt, need):
    """从回复里按出现顺序抓够 need 个浮点数（对超长权重列表最稳）。"""
    if not txt:
        return None
    nums = re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt)
    vals = [float(x) for x in nums]
    return vals[:need] if len(vals) >= need else None


def fmt_grid(v, side=SIDE, digits=3):
    out = []
    for r in range(side):
        out.append(" ".join(("%." + str(digits) + "f") % v[r * side + c]
                            for c in range(side)))
    return "\n".join(out)


def acc(W, b, X, y):
    scores = X @ W.T + b
    return float((scores.argmax(axis=1) == y).mean())


def calibrate_binary(w, Xa, ya):
    """只调偏置：在训练集上扫一遍阈值，找出让准确率最高的那个。
    这一步不改变 LLM 给出的权重方向，只回答「方向对不对」。"""
    s = Xa @ w
    best_b, best = 0.0, -1.0
    for thr in np.percentile(s, np.linspace(0.5, 99.5, 199)):
        a = float(((s > thr).astype(int) == ya).mean())
        if a > best:
            best, best_b = a, -float(thr)
    return best_b, best


def lda_from_means(mu, priors=None):
    """最近类均值判别器：w_c = mu_c，b_c = -||mu_c||^2/2（等协方差下的 LDA）。"""
    k = mu.shape[0]
    W = mu.copy()
    b = -0.5 * (mu ** 2).sum(axis=1)
    if priors is not None:
        b = b + np.log(priors)
    return W, b


def logreg(X, y, k, iters=1500, lr=0.5):
    n, d = X.shape
    W = np.zeros((k, d))
    b = np.zeros(k)
    Y = np.eye(k)[y]
    for _ in range(iters):
        z = X @ W.T + b
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        g = (p - Y) / n
        W -= lr * (g.T @ X + 1e-4 * W)
        b -= lr * g.sum(axis=0)
    return W, b


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    log("\n" + "=" * 74)
    log("S7 阶段二补充：MNIST 3v8 / 6v9 权重直写（7x7 降采样，%d 维）" % DIM)
    log("=" * 74)

    Xtr = downsample(read_idx(DATA / "train-images-idx3-ubyte") / 255.0).reshape(-1, DIM)
    ytr = read_idx(DATA / "train-labels-idx1-ubyte")
    Xte = downsample(read_idx(DATA / "t10k-images-idx3-ubyte") / 255.0).reshape(-1, DIM)
    yte = read_idx(DATA / "t10k-labels-idx1-ubyte")
    log("训练 %s 测试 %s 降采样后每张 %d 个数" % (Xtr.shape, Xte.shape, DIM))

    # 仅此一处与 s7_mnist.py 不同：任务换成 3 对 8 与 6 对 9
    tasks = [("T8_3v8", [3, 8]), ("T9_6v9", [6, 9])]
    rows = []

    for tname, classes in tasks:
        k = len(classes)
        m_tr = np.isin(ytr, classes)
        m_te = np.isin(yte, classes)
        Xa, ya_raw = Xtr[m_tr], ytr[m_tr]
        Xb, yb_raw = Xte[m_te], yte[m_te]
        # 只取前 N_TEST 张，保持各类均衡
        idx = []
        per = N_TEST // k
        for c in classes:
            idx.extend(np.where(yb_raw == c)[0][:per].tolist())
        Xb, yb_raw = Xb[idx], yb_raw[idx]
        remap = {c: i for i, c in enumerate(classes)}
        ya = np.array([remap[v] for v in ya_raw])
        yb = np.array([remap[v] for v in yb_raw])

        mu = np.stack([Xa[ya == i].mean(axis=0) for i in range(k)])
        priors = np.array([(ya == i).mean() for i in range(k)])

        # 三条基线
        Wr = np.zeros((k, DIM)); br = np.zeros(k)
        acc_rand = acc(Wr, br, Xb, yb)
        Wl, bl = lda_from_means(mu, priors)
        acc_lda = acc(Wl, bl, Xb, yb)
        Wg, bg = logreg(Xa, ya, k)
        acc_lr = acc(Wg, bg, Xb, yb)

        log("\n【%s】%d 类：%s  测试集 %d 张" % (tname, k, classes, len(yb)))
        log("  基线：随机=%.4f  最近类均值=%.4f  逻辑回归训练=%.4f" %
            (acc_rand, acc_lda, acc_lr))
        log("  理论随机水平 = %.4f" % (1.0 / k))

        # 三个信息条件
        name_map = {0: "零", 1: "一", 2: "二", 3: "三", 4: "四",
                    5: "五", 6: "六", 7: "七", 8: "八", 9: "九"}
        cls_desc = "、".join("数字%s" % name_map[c] for c in classes)
        head = ("你要为一个手写数字分类器手写权重。不允许训练、不允许试错、"
                "不允许查看任何样本图片。\n\n"
                "任务：判断一张 %dx%d 的灰度小图属于哪一类（候选：%s）。\n"
                "这张小图是把 28x28 的手写数字按 4x4 块取平均降采样得到的，"
                "共 %d 个数，取值范围 0 到 1，按行优先排列。\n\n") % (SIDE, SIDE, cls_desc, DIM)

        if k == 2:
            ask = ("请给出 %d 个权重 w1..w%d 和一个偏置 b。\n"
                   "当 w1*x1 + ... + w%d*x%d + b > 0 时判为第 2 类（数字%s），"
                   "否则判为第 1 类（数字%s）。\n"
                   "只输出 JSON：{\"w\": [%d 个数字], \"b\": 一个数字}") % (
                       DIM, DIM, DIM, DIM, name_map[classes[1]],
                       name_map[classes[0]], DIM)
        else:
            ask = ("请给出 %d 组权重。第 c 类的分数为 "
                   "w[c][0]*x1 + ... + w[c][%d]*x%d + b[c]，取分数最高的类作为预测。\n"
                   "只输出 JSON：{\"w\": [[...%d 个数字...], 共 %d 行], \"b\": [%d 个数字]}") % (
                       k, DIM - 1, DIM, DIM, k, k)

        conds = []
        conds.append(("C1_只给类别名", head + ask + "\n\n只输出 JSON，不要解释。"))
        mean_txt = "\n\n以下是训练集上每一类的平均图（%dx%d，按行优先，每个数在 0-1 之间）：\n" % (SIDE, SIDE)
        for i, c in enumerate(classes):
            mean_txt += "\n数字%s 的平均图：\n%s\n" % (name_map[c], fmt_grid(mu[i]))
        conds.append(("C2_只给平均图", head + mean_txt + "\n" + ask + "\n\n只输出 JSON，不要解释。"))
        conds.append(("C3_两者都给", head + "\n（你了解手写数字的样子，可以结合下表。）\n"
                      + mean_txt + "\n" + ask + "\n\n只输出 JSON，不要解释。"))

        for cname, prompt in conds:
            for rep in range(REPEAT):
                txt = call_llm(prompt, "%s_%s_r%d" % (tname, cname[:2], rep))
                # 二分类只要一组权重 + 一个偏置；多分类要 k 组
                need = (DIM + 1) if k == 2 else (DIM * k + k)
                vals = grab_floats(txt, need)
                row = {"task": tname, "cond": cname, "rep": rep, "acc": "",
                       "acc_rand": "%.4f" % acc_rand, "acc_lda": "%.4f" % acc_lda,
                       "acc_lr": "%.4f" % acc_lr, "status": "failed"}
                if not (txt or "").strip():
                    # API 调用失败：保留该行，记 failed，不跳过、不填充随机数
                    log("    %s 第%d次：API 返回空正文，记 status=failed" %
                        (cname, rep + 1))
                    rows.append(row)
                    continue
                if vals is None:
                    got = len(re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt or ""))
                    row["status"] = "parse_failed"
                    log("    %s 第%d次：只抓到 %d/%d 个数，记 parse_failed" %
                        (cname, rep + 1, got, need))
                    log("      正文前 320 字：%s" %
                        (txt or "").replace("\n", " ")[:320])
                    rows.append(row)
                    continue
                if k == 2:
                    w = np.array(vals[:DIM], dtype=float)
                    bb_given = float(vals[DIM])
                    a_raw = float((((Xb @ w + bb_given) > 0).astype(int) == yb).mean())
                    bb_cal, _ = calibrate_binary(w, Xa, ya)
                    a_cal = float((((Xb @ w + bb_cal) > 0).astype(int) == yb).mean())
                    row.update({"acc": "%.4f" % a_raw, "acc_cal": "%.4f" % a_cal,
                                "b_given": "%.4f" % bb_given, "b_cal": "%.4f" % bb_cal,
                                "status": "ok", "w_mean": "%.4f" % w.mean(),
                                "w_absmax": "%.4f" % np.abs(w).max()})
                    log("    %-14s 第%d次：原样=%.4f  校准阈值后=%.4f  (b: 给%.3f → 校准%.3f)" %
                        (cname, rep + 1, a_raw, a_cal, bb_given, bb_cal))
                else:
                    W = np.array(vals[:DIM * k], dtype=float).reshape(k, DIM)
                    bb_given = np.array(vals[DIM * k:need], dtype=float)
                    a_raw = acc(W, bb_given, Xb, yb)
                    a_cal = acc(W, bb_given, Xb, yb)
                    row.update({"acc": "%.4f" % a_raw, "acc_cal": "%.4f" % a_cal,
                                "status": "ok", "w_mean": "%.4f" % W.mean(),
                                "w_absmax": "%.4f" % np.abs(W).max()})
                    log("    %-14s 第%d次：原样=%.4f" % (cname, rep + 1, a_raw))
                rows.append(row)

    log("\n" + "=" * 74)
    log("%-10s %-16s %8s %8s %8s %8s" % ("任务", "条件", "原样", "校准后", "最近均值", "训练"))
    log("-" * 74)
    for tname, _ in tasks:
        for cname in ["C1_只给类别名", "C2_只给平均图", "C3_两者都给"]:
            sub = [r for r in rows if r["task"] == tname and r["cond"] == cname
                   and r["status"] == "ok"]
            if not sub:
                log("%-10s %-16s %8s %8s %8s %8s" % (tname, cname, "失败", "-", "-", "-"))
                continue
            a = [float(r["acc"]) for r in sub]
            c = [float(r.get("acc_cal", "nan")) for r in sub]
            log("%-10s %-16s %8.4f %8.4f %8s %8s" %
                (tname, cname, sum(a) / len(a), sum(c) / len(c),
                 sub[0]["acc_lda"], sub[0]["acc_lr"]))

    # 表头与 s7_mnist.csv 完全一致，便于直接并表
    keys = ["task", "cond", "rep", "acc", "acc_rand", "acc_lda", "acc_lr",
            "status", "w_mean", "w_absmax"]
    with (ROOT / "s7_mnist_pairs.csv").open("w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in keys})

    # 附带完整中间量（含校准偏置、给定偏置），只作证据，不改主表
    with (ROOT / "s7_mnist_pairs_full.json").open("w", encoding="utf-8") as fh:
        json.dump({"model": MODEL, "side": SIDE, "dim": DIM, "n_test": N_TEST,
                   "repeat": REPEAT, "logreg": {"lr": 0.5, "iters": 1500},
                   "rows": rows}, fh, ensure_ascii=False, indent=2)
    log("\nS7_MNIST_PAIRS_OK")


if __name__ == "__main__":
    main()
