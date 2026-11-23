#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段二之二：MNIST 十分类，逐类生成权重。

为什么改成逐类
--------------
上一次一次性索要 10 类共 500 个数字，模型挂死超过十分钟（返回为空）。
而单次索要 50 个数字（二分类）是稳定成功的。所以这里改用"逐类生成"：
每次只问一个类，要 49 个权重 + 1 个偏置，共 10 次调用。

每次的提示词里都包含全部 10 类的平均图，因此模型能看到"目标类相对其他类
有什么不同"，但只需回答一个类的权重。

三种评估口径，缺一不可
--------------------
  原样      —— 直接用模型给的偏置
  归一化    —— 把每类权重缩到单位长度（消除不同调用之间的尺度漂移）
  校准偏置  —— 在训练集上为每类分数选一个中心，使 argmax 最准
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
LOG = ROOT / "run_s7_mnist10.log"
DATA = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\final-project\data\mnist_raw\MNIST\raw")
sys.path.insert(0, str(Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s3_obstacle") / "code"))

URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"
SIDE = 7
DIM = SIDE * SIDE
CLASSES = list(range(10))
N_TEST = 1000           # 每类取 1000 张测试
REPEAT = 1              # 每类只问一次（10 类 × 1 次 = 10 次调用）

CN = {0: "零", 1: "一", 2: "二", 3: "三", 4: "四",
      5: "五", 6: "六", 7: "七", 8: "八", 9: "九"}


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
    return X.reshape(n, h // k, k, w // k, k).mean(axis=(2, 4)).reshape(n, -1)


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
        with urllib.request.urlopen(req, timeout=150,
                                    context=ssl.create_default_context()) as r:
            p = json.loads(r.read().decode("utf-8"))
        ch = (p.get("choices") or [{}])[0]
        txt = ((ch.get("message") or {}).get("content") or "")
        log("  %-8s %5.1fs finish=%s 正文=%d字" %
            (tag, time.time() - t0, ch.get("finish_reason"), len(txt)))
        return txt
    except Exception as exc:                                    # noqa: BLE001
        log("  %-8s 失败 %s: %s" % (tag, type(exc).__name__, str(exc)[:90]))
        return ""


def grab_floats(txt, need):
    if not txt:
        return None
    vals = [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt)]
    return vals[:need] if len(vals) >= need else None


def fmt_grid(v, digits=2):
    return "\n".join(" ".join(("%." + str(digits) + "f") % v[r * SIDE + c]
                              for c in range(SIDE)) for r in range(SIDE))


def acc_argmax(S, y):
    return float((S.argmax(axis=1) == y).mean())


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    log("\n" + "=" * 74)
    log("S7 阶段二之二：MNIST 十分类，逐类生成权重（%d 维，%d 类）" % (DIM, len(CLASSES)))
    log("=" * 74)

    Xtr = downsample(read_idx(DATA / "train-images-idx3-ubyte") / 255.0)
    ytr = read_idx(DATA / "train-labels-idx1-ubyte")
    Xte = downsample(read_idx(DATA / "t10k-images-idx3-ubyte") / 255.0)
    yte = read_idx(DATA / "t10k-labels-idx1-ubyte")

    mu = np.stack([Xtr[ytr == c].mean(axis=0) for c in CLASSES])
    priors = np.array([(ytr == c).mean() for c in CLASSES])

    idx = []
    for c in CLASSES:
        idx.extend(np.where(yte == c)[0][:N_TEST].tolist())
    Xb, yb = Xte[idx], yte[idx]

    # 三条基线
    acc_major = float((np.bincount(yb).argmax() == yb).mean())
    W_lda = mu.copy()
    b_lda = -0.5 * (mu ** 2).sum(axis=1) + np.log(priors)
    acc_lda = acc_argmax(Xb @ W_lda.T + b_lda, yb)
    log("测试集 %d 张（每类 %d）" % (len(yb), N_TEST))
    log("基线：全判众数=%.4f  最近类均值(带先验)=%.4f" % (acc_major, acc_lda))

    # 逐类生成
    all_means_txt = "\n\n训练集上十个数字的平均图（7x7，行优先，取值 0 到 1）：\n"
    for c in CLASSES:
        all_means_txt += "\n数字%s（%d）的平均图：\n%s\n" % (CN[c], c, fmt_grid(mu[c]))

    W = np.zeros((len(CLASSES), DIM))
    B = np.zeros(len(CLASSES))
    ok = np.zeros(len(CLASSES), dtype=bool)

    for c in CLASSES:
        prompt = (
            "你要为一个手写数字识别器写一组权重，用来给候选数字 %d 打分。"
            "不允许训练、不允许试错、不允许查看任何样本图片。\n\n"
            "输入是一张 7x7 的灰度小图（由 28x28 手写数字按 4x4 块取平均降采样得到），"
            "共 %d 个数，取值 0 到 1，按行优先排列。\n" % (c, DIM)
            + all_means_txt +
            "\n请给出 %d 个权重 w1..w%d 和一个偏置 b，使得"
            "\"这张图是数字%d\"的得分 = w1*x1 + ... + w%d*x%d + b。\n"
            "打分时会把十个数字各自算一个得分，取最高的那个作为预测。"
            "所以你的权重要让数字%d得分高、其他数字得分低。\n"
            "只输出 JSON：{\"w\": [%d 个数字], \"b\": 一个数字}，不要解释。"
            % (DIM, DIM, c, DIM, DIM, c, DIM)
        )
        txt = call_llm(prompt, "digit%d" % c)
        vals = grab_floats(txt, DIM + 1)
        if vals is None:
            got = len(re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt or ""))
            log("    数字%d：只抓到 %d/%d 个数，跳过" % (c, got, DIM + 1))
            log("      正文前 200 字：%s" % (txt or "").replace("\n", " ")[:200])
            continue
        W[c] = np.array(vals[:DIM])
        B[c] = float(vals[DIM])
        ok[c] = True
        log("    数字%d：拿到 %d 个权重，w 范围 [%.2f, %.2f]，b=%.3f" %
            (c, DIM, W[c].min(), W[c].max(), B[c]))

    log("\n有效类别 %d/10" % ok.sum())
    if ok.sum() < 2:
        log("有效类别太少，无法评估")
        log("S7_MNIST10_FAIL")
        return

    # 三种口径
    S_raw = Xb @ W.T + B
    a_raw = acc_argmax(S_raw, yb)

    Wn = W.copy()
    for c in CLASSES:
        nrm = np.linalg.norm(Wn[c])
        if nrm > 1e-9:
            Wn[c] /= nrm
    a_norm = acc_argmax(Xb @ Wn.T, yb)

    # 余弦相似度分类：完全忽略模长，只比方向
    Xn = Xb / (np.linalg.norm(Xb, axis=1, keepdims=True) + 1e-9)
    a_cos = acc_argmax(Xn @ Wn.T, yb)

    # 校准：每类分数在训练集上的均值中心化
    Str = Xtr @ Wn.T
    b_cal = np.array([-float(Str[ytr == c, c].mean()) if (ytr == c).any() else 0.0
                      for c in CLASSES])
    a_cal = acc_argmax(Xb @ Wn.T + b_cal, yb)

    # 保存权重，供后续诊断复用
    np.savez(ROOT / "mnist10_weights.npz", W=W, B=B, ok=ok, mu=mu)

    # 与最近类均值的方向一致性
    cosines = []
    for c in CLASSES:
        if ok[c]:
            a, b_ = W[c], mu[c]
            na, nb = np.linalg.norm(a), np.linalg.norm(b_)
            if na > 1e-9 and nb > 1e-9:
                cosines.append(float(a @ b_ / (na * nb)))

    log("\n" + "=" * 74)
    log("结果")
    log("-" * 74)
    log("  全判众数       = %.4f" % acc_major)
    log("  最近类均值     = %.4f" % acc_lda)
    log("  LLM 原样       = %.4f" % a_raw)
    log("  LLM 归一化     = %.4f" % a_norm)
    log("  LLM 余弦分类   = %.4f  （忽略模长，只比方向）" % a_cos)
    log("  LLM 归一化+校准= %.4f" % a_cal)
    if cosines:
        log("  与类均值的平均方向余弦 = %.4f" % (sum(cosines) / len(cosines)))

    rows = [{"metric": "全判众数", "acc": "%.4f" % acc_major},
            {"metric": "最近类均值", "acc": "%.4f" % acc_lda},
            {"metric": "LLM_原样", "acc": "%.4f" % a_raw},
            {"metric": "LLM_归一化", "acc": "%.4f" % a_norm},
            {"metric": "LLM_余弦分类", "acc": "%.4f" % a_cos},
            {"metric": "LLM_归一化校准", "acc": "%.4f" % a_cal},
            {"metric": "方向余弦均值",
             "acc": "%.4f" % (sum(cosines) / len(cosines)) if cosines else ""}]
    with (ROOT / "s7_mnist10.csv").open("w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["metric", "acc"])
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    log("\nS7_MNIST10_OK")


if __name__ == "__main__":
    main()
