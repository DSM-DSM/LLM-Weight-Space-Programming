#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段二之三（路线 A）：补上多类判别之间的"基准一致性"。

问题回顾
--------
上次逐类生成十类权重，方向余弦高达 0.88，但准确率只有 0.4989（最近类均值 0.7404）。
诊断结论：最近类均值判别器是
    argmax_c ( x·μ_c − 0.5‖μ_c‖² )
LLM 复现了第一项（方向），却完全没有构造第二项（每类的基准能量）。
十次独立调用各自以不同基准生成，argmax 一比较就偏了。

四个变体，逐级给"基准"这件事加码
--------------------------------
  V0  原样                     —— 复制上次的条件，作为对照
  V1  数学提示                 —— 告知"各类平均图能量不同，要减去半个平方和"
  V2  直接给能量数值           —— 把 ‖μ_c‖² 算好写在题面里
  V3  几何规则：自己的图上得分为 0
        要求 b 满足 b = −(w·μ_c)。这条规则同时定住方向与基准，
        而且所需信息题面里全有，不需要额外喂数值。
  V4  V3 + 明确要求权重归一化   —— 再压一次跨类尺度漂移

评估口径：原样 / 归一化 / 余弦 / 规则化偏置（用 b = −w·μ_c 重算，检验"只借 w"能到多少）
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
LOG = ROOT / "run_s7_routeA.log"
DATA = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\final-project\data\mnist_raw\MNIST\raw")
sys.path.insert(0, str(Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s3_obstacle") / "code"))

URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"
SIDE = 7
DIM = SIDE * SIDE
CLASSES = list(range(10))
N_TEST = 1000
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
        log("    %-22s %5.1fs %s 正文=%d字" %
            (tag, time.time() - t0, ch.get("finish_reason"), len(txt)))
        return txt
    except Exception as exc:                                    # noqa: BLE001
        log("    %-22s 失败 %s: %s" % (tag, type(exc).__name__, str(exc)[:80]))
        return ""


def grab_floats(txt, need):
    if not txt:
        return None
    vals = [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt)]
    return vals[:need] if len(vals) >= need else None


def fmt_grid(v, digits=2):
    return "\n".join(" ".join(("%." + str(digits) + "f") % v[r * SIDE + c]
                              for c in range(SIDE)) for r in range(SIDE))


def build_prompt(variant, c, mu, energies, means_txt):
    head = ("你要为一个手写数字识别器写一组权重，用来给候选数字 %d 打分。"
            "不允许训练、不允许试错、不允许查看任何样本图片。\n\n"
            "输入是一张 7x7 的灰度小图（由 28x28 手写数字按 4x4 块取平均降采样得到），"
            "共 %d 个数，取值 0 到 1，按行优先排列。\n" % (c, DIM)
            + means_txt + "\n")
    ask = ("请给出 %d 个权重 w1..w%d 和一个偏置 b，"
           "使\"这张图是数字%d\"的得分 = w1*x1 + ... + w%d*x%d + b。\n"
           "打分时会给十个数字各算一个得分，取最高的那个作为预测，"
           "所以你的权重要让数字%d得分高、其他数字得分低。\n"
           % (DIM, DIM, c, DIM, DIM, c))

    if variant == "V0_原样":
        extra = ""
    elif variant == "V1_数学提示":
        extra = ("\n注意：十个数字的平均图，其整体明暗程度并不相同——有的数字笔画粗、"
                 "平均图能量大，有的笔画细、能量小。如果直接用各自的正向权重打分，"
                 "能量大的类会天然占便宜。为了让十个类可比，通常的做法是让每类的得分"
                 "再减去它与自身平均图的内积的一半。请把这一点考虑进去。\n")
    elif variant == "V2_给能量":
        e_txt = "；".join("数字%d 为 %.2f" % (k, energies[k]) for k in CLASSES)
        extra = ("\n补充信息：十个数字平均图的能量（49 个数的平方和）分别是：%s。\n"
                 "合理的判别方式是让每类的得分再减去它自身能量的一半，"
                 "这样能量大的类不会天然占便宜。\n" % e_txt)
    elif variant == "V3_自身得分为零":
        extra = ("\n硬性要求（务必满足）：把数字%d自己的那张平均图代入你的打分公式，"
                 "得分必须恰好等于 0。也就是说，偏置 b 必须等于 "
                 "−(w1*m1 + w2*m2 + ... + w%d*m%d)，其中 m 是数字%d平均图的那 %d 个数。\n"
                 "这条规则的作用是让十个数字的得分站在同一条基准线上，彼此可比。\n"
                 % (c, DIM, DIM, c, DIM))
    elif variant == "V4_零基准+归一化":
        extra = ("\n硬性要求（务必同时满足两条）：\n"
                 "第一，把数字%d自己的那张平均图代入你的打分公式，得分必须恰好等于 0，"
                 "即 b = −(w1*m1 + ... + w%d*m%d)，m 为数字%d平均图的 %d 个数。\n"
                 "第二，把你给出的 %d 个权重整体缩放，使它们的平方和恰好等于 1。\n"
                 "这两条的作用是让十个数字的得分站在同一条基准线上、同一个尺度上。\n"
                 % (c, DIM, DIM, c, DIM, DIM))
    else:
        extra = ""

    return head + ask + extra + "\n只输出 JSON：{\"w\": [%d 个数字], \"b\": 一个数字}，不要解释。" % DIM


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    log("\n" + "=" * 78)
    log("S7 路线 A：补上多类判别之间的基准一致性（MNIST 十分类，逐类生成）")
    log("=" * 78)

    Xtr = downsample(read_idx(DATA / "train-images-idx3-ubyte") / 255.0)
    ytr = read_idx(DATA / "train-labels-idx1-ubyte")
    Xte = downsample(read_idx(DATA / "t10k-images-idx3-ubyte") / 255.0)
    yte = read_idx(DATA / "t10k-labels-idx1-ubyte")

    mu = np.stack([Xtr[ytr == c].mean(axis=0) for c in CLASSES])
    energies = (mu ** 2).sum(axis=1)
    priors = np.array([(ytr == c).mean() for c in CLASSES])

    idx = []
    for c in CLASSES:
        idx.extend(np.where(yte == c)[0][:N_TEST].tolist())
    Xb, yb = Xte[idx], yte[idx]

    def acc_argmax(S):
        return float((S.argmax(axis=1) == yb).mean())

    # 参照基线
    acc_major = float((np.bincount(yb).argmax() == yb).mean())
    b_lda = -0.5 * energies + np.log(priors)
    acc_lda = acc_argmax(Xb @ mu.T + b_lda)
    # 无先验版本
    acc_lda0 = acc_argmax(Xb @ mu.T - 0.5 * energies)
    log("测试集 %d 张（每类 %d）" % (len(yb), N_TEST))
    log("基线：全判众数=%.4f  最近类均值(带先验)=%.4f  最近类均值(不带先验)=%.4f" %
        (acc_major, acc_lda, acc_lda0))
    log("各类平均图能量：%s" %
        " ".join("%d:%.2f" % (c, energies[c]) for c in CLASSES))

    means_txt = "\n训练集上十个数字的平均图（7x7，行优先，取值 0 到 1）：\n"
    for c in CLASSES:
        means_txt += "\n数字%s（%d）的平均图：\n%s\n" % (CN[c], c, fmt_grid(mu[c]))

    variants = ["V0_原样", "V1_数学提示", "V2_给能量", "V3_自身得分为零", "V4_零基准+归一化"]
    summary = []

    for v in variants:
        log("\n【%s】" % v)
        W = np.zeros((len(CLASSES), DIM))
        B = np.zeros(len(CLASSES))
        ok = np.zeros(len(CLASSES), dtype=bool)
        for c in CLASSES:
            prompt = build_prompt(v, c, mu, energies, means_txt)
            txt = call_llm(prompt, "%s_c%d" % (v[:2], c))
            vals = grab_floats(txt, DIM + 1)
            if vals is None:
                got = len(re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt or ""))
                log("    数字%d 只拿到 %d/%d 个数，跳过" % (c, got, DIM + 1))
                continue
            W[c] = np.array(vals[:DIM])
            B[c] = float(vals[DIM])
            ok[c] = True

        if ok.sum() < 5:
            log("    有效类 %d/10，本变体作废" % ok.sum())
            summary.append({"variant": v, "raw": "-", "norm": "-", "cos": "-",
                            "rule_b": "-", "ok": str(int(ok.sum()))})
            continue

        Wn = W.copy()
        for c in CLASSES:
            n = np.linalg.norm(Wn[c])
            if n > 1e-9:
                Wn[c] /= n
        Xn = Xb / (np.linalg.norm(Xb, axis=1, keepdims=True) + 1e-9)

        # 规则化偏置：b_c = -w_c·μ_c（不管 LLM 给的 b）
        b_rule = -(Wn * mu).sum(axis=1)

        a_raw = acc_argmax(Xb @ W.T + B)
        a_norm = acc_argmax(Xb @ Wn.T)
        a_cos = acc_argmax(Xn @ Wn.T)
        a_rule = acc_argmax(Xb @ Wn.T + b_rule)

        cosines = []
        for c in CLASSES:
            if ok[c]:
                na, nb = np.linalg.norm(W[c]), np.linalg.norm(mu[c])
                if na > 1e-9 and nb > 1e-9:
                    cosines.append(float(W[c] @ mu[c] / (na * nb)))
        cos_mean = sum(cosines) / len(cosines) if cosines else 0.0

        log("    有效 %d/10  原样=%.4f  归一化=%.4f  余弦=%.4f  规则偏置=%.4f  方向余弦=%.4f" %
            (ok.sum(), a_raw, a_norm, a_cos, a_rule, cos_mean))
        summary.append({"variant": v, "raw": "%.4f" % a_raw, "norm": "%.4f" % a_norm,
                        "cos": "%.4f" % a_cos, "rule_b": "%.4f" % a_rule,
                        "ok": str(int(ok.sum())), "cosine": "%.4f" % cos_mean})

    log("\n" + "=" * 78)
    log("%-20s %8s %8s %8s %8s %8s" % ("变体", "原样", "归一化", "余弦", "规则偏置", "方向余弦"))
    log("-" * 78)
    for s in summary:
        log("%-20s %8s %8s %8s %8s %8s" %
            (s["variant"], s["raw"], s["norm"], s["cos"], s["rule_b"], s.get("cosine", "-")))
    log("-" * 78)
    log("%-20s %8.4f %8s %8s %8s" % ("参照：最近类均值", acc_lda0, "", "", ""))
    log("%-20s %8.4f %8s %8s %8s" % ("参照：全判众数", acc_major, "", "", ""))

    keys = ["variant", "raw", "norm", "cos", "rule_b", "ok", "cosine"]
    with (ROOT / "s7_routeA.csv").open("w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for s in summary:
            wr.writerow({k: s.get(k, "") for k in keys})
    log("\nS7_ROUTEA_OK")


if __name__ == "__main__":
    main()
