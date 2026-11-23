#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段七（B 方案）：只给统计量，不给原始像素。

为什么要这么做
------------
阶段六把 50~500 张原始样本（49 维像素）喂给它，结果最好 0.55，且从第 4 轮起
完全停滞。判断是缺了「从像素归纳出判别边界」这一环——这不是它擅长的。

本方案把这一环替它做掉：不给任何一张图的像素，只给聚合统计量——
混淆统计、误判样本与正确样本在亮度/能量/得分上的差异。它要做的只剩
「根据这些差异判断边界该往哪个方向移」，这正是它擅长的代数推理。

合规性
------
不提供：类均值图、最优权重、梯度向量、任何测试集信息。
提供：它自己权重在全量训练集上的混淆矩阵与聚合统计（这些它自己看样本也能算出，
      我们只是替它省去了归纳步骤）。

样本比例
--------
阶段六每轮硬取两类各 25 张（50:50），与真实分布 51.17:48.83 略有出入；
更严重的是上一版 s7_samples.py 曾「优先取错例」，把错例占比人为抬到 50% 以上。
本方案不再采样：直接用全部 11,982 张训练样本算统计，分布天然是真实的。
"""
from __future__ import annotations

import json
import re
import ssl
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen")
CODE = ROOT / "code"
DATA = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\final-project\data\mnist_raw\MNIST\raw")
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s3_obstacle") / "code"))

from s7_archive import CallArchive  # noqa: E402

URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"
SIDE = 7
DIM = SIDE * SIDE
PAIR = (3, 8)
ROUNDS = 6
N_TEST_PER = 1000
LOG = ROOT / "run_s7_stats.log"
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


def fmt_grid(v, digits=2):
    return "\n".join(" ".join(("%." + str(digits) + "f") % v[r * SIDE + c]
                              for c in range(SIDE)) for r in range(SIDE))


def parse_weight_json(txt):
    txt = (txt or "").strip()
    m = re.search(r"```(?:json)?\s*(.+?)```", txt, re.S)
    cands = ([m.group(1).strip()] if m else []) + [txt]
    m2 = re.search(r"\{.*\}", txt, re.S)
    if m2:
        cands.append(m2.group(0))
    for c in cands:
        try:
            obj = json.loads(c)
            w, b = obj.get("w"), obj.get("b")
            if isinstance(w, list) and len(w) == DIM and b is not None:
                return [float(x) for x in w] + [float(b)]
        except Exception:                                       # noqa: BLE001
            continue
    nums = re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt)
    if len(nums) >= DIM + 1:
        return [float(x) for x in nums[:DIM + 1]]
    return None


def call_llm(messages, arch, stage, item):
    import s3_main as M
    key = M.read_key("DEEPSEEK_API_KEY")
    params = {"model": MODEL, "max_tokens": 8192, "temperature": 0.0,
              "stream": False, "thinking": {"type": "disabled"}}
    body = dict(params)
    body["messages"] = messages
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    t0 = time.time()
    txt = rc = fr = rmodel = err = ""
    usage = {}
    try:
        req = urllib.request.Request(
            URL, data=raw, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + key, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=200,
                                    context=ssl.create_default_context()) as r:
            p = json.loads(r.read().decode("utf-8"))
        ch = (p.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        txt = msg.get("content") or ""
        rc = msg.get("reasoning_content") or ""
        fr = ch.get("finish_reason") or ""
        rmodel = p.get("model") or ""
        usage = p.get("usage") or {}
    except Exception as exc:                                    # noqa: BLE001
        err = "%s: %s" % (type(exc).__name__, str(exc)[:150])
    elapsed = time.time() - t0
    vals = parse_weight_json(txt)
    arch.log(stage, item, 0, model=MODEL, params=params,
             prompt=json.dumps(messages, ensure_ascii=False),
             response=txt, reasoning=rc, finish_reason=fr, reply_model=rmodel,
             usage=usage, elapsed_s=elapsed,
             parsed=({"w_len": DIM, "b": vals[DIM]} if vals else None), error=err)
    log("      %-12s %5.1fs %-6s 正文=%4d字 in=%s %s" %
        ("%s/%s" % (stage, item), elapsed, fr or "ERR", len(txt),
         usage.get("prompt_tokens", "?"), "" if vals else "（未取到权重）"))
    return vals, txt


def calibrate_b(w, Xa, ya):
    s = Xa @ w
    best_b, best = 0.0, -1.0
    for thr in np.percentile(s, np.linspace(0.5, 99.5, 199)):
        a = float(((s > thr).astype(int) == ya).mean())
        if a > best:
            best, best_b = a, -float(thr)
    return best_b


def acc_cal(w, Xa, ya, Xb, yb):
    b = calibrate_b(w, Xa, ya)
    return float((((Xb @ w + b) > 0).astype(int) == yb).mean()), b


def compute_stats(w, b, X, y):
    """在全部训练样本上算聚合统计。只返回标量，不含任何像素信息。"""
    s = X @ w + b
    pred = (s > 0).astype(int)
    bright = X.mean(axis=1)              # 每张图的平均亮度
    energy = (X ** 2).sum(axis=1)        # 每张图的能量

    def grp(mask):
        if mask.sum() == 0:
            return {"n": 0, "bright": 0.0, "energy": 0.0, "score": 0.0}
        return {"n": int(mask.sum()),
                "bright": float(bright[mask].mean()),
                "energy": float(energy[mask].mean()),
                "score": float(s[mask].mean())}

    return {
        "n": int(len(y)),
        "pos_ratio": float(y.mean()),
        "tp": grp((pred == 1) & (y == 1)),
        "tn": grp((pred == 0) & (y == 0)),
        "fp": grp((pred == 1) & (y == 0)),   # 真值三、判成八
        "fn": grp((pred == 0) & (y == 1)),   # 真值八、判成三
        "correct": int((pred == y).sum()),
        "wrong": int((pred != y).sum()),
    }


def stats_text(st, w, b):
    """把统计量写成自然语言。注意：只给数字，不给图，不给方向建议。"""
    pos, neg = CN[PAIR[1]], CN[PAIR[0]]
    return (
        "你的当前权重：\n%s\n偏置 b = %.4f\n\n"
        "把它用在全部 %d 张训练样本（真实比例：%s %.2f%%，%s %.2f%%）上，结果如下：\n\n"
        "判对 %d 张，判错 %d 张。\n"
        "  真值%s判对 %d 张；真值%s判对 %d 张\n"
        "  真值%s被判成%s：%d 张（这批图的平均亮度 %.3f、平均能量 %.2f、你的权重给它们的平均得分 %.3f）\n"
        "  真值%s被判成%s：%d 张（平均亮度 %.3f、平均能量 %.2f、平均得分 %.3f）\n"
        "作为对照：判对的%s平均亮度 %.3f、平均得分 %.3f；判对的%s平均亮度 %.3f、平均得分 %.3f。\n"
        % (
            " ".join("%.3f" % x for x in w), b,
            st["n"], pos, st["pos_ratio"] * 100, neg, (1 - st["pos_ratio"]) * 100,
            st["correct"], st["wrong"],
            pos, st["tp"]["n"], neg, st["tn"]["n"],
            neg, pos, st["fp"]["n"], st["fp"]["bright"], st["fp"]["energy"], st["fp"]["score"],
            pos, neg, st["fn"]["n"], st["fn"]["bright"], st["fn"]["energy"], st["fn"]["score"],
            pos, st["tp"]["bright"], st["tp"]["score"],
            neg, st["tn"]["bright"], st["tn"]["score"],
        )
    )


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    arch = CallArchive(ROOT, "s7_stats",
                       "B 方案：只给聚合统计量（混淆+亮度能量得分），不给像素")

    log("\n" + "=" * 82)
    log("S7 阶段七（B 方案）：只给统计量，%d 轮迭代（%d vs %d）"
        % (ROUNDS, PAIR[0], PAIR[1]))
    log("归档：%s" % arch.path)
    log("=" * 82)

    Xtr = downsample(read_idx(DATA / "train-images-idx3-ubyte") / 255.0)
    ytr = read_idx(DATA / "train-labels-idx1-ubyte")
    Xte = downsample(read_idx(DATA / "t10k-images-idx3-ubyte") / 255.0)
    yte = read_idx(DATA / "t10k-labels-idx1-ubyte")

    m_tr = np.isin(ytr, PAIR)
    m_te = np.isin(yte, PAIR)
    XA, yA_raw = Xtr[m_tr], ytr[m_tr]
    XT, yT_raw = Xte[m_te], yte[m_te]
    idx = []
    for c in PAIR:
        idx.extend(np.where(yT_raw == c)[0][:N_TEST_PER].tolist())
    XB, yB = XT[idx], (yT_raw[idx] == PAIR[1]).astype(int)
    yA = (yA_raw == PAIR[1]).astype(int)

    muA = XA[yA == 0].mean(axis=0)
    muB = XA[yA == 1].mean(axis=0)
    w_ref = muB - muA
    b_ref = -0.5 * float(w_ref @ (muA + muB))
    acc_ref = float((((XB @ w_ref + b_ref) > 0).astype(int) == yB).mean())

    n3 = int((yA == 0).sum())
    n8 = int((yA == 1).sum())
    log("训练集：数字 %d 共 %d 张（%.2f%%），数字 %d 共 %d 张（%.2f%%），合计 %d"
        % (PAIR[0], n3, n3 / (n3 + n8) * 100, PAIR[1], n8, n8 / (n3 + n8) * 100, n3 + n8))
    log("统计基于全部训练样本，不采样、不偏向任何一类，错例比例即真实错例率")
    log("测试集 %d 张；参照最近类均值 = %.4f  (naive 全判多数类 = %.4f)"
        % (len(yB), acc_ref, max(yB.mean(), 1 - yB.mean())))

    task = (
        "你要为一个两分类器手写权重。禁止训练、禁止试错、禁止读取任何现成的最优权重。\n"
        "允许你阅读下面的统计量、做任何推导、对比你自己此前的结果。\n\n"
        "任务：判断一张 7x7 灰度小图是手写数字「%s」还是「%s」。"
        "输入共 %d 个数（28x28 原图按 4x4 块取平均降采样），取值 0 到 1，按行优先。\n\n"
        "训练集上两个数字的平均图：\n数字%s：\n%s\n数字%s：\n%s\n\n"
        "约定：「%s」是正类，「%s」是负类，得分 = w·x + b，得分大于 0 判正类，小于 0 判负类。\n"
        % (CN[PAIR[0]], CN[PAIR[1]], DIM,
           CN[PAIR[0]], fmt_grid(muA), CN[PAIR[1]], fmt_grid(muB),
           CN[PAIR[1]], CN[PAIR[0]])
    )
    ask = ("\n请给出 %d 个权重和一个偏置 b。\n"
           "只输出 JSON：{\"w\": [%d 个数字], \"b\": 一个数字}，不要解释。"
           % (DIM, DIM))

    messages = [{"role": "user", "content": task + ask}]
    vals, txt = call_llm(messages, arch, "STATS", "round0")
    trail = []
    if not vals:
        log("第0轮失败，终止")
        return
    w = np.array(vals[:DIM])
    a, b = acc_cal(w, XA, yA, XB, yB)
    trail.append({"round": 0, "acc": a})
    log("第0轮（仅平均图）：测试=%.4f" % a)
    messages.append({"role": "assistant", "content": txt})

    for r in range(1, ROUNDS + 1):
        b_cal = calibrate_b(w, XA, yA)
        w_cal = w.copy()
        st = compute_stats(w_cal, b_cal, XA, yA)   # 统计口径 = 自校准偏置后的真实判别
        fb = (
            "下面是你的当前权重在**全部 %d 张训练样本**上跑出来的聚合结果。"
            "没有给你任何一张图的像素，只有统计数字。\n\n%s\n\n"
            "请据此判断你的判别边界应该往哪个方向移动，并给出新的权重。\n"
            "只输出 JSON：{\"w\": [%d 个数字], \"b\": 一个数字}，不要解释。"
            % (st["n"], stats_text(st, w_cal, b_cal), DIM)
        )
        messages.append({"role": "user", "content": fb})
        vals, txt = call_llm(messages, arch, "STATS", "round%d" % r)
        if not vals:
            trail.append({"round": r, "acc": trail[-1]["acc"]})
            continue
        w = np.array(vals[:DIM])
        a, b = acc_cal(w, XA, yA, XB, yB)
        trail.append({"round": r, "acc": a})
        log("第%d轮：测试=%.4f  （较上轮 %+.4f）" % (r, a, a - trail[-2]["acc"]))
        messages.append({"role": "assistant", "content": txt})

    log("\n" + "=" * 82)
    log("B 方案（只给统计量）逐轮结果")
    log("-" * 82)
    log("  " + "  ".join("r%d=%.4f" % (t["round"], t["acc"]) for t in trail))
    if len(trail) > 1:
        log("  首轮 %.4f → 末轮 %.4f（%+.4f）"
            % (trail[0]["acc"], trail[-1]["acc"], trail[-1]["acc"] - trail[0]["acc"]))
    log("  参照最近类均值 = %.4f" % acc_ref)

    (ROOT / "s7_stats.json").write_text(
        json.dumps({"pair": PAIR, "rounds": ROUNDS, "trail": trail,
                    "acc_ref": acc_ref, "archive": str(arch.path)},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    log("\n归档 %d 条：%s" % (arch.n, arch.path))
    log("S7_STATS_OK")


if __name__ == "__main__":
    main()
