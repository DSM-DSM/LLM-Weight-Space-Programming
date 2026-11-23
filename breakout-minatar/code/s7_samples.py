#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段五：反馈样本量扫描（不限制策略版本）。

与上一版的关键差别
----------------
上一版的反馈提示词里写了"保留上一版判对的部分、只修正暴露出来的偏差、不要推倒重来"。
那等于替模型决定了策略，违反"不限制它怎么做"的原则。

这一版只给事实：
  · 它自己上一轮给出的权重（原文）
  · 这些权重在一批训练样本上的实际判别结果（含对错标记）
  · 以及"请决定如何调整"这一句话
不给任何策略建议，不要求增量、不限制修改幅度、不暗示该保谁。

扫描的变量
----------
反馈样本量 N ∈ {0, 5, 20, 50}。N=0 表示只给历史而不给任何样本。
任务用 3 vs 8（简单任务 0 vs 1 在首轮就到 0.99，没有观察空间）。
每个设置跑 4 轮多轮对话，测试集只用于最终打分。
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
ROUNDS = 4
BUDGETS = [0, 5, 20, 50]
N_TEST_PER = 1000
LOG = ROOT / "run_s7_samples.log"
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


def fmt_flat(v):
    return " ".join("%.2f" % x for x in v)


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
    log("      %-14s %5.1fs %-6s 正文=%4d字 %s" %
        ("%s/%s" % (stage, item), elapsed, fr or "ERR", len(txt),
         "" if vals else "（未取到完整权重）"))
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


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    arch = CallArchive(ROOT, "s7_samples",
                       "反馈样本量扫描：只给事实不给策略，N∈{0,5,20,50}")

    log("\n" + "=" * 80)
    log("S7 阶段五：反馈样本量扫描（%d vs %d，%d 轮，不限制策略）"
        % (PAIR[0], PAIR[1], ROUNDS))
    log("归档：%s" % arch.path)
    log("=" * 80)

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
    log("测试集 %d 张；参照最近类均值 = %.4f" % (len(yB), acc_ref))

    rng = np.random.default_rng(23)
    task = (
        "你要为一个两分类器手写权重。禁止训练、禁止试错、禁止读取任何现成的最优权重。\n"
        "允许你阅读下面的统计量、做任何推导、对比你自己此前的结果。\n\n"
        "任务：判断一张 7x7 灰度小图是手写数字「%s」还是「%s」。"
        "输入共 %d 个数（28x28 原图按 4x4 块取平均降采样），取值 0 到 1，按行优先。\n\n"
        "训练集上两个数字的平均图：\n数字%s：\n%s\n数字%s：\n%s\n"
        % (CN[PAIR[0]], CN[PAIR[1]], DIM,
           CN[PAIR[0]], fmt_grid(muA), CN[PAIR[1]], fmt_grid(muB))
    )
    ask = (
        "\n请给出 %d 个权重和一个偏置 b。「%s」是正类，「%s」是负类，"
        "得分 = w·x + b，得分大于 0 判正类，小于 0 判负类。\n"
        "只输出 JSON：{\"w\": [%d 个数字], \"b\": 一个数字}，不要解释。"
        % (DIM, CN[PAIR[1]], CN[PAIR[0]], DIM)
    )

    summary = {}
    for N in BUDGETS:
        log("\n【反馈样本量 N=%d】%s" % (N, "（只给历史，不给样本）" if N == 0 else ""))
        messages = [{"role": "user", "content": task + ask}]
        vals, txt = call_llm(messages, arch, "N%d" % N, "round0")
        trail = []
        if not vals:
            log("      第0轮失败")
            summary[N] = trail
            continue
        w = np.array(vals[:DIM])
        a, b = acc_cal(w, XA, yA, XB, yB)
        trail.append({"round": 0, "acc": a})
        log("      第0轮：测试=%.4f" % a)
        messages.append({"role": "assistant", "content": txt})

        for r in range(1, ROUNDS + 1):
            b_cal = calibrate_b(w, XA, yA)
            pred = (XA @ w + b_cal > 0).astype(int)
            if N == 0:
                # 只给历史，不给任何样本：让它在看到自己上一版权重后自行决定
                fb = (
                    "这是你在本对话中上一轮给出的 %d 个权重（按行优先）：\n%s\n"
                    "偏置 b = %.4f。\n\n"
                    "请决定是否调整你的权重。如果调整，输出完整的新权重；"
                    "如果认为无需调整，原样输出即可。\n"
                    "只输出 JSON：{\"w\": [%d 个数字], \"b\": 一个数字}，不要解释。"
                    % (DIM, fmt_flat(w), b_cal, DIM)
                )
            else:
                wrong = np.where(pred != yA)[0]
                right = np.where(pred == yA)[0]
                # 优先取错例，但保证样本里两类都出现，避免系统性偏斜
                n_wrong = min(len(wrong), max(1, N // 2))
                take = list(rng.choice(wrong, size=n_wrong, replace=False)) if n_wrong else []
                rest = N - len(take)
                if rest > 0:
                    take += list(rng.choice(right, size=min(rest, len(right)), replace=False))
                rng.shuffle(take)
                lines = []
                for i, j in enumerate(take, 1):
                    mark = "错" if pred[j] != yA[j] else "对"
                    lines.append("样本 %d：真值%s，你判成%s，%s\n%s"
                                 % (i, CN[PAIR[yA[j]]], CN[PAIR[pred[j]]], mark, fmt_flat(XA[j])))
                fb = (
                    "这是你在本对话中上一轮给出的 %d 个权重（按行优先）：\n%s\n"
                    "偏置 b = %.4f。\n\n"
                    "这一版在 %d 张训练样本上的实际判别结果：\n\n%s\n\n"
                    "请决定如何调整你的权重，输出完整的新权重。\n"
                    "只输出 JSON：{\"w\": [%d 个数字], \"b\": 一个数字}，不要解释。"
                    % (DIM, fmt_flat(w), b_cal, len(take), "\n\n".join(lines), DIM)
                )
            messages.append({"role": "user", "content": fb})
            vals, txt = call_llm(messages, arch, "N%d" % N, "round%d" % r)
            if not vals:
                trail.append({"round": r, "acc": trail[-1]["acc"]})
                continue
            w = np.array(vals[:DIM])
            a, b = acc_cal(w, XA, yA, XB, yB)
            trail.append({"round": r, "acc": a})
            log("      第%d轮：测试=%.4f  （较上轮 %+.4f）" % (r, a, a - trail[-2]["acc"]))
            messages.append({"role": "assistant", "content": txt})
        summary[N] = trail

    log("\n" + "=" * 80)
    log("%-14s %8s %8s %8s %8s %8s %10s" %
        ("样本量N", "第0轮", "第1轮", "第2轮", "第3轮", "第4轮", "末轮-首轮"))
    log("-" * 80)
    for N in BUDGETS:
        tr = summary.get(N) or []
        cells = []
        for r in range(ROUNDS + 1):
            v = next((t["acc"] for t in tr if t["round"] == r), None)
            cells.append("%8.4f" % v if v is not None else "%8s" % "-")
        d = (tr[-1]["acc"] - tr[0]["acc"]) if len(tr) > 1 else 0
        log("%-14s %s %+10.4f" % ("N=%d" % N, " ".join(cells), d))
    log("%-14s %8.4f" % ("参照最近类均值", acc_ref))

    (ROOT / "s7_samples.json").write_text(
        json.dumps({"pair": PAIR, "rounds": ROUNDS, "budgets": BUDGETS,
                    "summary": {str(k): v for k, v in summary.items()},
                    "acc_ref": acc_ref, "archive": str(arch.path)},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    log("\n归档 %d 条：%s" % (arch.n, arch.path))
    log("S7_SAMPLES_OK")


if __name__ == "__main__":
    main()
