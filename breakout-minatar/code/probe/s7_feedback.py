#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段三：给 LLM 前向预算，看它能否根据误判结果迭代改进权重。

实验问题
--------
上一阶段（路线A）证明：把十类的平均图与能量直接写进题面，LLM 能写出
十分类准确率 71.4% 的权重，接近最近类均值 78.0%。但那是"一次成型"。

这一阶段换一个问法：**如果允许它看几张图片的实际判别结果，它能不能改得更好？**

任务选 3 vs 8 —— 手写数字里最容易混的一对（0 vs 1 已到 97.6%，天花板太近）。
预算：每轮 5 张前向（把图片数值 + 预测 + 真值一并给它）。

三个条件，各自独立
----------------
  F  反馈条件     每轮给 5 张样本，优先包含它判错的
  N  无反馈对照   同样轮数，但不给任何样本（只重复问），用于测波动
  P  正向对照     每轮给 5 张它已判对的样本（检验"只喂正确案例"是否有害）

每轮都跑全测试集评估，并同时记录训练集准确率，以发现过拟合。

全部调用经 CallArchive 落盘，prompt/response 原样保存。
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
PAIR = tuple(int(x) for x in (sys.argv[1:3] if len(sys.argv) >= 3 else ["3", "8"]))
# 是否在题面里给出「平均图能量 + 减去半个能量」的提示。
# 路线 A 证明它对多类有效；对两类是否也有益未经检验，故默认关闭、可显式开启。
HINT = (len(sys.argv) < 4 or sys.argv[3].lower() != "nohint")
BUDGET = 5               # 每轮看几张图
ROUNDS = 3               # 迭代几轮
N_TEST_PER = 1000

LOG = ROOT / "run_s7_feedback.log"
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


def call_llm(prompt, arch, stage, item, attempt=0):
    """调用并归档。归档写失败会被记录，调用方仍需检查返回是否为空。"""
    import s3_main as M
    key = M.read_key("DEEPSEEK_API_KEY")
    params = {"model": MODEL, "max_tokens": 8192, "temperature": 0.0,
              "stream": False, "thinking": {"type": "disabled"}}
    body = dict(params)
    body["messages"] = [{"role": "user", "content": prompt}]
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    t0 = time.time()
    txt = rc = fr = rmodel = err = ""
    usage = {}
    try:
        req = urllib.request.Request(
            URL, data=raw, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + key, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=150,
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

    parsed = None
    vals = None
    if txt:
        nums = re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt)
        if len(nums) >= DIM + 1:
            vals = [float(x) for x in nums[:DIM + 1]]
            parsed = {"w_len": DIM, "b": vals[DIM], "n_numbers": len(nums)}

    arch.log(stage, item, attempt, model=MODEL, params=params, prompt=prompt,
             response=txt, reasoning=rc, finish_reason=fr, reply_model=rmodel,
             usage=usage, elapsed_s=elapsed, parsed=parsed, error=err)
    log("    %-26s %5.1fs %-7s 正文=%4d字 %s" %
        ("%s/%s" % (stage, item), elapsed, fr or "ERR", len(txt),
         "" if vals else "（未取到完整权重）"))
    return vals, txt


def build_prompt(round_id, wa, wb, muA, muB, eA, eB, samples=None, kind="", hint=True):
    head = (
        "你要为一个两分类器手写权重。不允许训练、不允许试错、不允许查看训练集。\n\n"
        "任务：判断一张 7x7 的灰度小图是手写数字「%s」还是「%s」。"
        "输入共 %d 个数（由 28x28 原图按 4x4 块取平均降采样），取值 0 到 1，按行优先排列。\n"
        % (CN[PAIR[0]], CN[PAIR[1]], DIM)
    )
    means = (
        "\n训练集上两个数字的平均图：\n"
        "数字%s的平均图：\n%s\n"
        "数字%s的平均图：\n%s\n"
        % (CN[PAIR[0]], fmt_grid(muA), CN[PAIR[1]], fmt_grid(muB))
    )
    if hint:
        # 能量提示：路线 A 证明它对「多类」有效，但对「两类」可能破坏方向判断，
        # 因此做成开关，默认关闭，需要时显式打开。
        means += (
            "\n两个平均图的能量（49 个数的平方和）分别为：%s %.2f，%s %.2f。\n"
            "合理的做法是让每类的得分再减去它自身能量的一半，这样能量大的类不会天然占便宜。\n"
            % (CN[PAIR[0]], eA, CN[PAIR[1]], eB)
        )
    ask = (
        "\n请给出 %d 个权重 w1..w%d 和一个偏置 b，使"
        "\"这张图是%s\"的得分 = w1*x1 + ... + w%d*x%d + b。\n"
        "得分为正判为「%s」，为负判为「%s」。\n"
        % (DIM, DIM, CN[PAIR[0]], DIM, DIM, CN[PAIR[0]], CN[PAIR[1]])
    )
    out = "只输出 JSON：{\"w\": [%d 个数字], \"b\": 一个数字}，不要解释。" % DIM

    if samples is None:
        return head + means + ask + "\n" + out

    body = "\n下面是你上一版权重在 %d 张真实图片上的实际判别结果。"
    if kind == "feedback":
        body += "这些是本轮给你的观察样本（其中包含你判错的）。\n\n"
    else:
        body += "这些样本你都判对了，供你确认当前权重的表现。\n\n"
    parts = [body % len(samples)]
    for i, (x, y, pred) in enumerate(samples, 1):
        ok = "正确" if pred == y else "错误"
        parts.append(
            "样本 %d —— 真值：%s，你的权重判为：%s（%s）\n%s\n"
            % (i, CN[PAIR[int(y)]], CN[PAIR[int(pred)]], ok, fmt_flat(x))
        )
    tail = (
        "\n请据此调整你的权重。注意两点：\n"
        "第一，不要只让这几张图判对，而要在所有同类图片上都判对——"
        "这几个样本只是让你看清自己错在哪儿，不是让你背下它们。\n"
        "第二，保持上一版的优点，只修正暴露出来的偏差。\n\n"
    )
    return head + means + "".join(parts) + tail + ask + "\n" + out


def acc_binary(w, b, X, y01):
    pred = (X @ w + b > 0).astype(int)
    return float((pred == y01).mean())


def calibrate_b(w, Xa, ya):
    """在训练集上扫阈值，给 LLM 的权重配一个最合适的偏置。
    偏置这一步是确定性可解的（一维扫描），不该成为评价它「方向是否有效」的干扰项。"""
    s = Xa @ w
    best_b, best = 0.0, -1.0
    for thr in np.percentile(s, np.linspace(0.5, 99.5, 199)):
        acc = float(((s > thr).astype(int) == ya).mean())
        if acc > best:
            best, best_b = acc, -float(thr)
    return best_b


def acc_calibrated(w, Xa, ya, Xb, yb):
    """先校准偏置，再在测试集上评估。这是评价「方向是否有效」的公平口径。"""
    b = calibrate_b(w, Xa, ya)
    return acc_binary(w, b, Xb, yb), b


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    arch = CallArchive(ROOT, "s7_feedback_%d%d%s" % (PAIR[0], PAIR[1], "" if HINT else "_nohint"),
                       "前向预算迭代：给 LLM 看误判结果后能否改进权重（%d vs %d，能量提示=%s）"
                       % (PAIR[0], PAIR[1], HINT))

    log("\n" + "=" * 78)
    log("S7 阶段三：前向预算迭代（%d vs %d，每轮看 %d 张，共 %d 轮）" %
        (PAIR[0], PAIR[1], BUDGET, ROUNDS))
    log("归档文件：%s" % arch.path)
    log("=" * 78)

    Xtr = downsample(read_idx(DATA / "train-images-idx3-ubyte") / 255.0)
    ytr = read_idx(DATA / "train-labels-idx1-ubyte")
    Xte = downsample(read_idx(DATA / "t10k-images-idx3-ubyte") / 255.0)
    yte = read_idx(DATA / "t10k-labels-idx1-ubyte")

    a, bb = PAIR
    m_tr = np.isin(ytr, PAIR)
    m_te = np.isin(yte, PAIR)
    XA_tr, yA_tr = Xtr[m_tr], ytr[m_tr]
    XA_te, yA_te = Xte[m_te], yte[m_te]

    idx = []
    for c in PAIR:
        idx.extend(np.where(yA_te == c)[0][:N_TEST_PER].tolist())
    XB, yB_raw = XA_te[idx], yA_te[idx]
    yB = (yB_raw == bb).astype(int)          # 1 = 八，0 = 三
    yA01 = (yA_tr == bb).astype(int)

    muA = XA_tr[yA_tr == a].mean(axis=0)
    muB = XA_tr[yA_tr == bb].mean(axis=0)
    eA = float((muA ** 2).sum())
    eB = float((muB ** 2).sum())

    # 参照：最近类均值（不带先验）
    w_ref = muB - muA
    b_ref = -0.5 * float(w_ref @ (muA + muB))
    acc_ref = acc_binary(w_ref, b_ref, XB, yB)
    log("测试集 %d 张（%d 类各 %d）" % (len(yB), len(PAIR), N_TEST_PER))
    log("参照：最近类均值 = %.4f" % acc_ref)

    rng = np.random.default_rng(7)

    def pick(w, want_error):
        """用校准后的偏置选样本，避免把「偏置没配好」误当成「方向错」。"""
        b = calibrate_b(w, XA_tr, yA01)
        pred = (XA_tr @ w + b > 0).astype(int)
        wrong = np.where(pred != yA01)[0]
        right = np.where(pred == yA01)[0]
        pool = wrong if want_error else right
        if len(pool) == 0:
            pool = right if want_error else wrong
        take = rng.choice(pool, size=min(BUDGET, len(pool)), replace=False)
        return [(XA_tr[i], yA01[i], pred[i]) for i in take]

    results = {"F_反馈": [], "N_无反馈": [], "P_只给正确": []}

    for cond, kind in [("F_反馈", "feedback"), ("N_无反馈", "none"), ("P_只给正确", "pos")]:
        log("\n【条件 %s】" % cond)
        # 第 0 轮：只给平均图
        prompt0 = build_prompt(0, None, None, muA, muB, eA, eB, hint=HINT)
        vals, _ = call_llm(prompt0, arch, cond, "round0")
        trail = [{"round": 0, "acc": None, "acc_train": None, "w": None, "b": None}]
        if vals is None:
            log("    第0轮失败，本条件作废")
            results[cond] = trail
            continue
        w = np.array(vals[:DIM])
        b_given = float(vals[DIM])
        a0, b_cal0 = acc_calibrated(w, XA_tr, yA01, XB, yB)
        trail[0].update({"acc": a0, "acc_raw": acc_binary(w, b_given, XB, yB),
                         "acc_train": acc_binary(w, b_cal0, XA_tr, yA01),
                         "w": w.tolist(), "b": b_cal0, "b_given": b_given})
        log("    第0轮（只有平均图）：校准后=%.4f  原样=%.4f  训练=%.4f" %
            (trail[0]["acc"], trail[0]["acc_raw"], trail[0]["acc_train"]))
        b = b_cal0

        for r in range(1, ROUNDS + 1):
            if kind == "none":
                prompt = build_prompt(r, w, b, muA, muB, eA, eB, hint=HINT)  # 不给样本，只重复问
            else:
                samples = pick(w, want_error=(kind == "feedback"))
                prompt = build_prompt(r, w, b, muA, muB, eA, eB,
                                      samples=samples, kind=kind, hint=HINT)
            vals, _ = call_llm(prompt, arch, cond, "round%d" % r)
            if vals is None:
                log("    第%d轮失败，沿用上一轮权重" % r)
                trail.append({"round": r, "acc": trail[-1]["acc"],
                              "acc_raw": trail[-1]["acc_raw"],
                              "acc_train": trail[-1]["acc_train"], "w": None, "b": None})
                continue
            w = np.array(vals[:DIM])
            b_given = float(vals[DIM])
            pa, b = acc_calibrated(w, XA_tr, yA01, XB, yB)
            pt = acc_binary(w, b, XA_tr, yA01)
            trail.append({"round": r, "acc": pa,
                          "acc_raw": acc_binary(w, b_given, XB, yB),
                          "acc_train": pt, "w": w.tolist(), "b": b,
                          "b_given": b_given})
            log("    第%d轮：校准后=%.4f  原样=%.4f  训练=%.4f  （较上轮 %+.4f）" %
                (r, pa, trail[-1]["acc_raw"], pt, pa - trail[-2]["acc"]))
        results[cond] = trail

    log("\n" + "=" * 78)
    log("（以下均为校准偏置后的测试集准确率）")
    log("%-12s %8s %8s %8s %8s   末轮-首轮" % ("条件", "第0轮", "第1轮", "第2轮", "第3轮"))
    log("-" * 78)
    for cond, trail in results.items():
        if not trail:
            continue
        cells = []
        for r in range(ROUNDS + 1):
            v = next((t["acc"] for t in trail if t["round"] == r), None)
            cells.append("%8.4f" % v if v is not None else "%8s" % "-")
        delta = (trail[-1]["acc"] - trail[0]["acc"]) if trail[-1]["acc"] is not None else 0
        log("%-12s %s   %+.4f" % (cond, " ".join(cells), delta))
    log("%-12s %8.4f" % ("参照最近类均值", acc_ref))

    out = {"pair": PAIR, "budget": BUDGET, "rounds": ROUNDS,
           "acc_ref_lda": acc_ref, "results": results,
           "archive": str(arch.path)}
    (ROOT / ("s7_feedback_%d%d.json" % PAIR)).write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log("\n归档：%s（%d 条）" % (arch.path, arch.n))
    log("S7_FEEDBACK_OK")


if __name__ == "__main__":
    main()
