#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段十一（续）：MLP 的"两轮分离"版本。

上一版为什么卡住
----------------
把"强制逐样本验算"和"输出 49*k 个参数"放进同一次回答，两次都挂死
（k=4 输出 205 个数、k=2 输出 103 个数，均在 15 分钟以上无响应）。
XOR 那轮验算成功是因为参数量只有 9 个，验算表很短；一旦要同时吐上百个数，
模型会陷在"算一遍、发现不对、再算一遍"的长循环里出不来。

两轮分离
--------
  第 1 轮：只给结构+平均图，要参数（不给样本，不要求验算）。
            —— 这一轮输出短，稳定。
  第 2 轮：把它给的参数原样回贴，附上 N 张样本，只问"逐张算出来对不对"，
            并要求输出**修正后的参数**。若第 1 轮已经很好，第 2 轮可以只微调。

评估仍用全测试集，测试集不参与任何一轮。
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
K = 2
N_PROBE = 6
REPS = 3
N_TEST_PER = 1000
LOG = ROOT / "run_s7_mlp2.log"
CN = {3: "三", 8: "八"}
SHAPE = {3: "上下两个向右开口的弧，整体不闭合；上半是小弧，下半是大弧。",
         8: "上下两个闭合的圈，中间收腰；整体闭合，笔画较粗。"}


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


def fmt_row(v):
    return " ".join("%.2f" % x for x in v)


def n_par(k):
    return DIM * k + k + k + 1


def parse_mlp(txt, k):
    need = n_par(k)
    txt = (txt or "").strip()
    m = re.search(r"\{.*\}", txt, re.S)
    cand = m.group(0) if m else txt
    try:
        obj = json.loads(cand)
        w1, b1, w2, b2 = obj.get("w1"), obj.get("b1"), obj.get("w2"), obj.get("b2")
        if None not in (w1, b1, w2, b2):
            flat = []
            for row in w1:
                flat.extend(row if isinstance(row, list) else [row])
            flat = [float(x) for x in flat]
            flat += [float(x) for x in (b1 if isinstance(b1, list) else [b1])]
            flat += [float(x) for x in (w2 if isinstance(w2, list) else [w2])]
            flat += [float(b2)]
            if len(flat) == need:
                return flat
    except Exception:                                           # noqa: BLE001
        pass
    nums = re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt)
    return [float(x) for x in nums[:need]] if len(nums) >= need else None


def call_llm(prompt, arch, item, maxtok=6000):
    import s3_main as M
    key = M.read_key("DEEPSEEK_API_KEY")
    params = {"model": MODEL, "max_tokens": maxtok, "temperature": 0.0,
              "stream": False, "thinking": {"type": "disabled"}}
    body = dict(params)
    body["messages"] = [{"role": "user", "content": prompt}]
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    t0 = time.time()
    txt = fr = err = ""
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
        fr = ch.get("finish_reason") or ""
        usage = p.get("usage") or {}
    except Exception as exc:                                    # noqa: BLE001
        err = "%s: %s" % (type(exc).__name__, str(exc)[:120])
    elapsed = time.time() - t0
    vals = parse_mlp(txt, K)
    arch.log("R" + item[0], item, 0, model=MODEL, params=params, prompt=prompt,
             response=txt, finish_reason=fr, usage=usage, elapsed_s=elapsed,
             parsed=({"n": len(vals)} if vals else None), error=err)
    log("    %-10s %5.1fs %-6s 正文=%5d字 %s" %
        (item, elapsed, fr or "ERR", len(txt),
         "" if vals else "（未取到 %d 个数）" % n_par(K)))
    return vals, txt


def forward(flat, X, k):
    w1 = np.array(flat[0:DIM * k]).reshape(k, DIM)
    b1 = np.array(flat[DIM * k:DIM * k + k])
    w2 = np.array(flat[DIM * k + k:DIM * k + 2 * k])
    b2 = float(flat[-1])
    H = np.tanh(X @ w1.T + b1)
    return H @ w2 + b2, H


def main():
    arch = CallArchive(ROOT, "s7_mlp2",
                       "49-%d-1 MLP 两轮分离：先要参数，再单独验证并修正" % K)

    log("\n" + "=" * 82)
    log("S7 阶段十一（续）：49 -> %d -> 1，两轮分离，%d 次" % (K, REPS))
    log("归档：%s" % arch.path)
    log("=" * 82)

    Xtr = downsample(read_idx(DATA / "train-images-idx3-ubyte") / 255.0)
    ytr = read_idx(DATA / "train-labels-idx1-ubyte")
    Xte = downsample(read_idx(DATA / "t10k-images-idx3-ubyte") / 255.0)
    yte = read_idx(DATA / "t10k-labels-idx1-ubyte")

    a, bb = PAIR
    m_tr = np.isin(ytr, PAIR)
    m_te = np.isin(yte, PAIR)
    XA, yA_raw = Xtr[m_tr], ytr[m_tr]
    XT, yT_raw = Xte[m_te], yte[m_te]
    idx = []
    for c in PAIR:
        idx.extend(np.where(yT_raw == c)[0][:N_TEST_PER].tolist())
    XB, yB = XT[idx], (yT_raw[idx] == bb).astype(int)
    yA = (yA_raw == bb).astype(int)
    muA, muB = XA[yA == 0].mean(axis=0), XA[yA == 1].mean(axis=0)
    w_ref = muB - muA
    b_ref = -0.5 * float(w_ref @ (muA + muB))
    acc_lin = float((((XB @ w_ref + b_ref) > 0).astype(int) == yB).mean())

    rng = np.random.default_rng(7)
    pidx = []
    for c in PAIR:
        pool = np.where(yA_raw == c)[0]
        pidx.extend(rng.choice(pool, size=N_PROBE // 2, replace=False).tolist())
    XP, yP = XA[pidx], (yA_raw[pidx] == bb).astype(int)

    log("参照：线性最近类均值 = %.4f" % acc_lin)
    log("验算样本 %d 张" % len(yP))

    head = (
        "【任务】判断 7x7 灰度小图是手写数字「三」还是「八」。\n\n"
        "【模型架构】两层全连接 %d -> %d -> 1，隐藏层 tanh，输出层线性：\n"
        "  h_j = tanh( sum_i w1[j][i]*x_i + b1[j] )，j=1..%d\n"
        "  out = sum_j w2[j]*h_j + b2；out>0 判「八」，否则判「三」\n"
        "参数共 %d 个：w1 为 %d 行 x %d 列，b1 为 %d 个，w2 为 %d 个，b2 为 1 个。\n\n"
        "【数据背景】MNIST 28x28 按 4x4 块平均降采样成 7x7，取值 0-1，行优先。\n"
        "  数字三：%s\n  数字八：%s\n"
        "训练集平均图：\n数字三：\n%s\n数字八：\n%s\n\n"
        "【不许做什么】不许训练、不许用梯度或优化器、不许读数据集、不许外部搜索。\n\n"
        % (DIM, K, K, n_par(K), K, DIM, K, K,
           SHAPE[3], SHAPE[8], fmt_grid(muA), fmt_grid(muB))
    )
    ask = ("【输出】只输出一行 JSON，不要解释：\n"
           "{\"w1\": [[%d 个数], 共 %d 行], \"b1\": [%d 个数], "
           "\"w2\": [%d 个数], \"b2\": 一个数}" % (DIM, K, K, K))

    probe_txt = ""
    for i in range(len(XP)):
        probe_txt += "\n样本 %d（真值「%s」）：\n%s\n" % (
            i + 1, CN[PAIR[yP[i]]], fmt_row(XP[i]))

    results = []
    for r in range(REPS):
        log("\n【第 %d 次】" % (r + 1))
        # ---- 第 1 轮：只要参数
        f1, _ = call_llm(head + ask, arch, "1a_rep%d" % r)
        if not f1:
            results.append({"acc": None})
            continue
        out, _ = forward(f1, XB, K)
        acc1 = float(((out > 0).astype(int) == yB).mean())
        outP, _ = forward(f1, XP, K)
        accP1 = float(((outP > 0).astype(int) == yP).mean())
        log("    第1轮：测试=%.4f  验算样本 %d/%d  b2=%.3f"
            % (acc1, int(accP1 * len(yP)), len(yP), f1[-1]))

        # ---- 第 2 轮：回贴参数 + 样本，要求验算并给修正后的参数
        w1 = np.array(f1[0:DIM * K]).reshape(K, DIM)
        w1s = "\n".join("  [" + ", ".join("%.3f" % v for v in row) + "]" for row in w1)
        b1 = ", ".join("%.3f" % v for v in f1[DIM * K:DIM * K + K])
        w2 = ", ".join("%.3f" % v for v in f1[DIM * K + K:DIM * K + 2 * K])
        fb = (
            "上一轮你给出的参数是：\n"
            "w1 = [\n%s\n]\n b1 = [%s]\n w2 = [%s]\n b2 = %.3f\n\n"
            "下面是从训练集抽出的 %d 张真实样本。请把它们**逐张代入**上面这组参数，"
            "算出 h1..h%d 与 out 的具体数值，写出预测，并与真值对照。\n%s\n"
            "若有任何一张不符，修改参数后重算，直到 %d 张全部相符。\n\n"
            "最后输出修正后的完整参数（即便未改动也要完整重述），格式：\n"
            "{\"w1\": [[%d 个数], 共 %d 行], \"b1\": [%d 个数], \"w2\": [%d 个数], \"b2\": 一个数}\n"
            "在 JSON 之前，请先给出 %d 行的验算表。"
            % (w1s, b1, w2, f1[-1], len(XP), K, probe_txt, len(XP),
               DIM, K, K, K, len(XP))
        )
        f2, _ = call_llm(head + fb, arch, "2b_rep%d" % r, maxtok=8000)
        if not f2:
            results.append({"acc": acc1, "acc_round2": None})
            continue
        out2, _ = forward(f2, XB, K)
        acc2 = float(((out2 > 0).astype(int) == yB).mean())
        outP2, _ = forward(f2, XP, K)
        accP2 = float(((outP2 > 0).astype(int) == yP).mean())
        log("    第2轮：测试=%.4f  验算样本 %d/%d  b2=%.3f  （较第1轮 %+.4f）"
            % (acc2, int(accP2 * len(yP)), len(yP), f2[-1], acc2 - acc1))
        results.append({"acc": acc1, "acc_round2": acc2, "b2": f2[-1]})

    ok1 = [x["acc"] for x in results if x.get("acc") is not None]
    ok2 = [x["acc_round2"] for x in results if x.get("acc_round2") is not None]
    log("\n" + "=" * 82)
    if ok1:
        log("第1轮（只要参数）  均值 %.4f" % (sum(ok1) / len(ok1)))
    if ok2:
        log("第2轮（验算+修正） 均值 %.4f" % (sum(ok2) / len(ok2)))
    log("参照：线性最近类均值 = %.4f" % acc_lin)

    (ROOT / "s7_mlp2.json").write_text(
        json.dumps({"k": K, "acc_lin": acc_lin, "results": results},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    log("归档 %d 条：%s" % (arch.n, arch.path))
    log("S7_MLP2_OK")


if __name__ == "__main__":
    main()
