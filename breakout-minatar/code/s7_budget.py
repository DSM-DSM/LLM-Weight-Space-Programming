#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段六：累计前向预算扫描（样本不重复 + 两类分层）。

上一轮的三个设计缺陷
------------------
① 每轮独立随机采样，同一张图会被反复展示；
② 优先取错例，可能整轮只出现一个类别；
③ 最多 4 轮 × 50 = 200 张，仅占 3 vs 8 训练集（约 12000 张）的 1.7%。

你的判断：给足够预算与足够样本，模型相当于做了一次全样本前向推理，
能看出哪些样本总对、哪些总错，指标应当单调不减。这个逻辑成立的前提是
样本必须"覆盖分布且不重复"。

本轮设计
--------
  · 每轮取 50 张（3 和 8 各 25 张），从**未展示过**的池子里取；
  · 累计预算 B ∈ {0, 100, 300, 500}，对应轮数 1 / 2 / 6 / 10；
  · 每轮只把"本轮新样本"写进提示词，历史里保留模型自己给过的权重，
    避免 context 被重复样本撑爆；
  · 每轮都跑全测试集打分（只用训练样本做反馈，测试集不参与任何选择）。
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
PER_ROUND = 50                 # 每轮展示 50 张（两类各 25）
BUDGETS = [0, 100, 300, 500]   # 累计预算，对应轮数 1 / 2 / 6 / 10
N_TEST_PER = 1000
LOG = ROOT / "run_s7_budget.log"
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
        with urllib.request.urlopen(req, timeout=240,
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


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    arch = CallArchive(ROOT, "s7_budget",
                       "累计前向预算扫描：样本不重复 + 两类分层，B∈{0,100,300,500}")

    log("\n" + "=" * 82)
    log("S7 阶段六：累计前向预算（%d vs %d，每轮 %d 张，样本不重复且两类均衡）"
        % (PAIR[0], PAIR[1], PER_ROUND))
    log("归档：%s" % arch.path)
    log("=" * 82)

    Xtr = downsample(read_idx(DATA / "train-images-idx3-ubyte") / 255.0)
    ytr = read_idx(DATA / "train-labels-idx1-ubyte")
    Xte = downsample(read_idx(DATA / "t10k-images-idx3-ubyte") / 255.0)
    yte = read_idx(DATA / "t10k-labels-idx1-ubyte")

    m_tr = np.isin(ytr, PAIR)
    m_te = np.isin(yte, PAIR)
    XA_all, yA_all = Xtr[m_tr], ytr[m_tr]
    XT, yT_raw = Xte[m_te], yte[m_te]
    idx = []
    for c in PAIR:
        idx.extend(np.where(yT_raw == c)[0][:N_TEST_PER].tolist())
    XB, yB = XT[idx], (yT_raw[idx] == PAIR[1]).astype(int)

    muA = XA_all[yA_all == PAIR[0]].mean(axis=0)
    muB = XA_all[yA_all == PAIR[1]].mean(axis=0)
    w_ref = muB - muA
    b_ref = -0.5 * float(w_ref @ (muA + muB))
    acc_ref = float((((XB @ w_ref + b_ref) > 0).astype(int) == yB).mean())

    n3 = int((yA_all == PAIR[0]).sum())
    n8 = int((yA_all == PAIR[1]).sum())
    log("训练集里数字 %d 有 %d 张、数字 %d 有 %d 张，合计 %d 张"
        % (PAIR[0], n3, PAIR[1], n8, n3 + n8))
    log("每轮取 %d 张（两类各 %d），预算 500 相当于看了全部训练样本的 %.1f%%"
        % (PER_ROUND, PER_ROUND // 2, 500.0 / (n3 + n8) * 100))
    log("测试集 %d 张；参照最近类均值 = %.4f" % (len(yB), acc_ref))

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
    for B in BUDGETS:
        rounds = max(1, B // PER_ROUND)
        log("\n【累计预算 B=%d（%d 轮）】" % (B, rounds))

        # 每个预算独立重新洗牌，避免预算之间共用同一批样本
        rng = np.random.default_rng(1000 + B)
        p3 = np.where(yA_all == PAIR[0])[0].copy()
        p8 = np.where(yA_all == PAIR[1])[0].copy()
        rng.shuffle(p3)
        rng.shuffle(p8)

        def take_batch(k):
            """取第 k 批：两类各 PER_ROUND/2 张，且不与之前批次重复。"""
            half = PER_ROUND // 2
            s = slice(k * half, (k + 1) * half)
            return np.concatenate([p3[s], p8[s]])

        messages = [{"role": "user", "content": task + ask}]
        vals, txt = call_llm(messages, arch, "B%d" % B, "round0")
        trail = []
        if not vals:
            log("      第0轮失败")
            summary[B] = trail
            continue
        w = np.array(vals[:DIM])
        a, b = acc_cal(w, XA_all, (yA_all == PAIR[1]).astype(int), XB, yB)
        trail.append({"round": 0, "acc": a, "seen": 0})
        log("      第0轮：测试=%.4f（尚未看任何样本）" % a)
        messages.append({"role": "assistant", "content": txt})

        seen = 0
        for r in range(1, rounds + 1):
            sel = take_batch(r - 1)
            b_cal = calibrate_b(w, XA_all, (yA_all == PAIR[1]).astype(int))
            pred = (XA_all @ w + b_cal > 0).astype(int)
            ytrue = (yA_all == PAIR[1]).astype(int)
            lines = []
            for i, j in enumerate(sel, 1):
                mark = "错" if pred[j] != ytrue[j] else "对"
                lines.append("样本 %d：真值%s，你判成%s，%s\n%s"
                             % (i, CN[PAIR[ytrue[j]]], CN[PAIR[pred[j]]], mark,
                                fmt_flat(XA_all[j])))
            seen += len(sel)
            n_wrong = int((pred[sel] != ytrue[sel]).sum())
            fb = (
                "这是你在本对话中上一轮给出的 %d 个权重（按行优先）：\n%s\n"
                "偏置 b = %.4f。\n\n"
                "下面是 %d 张你此前**没有见过**的训练样本（数字%s %d 张、数字%s %d 张）。"
                "你的当前权重在它们上面的表现是 %d 张判错：\n\n%s\n\n"
                "到目前为止，你累计看过的训练样本共 %d 张。\n"
                "请决定如何调整你的权重，输出完整的新权重。\n"
                "只输出 JSON：{\"w\": [%d 个数字], \"b\": 一个数字}，不要解释。"
                % (DIM, fmt_flat(w), b_cal, len(sel),
                   CN[PAIR[0]], PER_ROUND // 2, CN[PAIR[1]], PER_ROUND // 2,
                   n_wrong, "\n\n".join(lines), seen, DIM)
            )
            messages.append({"role": "user", "content": fb})
            vals, txt = call_llm(messages, arch, "B%d" % B, "round%d" % r)
            if not vals:
                trail.append({"round": r, "acc": trail[-1]["acc"], "seen": seen})
                continue
            w = np.array(vals[:DIM])
            a, b = acc_cal(w, XA_all, ytrue, XB, yB)
            trail.append({"round": r, "acc": a, "seen": seen})
            log("      第%d轮：看过 %3d 张，测试=%.4f  （较上轮 %+.4f）"
                % (r, seen, a, a - trail[-2]["acc"]))
            messages.append({"role": "assistant", "content": txt})
        summary[B] = trail

    log("\n" + "=" * 82)
    log("累计预算与准确率（每行是该预算下逐轮的结果）")
    log("-" * 82)
    for B in BUDGETS:
        tr = summary.get(B) or []
        if not tr:
            log("B=%-5d 失败" % B)
            continue
        accs = " ".join("%.4f" % t["acc"] for t in tr)
        log("B=%-5d 首轮 %.4f → 末轮 %.4f（%+.4f）  全程：%s"
            % (B, tr[0]["acc"], tr[-1]["acc"], tr[-1]["acc"] - tr[0]["acc"], accs))
    log("%-7s 参照最近类均值 %.4f" % ("", acc_ref))

    (ROOT / "s7_budget.json").write_text(
        json.dumps({"pair": PAIR, "per_round": PER_ROUND, "budgets": BUDGETS,
                    "summary": {str(k): v for k, v in summary.items()},
                    "acc_ref": acc_ref, "archive": str(arch.path)},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    log("\n归档 %d 条：%s" % (arch.n, arch.path))
    log("S7_BUDGET_OK")


if __name__ == "__main__":
    main()
