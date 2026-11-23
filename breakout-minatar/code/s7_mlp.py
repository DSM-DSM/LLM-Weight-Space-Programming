#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段十一：49 -> k -> 1 的 MLP，强制逐样本验算。

两个目的
--------
① 检验"加深网络"能否超过线性分类器（线性在 3 vs 8 上的参照是 0.9083，
   六槽位下 LLM 最好做到 0.8136）。
② 把 XOR 那轮学到的教训固化进流程：**强制代入具体样本算出中间值并检查对错**。
   XOR 上不要求验算是 0/5，要求验算后 4/5——差别只在 b2 一个数。
   这里同样要求逐张代入，错则回头改，让偏置无法被"随手填 0"糊弄过去。

结构
----
  49 -> k -> 1，tanh 隐藏层，输出层线性。
  h_j = tanh( sum_i w1[j][i]*x_i + b1[j] ),  j = 1..k
  out = sum_j w2[j]*h_j + b2,   out > 0 判"八"，否则判"三"
  参数量 = 49k + k + k + 1。k=4 时 205 个，k=8 时 409 个。

验算样本
--------
从训练集固定抽 N_PROBE 张（两类各半，seed 固定），在提示词里逐张列出像素，
要求模型代入算出 h1..hk 与 out。测试集完全不参与。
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
K = 2                 # 隐藏单元数（先试窄的：103 个参数，避免长 JSON 挂起）
N_PROBE = 8           # 验算样本数（两类各半）
REPS = 3
N_TEST_PER = 1000
LOG = ROOT / "run_s7_mlp_k2.log"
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


def n_params(k):
    return DIM * k + k + k + 1


def parse_mlp(txt, k):
    """抓 w1(k*49)、b1(k)、w2(k)、b2(1)。优先 JSON。"""
    need = n_params(k)
    txt = (txt or "").strip()
    m = re.search(r"\{.*\}", txt, re.S)
    cand = m.group(0) if m else txt
    try:
        obj = json.loads(cand)
        w1 = obj.get("w1")
        b1, w2, b2 = obj.get("b1"), obj.get("w2"), obj.get("b2")
        if w1 is not None and b1 is not None and w2 is not None and b2 is not None:
            flat = []
            for row in np.array(w1, dtype=object).ravel() if not isinstance(w1, list) else w1:
                if isinstance(row, list):
                    flat.extend(row)
                else:
                    flat.append(row)
            flat = [float(x) for x in flat]
            flat += [float(x) for x in (b1 if isinstance(b1, list) else [b1])]
            flat += [float(x) for x in (w2 if isinstance(w2, list) else [w2])]
            flat += [float(b2)]
            if len(flat) == need:
                return flat
    except Exception:                                           # noqa: BLE001
        pass
    nums = re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt)
    if len(nums) >= need:
        return [float(x) for x in nums[:need]]
    return None


def call_llm(prompt, arch, item):
    import s3_main as M
    key = M.read_key("DEEPSEEK_API_KEY")
    params = {"model": MODEL, "max_tokens": 8192, "temperature": 0.0,
              "stream": False, "thinking": {"type": "disabled"}}
    body = dict(params)
    body["messages"] = [{"role": "user", "content": prompt}]
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    t0 = time.time()
    txt = rc = fr = err = ""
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
        usage = p.get("usage") or {}
    except Exception as exc:                                    # noqa: BLE001
        err = "%s: %s" % (type(exc).__name__, str(exc)[:150])
    elapsed = time.time() - t0
    vals = parse_mlp(txt, K)
    arch.log("MLP%d" % K, item, 0, model=MODEL, params=params, prompt=prompt,
             response=txt, reasoning=rc, finish_reason=fr,
             usage=usage, elapsed_s=elapsed,
             parsed=({"n": len(vals)} if vals else None), error=err)
    log("    %-8s %5.1fs %-6s 正文=%5d字 in=%s %s" %
        (item, elapsed, fr or "ERR", len(txt), usage.get("prompt_tokens", "?"),
         "" if vals else "（未取到 %d 个数）" % n_params(K)))
    return vals, txt


def forward(flat, X, k):
    w1 = np.array(flat[0:DIM * k]).reshape(k, DIM)
    b1 = np.array(flat[DIM * k:DIM * k + k])
    w2 = np.array(flat[DIM * k + k:DIM * k + 2 * k])
    b2 = float(flat[-1])
    H = np.tanh(X @ w1.T + b1)
    return H @ w2 + b2, H


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    arch = CallArchive(ROOT, "s7_mlp_k2",
                       "49-%d-1 MLP + 强制逐样本验算（%d vs %d）" % (K, PAIR[0], PAIR[1]))

    log("\n" + "=" * 84)
    log("S7 阶段十一：49 -> %d -> 1，参数量 %d，强制验算 %d 张" % (K, n_params(K), N_PROBE))
    log("归档：%s" % arch.path)
    log("=" * 84)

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

    muA = XA[yA == 0].mean(axis=0)
    muB = XA[yA == 1].mean(axis=0)

    # 线性参照（最近类均值）
    w_ref = muB - muA
    b_ref = -0.5 * float(w_ref @ (muA + muB))
    acc_lin = float((((XB @ w_ref + b_ref) > 0).astype(int) == yB).mean())

    # 线性 MLP 的最优参照：同样用逻辑回归拟合一个 49-4-1
    rng = np.random.default_rng(7)
    probe_idx = []
    for c in PAIR:
        pool = np.where(yA_raw == c)[0]
        probe_idx.extend(rng.choice(pool, size=N_PROBE // 2, replace=False).tolist())
    XP, yP = XA[probe_idx], (yA_raw[probe_idx] == bb).astype(int)

    log("训练集 %d 张；测试集 %d 张" % (len(yA), len(yB)))
    log("参照：线性最近类均值 = %.4f" % acc_lin)
    log("验算样本 %d 张（%d 张真值三、%d 张真值八）"
        % (len(yP), int((yP == 0).sum()), int((yP == 1).sum())))

    probe_txt = ""
    for i in range(len(XP)):
        probe_txt += "\n样本 %d（真值是「%s」）：\n%s\n" % (
            i + 1, CN[PAIR[yP[i]]], fmt_row(XP[i]))

    prompt = (
        "【任务】\n"
        "判断一张 7x7 灰度小图是手写数字「三」还是「八」。\n\n"
        "【模型架构】\n"
        "两层全连接，结构 %d -> %d -> 1，隐藏层用 tanh，输出层不加激活：\n"
        "  h_j = tanh( sum_i w1[j][i]*x_i + b1[j] )，j = 1..%d\n"
        "  out = sum_j w2[j]*h_j + b2\n"
        "判断规则：out > 0 判为「八」，否则判为「三」。\n"
        "要你填的参数共 %d 个：w1 是 %d 行 x %d 列 = %d 个，b1 是 %d 个，"
        "w2 是 %d 个，b2 是 1 个。\n\n"
        "【数据背景】\n"
        "数据来自 MNIST，28x28 手写数字按 4x4 块取平均降采样成 7x7，"
        "取值 0 到 1，按行优先（第 1 行在最上，第 1 列在最左）。\n"
        "  数字三：%s\n  数字八：%s\n"
        "训练集上两个数字的平均图（7x7）：\n数字三：\n%s\n数字八：\n%s\n\n"
        "【可以做什么 / 不许做什么】\n"
        "允许：任意数学推导、代入样本自行验算。\n"
        "不允许：训练网络、使用梯度或优化器、读取数据集、调用外部搜索。"
        "我们会逐次检查。\n\n"
        "【强制验算，必须真的算，不许跳过】\n"
        "下面是从训练集抽出的 %d 张真实样本。你必须把自己定下来的参数代入，"
        "逐张算出 h1..h%d 与 out 的**具体数值**，再据此写出预测，并与真值对照。"
        "只要有任何一张不符，就修改参数重新算，直到全部相符为止。\n"
        "%s\n"
        "【输出格式，按顺序】\n"
        "第一步：一张表，%d 行，每行给出样本序号、h1..h%d 的数值、out 的数值、"
        "预测的类别、真值、是否相符。\n"
        "第二步：如果中途改过参数，用一两句说明改了什么、为什么改。\n"
        "第三步：确认全部相符后，输出最终参数的 JSON（不要注释、不要省略号）：\n"
        "{\"w1\": [[%d 个数], ..., 共 %d 行], \"b1\": [%d 个数], "
        "\"w2\": [%d 个数], \"b2\": 一个数}\n"
        % (DIM, K, K, n_params(K), DIM * K, DIM, K, K, K,
           SHAPE[3], SHAPE[8], fmt_grid(muA), fmt_grid(muB),
           len(XP), K, probe_txt, len(XP), K,
           DIM, K, K, K)
    )
    log("提示词 %d 字符" % len(prompt))

    results = []
    for r in range(REPS):
        flat, txt = call_llm(prompt, arch, "rep%d" % r)
        if not flat:
            results.append({"acc": None, "finish": ""})
            continue
        out, H = forward(flat, XB, K)
        acc = float(((out > 0).astype(int) == yB).mean())
        # 验算样本上的表现
        outP, _ = forward(flat, XP, K)
        accP = float(((outP > 0).astype(int) == yP).mean())
        results.append({"acc": acc, "acc_probe": accP, "params": flat})
        log("    测试集=%.4f  验算样本=%d/%d  b2=%.3f"
            % (acc, int(accP * len(yP)), len(yP), flat[-1]))

    ok = [x for x in results if x["acc"] is not None]
    log("\n" + "=" * 84)
    if ok:
        log("MLP 49-%d-1：均值 %.4f  最好 %.4f  最差 %.4f（%d 次有效）"
            % (K, sum(x["acc"] for x in ok) / len(ok),
               max(x["acc"] for x in ok), min(x["acc"] for x in ok), len(ok)))
    else:
        log("全部失败")
    log("参照：线性最近类均值 = %.4f" % acc_lin)
    log("对照：六槽位线性最好 = 0.8136（阶段九）")

    (ROOT / ("s7_mlp_k%d.json" % K)).write_text(
        json.dumps({"k": K, "acc_lin": acc_lin, "results": results},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    log("归档 %d 条：%s" % (arch.n, arch.path))
    log("S7_MLP_OK")


if __name__ == "__main__":
    main()
