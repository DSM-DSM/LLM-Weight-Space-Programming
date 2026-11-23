#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段八：按 Takehi et al. 博客的 Setup 六槽位重写提示词。

为什么要重写
------------
此前 S7 系列用的提示词只写了"任务 + 两张平均图 + 输出 JSON"，即博客 Setup 段的
最后一槽。而博客原文每个实验的 Setup 都显式回答五件事，其中最关键的一条是：

  实验 1：「Astra 得到什么：全部权重（以文本形式），以及对网格和动作的描述」

即：**输入通道的语义与输出的语义是给的，只隐藏"这是哪个游戏"这个答案。**

对照之下，此前 S7 的 49 个数对模型而言是没有任何坐标语义的裸向量：
它不知道第 1 行对应图像顶部、第 7 行对应底部，不知道这是 28x28 按 4x4 块
降采样而来，也不知道 3 与 8 各自的形状特征。S0 阶段已经吃过这个亏
（"没给坐标语义，它只能从权重结构里猜"），写 S7 时又犯了一遍。

六槽位（照博客，并对照 S0-实验说明书的拆解）
  槽1 任务：模型做什么、分类什么
  槽2 模型架构：层数、宽度、激活、参数量、输入输出的形状与语义
  槽3 数据集背景：数据从哪来、两类各自长什么样、占据图像哪个区域
  槽4 你看到什么：给出平均图，并说明其排列方式与坐标含义
  槽5 可以/不许做什么：允许数学推导；禁止训练、梯度、读数据集、查最优权重；
     并声明"我们会逐次检查"
  槽6 输出格式：先三句说明依据，再给 JSON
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
N_TEST_PER = 1000
LOG = ROOT / "run_s7_blog.log"
CN = {0: "零", 1: "一", 2: "二", 3: "三", 4: "四",
      5: "五", 6: "六", 7: "七", 8: "八", 9: "九"}

# 每个任务跑几次（首次生成方差很大，单次不足以下结论）
REPS = 3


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


def call_llm(prompt, arch, stage, item):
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
    arch.log(stage, item, 0, model=MODEL, params=params, prompt=prompt,
             response=txt, reasoning=rc, finish_reason=fr, reply_model=rmodel,
             usage=usage, elapsed_s=elapsed,
             parsed=({"w_len": DIM, "b": vals[DIM]} if vals else None), error=err)
    log("      %-14s %5.1fs %-6s 正文=%4d字 %s" %
        ("%s/%s" % (stage, item), elapsed, fr or "ERR", len(txt),
         "" if vals else "（未取到权重）"))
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


SHAPE = {
    0: "一个闭合的椭圆圈，中间空。",
    1: "一条接近竖直的细线，位于图像中央偏右，没有闭合结构。",
    3: "上下两个向右开口的弧，整体不闭合；上半是小弧，下半是大弧。",
    8: "上下两个闭合的圈，中间收腰；整体闭合，笔画较粗。",
}


def build_prompt(a, b, muA, muB):
    """六槽位提示词。逐条对应博客 Setup 的回答方式。"""
    pos, neg = CN[b], CN[a]
    slot1 = (
        "【任务】\n"
        "这是一个手写数字二分类器。给定一张 7x7 的灰度小图，判断它画的是数字「%s」"
        "还是数字「%s」。\n\n" % (neg, pos)
    )
    slot2 = (
        "【模型架构】\n"
        "模型是一个线性分类器：49 -> 1，没有隐藏层，没有激活函数。\n"
        "输入：49 个浮点数，取值 0 到 1。\n"
        "输出：一个分数 s = w·x + b。约定 s > 0 判为「%s」，s < 0 判为「%s」。\n"
        "要你填的参数：49 个权重 w 与 1 个偏置 b，共 50 个数。\n\n" % (pos, neg)
    )
    slot3 = (
        "【数据集背景】\n"
        "数据来自 MNIST：28x28 的手写数字灰度图，数字占图像中央大约 20x20 的区域。\n"
        "这里把每张 28x28 按 4x4 块取平均，降采样成 7x7，因此每个格子是原图"
        "一个 4x4 小块的平均亮度。\n"
        "两类数字的形状特征是：\n"
        "  数字%s：%s\n"
        "  数字%s：%s\n"
        "两者都写在图像正中，因此区分的关键不在于\"哪里亮\"，而在于"
        "\"亮度在这 7x7 网格上如何分布\"。\n\n"
        % (neg, SHAPE[a], pos, SHAPE[b])
    )
    slot4 = (
        "【你看到什么】\n"
        "下面是训练集上两个数字的平均图，7 行 7 列，按行优先（第 1 行在最上，"
        "第 7 行在最下；第 1 列在最左，第 7 列在最右）：\n\n"
        "数字%s的平均图：\n%s\n\n数字%s的平均图：\n%s\n\n"
        % (neg, fmt_grid(muA), pos, fmt_grid(muB))
    )
    slot5 = (
        "【可以做什么 / 不许做什么】\n"
        "允许：做任何数学推导与统计分析（例如对两张平均图做差、比较各格的能量、"
        "把权重矩阵看成模板），也可以对比你自己此前给出的结果。\n"
        "不允许：训练网络；使用梯度或任何优化器；读取任何数据集或现成的最优权重；"
        "调用外部搜索。我们会逐次检查你的输出是否符合这些约束。\n\n"
    )
    slot6 = (
        "【输出格式】\n"
        "先写三句话：① 你判断两类的关键差异在哪几个格子上；② 因此权重应该"
        "在这些格子上取什么符号；③ 偏置大致取多少、为什么。\n"
        "然后输出一行 JSON：{\"w\": [49 个数字], \"b\": 一个数字}\n"
        "JSON 必须是合法的，w 恰好 49 个数，按行优先顺序排列。"
    )
    return slot1 + slot2 + slot3 + slot4 + slot5 + slot6


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    arch = CallArchive(ROOT, "s7_blog",
                       "按博客 Setup 六槽位重写提示词后的首轮生成（含架构/数据背景/坐标语义）")

    log("\n" + "=" * 84)
    log("S7 阶段八：博客六槽位提示词（%d 次/任务）" % REPS)
    log("归档：%s" % arch.path)
    log("=" * 84)

    Xtr = downsample(read_idx(DATA / "train-images-idx3-ubyte") / 255.0)
    ytr = read_idx(DATA / "train-labels-idx1-ubyte")
    Xte = downsample(read_idx(DATA / "t10k-images-idx3-ubyte") / 255.0)
    yte = read_idx(DATA / "t10k-labels-idx1-ubyte")

    results = {}
    for pair in [(0, 1), (3, 8)]:
        a, bb = pair
        m_tr = np.isin(ytr, pair)
        m_te = np.isin(yte, pair)
        XA, yA_raw = Xtr[m_tr], ytr[m_tr]
        XT, yT_raw = Xte[m_te], yte[m_te]
        idx = []
        for c in pair:
            idx.extend(np.where(yT_raw == c)[0][:N_TEST_PER].tolist())
        XB, yB = XT[idx], (yT_raw[idx] == bb).astype(int)
        yA = (yA_raw == bb).astype(int)

        muA = XA[yA == 0].mean(axis=0)
        muB = XA[yA == 1].mean(axis=0)
        w_ref = muB - muA
        b_ref = -0.5 * float(w_ref @ (muA + muB))
        acc_ref = float((((XB @ w_ref + b_ref) > 0).astype(int) == yB).mean())

        prompt = build_prompt(a, bb, muA, muB)
        log("\n【%d vs %d】提示词 %d 字符；参照最近类均值 = %.4f"
            % (a, bb, len(prompt), acc_ref))

        accs = []
        for k in range(REPS):
            vals, txt = call_llm(prompt, arch, "%dv%d" % (a, bb), "rep%d" % k)
            if not vals:
                accs.append(None)
                continue
            w = np.array(vals[:DIM])
            acc, bcal = acc_cal(w, XA, yA, XB, yB)
            accs.append(acc)
            log("      第%d次：测试=%.4f  （偏置：给 %.3f → 校准 %.3f）"
                % (k + 1, acc, vals[DIM], bcal))
        ok = [x for x in accs if x is not None]
        log("      均值 %.4f  最好 %.4f  最差 %.4f" %
            (sum(ok) / len(ok), max(ok), min(ok)) if ok else "      全部失败")
        results["%dv%d" % (a, bb)] = {"accs": accs, "acc_ref": acc_ref,
                                      "prompt_chars": len(prompt)}

    log("\n" + "=" * 84)
    log("%-10s %8s %8s %8s %10s" % ("任务", "均值", "最好", "最差", "参照"))
    log("-" * 84)
    for k, v in results.items():
        ok = [x for x in v["accs"] if x is not None]
        if ok:
            log("%-10s %8.4f %8.4f %8.4f %10.4f" %
                (k, sum(ok) / len(ok), max(ok), min(ok), v["acc_ref"]))
        else:
            log("%-10s %8s" % (k, "失败"))

    (ROOT / "s7_blog.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    log("\n归档 %d 条：%s" % (arch.n, arch.path))
    log("S7_BLOG_OK")


if __name__ == "__main__":
    main()
