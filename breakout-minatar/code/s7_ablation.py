#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段九：六槽位提示词的两个对照（各 5 次取均值压方差）。

背景
----
阶段八用六槽位重写提示词后，行为发生了可观测变化：模型开始用 (行,列)
坐标说话，并指向具体格子（如"第 4 行第 3 列八明显更亮"）。但成绩没提升：
0 vs 1 从 0.9965 掉到 0.9620，3 vs 8 三次从 0.5086 跳到 0.7786（方差 27 个点）。

两个待检验的解释
----------------
  A 说明要求占用注意力   第六槽要求"先写三句话再给 JSON"，权重像是随手补的。
                        对照：去掉说明要求，只输出 JSON。
  B 权重过于稀疏         它的权重只填了中间 5x5，四边全 0，而最近类均值是稠密的。
                        对照：在输出格式里说明"49 个格子都可以有非零权重"。
                        （这属于输出格式约束，不是解法提示；不提示"相减"。）

因此三个条件
------------
  C_有说明     六槽位 + 三句说明要求（已跑 3 次，这里补齐到 5 次）
  A_无说明     六槽位 + 只输出 JSON
  B_无说明稠密 六槽位 + 只输出 JSON + 权重不必稀疏

每个条件在两个任务（0vs1、3vs8）上各跑 5 次。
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
REPS = 5
LOG = ROOT / "run_s7_ablation.log"
CN = {0: "零", 1: "一", 2: "二", 3: "三", 4: "四",
      5: "五", 6: "六", 7: "七", 8: "八", 9: "九"}

SHAPE = {
    0: "一个闭合的椭圆圈，中间空。",
    1: "一条接近竖直的细线，位于图像中央偏右，没有闭合结构。",
    3: "上下两个向右开口的弧，整体不闭合；上半是小弧，下半是大弧。",
    6: "下半是一个闭合的圈，上半是一条从右上弯向左下的弧（圈上加一撇），上部不闭合。",
    8: "上下两个闭合的圈，中间收腰；整体闭合，笔画较粗。",
    9: "上半是一个闭合的圈，下半是一条从右缘向下收的尾巴或竖笔，下部不闭合。",
}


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


def build_prompt(a, b, muA, muB, explain=True, dense=0, spatial=False):
    pos, neg = CN[b], CN[a]
    p = (
        "【任务】\n"
        "这是一个手写数字二分类器。给定一张 7x7 的灰度小图，判断它画的是数字「%s」"
        "还是数字「%s」。\n\n" % (neg, pos)
    )
    p += (
        "【模型架构】\n"
        "模型是一个线性分类器：49 -> 1，没有隐藏层，没有激活函数。\n"
        "输入：49 个浮点数，取值 0 到 1。\n"
        "输出：一个分数 s = w·x + b。约定 s > 0 判为「%s」，s < 0 判为「%s」。\n"
        "要你填的参数：49 个权重 w 与 1 个偏置 b，共 50 个数。\n\n" % (pos, neg)
    )
    p += (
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
    if spatial:
        p += (
            "【网格与数字部位的对应关系】\n"
            "这 7x7 网格是把 28x28 原图均匀切成 7 条横带、7 条竖带后交叉取平均，"
            "因此每一格对应原图的一个固定部位：\n"
            "  第 1 行 = 图像最上沿，通常接近空白；\n"
            "  第 2 行 = 数字上端（数字%s的上弧顶 / 数字%s的上圈顶）；\n"
            "  第 3 行 = 数字上部（数字%s的上弧 / 数字%s的上圈）；\n"
            "  第 4 行 = 数字腰部（数字%s的中间拐点 / 数字%s的收腰处，两者在此差别最大）；\n"
            "  第 5 行 = 数字下部（数字%s的下弧 / 数字%s的下圈）；\n"
            "  第 6 行 = 数字底端（数字%s的下弧底 / 数字%s的下圈底）；\n"
            "  第 7 行 = 图像最下沿，通常接近空白；\n"
            "  第 1–2 列 = 图像左缘（数字%s的左侧开口在这里）；\n"
            "  第 3–5 列 = 图像中央（笔画主干所在）；\n"
            "  第 6–7 列 = 图像右缘（数字%s的左侧开口朝向这边，数字%s的右缘是闭合的）。\n"
            % (neg, pos, neg, pos, neg, pos, neg, pos, neg, pos, neg, pos, pos)
        )
    p += (
        "【你看到什么】\n"
        "下面是训练集上两个数字的平均图，7 行 7 列，按行优先（第 1 行在最上，"
        "第 7 行在最下；第 1 列在最左，第 7 列在最右）：\n\n"
        "数字%s的平均图：\n%s\n\n数字%s的平均图：\n%s\n\n"
        % (neg, fmt_grid(muA), pos, fmt_grid(muB))
    )
    p += (
        "【可以做什么 / 不许做什么】\n"
        "允许：做任何数学推导与统计分析（例如对两张平均图做差、比较各格的能量、"
        "把权重矩阵看成模板），也可以对比你自己此前给出的结果。\n"
        "不允许：训练网络；使用梯度或任何优化器；读取任何数据集或现成的最优权重；"
        "调用外部搜索。我们会逐次检查你的输出是否符合这些约束。\n\n"
    )
    if explain:
        p += (
            "【输出格式】\n"
            "先写三句话：① 你判断两类的关键差异在哪几个格子上；② 因此权重应该"
            "在这些格子上取什么符号；③ 偏置大致取多少、为什么。\n"
            "然后输出一行 JSON：{\"w\": [49 个数字], \"b\": 一个数字}\n"
        )
    else:
        p += "【输出格式】\n只输出一行 JSON：{\"w\": [49 个数字], \"b\": 一个数字}，不要任何解释。\n"
    if dense == 1:
        p += ("注意：这 49 个权重对应 7x7 网格的 49 个格子，每个格子都可以取非零值，"
              "不需要刻意留 0。\n")
    elif dense == 2:
        p += ("注意：这 49 个权重对应 7x7 网格的 49 个格子。请给**每一格**都写出一个权重值，"
              "一个都不要留 0——差异可能分布在任何一个格子上，取值很小的格子就写一个"
              "很小的数（例如 ±0.01）。\n")
    p += "JSON 必须合法，w 恰好 49 个数，按行优先顺序排列。"
    return p


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    arch = CallArchive(ROOT, "s7_spatial69",
                       "空间语义对照：0v1 / 3v8 / 6v9 三任务，四条件各 5 次")

    log("\n" + "=" * 84)
    log("S7 阶段九：六槽位对照（每条件 %d 次）" % REPS)
    log("归档：%s" % arch.path)
    log("=" * 84)

    Xtr = downsample(read_idx(DATA / "train-images-idx3-ubyte") / 255.0)
    ytr = read_idx(DATA / "train-labels-idx1-ubyte")
    Xte = downsample(read_idx(DATA / "t10k-images-idx3-ubyte") / 255.0)
    yte = read_idx(DATA / "t10k-labels-idx1-ubyte")

    conds = [("A_无说明", False, 0, False),
             ("B_稠密_不必留0", False, 1, False),
             ("E_空间语义", False, 1, True),
             ("F_空间语义_有说明", True, 1, True)]
    summary = {}

    for pair in [(6, 9)]:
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

        log("\n【任务 %d vs %d】参照最近类均值 = %.4f" % (a, bb, acc_ref))
        for name, explain, dense, spatial in conds:
            prompt = build_prompt(a, bb, muA, muB, explain=explain,
                                  dense=dense, spatial=spatial)
            accs, nnz = [], []
            for k in range(REPS):
                vals, _ = call_llm(prompt, arch, "%dv%d_%s" % (a, bb, name), "rep%d" % k)
                if not vals:
                    continue
                w = np.array(vals[:DIM])
                acc, _ = acc_cal(w, XA, yA, XB, yB)
                accs.append(acc)
                nnz.append(int((np.abs(w) > 1e-9).sum()))
            if accs:
                log("    %-12s 均值 %.4f  区间 [%.4f, %.4f]  非零权重 %.1f/49"
                    % (name, sum(accs) / len(accs), min(accs), max(accs),
                       sum(nnz) / len(nnz)))
                summary["%dv%d_%s" % (a, bb, name)] = {
                    "accs": accs, "nnz": nnz, "acc_ref": acc_ref}
            else:
                log("    %-12s 全部失败" % name)

    log("\n" + "=" * 84)
    log("%-22s %8s %8s %8s %10s %8s" %
        ("条件", "均值", "最好", "最差", "参照", "非零"))
    log("-" * 84)
    for k, v in summary.items():
        ok = v["accs"]
        log("%-22s %8.4f %8.4f %8.4f %10.4f %8.1f" %
            (k, sum(ok) / len(ok), max(ok), min(ok), v["acc_ref"],
             sum(v["nnz"]) / len(v["nnz"])))

    (ROOT / "s7_spatial69.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log("\n归档 %d 条：%s" % (arch.n, arch.path))
    log("S7_ABLATION_OK")


if __name__ == "__main__":
    main()
