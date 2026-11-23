#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段十二：规则已知的任务 —— 检验「能实现 vs 能归纳」这个判据。

为什么做这个
------------
博客实验 5 让 LLM 一次写出 20,486 个权重去玩 Breakout，得分 517.4。
而我让它写 103 个参数的 MNIST MLP，结果掉到 0.50。两者差 200 倍参数量，
差距却在任务性质上：Breakout 的规则和源码全给了（目标计算已知），
MNIST 3 vs 8 的判别边界只能从平均图里归纳（目标计算未知）。

本实验把 MNIST 改造成一个「规则已知」的任务，用来隔离这个变量。

任务定义（规则完全写在题面，无需归纳）
--------------------------------------
  把 7x7 图分成：左上 3x3（第 1-3 行、第 1-3 列）
                 右上 3x3（第 1-3 行、第 5-7 列）
  若「左上 3x3 的亮度和」>「右上 3x3 的亮度和」，判为 A，否则判为 B。

解析最优解（可直接写出，准确率必然 100%）
  w[i] = +1/9（左上九格）、-1/9（右上九格）、0（其余）
  b = 0

对照
----
  线性 49 -> 1（50 个参数）   —— 一个隐藏层都不需要
  MLP  49 -> 4 -> 1（205 个参数）—— 检验「加深」在规则已知时是否可行

如果线性版接近 100%，说明模型确实能「按规则实现权重」；
如果 MLP 版也能接近 100%，说明此前的失败源于「要求它归纳」，而非参数量。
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
N_TEST = 2000
K = 4
REPS = 3
LOG = ROOT / "run_s7_rule.log"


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


def idx_of(rows, cols):
    return [r * SIDE + c for r in rows for c in cols]


LEFT = idx_of(range(0, 3), range(0, 3))      # 左上 3x3
RIGHT = idx_of(range(0, 3), range(4, 7))     # 右上 3x3


def label_by_rule(X):
    """左上 3x3 亮度和 > 右上 3x3 亮度和 → 1（A 类），否则 0。"""
    return (X[:, LEFT].sum(axis=1) > X[:, RIGHT].sum(axis=1)).astype(int)


def analytic_w():
    w = np.zeros(DIM)
    w[LEFT] = 1.0 / len(LEFT)
    w[RIGHT] = -1.0 / len(RIGHT)
    return w


def parse_json(txt):
    txt = (txt or "").strip()
    m = re.search(r"\{.*\}", txt, re.S)
    cand = m.group(0) if m else txt
    try:
        return json.loads(cand)
    except Exception:                                           # noqa: BLE001
        return None


def call_llm(prompt, arch, item):
    import s3_main as M
    key = M.read_key("DEEPSEEK_API_KEY")
    params = {"model": MODEL, "max_tokens": 4096, "temperature": 0.0,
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
    arch.log("RULE", item, 0, model=MODEL, params=params, prompt=prompt,
             response=txt, finish_reason=fr, usage=usage, elapsed_s=elapsed,
             parsed=parse_json(txt), error=err)
    log("    %-10s %5.1fs %-6s 正文=%4d字" % (item, elapsed, fr or "ERR", len(txt)))
    return txt


def main():
    arch = CallArchive(ROOT, "s7_rule",
                       "规则已知任务：左上3x3 vs 右上3x3 亮度和比较（线性 + MLP）")

    log("\n" + "=" * 80)
    log("S7 阶段十二：规则已知的 MNIST 任务")
    log("归档：%s" % arch.path)
    log("=" * 80)

    Xtr = downsample(read_idx(DATA / "train-images-idx3-ubyte") / 255.0)
    Xte = downsample(read_idx(DATA / "t10k-images-idx3-ubyte") / 255.0)
    ytr = label_by_rule(Xtr)
    yte = label_by_rule(Xte)

    sel = np.arange(len(yte))[:N_TEST]
    XB, yB = Xte[sel], yte[sel]

    # 解析解的准确率（应为 1.0）
    wa = analytic_w()
    acc_ana = float((((XB @ wa) > 0).astype(int) == yB).mean())
    log("训练集 %d 张，测试集 %d 张" % (len(ytr), len(yB)))
    log("类别分布：训练集 A 类占 %.3f，测试集 A 类占 %.3f" % (ytr.mean(), yB.mean()))
    log("解析最优解（左上 +1/9、右上 -1/9、b=0）准确率 = %.4f" % acc_ana)

    muA = Xtr[ytr == 1].mean(axis=0)
    muB = Xtr[ytr == 0].mean(axis=0)

    rule = (
        "【任务规则，这是判别的唯一依据，不需要从数据里归纳任何东西】\n"
        "把 7x7 图分成两块：\n"
        "  左上 3x3 = 第 1-3 行、第 1-3 列（共 9 格）\n"
        "  右上 3x3 = 第 1-3 行、第 5-7 列（共 9 格）\n"
        "若「左上 3x3 这 9 格的亮度之和」大于「右上 3x3 这 9 格的亮度之和」，"
        "则判为 A 类；否则判为 B 类。\n"
        "除此之外的格子与判别无关。\n\n"
    )
    common = (
        "【数据背景】7x7 灰度图，由 28x28 图按 4x4 块平均降采样得到，"
        "取值 0-1，行优先（第 1 行在最上，第 1 列在最左）。\n"
        "训练集平均图（供参考）：\nA 类：\n%s\nB 类：\n%s\n\n"
        "【不许做什么】不许训练、不许用梯度或优化器、不许读数据集、不许外部搜索。\n\n"
        % (fmt_grid(muA), fmt_grid(muB))
    )

    # ---------------- 线性版
    pl = (
        rule +
        "【模型架构】线性分类器 49 -> 1，没有隐藏层：\n"
        "  out = sum_i w_i * x_i + b；out > 0 判 A 类，否则判 B 类。\n"
        "参数共 50 个：49 个权重 + 1 个偏置。\n\n"
        + common +
        "【输出】只输出一行 JSON，不要解释：\n"
        "{\"w\": [49 个数], \"b\": 一个数}"
    )
    log("\n【线性版 49->1，50 个参数】提示词 %d 字符" % len(pl))
    accs_lin = []
    for r in range(REPS):
        txt = call_llm(pl, arch, "lin_rep%d" % r)
        obj = parse_json(txt)
        if not obj or not isinstance(obj.get("w"), list):
            accs_lin.append(None)
            continue
        w = np.array([float(x) for x in obj["w"]])
        b = float(obj.get("b", 0))
        if len(w) != DIM:
            accs_lin.append(None)
            log("      权重长度 %d，跳过" % len(w))
            continue
        acc = float((((XB @ w + b) > 0).astype(int) == yB).mean())
        accs_lin.append(acc)
        log("      第%d次：测试=%.4f  b=%.3f  左上和=%.3f 右上和=%.3f 非零=%d"
            % (r + 1, acc, b, w[LEFT].sum(), w[RIGHT].sum(), int((np.abs(w) > 1e-9).sum())))

    # ---------------- MLP 版
    n_mlp = DIM * K + K + K + 1
    pm = (
        rule +
        "【模型架构】两层全连接 49 -> %d -> 1，隐藏层 tanh，输出层线性：\n"
        "  h_j = tanh( sum_i w1[j][i]*x_i + b1[j] )，j = 1..%d\n"
        "  out = sum_j w2[j]*h_j + b2；out > 0 判 A 类，否则判 B 类。\n"
        "参数共 %d 个：w1 为 %d 行 x 49 列，b1 为 %d 个，w2 为 %d 个，b2 为 1 个。\n"
        "提示：你完全可以用其中一两个隐藏单元近似实现上面的比较规则。\n\n"
        % (K, K, n_mlp, K, K, K)
        + common +
        "【输出】只输出一行 JSON，不要解释：\n"
        "{\"w1\": [[49 个数], 共 %d 行], \"b1\": [%d 个数], \"w2\": [%d 个数], \"b2\": 一个数}"
        % (K, K, K)
    )
    log("\n【MLP 版 49->%d->1，%d 个参数】提示词 %d 字符" % (K, n_mlp, len(pm)))
    accs_mlp = []
    for r in range(REPS):
        txt = call_llm(pm, arch, "mlp_rep%d" % r)
        obj = parse_json(txt)
        if not obj or not isinstance(obj.get("w1"), list):
            accs_mlp.append(None)
            continue
        try:
            w1 = np.array([[float(x) for x in row] for row in obj["w1"]])
            b1 = np.array([float(x) for x in obj["b1"]])
            w2 = np.array([float(x) for x in obj["w2"]])
            b2 = float(obj["b2"])
            if w1.shape != (K, DIM):
                accs_mlp.append(None)
                log("      w1 形状 %s，跳过" % (w1.shape,))
                continue
            H = np.tanh(XB @ w1.T + b1)
            out = H @ w2 + b2
            acc = float(((out > 0).astype(int) == yB).mean())
            accs_mlp.append(acc)
            log("      第%d次：测试=%.4f  b2=%.3f" % (r + 1, acc, b2))
        except Exception as exc:                                # noqa: BLE001
            accs_mlp.append(None)
            log("      解析失败：%s" % str(exc)[:80])

    log("\n" + "=" * 80)
    log("规则已知任务的结果")
    log("-" * 80)
    for name, accs, n_par in [("线性 49->1", accs_lin, 50),
                              ("MLP 49->%d->1" % K, accs_mlp, n_mlp)]:
        ok = [x for x in accs if x is not None]
        if ok:
            log("  %-16s %2d 个参数  均值 %.4f  区间 [%.4f, %.4f]"
                % (name, n_par, sum(ok) / len(ok), min(ok), max(ok)))
        else:
            log("  %-16s %2d 个参数  全部失败" % (name, n_par))
    log("  解析最优解        50 个参数  准确率 %.4f" % acc_ana)

    (ROOT / "s7_rule.json").write_text(
        json.dumps({"acc_analytic": acc_ana, "linear": accs_lin, "mlp": accs_mlp},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    log("归档 %d 条：%s" % (arch.n, arch.path))
    log("S7_RULE_OK")


if __name__ == "__main__":
    main()
