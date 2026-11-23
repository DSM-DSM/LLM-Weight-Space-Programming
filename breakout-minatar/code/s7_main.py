#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段一：让大语言模型不训练、直接写出线性分类器的权重。

设计思路
--------
高斯团分类是极少数"最优权重有闭式解"的任务：两类同方差高斯时，
贝叶斯最优判别方向就是两中心之差，判别面在两中心的中点。
因此可以把"LLM 给出的权重"与"理论最优权重"精确对照，
分数差异不会被训练随机性污染。

五个任务由易到难，最后一个是负对照：
  T1 两维两团（同方差）       —— 最优解是两个中心之差，纯代数
  T2 两维两团（异方差）       —— 需要用到协方差的逆
  T3 两维多类（三类）         —— 需要一次给出三组权重
  T4 十维两团                 —— 数字量上去后看会不会崩
  T5 同心圆环（负对照）       —— 线性分类器做不到，若它拿到高分说明在瞎蒙

每个任务调三次，看稳定性。评估三件事：准确率、权重方向与最优方向的夹角、
阈值与最优阈值的偏差。
"""
from __future__ import annotations

import json
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen")
CODE = ROOT / "code"
LOG = ROOT / "run_s7.log"
sys.path.insert(0, str(Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s3_obstacle") / "code"))

URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"
N_TRAIN = 1000
N_TEST = 2000
REPEAT = 3
SEED = 20261118


def log(msg):
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")
    print(msg, flush=True)


def read_key():
    import s3_main as M
    return M.read_key("DEEPSEEK_API_KEY")


def call_llm(prompt, tag):
    key = read_key()
    body = {"model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 8192, "temperature": 0.0, "stream": False,
            # 这个任务要的是精确数字，不要长篇自我辩论
            "thinking": {"type": "disabled"}}
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    t0 = time.time()
    try:
        req = urllib.request.Request(
            URL, data=raw, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + key,
                     "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=120,
                                    context=ssl.create_default_context()) as r:
            p = json.loads(r.read().decode("utf-8"))
        ch = (p.get("choices") or [{}])[0]
        txt = ((ch.get("message") or {}).get("content") or "")
        log("  %-14s %5.1fs finish=%s 正文=%d字" %
            (tag, time.time() - t0, ch.get("finish_reason"), len(txt)))
        return txt
    except Exception as exc:                                    # noqa: BLE001
        log("  %-14s 调用失败 %s: %s" % (tag, type(exc).__name__, str(exc)[:100]))
        return ""


def _deep_float(v):
    """把可能是「标量 / 列表 / 嵌套列表」的值统一转成浮点（保留嵌套结构）。"""
    if isinstance(v, (list, tuple)):
        return [_deep_float(x) for x in v]
    return float(v)


def parse_numbers(txt, keys):
    """从回复里取出所有需要的数值。先试 JSON，再退回正则。"""
    txt = txt.strip()
    if not txt:
        return None
    # 去掉 ```json 围栏
    m = re.search(r"```(?:json)?\s*(.+?)```", txt, re.S)
    if m:
        txt = m.group(1).strip()
    # 优先整体解析
    for candidate in (txt, (re.search(r"\{.*\}", txt, re.S).group(0)
                            if re.search(r"\{.*\}", txt, re.S) else None)):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
            return [_deep_float(obj[k]) for k in keys]
        except Exception:                                       # noqa: BLE001
            continue
    # 最后退回：按 key 顺序抓数字
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt)]
    if len(nums) >= len(keys):
        return nums[:len(keys)]
    return None


# ---------------------------------------------------------------- 任务定义
def make_task(name):
    """返回 (Xtr, ytr, Xte, yte, 描述文字, 最优参数, 输出字段名)。"""
    rng = np.random.default_rng(SEED)

    if name == "T1_gauss2d":
        mu1, mu2, sd = np.array([-1.5, 0.0]), np.array([1.5, 0.0]), 1.0
        X1 = rng.normal(mu1, sd, (N_TRAIN, 2))
        X2 = rng.normal(mu2, sd, (N_TRAIN, 2))
        Xte = np.vstack([rng.normal(mu1, sd, (N_TEST, 2)),
                         rng.normal(mu2, sd, (N_TEST, 2))])
        yte = np.array([0] * N_TEST + [1] * N_TEST)
        Xtr = np.vstack([X1, X2])
        ytr = np.array([0] * N_TRAIN + [1] * N_TRAIN)
        desc = ("二维平面上的两类点。A 类两个坐标分别服从均值 (-1.5, 0.0)、"
                "标准差 1.0 的正态分布；B 类分别服从均值 (+1.5, 0.0)、标准差 1.0 的正态分布。"
                "两类样本数相等，标准差相同，两个坐标相互独立。")
        w = np.array([3.0, 0.0])
        b = 0.0
        fields = ["w1", "w2", "b"]

    elif name == "T2_hetero":
        mu1, mu2 = np.array([-1.5, 0.0]), np.array([1.5, 0.0])
        sd1, sd2 = 0.6, 2.0
        X1 = rng.normal(mu1, sd1, (N_TRAIN, 2))
        X2 = rng.normal(mu2, sd2, (N_TRAIN, 2))
        Xte = np.vstack([rng.normal(mu1, sd1, (N_TEST, 2)),
                         rng.normal(mu2, sd2, (N_TEST, 2))])
        yte = np.array([0] * N_TEST + [1] * N_TEST)
        Xtr = np.vstack([X1, X2])
        ytr = np.array([0] * N_TRAIN + [1] * N_TRAIN)
        desc = ("二维平面上的两类点。A 类两个坐标分别服从均值 (-1.5, 0.0)、"
                "标准差 0.6 的正态分布；B 类分别服从均值 (+1.5, 0.0)、标准差 2.0 的正态分布。"
                "两类样本数相等，但标准差不同，两个坐标相互独立。")
        # 共同协方差取两者的平均，按 LDA 解
        cov = np.diag([(sd1 ** 2 + sd2 ** 2) / 2] * 2)
        w = np.linalg.solve(cov, mu2 - mu1)
        b = float(-w @ (mu1 + mu2) / 2)
        fields = ["w1", "w2", "b"]

    elif name == "T3_three":
        centers = [np.array([-1.5, 0.0]), np.array([1.5, 0.0]), np.array([0.0, 2.2])]
        sd = 1.0
        Xtr_list, ytr_list, Xte_list, yte_list = [], [], [], []
        for i, mu in enumerate(centers):
            Xtr_list.append(rng.normal(mu, sd, (N_TRAIN, 2)))
            ytr_list.append(np.full(N_TRAIN, i))
            Xte_list.append(rng.normal(mu, sd, (N_TEST, 2)))
            yte_list.append(np.full(N_TEST, i))
        Xtr = np.vstack(Xtr_list)
        ytr = np.concatenate(ytr_list)
        Xte = np.vstack(Xte_list)
        yte = np.concatenate(yte_list)
        desc = ("二维平面上的三类点，每类 1000 个。三个中心分别是 (-1.5, 0.0)、(1.5, 0.0)、"
                "(0.0, 2.2)，每一类的两个坐标都服从标准差 1.0 的正态分布，两个坐标相互独立、"
                "三类标准差相同。")
        # 多类 LDA：w_c = mu_c / sd^2, b_c = -||mu_c||^2 / (2 sd^2)
        W = np.array(centers) / sd ** 2
        bb = -np.array([float(mu @ mu) / (2 * sd ** 2) for mu in centers])
        w = W
        b = bb
        fields = ["w", "b"]

    elif name == "T4_ten":
        d = 10
        rng2 = np.random.default_rng(SEED + 1)
        mu1 = -1.5 * np.ones(d)
        mu2 = 1.5 * np.ones(d)
        sd = 1.0
        X1 = rng2.normal(mu1, sd, (N_TRAIN, d))
        X2 = rng2.normal(mu2, sd, (N_TRAIN, d))
        Xte = np.vstack([rng2.normal(mu1, sd, (N_TEST, d)),
                         rng2.normal(mu2, sd, (N_TEST, d))])
        yte = np.array([0] * N_TEST + [1] * N_TEST)
        Xtr = np.vstack([X1, X2])
        ytr = np.array([0] * N_TRAIN + [1] * N_TRAIN)
        desc = ("十维空间中的两类点，每类 1000 个。A 类每个坐标都服从均值 -1.5、标准差 1.0 "
                "的正态分布；B 类每个坐标都服从均值 +1.5、标准差 1.0 的正态分布。"
                "十个坐标彼此独立，两类标准差相同。")
        w = 3.0 * np.ones(d)
        b = 0.0
        fields = ["w", "b"]

    elif name == "T5_ring":
        r_in, r_out = 0.8, 2.2
        sd = 0.15
        n = N_TRAIN

        def ring(nn, lo, hi, rr):
            r = rr.uniform(lo, hi, nn)
            t = rr.uniform(0, 2 * np.pi, nn)
            return np.c_[r * np.cos(t), r * np.sin(t)] + rr.normal(0, sd, (nn, 2))

        X1 = ring(n, 0, r_in, rng)
        X2 = ring(n, r_out, r_out + 1.4, rng)
        Xte = np.vstack([ring(N_TEST, 0, r_in, rng), ring(N_TEST, r_out, r_out + 1.4, rng)])
        yte = np.array([0] * N_TEST + [1] * N_TEST)
        Xtr = np.vstack([X1, X2])
        ytr = np.array([0] * n + [1] * n)
        desc = ("二维平面上的两类点，每类 1000 个。A 类位于半径 0 到 0.8 的圆盘内"
                "（半径均匀分布），B 类位于半径 2.2 到 3.6 的圆环内。两者都加了标准差 0.15 "
                "的测量噪声。注意：B 类在半径上比 A 类大，但两类在 x 方向上是对称的。")
        # 负对照：线性分类器的最优解约为"判半径"，但线性做不到，故基准用经验最优
        w = np.array([1.0, 0.0])
        b = 0.0
        fields = ["w1", "w2", "b"]

    else:
        raise ValueError(name)

    return Xtr, ytr, Xte, yte, desc, (w, b), fields


def acc_two_class(w, b, X, y):
    return float((((X @ w + b) > 0).astype(int) == y).mean())


def acc_multi(W, bb, X, y):
    scores = X @ W.T + bb
    return float((scores.argmax(axis=1) == y).mean())


def best_linear_two_class(X, y, restarts=8):
    """多起点逻辑回归，求经验最优线性分类器（仅作参照上界）。
    单起点容易在环形等非凸数据上停在零解，故用多起点取最好。"""
    best = (np.zeros(X.shape[1]), 0.0, 0.0)
    rng = np.random.default_rng(0)
    for k in range(restarts):
        w = rng.normal(0, 0.5, X.shape[1]) if k else np.zeros(X.shape[1])
        b = 0.0
        for _ in range(4000):
            z = X @ w + b
            p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
            g = p - y
            w -= 0.15 * (X.T @ g / len(y) + 1e-4 * w)
            b -= 0.15 * g.mean()
        a = acc_two_class(w, b, X, y)
        if a > best[2]:
            best = (w, b, a)
    return best


def unpack_weight(vals, fields):
    """把解析出的数值整理成 (w, b)。两种字段布局要分开处理：
    ["w1","w2","b"] 是三个标量；["w","b"] 是「列表 + 标量」。"""
    if fields == ["w", "b"]:
        return np.asarray(vals[0], dtype=float).reshape(-1), float(vals[1])
    if fields == ["w1", "w2", "b"]:
        return np.array([float(vals[0]), float(vals[1])], dtype=float), float(vals[2])
    raise ValueError("未知字段布局: %s" % fields)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    log("\n" + "=" * 74)
    log("S7 阶段一：不训练，直接让 LLM 写线性分类器权重")
    log("=" * 74)

    tasks = ["T1_gauss2d", "T2_hetero", "T3_three", "T4_ten", "T5_ring"]
    rows = []

    for name in tasks:
        Xtr, ytr, Xte, yte, desc, (w_opt, b_opt), fields = make_task(name)
        multi = (name == "T3_three")

        # 参照：理论最优 / 经验最优 / 随机
        if multi:
            acc_opt = acc_multi(w_opt, b_opt, Xte, yte)
            acc_rand = acc_multi(np.zeros_like(w_opt), np.zeros_like(b_opt), Xte, yte)
        else:
            acc_opt = acc_two_class(w_opt, b_opt, Xte, yte)
            wv, bv, acc_lin = best_linear_two_class(Xtr, ytr)
            acc_rand = acc_two_class(np.zeros_like(wv), 0.0, Xte, yte)

        log("\n【%s】%s" % (name, desc[:60] + "..."))
        if multi:
            log("  参照：理论最优(多类LDA)=%.4f  全零(必选第0类)=%.4f" % (acc_opt, acc_rand))
        else:
            log("  参照：闭式最优=%.4f  经验最优=%.4f  零权重=%.4f" %
                (acc_opt, acc_lin, acc_rand))

        # 构造提示词
        if name == "T3_three":
            ask = ('请给出三组权重。第 c 类的分数为 w[c][0]*x1 + w[c][1]*x2 + b[c]，'
                   '取分数最高的那一类作为预测。\n'
                   '只输出 JSON：{"w": [[a,b],[c,d],[e,f]], "b": [g,h,i]}')
        elif name == "T4_ten":
            ask = ('请给出十个权重 w1..w10 和一个偏置 b。当 w1*x1+...+w10*x10+b>0 时判为 B 类。\n'
                   '只输出 JSON：{"w": [十个数字], "b": 一个数字}')
        else:
            ask = ('请给出 w1、w2、b 三个数。当 w1*x1 + w2*x2 + b > 0 时判为 B 类，否则判为 A 类。\n'
                   '只输出 JSON：{"w1": 数字, "w2": 数字, "b": 数字}')

        prompt = ("你在为一个分类器手写权重。不允许训练、不允许试错、不允许查看任何样本。\n\n"
                  "数据情况：" + desc + "\n\n" + ask +
                  "\n\n只输出这个 JSON，不要任何解释文字。")

        for rep in range(REPEAT):
            txt = call_llm(prompt, "%s_r%d" % (name, rep))
            vals = parse_numbers(txt, fields)
            row = {"task": name, "rep": rep, "acc": "", "acc_opt": "%.4f" % acc_opt,
                   "cos": "", "b_dev": "", "status": "parse_failed", "raw": txt[:120]}
            if vals is None:
                log("    解析失败，跳过")
                rows.append(row)
                continue
            try:
                if multi:
                    W = np.array(vals[0], dtype=float)
                    bb = np.array(vals[1], dtype=float)
                    a = acc_multi(W, bb, Xte, yte)
                    row.update({"acc": "%.4f" % a, "status": "ok"})
                    log("    第%d次：准确率=%.4f（理论最优 %.4f）" % (rep + 1, a, acc_opt))
                else:
                    w, b = unpack_weight(vals, fields)
                    a = acc_two_class(w, b, Xte, yte)
                    nw = np.linalg.norm(w)
                    cos = float(w @ w_opt / (nw * np.linalg.norm(w_opt))) if nw > 1e-9 else 0.0
                    row.update({"acc": "%.4f" % a, "cos": "%.4f" % cos,
                                "b_dev": "%.4f" % (b - b_opt), "status": "ok"})
                    log("    第%d次：准确率=%.4f  与最优方向余弦=%.4f  b偏差=%.4f  权重=%s" %
                        (rep + 1, a, cos, b - b_opt,
                         np.array2string(w, precision=3, max_line_width=200)))
            except Exception as exc:                            # noqa: BLE001
                log("    解析出错 %s" % str(exc)[:80])
                row["status"] = "shape_error"
            rows.append(row)

    # 汇总
    log("\n" + "=" * 74)
    log("%-14s %10s %10s %10s" % ("任务", "理论最优", "LLM 均值", "LLM 最好"))
    log("-" * 74)
    for name in tasks:
        sub = [r for r in rows if r["task"] == name and r["status"] == "ok"]
        if not sub:
            log("%-14s %10s %10s %10s" % (name, "-", "全部失败", "-"))
            continue
        accs = [float(r["acc"]) for r in sub]
        log("%-14s %10s %10.4f %10.4f" %
            (name, sub[0]["acc_opt"], sum(accs) / len(accs), max(accs)))

    import csv
    if rows:
        keys = ["task", "rep", "acc", "acc_opt", "cos", "b_dev", "status", "raw"]
        with (ROOT / "s7_stage1.csv").open("w", encoding="utf-8", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader()
            for r in rows:
                wr.writerow({k: r.get(k, "") for k in keys})
    log("\nS7_STAGE1_OK")


if __name__ == "__main__":
    main()
