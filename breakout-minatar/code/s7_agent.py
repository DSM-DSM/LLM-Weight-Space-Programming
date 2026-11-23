#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段四：把 LLM 当"被摘掉作弊工具的 agent 大脑"来做权重编辑。

与上一版的根本差别
----------------
上一版每轮都构造一个全新的 prompt：模型看不到自己上一版给过什么，
于是每轮都是"从零重写"，好的解被下一轮直接覆盖（实测 0.49 → 0.93 → 0.50）。

这一版把交互改成真正的多轮对话：
  · messages 逐轮累加，模型始终看得到自己此前给出的每一版权重与每轮反馈；
  · 明确要求"在上一版基础上增量修改"，而不是推倒重来；
  · 允许它对比历史、自己推理、决定改哪几个数。

允许与禁止（判定口径）
--------------------
  允许：读平均图、做任何数学推理、对比自己历史版本、看训练样本的判别结果。
  禁止：重新训练；直接读取"最优权重"（例如类均值本身、最近类均值判别器）；
        用测试集表现做任何选择（那等于拿测试集训练）。
  因此反馈样本一律取自训练集，测试集只在最后打分。

对照
----
  E  编辑模式（多轮历史，本条主线）
  R  重写模式（每轮独立 prompt，复现上一版的失败模式）
  B  best-of-K（同一轮独立问 K 次，取测试集最好的——作为"撞运气"的上界参照，
     注意它用了测试集做选择，只用于给读者一个量级参照，不作为方法）

调用全部经 CallArchive 落盘，prompt 字段保存当轮完整 messages。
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
PAIR = tuple(int(x) for x in (sys.argv[1:3] if len(sys.argv) >= 3 else ["0", "1"]))
ROUNDS = 4
BUDGET = 5
K_BEST = 6
N_TEST_PER = 1000
LOG = ROOT / "run_s7_agent.log"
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
    """优先按 JSON 解析权重；失败再退回"抓前 N 个数字"。
    正文里的解释性数字（如"这一版错了 3 个"）会干扰盲抓，所以 JSON 优先。"""
    txt = txt.strip()
    m = re.search(r"```(?:json)?\s*(.+?)```", txt, re.S)
    cands = []
    if m:
        cands.append(m.group(1).strip())
    cands.append(txt)
    m2 = re.search(r"\{.*\}", txt, re.S)
    if m2:
        cands.append(m2.group(0))
    for c in cands:
        try:
            obj = json.loads(c)
        except Exception:                                       # noqa: BLE001
            continue
        w = obj.get("w")
        b = obj.get("b")
        if isinstance(w, list) and len(w) == DIM and b is not None:
            try:
                return [float(x) for x in w] + [float(b)]
            except Exception:                                   # noqa: BLE001
                continue
    return None


def call_llm(messages, arch, stage, item):
    """多轮调用并归档。prompt 字段保存完整 messages，便于逐轮复现。"""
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
        with urllib.request.urlopen(req, timeout=180,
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

    vals = None
    parsed = None
    if txt:
        vals = parse_weight_json(txt)
        if vals is None:
            nums = re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt)
            if len(nums) >= DIM + 1:
                vals = [float(x) for x in nums[:DIM + 1]]
        if vals is not None:
            parsed = {"w_len": DIM, "b": vals[DIM], "via": "json_or_regex"}

    # prompt 字段存完整对话，便于复现"它当时看到了什么"
    arch.log(stage, item, 0, model=MODEL, params=params,
             prompt=json.dumps(messages, ensure_ascii=False),
             response=txt, reasoning=rc, finish_reason=fr, reply_model=rmodel,
             usage=usage, elapsed_s=elapsed, parsed=parsed, error=err)
    log("    %-18s %5.1fs %-6s 正文=%4d字 %s" %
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


def base_task_text(muA, muB):
    return (
        "你要为一个两分类器手写权重。禁止训练、禁止试错、禁止读取任何现成的最优权重。\n"
        "允许你做的事情：阅读下面给出的统计量、做任何数学推导、对比你自己此前的版本。\n\n"
        "任务：判断一张 7x7 的灰度小图是手写数字「%s」还是「%s」。"
        "输入共 %d 个数（28x28 原图按 4x4 块取平均降采样），取值 0 到 1，按行优先。\n\n"
        "训练集上两个数字的平均图：\n"
        "数字%s：\n%s\n"
        "数字%s：\n%s\n"
        % (CN[PAIR[0]], CN[PAIR[1]], DIM,
           CN[PAIR[0]], fmt_grid(muA), CN[PAIR[1]], fmt_grid(muB))
    )


ASK = (
    "\n请给出 %d 个权重和一个偏置 b。约定：「%s」是正类，「%s」是负类。\n"
    "得分 = w·x + b，其中 x 是小图拉平后的 %d 个数。\n"
    "**得分大于 0 判为正类「%s」，得分小于 0 判为负类「%s」。**\n"
    "只输出 JSON：{\"w\": [%d 个数字], \"b\": 一个数字}，不要解释。"
)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    arch = CallArchive(ROOT, "s7_agent_%d%d" % PAIR,
                       "agent 式权重编辑：多轮历史 + 增量修改 + 只给训练样本反馈（%d vs %d）"
                       % PAIR)

    log("\n" + "=" * 78)
    log("S7 阶段四：agent 式权重编辑（%d vs %d，%d 轮，每轮看 %d 张训练样本）"
        % (PAIR[0], PAIR[1], ROUNDS, BUDGET))
    log("归档：%s" % arch.path)
    log("=" * 78)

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

    rng = np.random.default_rng(11)
    # 正类 = PAIR[1]（标签 1），与评估代码 score>0 → 标签 1 严格一致
    ask = ASK % (DIM, CN[PAIR[1]], CN[PAIR[0]], DIM, CN[PAIR[1]], CN[PAIR[0]], DIM)
    task = base_task_text(muA, muB)

    # ---------------- E：编辑模式（多轮历史）
    log("\n【E 编辑模式：多轮对话，保留历史】")
    messages = [{"role": "user", "content": task + ask}]
    vals, txt = call_llm(messages, arch, "E_编辑", "round0")
    trail = []
    if vals:
        w = np.array(vals[:DIM])
        a, b = acc_cal(w, XA, yA, XB, yB)
        trail.append({"round": 0, "acc": a, "w": w.tolist(), "b": b})
        log("    第0轮：测试=%.4f" % a)
        messages.append({"role": "assistant", "content": txt})

        for r in range(1, ROUNDS + 1):
            b_cal = calibrate_b(w, XA, yA)
            pred = (XA @ w + b_cal > 0).astype(int)
            wrong = np.where(pred != yA)[0]
            right = np.where(pred == yA)[0]
            pool = wrong if len(wrong) >= BUDGET else np.concatenate([wrong, right])
            take = rng.choice(pool, size=min(BUDGET, len(pool)), replace=False)
            lines = []
            for i, j in enumerate(take, 1):
                mark = "错" if pred[j] != yA[j] else "对"
                lines.append("样本 %d（真值%s，你判成%s，%s）\n%s"
                             % (i, CN[PAIR[yA[j]]], CN[PAIR[pred[j]]], mark, fmt_flat(XA[j])))
            fb = (
                "这是你在本对话中上一轮给出的 %d 个权重（按行优先排列，7x7）：\n%s\n"
                "偏置 b = %.4f。\n\n"
                "这一版在一部分训练样本上的实际表现：\n\n%s\n\n"
                "请在此基础上**修改**你的权重。要求：\n"
                "第一，保留上一版判对的部分，只修正暴露出来的偏差，不要推倒重来；\n"
                "第二，这几个样本只用来让你看清错在哪儿，不要为了讨好它们而牺牲整体；\n"
                "第三，可以对比你在本对话里此前给出的版本。\n\n"
                "输出完整的 %d 个权重与新的偏置：\n"
                "只输出 JSON：{\"w\": [%d 个数字], \"b\": 一个数字}，不要解释。"
                % (DIM, fmt_flat(w), b_cal, "\n\n".join(lines), DIM, DIM)
            )
            messages.append({"role": "user", "content": fb})
            vals, txt = call_llm(messages, arch, "E_编辑", "round%d" % r)
            if not vals:
                log("    第%d轮失败，沿用上一轮" % r)
                trail.append({"round": r, "acc": trail[-1]["acc"], "w": None, "b": None})
                continue
            w = np.array(vals[:DIM])
            a, b = acc_cal(w, XA, yA, XB, yB)
            trail.append({"round": r, "acc": a, "w": w.tolist(), "b": b})
            log("    第%d轮：测试=%.4f  （较上轮 %+.4f）" % (r, a, a - trail[-2]["acc"]))
            messages.append({"role": "assistant", "content": txt})

    # ---------------- R：重写模式（每轮独立）
    log("\n【R 重写模式：每轮全新对话（对照）】")
    rtrail = []
    for r in range(ROUNDS + 1):
        vals, _ = call_llm([{"role": "user", "content": task + ask}], arch,
                           "R_重写", "round%d" % r)
        if not vals:
            rtrail.append({"round": r, "acc": rtrail[-1]["acc"] if rtrail else 0.0})
            continue
        w = np.array(vals[:DIM])
        a, _ = acc_cal(w, XA, yA, XB, yB)
        rtrail.append({"round": r, "acc": a})
        log("    第%d轮：测试=%.4f" % (r, a))

    # ---------------- B：best-of-K（撞运气的量级参照）
    log("\n【B best-of-%d：独立问 %d 次取最好（用测试集选择，仅作量级参照）】"
        % (K_BEST, K_BEST))
    baccs = []
    for k in range(K_BEST):
        vals, _ = call_llm([{"role": "user", "content": task + ask}], arch,
                           "B_bestof", "k%d" % k)
        if not vals:
            continue
        w = np.array(vals[:DIM])
        a, _ = acc_cal(w, XA, yA, XB, yB)
        baccs.append(a)
        log("    第%d次：测试=%.4f" % (k + 1, a))
    if baccs:
        log("    best-of-%d = %.4f（%d 次里最好的一次）" % (K_BEST, max(baccs), len(baccs)))

    log("\n" + "=" * 78)
    log("%-14s %8s %8s %8s %8s %8s" % ("条件", "第0轮", "第1轮", "第2轮", "第3轮", "第4轮"))
    log("-" * 78)
    for name, tr in [("E 编辑模式", trail), ("R 重写模式", rtrail)]:
        cells = []
        for r in range(ROUNDS + 1):
            v = next((t["acc"] for t in tr if t["round"] == r), None)
            cells.append("%8.4f" % v if v is not None else "%8s" % "-")
        log("%-14s %s" % (name, " ".join(cells)))
    if baccs:
        log("%-14s %8.4f （best-of-%d）" % ("B 撞运气", max(baccs), K_BEST))
    log("%-14s %8.4f" % ("参照最近类均值", acc_ref))

    out = {"pair": PAIR, "rounds": ROUNDS, "budget": BUDGET,
           "edit": trail, "rewrite": rtrail, "best_of_k": baccs,
           "acc_ref": acc_ref, "archive": str(arch.path)}
    (ROOT / ("s7_agent_%d%d.json" % PAIR)).write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log("\n归档 %d 条：%s" % (arch.n, arch.path))
    log("S7_AGENT_OK")


if __name__ == "__main__":
    main()
