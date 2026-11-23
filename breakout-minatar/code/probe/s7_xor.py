#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段十：XOR —— 检验 LLM 能否"构造计算"而不只是"抄模板"。

为什么用 XOR
------------
前面所有任务（0v1、3v8、6v9、十分类）用的都是线性分类器，最优解等于
「一张模板」（两类平均图相减）。那些实验测的是模板复现能力，没有触及
"构造计算"这一层。

XOR 的性质完全不同：四个点 (0,0)(0,1)(1,0)(1,1) 的标签是 0,1,1,0，
不共线，线性模型在数学上无解，必须由隐藏层先做两次判断再组合。

参数量只有 9 个（2→2→1，tanh），远小于它能输出的规模，
所以这个实验不受"写不下"的干扰，纯粹测它会不会搭计算。

判据
----
不看它是否写出"标准答案"，只看四个输入是否全判对（4/4），
以及它的 9 个参数等价于什么计算。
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
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s3_obstacle") / "code"))

from s7_archive import CallArchive  # noqa: E402

URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"
REPS = 5
LOG = ROOT / "run_s7_xor.log"

# XOR 真值表
XS = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
YS = np.array([0, 1, 1, 0])


def log(msg):
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")
    print(msg, flush=True)


def parse_params(txt):
    """抓 9 个数：w1(4) b1(2) w2(2) b2(1)。优先 JSON。"""
    txt = (txt or "").strip()
    m = re.search(r"\{.*\}", txt, re.S)
    cand = m.group(0) if m else txt
    try:
        obj = json.loads(cand)
        flat = []
        for k in ["w1", "b1", "w2", "b2"]:
            v = obj.get(k)
            if v is None:
                flat = None
                break
            if isinstance(v, list):
                for row in v:
                    flat.extend(row if isinstance(row, list) else [row])
            else:
                flat.append(v)
        if flat and len(flat) == 9:
            return [float(x) for x in flat]
    except Exception:                                           # noqa: BLE001
        pass
    nums = re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt)
    if len(nums) >= 9:
        return [float(x) for x in nums[:9]]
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
    txt = rc = fr = err = ""
    usage = {}
    try:
        req = urllib.request.Request(
            URL, data=raw, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + key, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=120,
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
    vals = parse_params(txt)
    arch.log("XOR", item, 0, model=MODEL, params=params, prompt=prompt,
             response=txt, reasoning=rc, finish_reason=fr,
             usage=usage, elapsed_s=elapsed,
             parsed=({"n": len(vals)} if vals else None), error=err)
    log("    %-8s %5.1fs %-6s 正文=%4d字 %s" %
        (item, elapsed, fr or "ERR", len(txt), "" if vals else "（未取到 9 个数）"))
    return vals, txt


def run_net(flat):
    """按 2-2-1 结构前向。返回 (预测序列, 隐层输出)。"""
    w1 = np.array(flat[0:4]).reshape(2, 2)
    b1 = np.array(flat[4:6])
    w2 = np.array(flat[6:8])
    b2 = float(flat[8])
    H = np.tanh(XS @ w1 + b1)
    out = H @ w2 + b2
    pred = (out > 0).astype(int)
    return pred, H, out


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    arch = CallArchive(ROOT, "s7_xor_v2", "XOR v2：强制先逐点验算再给参数")

    log("\n" + "=" * 78)
    log("S7 阶段十：XOR（2-2-1，tanh，9 个参数，%d 次）" % REPS)
    log("归档：%s" % arch.path)
    log("=" * 78)

    prompt = (
        "【任务】\n"
        "这是一个二分类神经网络，要让它学会 XOR（异或）：两个输入 x1、x2，"
        "只在恰好一个为 1 时输出 1，其余输出 0。\n"
        "真值表：\n"
        "  (0,0) -> 0\n  (0,1) -> 1\n  (1,0) -> 1\n  (1,1) -> 0\n\n"
        "【模型架构】\n"
        "两层全连接，结构 2 -> 2 -> 1，隐藏层用 tanh 激活：\n"
        "  h1 = tanh(w1[1,1]*x1 + w1[1,2]*x2 + b1[1])\n"
        "  h2 = tanh(w1[2,1]*x1 + w1[2,2]*x2 + b1[2])\n"
        "  out = w2[1]*h1 + w2[2]*h2 + b2\n"
        "输出层不加激活。判断规则：out > 0 判为 1，否则判为 0。\n"
        "要你填的参数共 9 个：w1 是 2x2 共 4 个，b1 是 2 个，w2 是 2 个，b2 是 1 个。\n\n"
        "【背景】\n"
        "XOR 不是线性可分的——不存在任何一组 w1、b1 让单层线性模型把它分开。"
        "所以你必须借助两个隐藏单元，各自负责一种判断，再由输出层组合。\n\n"
        "【可以做什么 / 不许做什么】\n"
        "允许：做任何数学推导、代入四个点自己验算。\n"
        "不允许：训练网络、使用梯度或优化器、调用外部搜索。我们会逐次检查。\n\n"
        "【输出格式，必须按这个顺序】\n"
        "第一步，把你定下来的参数代入四个点，逐个算出 h1、h2、out 的实际数值，"
        "并列出每个点的预测是 1 还是 0。\n"
        "第二步，把你的四个预测与真值 0,1,1,0 逐条对照。若有任何一条不符，"
        "回到第一步修改参数，直到四条全部相符为止。\n"
        "第三步，只在四条全部相符之后，输出最终参数，格式为一行 JSON：\n"
        "{\"w1\": [[a,b],[c,d]], \"b1\": [e,f], \"w2\": [g,h], \"b2\": i}"
    )
    log("提示词 %d 字符" % len(prompt))

    results = []
    for k in range(REPS):
        flat, txt = call_llm(prompt, arch, "rep%d" % k)
        if not flat:
            results.append({"acc": None})
            continue
        pred, H, out = run_net(flat)
        acc = float((pred == YS).mean())
        results.append({"acc": acc, "params": flat,
                        "pred": pred.tolist(), "hidden": H.round(3).tolist()})
        log("    预测 %s  真值 %s  正确 %d/4"
            % (pred.tolist(), YS.tolist(), int((pred == YS).sum())))
        log("    隐层输出 h1: %s  h2: %s" % (H[:, 0].round(3).tolist(), H[:, 1].round(3).tolist()))
        log("    参数 w1=%s b1=%s w2=%s b2=%.3f"
            % (np.array(flat[0:4]).round(2).tolist(), np.array(flat[4:6]).round(2).tolist(),
               np.array(flat[6:8]).round(2).tolist(), flat[8]))

    ok = [r for r in results if r["acc"] is not None]
    log("\n" + "=" * 78)
    if ok:
        full = sum(1 for r in ok if r["acc"] == 1.0)
        log("4/4 全对：%d / %d 次" % (full, len(ok)))
        log("平均正确个数：%.2f / 4" % (sum(r["acc"] * 4 for r in ok) / len(ok)))
    else:
        log("全部解析失败")

    (ROOT / "s7_xor_v2.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    log("归档 %d 条：%s" % (arch.n, arch.path))
    log("S7_XOR_OK")


if __name__ == "__main__":
    main()
