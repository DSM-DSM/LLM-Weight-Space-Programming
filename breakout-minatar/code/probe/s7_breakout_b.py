#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段十三（B 方案）：分批生成 14,086 个权重再拼接。

设定
----
目标网络：400 -> 32 -> 32 -> 6，参数 400*32+32 + 32*32+32 + 32*6+6 = 14,086
输出上限约 1,639 个数/次，因此切成 9 批：
  批 1-8：w1 的 32 行，每批 4 行 = 4*400 = 1,600 个数
  批 9：b1(32) + w2(192) + b2(6)

预期（先说清楚，便于事后对照）
--------------------------
A 方案已证明单次写 818 个数也生成不出有效结构（全正、偏置相同，等于常数网络）。
B 把同一件事拆成 9 次互不相干的调用，各批之间看不到彼此，
因此更可能各批尺度不一、结构不衔接。这个实验的价值在于把"分批拼接会失败"
变成有证据的结论，而不是停留在推测。

测试集/环境不参与生成，只在最后评估。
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
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s3_obstacle") / "code"))

URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"
D_IN, H1, H2, D_OUT = 400, 32, 32, 6
ROWS_PER_BATCH = 4
LOG = ROOT / "run_s7_breakout_b.log"
OUT = ROOT / "breakout_weights"


def log(msg):
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")
    print(msg, flush=True)


def context_text():
    return (
        "【任务】为 MinAtar 的 Breakout 手写一个神经网络的权重，不允许训练、不允许梯度、"
        "不允许试错、不允许联网；写完直接评测，评测前它没有玩过一局。\n\n"
        "【游戏】10x10 网格，底部有挡板，球在网格中运动反弹；玩家用挡板接球、"
        "把球弹回去打掉上方砖块得分，球落到最下面失一命。\n"
        "每帧观测是 10x10x4 张量，通道依次为：玩家(挡板)、砖块、奖励、投射物(球)。\n"
        "按通道优先、再行、再列拉平成 400 维输入。\n"
        "6 个动作：0=不动、1=左移、2=右移、3=上、4=下、5=开火。\n\n"
        "【网络】400 -> 32 -> 32 -> 6，隐藏层 tanh，输出 6 个 logit，评测时按 softmax 采样。\n"
        "  h1_j = tanh( sum_i w1[j][i]*x_i + b1[j] ), j=1..32\n"
        "  h2_j = tanh( sum_i w2[j][i]*h1_i + b2[j] ), j=1..32\n"
        "  o_k  = sum_j w3[k][j]*h2_j + b3[k], k=1..6\n\n"
    )


def ask_rows(r0, r1):
    """要 w1 的第 r0..r1 行（每行 400 个数）。"""
    n = (r1 - r0) * D_IN
    return (
        context_text() +
        "【这一批要什么】\n"
        "这个网络的输入层权重 w1 有 32 行、每行 400 个数（对应 400 维输入的权重）。\n"
        "现在只要其中第 %d 到第 %d 行，共 %d 行、%d 个数。\n"
        "每一行是一个「感受野」：它在输入某一片区域取正、另一片取负，"
        "从而对某种局面（例如球位于挡板左侧、球接近底部）做出响应。\n"
        "**不要用 0 填充凑数**，也不要让所有值同号——同号意味着这个单元对任何局面都给出同一反应，"
        "等于没用。\n\n"
        "【输出】只输出一个 JSON 数组的数组，共 %d 行，每行恰好 400 个数：\n"
        "[[400 个数], [400 个数], [400 个数], [400 个数]]\n"
        "不要解释、不要省略号。"
        % (r0 + 1, r1, r1 - r0, n, r1 - r0)
    )


def ask_tail():
    return (
        context_text() +
        "【这一批要什么】\n"
        "只要三样：\n"
        "  b1：第一隐藏层 32 个偏置\n"
        "  w3：输出层权重，6 行 x 32 列 = 192 个数\n"
        "  b3：输出层 6 个偏置\n"
        "合计 230 个数。\n"
        "注意：b3 的 6 个值不要全部相同，否则六个动作的 logit 就没有差别，等于随机；"
        "w3 也要让不同动作得到不同加权。\n\n"
        "【输出】只输出一个 JSON 对象：\n"
        "{\"b1\": [32 个数], \"w3\": [[32 个数], 共 6 行], \"b3\": [6 个数]}\n"
        "不要解释、不要省略号。"
    )


def call(prompt, tag):
    import s3_main as M
    key = M.read_key("DEEPSEEK_API_KEY")
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 8192, "temperature": 0.0, "stream": False,
            "thinking": {"type": "disabled"}}
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    t0 = time.time()
    txt = fr = err = ""
    try:
        req = urllib.request.Request(
            URL, data=raw, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + key, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=300,
                                    context=ssl.create_default_context()) as r:
            p = json.loads(r.read().decode("utf-8"))
        ch = (p.get("choices") or [{}])[0]
        txt = ((ch.get("message") or {}).get("content") or "")
        fr = ch.get("finish_reason") or ""
    except Exception as exc:                                    # noqa: BLE001
        err = "%s: %s" % (type(exc).__name__, str(exc)[:120])
    log("  %-10s %6.1fs finish=%-7s 正文=%6d字 %s"
        % (tag, time.time() - t0, fr or "ERR", len(txt), err[:50]))
    return txt


def nums_from(txt, n):
    v = [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt or "")]
    return v[:n] if len(v) >= n else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log("\n" + "=" * 78)
    log("B 方案：分批生成 400-%d-%d-6（%d 个参数）" % (H1, H2, D_IN * H1 + H1 + H1 * H2 + H2 + H2 * D_OUT + D_OUT))
    log("=" * 78)

    w1 = np.zeros((H1, D_IN))
    got_rows = 0
    for r0 in range(0, H1, ROWS_PER_BATCH):
        r1 = min(r0 + ROWS_PER_BATCH, H1)
        txt = call(ask_rows(r0, r1), "w1_%02d-%02d" % (r0 + 1, r1))
        v = nums_from(txt, (r1 - r0) * D_IN)
        if v is None:
            log("    该批失败，留 0")
            continue
        w1[r0:r1] = np.array(v).reshape(r1 - r0, D_IN)
        got_rows += r1 - r0
        log("    已收 %d/%d 行；本批非零 %d/%d，同号率 %.2f"
            % (got_rows, H1, int((np.abs(w1[r0:r1]) > 1e-9).sum()), (r1 - r0) * D_IN,
               float((w1[r0:r1] > 0).mean())))

    txt = call(ask_tail(), "tail")
    b1 = np.zeros(H1)
    w2 = np.zeros((H2, H1))
    b2 = np.zeros(H2)
    w3 = np.zeros((D_OUT, H2))
    b3 = np.zeros(D_OUT)
    m = re.search(r"\{.*\}", txt or "", re.S)
    tail_ok = False
    if m:
        try:
            o = json.loads(m.group(0))
            b1 = np.array(o["b1"], dtype=float)
            w3 = np.array(o["w3"], dtype=float)
            b3 = np.array(o["b3"], dtype=float)
            if b1.shape == (H1,) and w3.shape == (D_OUT, H2) and b3.shape == (D_OUT,):
                tail_ok = True
        except Exception:                                       # noqa: BLE001
            pass
    if not tail_ok:
        v = nums_from(txt, H1 + D_OUT * H2 + D_OUT)
        if v:
            b1 = np.array(v[:H1])
            w3 = np.array(v[H1:H1 + D_OUT * H2]).reshape(D_OUT, H2)
            b3 = np.array(v[H1 + D_OUT * H2:H1 + D_OUT * H2 + D_OUT])
            tail_ok = True
    log("  尾部（b1/w3/b3）解析%s" % ("成功" if tail_ok else "失败"))

    # 第二隐藏层没有在本方案里生成（预算所限），置为恒等直通：
    # 用 32->32 的单位矩阵把 h1 原样传下去，这样评估的是「第一层 + 输出层」的实际作用。
    w2 = np.eye(H2)
    b2 = np.zeros(H2)

    p = OUT / "b_full.npz"
    np.savez(p, w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3)
    log("\n已保存 %s" % p.name)
    log("  w1 非零 %d/%d，正数占比 %.2f" % (int((np.abs(w1) > 1e-9).sum()), w1.size, float((w1 > 0).mean())))
    log("  b1 唯一值 %d 个；b3 唯一值 %d 个" % (len(np.unique(np.round(b1, 6))), len(np.unique(np.round(b3, 6)))))
    log("  注意：第二隐藏层用单位矩阵直通（预算所限，未生成），评估的是第一层+输出层")


if __name__ == "__main__":
    main()
