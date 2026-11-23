#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段十三：MinAtar Breakout 上让 LLM 从零写权重（A 方案：单隐层小网络）。

约束来源
--------
实测 deepseek-flash 的输出换算比约为「1,000 个数字 = 5,000 tokens」，
max_tokens=8192 时最多约 1,639 个数。博客的 600-32-32-6（20,486 个）
需要约 100,000 tokens 输出，当前模型做不到。
因此这里把网络压到能一次吐完的规模：

  400 -> 4 -> 6，tanh 隐藏层，输出为 6 个动作 logit
  参数量 = 400*4 + 4 + 4*6 + 6 = 1,634

输入是 MinAtar Breakout 的 state（10x10x4，4 个通道），拉平成 400 维；
动作 6 个（noop, left, right, up, down, fire）。

本脚本只负责「生成权重 → 写成 npz/json」，评估在 new-5090 上进行。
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
D_IN = 400
D_H = 2
D_OUT = 6
N_PAR = D_IN * D_H + D_H + D_H * D_OUT + D_OUT   # 818
REPS = 2
LOG = ROOT / "run_s7_breakout_a2.log"
OUT = ROOT / "breakout_weights"


def log(msg):
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")
    print(msg, flush=True)


def build_prompt():
    chans = (
        "通道 0：玩家（挡板）位置\n"
        "通道 1：砖块（危险）\n"
        "通道 2：奖励\n"
        "通道 3：投射物（球）的位置\n"
    )
    p = "【任务】\n"
    p += (
        "你要为一个强化学习网络手写全部权重，使它能够玩 MinAtar 的 Breakout。\n"
        "不允许训练、不允许梯度、不允许试错、不允许联网；写完就评测，评测前它没有玩过一局。\n\n"
    )
    p += "【游戏规则】\n"
    p += (
        "10x10 的网格。底部有一块挡板（玩家），球在网格中运动并会反弹。"
        "玩家要用挡板接住球，把球弹回去打掉上方的砖块，打掉砖块得分。"
        "球落到最下面没被接住就失去一条命。\n"
        "每帧观测是一个 10x10x4 的张量，4 个通道分别是：\n"
    ) + chans
    p += (
        "\n把 10x10x4 按通道优先、再按行、再按列的顺序拉平，得到 400 维输入向量。\n\n"
    )
    p += "【动作】\n"
    p += (
        "共 6 个离散动作，编号 0-5：0=不动、1=左移挡板、2=右移挡板、3=向上（发射）、"
        "4=向下、5=开火/特殊。\n"
        "网络输出 6 个实数 logit，评测时按 softmax 采样动作（不是取 argmax）。\n\n"
    )
    p += "【网络架构】\n"
    p += (
        "单隐层全连接：400 -> %d -> 6，隐藏层用 tanh，输出层不加激活。\n"
        "  h_j = tanh( sum_i w1[j][i]*x_i + b1[j] ),  j = 1..%d\n"
        "  o_k = sum_j w2[k][j]*h_j + b2[k],           k = 1..6\n"
        % (D_H, D_H)
    )
    p += (
        "要你填的参数共 %d 个：w1 为 %d 行 x 400 列 = %d 个，b1 为 %d 个，"
        "w2 为 6 行 x %d 列 = %d 个，b2 为 6 个。\n\n"
        % (N_PAR, D_H, D_IN * D_H, D_H, D_H, D_H * D_OUT)
    )
    p += "【怎么想这个网络】\n"
    p += (
        "建议先想清楚你要它实现的目标程序，再把程序翻译成权重。例如：\n"
        "  用一个隐单元判断球在挡板的左边还是右边，另一个隐单元判断球的高度是否接近底部，"
        "输出层据此把「右移」「左移」「开火」的 logit 抬高。\n"
        "这些只是思路示例，具体怎么实现由你决定；但权重要真正实现一整套可运行的控制逻辑，"
        "而不是随便给数。\n\n"
    )
    p += "【输出格式】\n"
    p += (
        "只输出一行 JSON，不要解释、不要省略号、不要注释：\n"
        "{\"w1\": [[400 个数], 共 %d 行], \"b1\": [%d 个数], "
        "\"w2\": [[%d 个数], 共 6 行], \"b2\": [6 个数]}\n"
        "数值请写成小数（例如 0.05、-1.2），不要用科学计数法。\n\n"
        % (D_H, D_H, D_H)
    )
    p += "【硬性要求，违反即判无效】\n"
    p += (
        "第一，全体 %d 个权重里，非零值必须占绝大多数（至少九成）。"
        "**绝对不许用 0 去填充数组凑长度**——填 0 等于该连接不参与计算，"
        "如果大面积是 0，这个网络就退化成随机策略，评测得分会等于随机水平。\n"
        "第二，隐藏层的每一行都必须是一组有意义的「感受野」："
        "它应该在输入的某一片区域上取正、另一片区域上取负，从而对某种局面做出响应。\n"
        "第三，输出层要按照你设计的行为逻辑给不同动作分配不同的 logit 差异，"
        "不要六个动作给一样的值（一样就等于随机）。\n"
        % N_PAR
    )
    return p


def call(prompt, item):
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
    log("  %-8s %6.1fs finish=%-7s 正文=%6d字 %s"
        % (item, time.time() - t0, fr or "ERR", len(txt), err[:60]))
    return txt, fr


def parse(txt):
    """按 JSON 解析；失败则退回抓数（要求恰好 1634 个）。"""
    m = re.search(r"\{.*\}", txt or "", re.S)
    if m:
        try:
            o = json.loads(m.group(0))
            w1 = np.array(o["w1"], dtype=float)
            b1 = np.array(o["b1"], dtype=float)
            w2 = np.array(o["w2"], dtype=float)
            b2 = np.array(o["b2"], dtype=float)
            if w1.shape == (D_H, D_IN) and w2.shape == (D_OUT, D_H):
                return w1, b1, w2, b2, "json"
        except Exception:                                       # noqa: BLE001
            pass
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt or "")]
    if len(nums) >= N_PAR:
        nums = nums[:N_PAR]
        i = 0
        w1 = np.array(nums[i:i + D_IN * D_H]).reshape(D_H, D_IN); i += D_IN * D_H
        b1 = np.array(nums[i:i + D_H]); i += D_H
        w2 = np.array(nums[i:i + D_H * D_OUT]).reshape(D_OUT, D_H); i += D_H * D_OUT
        b2 = np.array(nums[i:i + D_OUT])
        return w1, b1, w2, b2, "regex"
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log("\n" + "=" * 76)
    log("MinAtar Breakout A 方案：400-%d-6，%d 个参数" % (D_H, N_PAR))
    log("=" * 76)
    prompt = build_prompt()
    log("提示词 %d 字符；目标 %d 个数" % (len(prompt), N_PAR))

    ok = 0
    for r in range(REPS):
        txt, fr = call(prompt, "rep%d" % r)
        res = parse(txt)
        if res is None:
            log("    解析失败（finish=%s，正文 %d 字）" % (fr, len(txt)))
            continue
        w1, b1, w2, b2, how = res
        p = OUT / ("a_k%d_rep%d.npz" % (D_H, r))
        np.savez(p, w1=w1, b1=b1, w2=w2, b2=b2)
        log("    解析成功(%s) → %s" % (how, p.name))
        log("      w1 范围 [%.3f, %.3f]，非零 %d/%d；b1=%s；b2=%s"
            % (w1.min(), w1.max(), int((np.abs(w1) > 1e-9).sum()), w1.size,
               np.round(b1, 2).tolist(), np.round(b2, 2).tolist()))
        ok += 1
    log("\n成功生成 %d/%d 份权重，存于 %s" % (ok, REPS, OUT))


if __name__ == "__main__":
    main()
