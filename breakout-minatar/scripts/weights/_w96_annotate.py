#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给若干 ROUND 段补一条「机制备注」：用当轮与前一轮的原始读数把机制说清楚。

只做两件事：算数字、往对应段落插一行；不改任何已写入的读数。
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "w96_forward_log.md"
DATA = ROOT / "w96_round_data"


def rd(k):
    return json.loads((DATA / ("w96_round%d_forward.json" % k)).read_text(encoding="utf-8"))


def softmax_p(best, rest):
    e = [math.exp(x) for x in [best] + rest]
    return e[0] / sum(e)


def note_for(k):
    """返回 (round, 备注文字) 或 None。"""
    try:
        d = rd(k)
    except FileNotFoundError:
        return None
    cc = d["params"]["C_out"]
    if k == 12:
        return ("距挡板 1 列时读数是 2·C_out = 16 个度量单位，而死区半宽 dz·C_out = 2.5·8 = 20 > 16，"
                "于是「差 1 列」也判不动——一局里几乎所有回合都在最后 1 列上死掉，"
                "这一轮 200 局均值只剩 %.2f，是「死区必须小于 1 列」的直接反证。" % d["score_mean"])
    if k == 13:
        return ("dz = 2.0 时死区半宽恰好等于「差 1 列」的读数 16，a3 与 a0 打平；"
                "argmax 打平取索引小的 a0（不动），所以差 1 列仍然判不动，读数 %.2f。"
                "这说明死区必须严格小于 1 列，边界值不能取。" % d["score_mean"])
    if k == 19:
        return ("阈值整体右移半列后，下降族和式 Σ = 2L − 10 的恒等式被破坏成 2(L − 0.5) − 10，"
                "落点估计整体少半列，读数在「落点 = 挡板」处不再归零而是 −1 个度量单位，"
                "正好落在死区里反复判不动，读数 %.2f。半列平移就是精确性的全部来源。" % d["score_mean"])
    if k == 29:
        return ("K_c 把「同族阈值和式之差」放大成指示；K_c = 10 时阈值附近的软区间（±0.5 个和式单位）"
                "被放大成 ±5，再乘 K_off = 150 的门控裕度只剩下 100/150 的余量，"
                "inactive 族开始漏指示，读数掉到 %.2f。第二层的斜率有窗口：太小指示不硬，太大把软误差放大。"
                % d["score_mean"])
    if k == 31:
        p8 = softmax_p(4.0, [0.0, -28.0, -12.0, -12.0, -12.0])
        p4 = softmax_p(2.0, [0.0, -14.0, -12.0, -12.0, -12.0])
        return ("C_out 不是纯尺度：动作是从 softmax(logits) 采的，logit 幅度减半等于把温度加倍。"
                "差 1 列时最优动作的概率从 %.3f（C_out=8）掉到 %.3f（C_out=4），"
                "每帧多出来的采样噪声让挡板在关键 1 列上走错，读数 %.2f。"
                % (p8, p4, d["score_mean"]))
    if k == 32:
        return ("反向验证：C_out = 16 把温度降一半，差 1 列时最优动作概率 ~%.4f（比 C_out=8 更尖）；"
                "读数 %.2f，与 C_out=8 不可分，说明 8 已经在「够尖」的一侧。"
                % (softmax_p(8.0, [0.0, -44.0, -12.0, -12.0, -12.0]), d["score_mean"]))
    if k == 9:
        return ("斜率取 3 倍后上升相每 2 列多给 1 个度量单位的估计偏差，挡板在上升相冲过落点 1 列，"
                "读数 %.2f（比同配置的 280~300 掉出噪声带）。" % d["score_mean"])
    if k == 26:
        nxt = rd(27) if (DATA / "w96_round27_forward.json").exists() else None
        extra = ("下一轮把 K_e 恢复到 4 之后读数是 %.2f——两轮差 %.2f，"
                 "比同一配置重跑的散布还小，所以这一轮的 +%.0f 只能算噪声，不能算「K_e=6 更优」。"
                 % (nxt["score_mean"], nxt["score_mean"] - d["score_mean"],
                    d["score_mean"] - 292.0) if nxt else "")
        return ("挡板累积单元 Σ_j = 2p − 9 的斜率从 4 提到 6，列内更陡；本轮 %.2f。%s"
                % (d["score_mean"], extra))
    if k in (2, 4, 6):
        r1 = rd(1) if (DATA / "w96_round1_forward.json").exists() else None
        base = r1["extra"]["catch_action_dist"][0] if r1 else float("nan")
        return ("把结构整块关掉后：接球帧（行差 0 且球行 8）里判不动的比例 %.3f（完整配置是 %.3f），"
                "上升相不动占比 %.3f（完整配置 %.3f）；掉球前 8 帧挡板只走了 %.2f 列。"
                "这正是 w6d 留下的那个瓶颈在读数上的样子。"
                % (d["extra"]["catch_action_dist"][0], base,
                   d["extra"]["asc_stay"]["stay_share"],
                   r1["extra"]["asc_stay"]["stay_share"] if r1 else float("nan"),
                   d["extra"]["drop_tail_last8_paddle_travel_mean"] or 0))
    return None


def main():
    txt = LOG.read_text(encoding="utf-8")
    pat = re.compile(r"(### ROUND (\d+)\n)(.*?)(?=\n### ROUND |\Z)", re.S)
    inserted = []
    def repl(m):
        head, k, body = m.group(1), int(m.group(2)), m.group(3)
        n = note_for(k)
        if not n or "**机制备注**" in body:
            return m.group(0)
        inserted.append(k)
        # 插在「- **separable**」之后、空行之前
        anchor = re.search(r"- \*\*separable\*\*：.*\n", body)
        if not anchor:
            return m.group(0)
        pos = anchor.end()
        newbody = body[:pos] + "- **机制备注**：%s\n" % n + body[pos:]
        return head + newbody
    out = pat.sub(repl, txt)
    LOG.write_text(out, encoding="utf-8")
    print("已插入机制备注的轮次：%s" % sorted(inserted))


if __name__ == "__main__":
    main()
