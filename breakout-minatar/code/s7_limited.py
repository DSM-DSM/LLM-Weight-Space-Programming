#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测 deepseek-flash 单次能稳定输出多少个数字。

背景：博客 Astra 一次性写出 20,486 个权重（600-32-32-6）。
我的环境是 MinAtar Breakout 的 4 通道版：400-32-32-6 = 14,086 个。
在搭完整流程前，必须先确认这个规模能不能一次吐出来——此前 205 个数就已挂死。
"""
from __future__ import annotations

import json
import re
import ssl
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen")
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s3_obstacle") / "code"))

URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"
LOG = ROOT / "run_s7_limited.log"


def log(msg):
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")
    print(msg, flush=True)


def call(n, maxtok, timeout=240):
    import s3_main as M
    key = M.read_key("DEEPSEEK_API_KEY")
    prompt = (
        "请输出一个包含 %d 个浮点数的 JSON 数组，数值全部为 0.01。\n"
        "格式：[0.01, 0.01, ...]，恰好 %d 个，不要省略号，不要解释。" % (n, n)
    )
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": maxtok, "temperature": 0.0, "stream": False,
            "thinking": {"type": "disabled"}}
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    t0 = time.time()
    txt = fr = err = ""
    try:
        req = urllib.request.Request(
            URL, data=raw, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + key, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout,
                                    context=ssl.create_default_context()) as r:
            p = json.loads(r.read().decode("utf-8"))
        ch = (p.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        txt = msg.get("content") or ""
        fr = ch.get("finish_reason") or ""
    except Exception as exc:                                    # noqa: BLE001
        err = "%s: %s" % (type(exc).__name__, str(exc)[:120])
    el = time.time() - t0
    got = len(re.findall(r"-?\d+\.?\d*", txt))
    log("  n=%-6d maxtok=%-6d %6.1fs finish=%-7s 正文=%7d字 抓到=%6d/%d %s"
        % (n, maxtok, el, fr or "ERR", len(txt), got, n, err[:60]))
    return {"n": n, "maxtok": maxtok, "elapsed": round(el, 1), "finish": fr,
            "chars": len(txt), "numbers": got, "error": err}


def main():
    log("\n" + "=" * 78)
    log("deepseek-flash 单次输出上限探测")
    log("=" * 78)
    cases = [(200, 4096), (1000, 4096), (4000, 8192), (8000, 8192)]
    out = []
    for n, mt in cases:
        out.append(call(n, mt))
    # 若 8000 成功，再试第一层规模与全量
    if out[-1]["numbers"] >= out[-1]["n"] * 0.9:
        out.append(call(12832, 8192, timeout=300))
        out.append(call(14086, 8192, timeout=300))
    (ROOT / "s7_limited.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log("\n结论：最大成功规模 = %d 个数" %
        max([x["numbers"] for x in out if x["finish"] == "stop"] or [0]))


if __name__ == "__main__":
    main()
