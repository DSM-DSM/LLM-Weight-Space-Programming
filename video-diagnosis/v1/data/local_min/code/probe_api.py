#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本机直连 https://api.deepseek.com 的连通性探针（只打印状态，不打印密钥）。

用途：确认「本机有外网、不需要隧道」这一前提，并确认工单指定的模型名
`deepseek-flash` 是否可被服务端接受（若不可用，退回到 deepseek-v4.1-flash）。
"""
from __future__ import annotations

import json
import re
import ssl
import urllib.error
import urllib.request
from pathlib import Path

CRED = Path(r"C:\Users\YJY\.dsh\.credentials.yaml")
URL = "https://api.deepseek.com/v1/chat/completions"


def load_key() -> str:
    """从 refs.DEEPSEEK_API_KEY 读取；只返回字符串，不打印、不落盘。"""
    for line in CRED.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("DEEPSEEK_API_KEY:"):
            return stripped.split(":", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("credentials 中缺少 refs.DEEPSEEK_API_KEY")


def redact(text: str, key: str) -> str:
    text = text.replace(key, "[REDACTED]") if key else text
    return re.sub(r"sk-[A-Za-z0-9]{8,}", "[REDACTED]", text)


def probe(model: str, key: str) -> dict:
    body = json.dumps({"model": model,
                       "messages": [{"role": "user", "content": "只回复两个字：连通"}],
                       "max_tokens": 16, "stream": False}).encode("utf-8")
    request = urllib.request.Request(
        URL, data=body, method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + key,
                 "Accept": "application/json"})
    context = ssl.create_default_context()
    try:
        with urllib.request.urlopen(request, timeout=120, context=context) as response:
            payload = json.loads(response.read().decode("utf-8"))
            text = ((payload.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            return {"model_requested": model, "http_status": response.status, "ok": True,
                    "api_model": payload.get("model"), "reply": text[:40],
                    "tokens_in": (payload.get("usage") or {}).get("prompt_tokens"),
                    "tokens_out": (payload.get("usage") or {}).get("completion_tokens")}
    except urllib.error.HTTPError as exc:  # 4xx/5xx 也如实记录
        detail = redact(exc.read().decode("utf-8", "replace")[:300], key)
        return {"model_requested": model, "http_status": exc.code, "ok": False, "error": detail}
    except Exception as exc:  # noqa: BLE001
        return {"model_requested": model, "http_status": 0, "ok": False,
                "error": redact("%s: %s" % (type(exc).__name__, exc), key)}


def main() -> None:
    key = load_key()
    results = [probe(model, key) for model in ("deepseek-flash", "deepseek-v4.1-flash")]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if key in json.dumps(results, ensure_ascii=False):
        raise RuntimeError("探针输出包含密钥，拒绝落盘")


if __name__ == "__main__":
    main()
