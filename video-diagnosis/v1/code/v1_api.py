#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V1 双 LLM 诊断：只发送架构与权重统计，原文保存每次响应。"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import socket
import ssl
import time
from pathlib import Path

from v1_core import DEFECTS, MODELS, architecture_description, log, write_csv, write_json

API_HOST = "<内网域名>"
ENV_FILE = Path("/data2/work/docshift/.env.internal")
TUNNEL = "127.0.0.1:18444"
API_COLS = ["timestamp", "tag", "model", "protocol", "http_status", "attempt", "tokens_in",
            "tokens_out", "latency_s", "reasoning_chars", "finish_reason", "route", "error"]


def load_key() -> str:
    """只从 chmod 600 配置读取密钥，不打印、不写入任何产物。"""
    config = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            config[key.strip()] = value.strip().strip('"').strip("'")
    key = config.get("INTERNAL_API_KEY", "")
    if not key:
        raise RuntimeError("缺少 INTERNAL_API_KEY")
    return key


def redact(text: object, key: str = "") -> str:
    value = str(text)
    if key:
        value = value.replace(key, "[REDACTED]")
    return re.sub(r"sk-[A-Za-z0-9]{8,}", "[REDACTED]", value)


def dechunk(payload: bytes) -> tuple[bytes, bool]:
    output = b""
    buffer = payload
    while True:
        index = buffer.find(b"\r\n")
        if index < 0:
            return payload, False
        try:
            size = int(buffer[:index].split(b";")[0].strip(), 16)
        except ValueError:
            return payload, False
        if size == 0:
            return output, True
        if len(buffer) < index + 2 + size + 2:
            return payload, False
        output += buffer[index + 2:index + 2 + size]
        buffer = buffer[index + 2 + size:]


def tls_post(path: str, body: bytes, key: str, timeout: int = 900) -> tuple[int, bytes]:
    """经既有反隧道发送 HTTP/1.1；SNI、Host 和证书校验仍指向真实域名。"""
    host, port = TUNNEL.rsplit(":", 1)
    context = ssl.create_default_context()
    raw = socket.create_connection((host, int(port)), timeout=30)
    sock = context.wrap_socket(raw, server_hostname=API_HOST)
    sock.settimeout(timeout)
    try:
        request = (
            "POST %s HTTP/1.1\r\nHost: %s\r\nAuthorization: Bearer %s\r\n"
            "Content-Type: application/json\r\nAccept: application/json\r\n"
            "Content-Length: %d\r\nConnection: close\r\n\r\n" %
            (path, API_HOST, key, len(body))
        ).encode("utf-8") + body
        sock.sendall(request)
        buffer = b""
        while b"\r\n\r\n" not in buffer:
            chunk = sock.recv(65536)
            if not chunk:
                raise RuntimeError("响应头未读完连接即关闭")
            buffer += chunk
        head, _, payload = buffer.partition(b"\r\n\r\n")
        lower = head.lower()
        if b"chunked" in lower:
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                payload += chunk
            payload, done = dechunk(payload)
            if not done:
                raise RuntimeError("chunked 响应未正常结束")
        else:
            match = re.search(rb"content-length:\s*(\d+)", lower)
            if match:
                wanted = int(match.group(1))
                while len(payload) < wanted:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    payload += chunk
                payload = payload[:wanted]
            else:
                while True:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    payload += chunk
        status = int(head.split(b"\r\n")[0].split()[1])
        return status, payload
    finally:
        sock.close()


def build_prompt(current: dict, original: dict) -> str:
    """不包含缺陷名、目标层、验证集或图像；current/original 仅为统计。"""
    instructions = """You are diagnosing a known-good trained sprite video model after ONE unknown weight-space corruption.
Use ONLY the architecture and the paired current/original weight statistics below. Do not request or use training/validation images.
Identify the corruption type and its location. Compare every layer before deciding. The candidates are:
- lowrank: a Conv2d weight was truncated by SVD (look especially at numerical rank/effective rank and lost spectral energy; top-3 values alone can remain unchanged).
- prune: a Conv2d weight had exactly its small-magnitude entries set to zero (zero_fraction is decisive).
- gn_scale: GroupNorm gains were uniformly rescaled (compare all six GN weight tensors).
Return EXACTLY one JSON object, with no Markdown fence and no extra text, using this schema:
{"defect_type":"lowrank|prune|gn_scale|unknown","layer":"mid.0|enc2.0|all_gn|unknown","severity":"mild|moderate|severe","rationale":"at most 100 Chinese characters","suggested_fix":"one sentence naming the parameters and a weight-only repair","confidence":0.0}
For layer, mid.0 and enc2.0 refer to Conv2d modules; all_gn means every GroupNorm gain. If the evidence is insufficient, use unknown rather than guessing.
The repair must not use training, gradients, validation data, or original weight tensors. For lowrank suggest data-free spectral restoration; for prune suggest data-free matrix completion; for gn_scale suggest restoring gains from the original gain statistics.
ARCHITECTURE:
""" + json.dumps(architecture_description(), ensure_ascii=False, indent=2)
    instructions += "\nCURRENT_WEIGHT_STATISTICS:\n" + json.dumps(current, ensure_ascii=False, indent=2)
    instructions += "\nORIGINAL_WEIGHT_STATISTICS:\n" + json.dumps(original, ensure_ascii=False, indent=2)
    instructions += "\nReturn the JSON object now."
    return instructions


def extract_diagnosis(raw_text: str) -> dict:
    """解析便利字段；raw_text 本身永不修改。解析失败按 unknown 记录。"""
    candidate = raw_text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate)
        candidate = re.sub(r"\s*```$", "", candidate)
    try:
        obj = json.loads(candidate)
    except Exception:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start < 0 or end <= start:
            return {"defect_type": "unknown", "layer": "unknown", "severity": "moderate",
                    "rationale": "响应不是可解析 JSON", "suggested_fix": "不修改权重",
                    "confidence": 0.0, "parse_error": True}
        try:
            obj = json.loads(candidate[start:end + 1])
        except Exception:
            return {"defect_type": "unknown", "layer": "unknown", "severity": "moderate",
                    "rationale": "响应不是可解析 JSON", "suggested_fix": "不修改权重",
                    "confidence": 0.0, "parse_error": True}
    required = ("defect_type", "layer", "severity", "rationale", "suggested_fix", "confidence")
    if not isinstance(obj, dict) or any(key not in obj for key in required):
        return {"defect_type": "unknown", "layer": "unknown", "severity": "moderate",
                "rationale": "响应缺少规定字段", "suggested_fix": "不修改权重",
                "confidence": 0.0, "parse_error": True, "received": obj}
    if obj["defect_type"] not in ("lowrank", "prune", "gn_scale", "unknown"):
        obj["defect_type"] = "unknown"
    if obj["layer"] not in ("mid.0", "enc2.0", "all_gn", "unknown"):
        obj["layer"] = "unknown"
    try:
        obj["confidence"] = float(obj["confidence"])
    except Exception:
        obj["confidence"] = 0.0
    return obj


def parse_response(model: str, response: dict) -> tuple[str, dict]:
    """同时保留文本、token 用量、推理字符数和结束原因。"""
    if model == "kimi-k3.1-pro":
        texts, reasoning = [], []
        for item in response.get("output") or []:
            if item.get("type") == "message":
                for content in item.get("content") or []:
                    if content.get("type") in ("output_text", "text"):
                        texts.append(content.get("text") or "")
            elif item.get("type") == "reasoning":
                for key in ("summary", "content"):
                    for part in item.get(key) or []:
                        if isinstance(part, dict):
                            reasoning.append(part.get("text") or part.get("summary_text") or "")
        text = "".join(texts) or response.get("output_text") or ""
        usage_raw = response.get("usage") or {}
        finish = response.get("status") or "unknown"
        if response.get("incomplete_details"):
            finish += ":" + str(response["incomplete_details"].get("reason") or "incomplete")
        return text, {"tokens_in": usage_raw.get("input_tokens") or 0,
                      "tokens_out": usage_raw.get("output_tokens") or 0,
                      "reasoning_chars": len("".join(reasoning)), "finish_reason": finish,
                      "api_model": response.get("model")}
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = message.get("content") or ""
    usage_raw = response.get("usage") or {}
    return text, {"tokens_in": usage_raw.get("prompt_tokens") or 0,
                  "tokens_out": usage_raw.get("completion_tokens") or 0,
                  "reasoning_chars": len(message.get("reasoning_content") or ""),
                  "finish_reason": choice.get("finish_reason") or "unknown",
                  "api_model": response.get("model")}


def request_body(model: str, prompt: str) -> tuple[str, dict]:
    messages = [{"role": "user", "content": prompt}]
    if model == "kimi-k3.1-pro":
        return "/v1/responses", {"model": model, "input": messages, "temperature": 1,
                                  "reasoning": {"effort": "max"}, "max_output_tokens": 8192,
                                  "stream": False}
    return "/v1/chat/completions", {"model": model, "messages": messages, "temperature": 0.3,
                                     "max_tokens": 4096, "stream": False}


def append_api_row(path: Path, row: dict) -> None:
    exists = path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=API_COLS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def call_api(model: str, prompt: str, tag: str, key: str, api_csv: Path) -> tuple[str, dict, dict, dict]:
    """429/5xx 与网络异常最多三次；每次 HTTP 结果均记账且隐藏密钥。"""
    path, body_obj = request_body(model, prompt)
    body = json.dumps(body_obj, ensure_ascii=False).encode("utf-8")
    protocol = "responses" if model == "kimi-k3.1-pro" else "chat_completions"
    last_error = ""
    for attempt in range(3):
        started = time.time()
        status = 0
        try:
            status, payload = tls_post(path, body, key)
            latency = time.time() - started
            if status == 200:
                response = json.loads(payload.decode("utf-8"))
                text, meta = parse_response(model, response)
                if key in text or key in payload.decode("utf-8", "replace"):
                    raise RuntimeError("响应意外包含密钥，拒绝落盘")
                row = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tag": tag,
                       "model": model, "protocol": protocol, "http_status": status, "attempt": attempt,
                       "latency_s": "%.3f" % latency, "route": "relay_tunnel", "error": "", **meta}
                append_api_row(api_csv, row)
                log("api_call " + json.dumps(row, ensure_ascii=False))
                return text, response, meta, body_obj
            detail = payload[:500].decode("utf-8", "replace")
            last_error = "HTTP %s %s" % (status, detail)
        except Exception as exc:  # noqa: BLE001
            latency = time.time() - started
            last_error = "%s: %s" % (type(exc).__name__, str(exc))
        row = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tag": tag, "model": model,
               "protocol": protocol, "http_status": status, "attempt": attempt, "tokens_in": 0,
               "tokens_out": 0, "latency_s": "%.3f" % latency, "reasoning_chars": 0,
               "finish_reason": "error", "route": "relay_tunnel", "error": redact(last_error, key)}
        append_api_row(api_csv, row)
        log("api_call " + json.dumps(row, ensure_ascii=False))
        if status and status not in (429, 500, 502, 503, 504):
            break
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(redact(last_error, key))


def run_diagnoses(root: Path, current_stats: dict, original_stats: dict) -> list[dict]:
    """六种组合各调用一次；成功原始记录存在时断点复用，不重复扣 API。"""
    key = load_key()
    call_dir = root / "llm_calls"
    prompt_dir = root / "prompts"
    call_dir.mkdir(parents=True, exist_ok=True)
    prompt_dir.mkdir(parents=True, exist_ok=True)
    api_csv = root / "api_calls.csv"
    envelopes = []
    for defect in DEFECTS:
        prompt = build_prompt(current_stats[defect], original_stats)
        prompt_path = prompt_dir / f"{defect}.txt"
        prompt_path.write_text(prompt, encoding="utf-8")
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        log("prompt_ready defect=%s chars=%d sha256=%s ground_truth_in_prompt=%s" %
            (defect, len(prompt), prompt_hash, "CURRENT" in prompt and "ORIGINAL" in prompt))
        for model in MODELS:
            tag = f"{defect}__{model}"
            raw_path = call_dir / f"{tag}.json"
            if raw_path.exists():
                record = json.loads(raw_path.read_text(encoding="utf-8"))
                if record.get("status") == "ok" and record.get("prompt_sha256") == prompt_hash:
                    log("api_call cache_reuse tag=%s model=%s raw_text_chars=%d" %
                        (tag, model, len(record.get("raw_text", ""))))
                else:
                    record = None
            else:
                record = None
            if record is None:
                log("api_start tag=%s model=%s protocol=%s route=relay_tunnel" %
                    (tag, model, "responses" if model == MODELS[0] else "chat_completions"))
                try:
                    text, response, meta, body_obj = call_api(model, prompt, tag, key, api_csv)
                    record = {"tag": tag, "model": model, "defect_ground_truth": defect,
                              "prompt_sha256": prompt_hash, "status": "ok", "raw_text": text,
                              "response": response, "api": meta, "request_body": body_obj}
                    record["diagnosis"] = extract_diagnosis(text)
                except Exception as exc:  # noqa: BLE001
                    # 失败也占据一次正式诊断，不伪造响应，不用另一模型顶替。
                    record = {"tag": tag, "model": model, "defect_ground_truth": defect,
                              "prompt_sha256": prompt_hash, "status": "api_error", "raw_text": "",
                              "error": redact(str(exc), key), "diagnosis": extract_diagnosis("")}
                write_json(raw_path, record)
            envelope = {key_: value for key_, value in record.items() if key_ not in ("response", "request_body")}
            envelopes.append(envelope)
            log("diagnosis_raw tag=%s raw_text=%s" % (tag, json.dumps(record.get("raw_text", ""), ensure_ascii=False)))
            log("diagnosis_parsed tag=%s value=%s" %
                (tag, json.dumps(record["diagnosis"], ensure_ascii=False)))
    jsonl = root / "llm_diagnoses.jsonl"
    with jsonl.open("w", encoding="utf-8", newline="\n") as handle:
        for envelope in envelopes:
            handle.write(json.dumps(envelope, ensure_ascii=False) + "\n")
    return envelopes
