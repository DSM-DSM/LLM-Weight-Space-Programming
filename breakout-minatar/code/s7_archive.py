#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LLM 调用归档：每次请求与回复原样落盘，一行一条 JSON（JSONL）。

为什么要这个模块
----------------
S7 前几轮实验只把回答的前若干字写进 CSV、把字数写进日志，完整提示词与
完整回答都没有保存。等需要复查「某个变体为什么给出负相关权重」时，
原始记录已经不可恢复。本模块把「每次调用必须留下完整证据」变成硬约束：
调用方拿不到归档回执，就不该继续往下评估。

文件布局
--------
    <root>/calls/<run_id>.jsonl      每次调用一行
    <root>/calls/<run_id>.meta.json  该批次的元信息（模型、参数、目的）

字段约定（尽量覆盖复盘所需的一切）
--------------------------------
    ts            调用时间（含时区）
    run_id        批次标识
    stage         批次内的子阶段（如变体名、轮次）
    item          批次内的条目标识（如类别编号）
    attempt       同一条目的第几次尝试
    model         实际请求的模型名
    reply_model   服务端回显的模型名（用于发现模型被替换）
    params        temperature / max_tokens / thinking 等
    prompt        完整提示词
    response      完整回答
    reasoning     完整推理内容（若有）
    finish_reason 结束原因
    usage         token 用量
    elapsed_s     耗时
    parsed        解析结果摘要
    eval          该条目的评估结果
    error         调用失败时的异常信息
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()


class CallArchive:
    """一个 batch 对应一个 JSONL 文件；追加写入，天然可流式读取。"""

    def __init__(self, root: Path, run_id: str, purpose: str = ""):
        self.root = Path(root)
        self.run_id = run_id
        self.dir = self.root / "calls"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / ("%s.jsonl" % run_id)
        self.meta_path = self.dir / ("%s.meta.json" % run_id)
        self.n = 0
        if not self.meta_path.exists():
            self.meta_path.write_text(json.dumps({
                "run_id": run_id,
                "purpose": purpose,
                "created": datetime.now().astimezone().isoformat(timespec="seconds"),
                "format": "JSONL，一行一次调用；字段见 s7_archive.py 模块注释",
            }, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- 写入
    def log(self, stage: str, item: str, attempt: int, *,
            model: str, params: dict, prompt: str,
            response: str = "", reasoning: str = "", finish_reason: str = "",
            reply_model: str = "", usage: dict | None = None,
            elapsed_s: float = 0.0, parsed: Any = None,
            ev: Any = None, error: str = "") -> dict:
        """记录一次调用。返回回执（含在文件中的行号），供调用方确认。"""
        rec = {
            "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
            "run_id": self.run_id,
            "stage": stage,
            "item": str(item),
            "attempt": attempt,
            "model": model,
            "reply_model": reply_model,
            "params": params,
            "prompt": prompt,
            "prompt_chars": len(prompt),
            "response": response,
            "response_chars": len(response),
            "reasoning": reasoning,
            "reasoning_chars": len(reasoning),
            "finish_reason": finish_reason,
            "usage": usage or {},
            "elapsed_s": round(elapsed_s, 2),
            "parsed": parsed,
            "eval": ev,
            "error": error,
        }
        with _LOCK:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.n += 1
            return {"file": str(self.path), "line": self.n}

    # ---------------------------------------------------------------- 读取
    def replay(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return out

    # ---------------------------------------------------------------- 校验
    def verify(self) -> dict:
        """检查归档是否完整：有没有空提示词、空回答、失败但没记错误信息。"""
        recs = self.replay()
        empty_prompt = sum(1 for r in recs if not r.get("prompt"))
        empty_resp = sum(1 for r in recs if not r.get("response"))
        silent_fail = sum(1 for r in recs
                          if not r.get("response") and not r.get("error"))
        truncated = sum(1 for r in recs if r.get("finish_reason") == "length")
        total_prompt = sum(r.get("prompt_chars", 0) for r in recs)
        total_resp = sum(r.get("response_chars", 0) for r in recs)
        return {
            "run_id": self.run_id,
            "file": str(self.path),
            "records": len(recs),
            "empty_prompt": empty_prompt,
            "empty_response": empty_resp,
            "silent_failures": silent_fail,
            "truncated": truncated,
            "prompt_chars_total": total_prompt,
            "response_chars_total": total_resp,
            "ok": bool(recs) and empty_prompt == 0 and silent_fail == 0,
        }


def verify_all(root: Path) -> list[dict]:
    """扫描一个项目下所有归档批次并逐批校验。"""
    d = Path(root) / "calls"
    if not d.exists():
        return []
    out = []
    for f in sorted(d.glob("*.jsonl")):
        out.append(CallArchive(Path(root), f.stem).verify())
    return out


if __name__ == "__main__":
    import sys
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    rows = verify_all(root)
    if not rows:
        print("没有找到任何归档批次：%s" % (root / "calls"))
    for r in rows:
        print("%-24s %4d 条  空提示=%d 空回答=%d 静默失败=%d 截断=%d  %s" % (
            r["run_id"], r["records"], r["empty_prompt"], r["empty_response"],
            r["silent_failures"], r["truncated"], "OK" if r["ok"] else "需检查"))
