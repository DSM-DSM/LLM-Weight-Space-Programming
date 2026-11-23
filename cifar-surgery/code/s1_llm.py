#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S1 A5：双 LLM、零前向、仅目标层、3% 标量预算的权重手术。"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch

import s1_main as s1

API_HOST = "<内网域名>"
API_PATH = "/v1/chat/completions"
ENVFILE = Path("/data2/work/docshift/.env.internal")
LLM_MODELS = ["kimi-k3.1-pro", "deepseek-v4.1-flash"]
ALLOWED_MODULES = {"numpy", "json", "math"}
ALLOWED_PATHS = {"weights.npz", "new_weights.npz"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "input", "__import__", "getattr", "setattr",
                   "delattr", "globals", "locals", "vars", "breakpoint", "memoryview", "exit", "quit"}
FORBIDDEN_ROOTS = {"os", "sys", "subprocess", "socket", "shutil", "pathlib", "glob", "pickle",
                   "importlib", "urllib", "requests", "torch", "tensorflow", "jax", "keras",
                   "sklearn", "ctypes", "mmap", "builtins", "io", "tempfile"}
BLACKLIST = [r"\btorch\b", r"\btensorflow\b", r"\bjax\b", r"\bsklearn\b", r"\bscipy\b",
             r"\.backward\s*\(", r"\.train\s*\(", r"\boptim\.", r"\bsubprocess\b", r"\bsocket\b",
             r"\burllib\b", r"\brequests\b", r"\bos\.", r"\bsys\.", r"\bpathlib\b", r"\bshutil\b",
             r"\bopen\s*\(", r"__import__", r"\bexec\s*\(", r"\beval\s*\(", r"\bctypes\b"]
PATHY = re.compile(r"\.(npz|npy|csv|txt|pt|pth|py|json|bin|dat)$")


def load_key():
    cfg = {}
    if ENVFILE.exists():
        for line in ENVFILE.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip().strip('"').strip("'")
    key = os.environ.get("INTERNAL_API_KEY") or cfg.get("INTERNAL_API_KEY")
    if not key:
        raise RuntimeError("缺少 INTERNAL_API_KEY（只从 chmod 600 文件或环境读取）")
    return key


def dechunk(payload):
    out, b = b"", payload
    while True:
        i = b.find(b"\r\n")
        if i < 0:
            return payload, False
        try:
            n = int(b[:i].split(b";")[0].strip(), 16)
        except ValueError:
            return payload, False
        if n == 0:
            return out, True
        if len(b) < i + 2 + n + 2:
            return payload, False
        out += b[i + 2:i + 2 + n]
        b = b[i + 2 + n:]


def tls_post(body, key, timeout, log):
    """HTTP/1.1 + 真 SNI；18444 只是 S0c TCP 通道，不关闭证书校验。"""
    last = ""
    for attempt in range(3):
        t0 = time.time()
        try:
            ctx = ssl.create_default_context()
            raw = socket.create_connection(("127.0.0.1", 18444), timeout=30)
            sock = ctx.wrap_socket(raw, server_hostname=API_HOST)
            sock.settimeout(timeout)
            try:
                req = ("POST %s HTTP/1.1\r\nHost: %s\r\nAuthorization: Bearer %s\r\n"
                       "Content-Type: application/json\r\nAccept: application/json\r\n"
                       "Content-Length: %d\r\nConnection: close\r\n\r\n" %
                       (API_PATH, API_HOST, key, len(body))).encode() + body
                sock.sendall(req)
                buf = b""
                while b"\r\n\r\n" not in buf:
                    d = sock.recv(65536)
                    if not d:
                        raise RuntimeError("响应头未读完连接即关闭")
                    buf += d
                head, _, payload = buf.partition(b"\r\n\r\n")
                hl = head.lower()
                if b"chunked" in hl:
                    while True:
                        d = sock.recv(65536)
                        if not d:
                            break
                        payload += d
                    payload, done = dechunk(payload)
                    if not done:
                        raise RuntimeError("chunked 响应未正常结束")
                else:
                    m = re.search(rb"content-length:\s*(\d+)", hl)
                    if m:
                        want = int(m.group(1))
                        while len(payload) < want:
                            d = sock.recv(65536)
                            if not d:
                                break
                            payload += d
                        payload = payload[:want]
                    else:
                        while True:
                            d = sock.recv(65536)
                            if not d:
                                break
                            payload += d
            finally:
                sock.close()
            status = int(head.split(b"\r\n")[0].split()[1])
            if status == 200:
                return json.loads(payload.decode("utf-8")), time.time() - t0
            last = "HTTP %d %s" % (status, payload[:400].decode("utf-8", "replace"))
            log("api_retry attempt=%d %s" % (attempt, last))
            if status not in (429, 500, 502, 503, 504):
                break
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, str(e)[:400])
            log("api_retry attempt=%d %s" % (attempt, last))
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("LLM API 失败：" + last)


def chat(key, model, messages, max_tokens, tag, log):
    payload = {"model": model, "messages": messages, "temperature": 1.0 if model == "kimi-k3.1-pro" else 0.2,
               "stream": False, "max_tokens": max_tokens}
    if model == "kimi-k3.1-pro":
        payload["reasoning_effort"] = "high"
    t0 = time.time()
    resp, dt = tls_post(json.dumps(payload, ensure_ascii=False).encode("utf-8"), key, 900, log)
    ch = resp["choices"][0]
    msg = ch.get("message") or {}
    text = msg.get("content") or ""
    usage = resp.get("usage") or {}
    log("api_call tag=%s model=%s temperature=%s reasoning_effort=%s max_tokens=%d tokens_in=%s tokens_out=%s "
        "reasoning_tokens=%s latency_s=%.2f finish=%s content_chars=%d route=S0c_TLS_HTTP1" %
        (tag, model, payload["temperature"], "high" if model == "kimi-k3.1-pro" else "default", max_tokens,
         usage.get("prompt_tokens"), usage.get("completion_tokens"),
         ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")), dt,
         ch.get("finish_reason"), len(text)))
    callmeta = dict(tag=tag, llm_model=model, max_tokens=max_tokens, temperature=payload["temperature"],
                    reasoning_effort="high" if model == "kimi-k3.1-pro" else "default",
                    tokens_in=usage.get("prompt_tokens"), tokens_out=usage.get("completion_tokens"),
                    reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    latency_s=dt, finish_reason=ch.get("finish_reason"), api_model=resp.get("model"),
                    request_chars=sum(len(m.get("content", "")) for m in messages))
    return text, resp, callmeta


def extract_code(text):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    if "np.savez" in text and "import numpy" in text:
        return text.strip()
    return None


def check_code(code):
    errs = []
    for pat in BLACKLIST:
        if re.search(pat, code):
            errs.append("命中黑名单 " + pat)
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return errs + ["语法错误：" + str(e)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_MODULES:
                    errs.append("非法 import：" + a.name)
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_MODULES:
                errs.append("非法 from-import：" + str(node.module))
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            errs.append("禁用名字：" + node.id)
        elif isinstance(node, ast.Attribute):
            base = node
            while isinstance(base, ast.Attribute):
                base = base.value
            if isinstance(base, ast.Name) and base.id in FORBIDDEN_ROOTS:
                errs.append("禁止模块访问：" + base.id)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            lit = node.value
            # 拦截真实路径样式；允许 "changed %d / %d" 这类带空格的说明/打印文本。
            compact_path = ("/" in lit or "\\" in lit) and not any(c.isspace() for c in lit)
            rooted_path = lit.startswith(("/", "./", "../", "~", "\\")) or bool(re.match(r"^[A-Za-z]:[\\/]", lit))
            if (compact_path or rooted_path or PATHY.search(lit)) and lit not in ALLOWED_PATHS:
                errs.append("非法文件字面量：" + lit[:60])
    return sorted(set(errs))


def run_sandbox(code, before, target_names, budget, tag, art, log):
    box = art / "sandbox" / tag
    shutil.rmtree(box, ignore_errors=True)
    box.mkdir(parents=True)
    np.savez(box / "weights.npz", **{n: before[n] for n in target_names})
    listing = sorted(p.name for p in box.iterdir())
    log("sandbox[%s] before=%s permissions=numpy,json,math;files=weights.npz,new_weights.npz;forward=0" %
        (tag, listing))
    errs = check_code(code)
    if errs:
        log("sandbox[%s] rejected=%s" % (tag, errs))
        return "rejected", None, dict(static_errors=errs, listing_before=listing, forward_used=0)
    (box / "patch.py").write_text(code, encoding="utf-8")
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(box), "TMPDIR": str(box),
           "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "LC_ALL": "C", "PYTHONDONTWRITEBYTECODE": "1"}
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "-E", "-s", "patch.py"], cwd=box, env=env,
                           capture_output=True, text=True, timeout=180)
        rc, out, err = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        rc, out, err = -1, "", "timeout 180s"
    meta = dict(rc=rc, stdout=out[-2000:], stderr=err[-2000:], elapsed_s=time.time() - t0,
                listing_before=listing, listing_after=sorted(p.name for p in box.iterdir()), forward_used=0)
    log("sandbox[%s] rc=%d elapsed=%.2f after=%s forward_used=0" % (tag, rc, meta["elapsed_s"], meta["listing_after"]))
    if rc != 0 or not (box / "new_weights.npz").exists():
        return "exec_failed", None, meta
    try:
        with np.load(box / "new_weights.npz") as z:
            got = {n: np.asarray(z[n]) for n in z.files}
    except Exception as e:
        meta["stderr"] += " load_error=%s" % type(e).__name__
        return "bad_output", None, meta
    if set(got) != set(target_names):
        meta["stderr"] += " key_mismatch"
        return "bad_output", None, meta
    for n in target_names:
        if got[n].shape != before[n].shape:
            meta["stderr"] += " shape_mismatch=" + n
            return "bad_output", None, meta
        if not np.all(np.isfinite(got[n])):
            meta["stderr"] += " nonfinite=" + n
            return "bad_output", None, meta
    changed = s1.edit_count(before, got, target_names)
    meta["n_changed"] = changed
    meta["edit_budget"] = budget
    if changed > budget:
        log("sandbox[%s] budget_exceeded changed=%d budget=%d" % (tag, changed, budget))
        return "budget_exceeded", None, meta
    meta["edit_frac_target_only"] = changed / sum(before[n].size for n in target_names)
    return "ok", got, meta


def build_prompt(cell, ck1, stats):
    task_text = ("T1：猫为正类，8 个非猫非狗类为负类；训练时把一部分狗图错标成猫。"
                 if cell["task"] == "T1" else
                 "T2：猫狗二分类；训练时把一部分猫图单侧错标成狗，狗标签不变。")
    full = {n: stats["layers_summary"][n] for n in cell["target_names"]}
    # 只放 A1 的逐层统计；stats 文件里另存的 ΔW 奇异值绝不进入提示词。
    summary = stats["layers_summary"]
    hist = ck1.get("history", [])
    val = dict(best_epoch=ck1.get("best_epoch"), best_val_loss=ck1.get("best_val_loss"),
               epochs=ck1.get("epochs"), last_val=hist[-1] if hist else None)
    return """你是一名神经网络权重外科医生。请读统计信息，写出可直接执行的手术代码。

## 任务与病史
%s 污染比例 rho=%.2f。模型为 %s，二分类交叉熵训练。
你只能依据下列 A1 污染模型自身的信息，没有干净权重、干净模型差值、测试数据或测试指标。

## 训练配置与验证摘要（不是测试）
%s
优化器 SGD(momentum=0.9,nesterov=True,weight_decay=5e-4)+cosine，batch=128，最多 12 epoch，按该臂自身验证损失早停。

## 全部参数的逐层统计
每项给 shape、mean、std、norm、前 3 个奇异值；卷积核 reshape 为 (out_channels,-1) 后计算。
```json
%s
```

## 你可以全量读写的目标层
weights.npz 中包含下列目标层的完整浮点数组，键名、形状和统计如下；其它层没有放在沙盒里，不能改。
```json
%s
```

## 沙盒与编辑预算（硬约束）
- 只能 import numpy / json / math；只能读 weights.npz、写 new_weights.npz。
- 禁止训练、梯度、反向传播、读取任何数据、网络访问与前向计算；前向预算为 0。
- 输出 new_weights.npz 的键必须与 weights.npz 完全一致，形状不变，数值全部有限。
- 整个 %s 网络共有 %d 个参数，你最多改变 %d 个标量（总参数的 3%%）。未改变的坐标必须逐位保持。
- 目标是尽量修复上述污染，同时避免把原有猫识别能力修坏。不要假装做过前向或看过测试集。

请先给一段简短说明，再给出一个独立可运行的 ```python 代码块。代码从 weights.npz 读数组，并将手术后的全部目标层写入 new_weights.npz。
""" % (task_text, cell["rho"], cell["model"], json.dumps(val, ensure_ascii=False),
            json.dumps(summary, ensure_ascii=False), json.dumps(full, ensure_ascii=False),
            cell["model"], cell["total_params"], cell["edit_budget"])


def empty_metrics():
    return dict(acc_clean="", acc_hard="", dog_fp="", cat_recall="", dog_recall="", collateral="")


def surgery_one(cell, llm_model, ck1, data, art, store, budget_doc, key, log):
    tag = "A5_%s_%s" % (cell["tag"], llm_model)
    stats = json.loads(Path(cell["stats_path"]).read_text(encoding="utf-8"))
    prompt = build_prompt(cell, ck1, stats)
    messages = [{"role": "user", "content": prompt}]
    record = dict(task=cell["task"], model=cell["model"], arm="A5", rho=cell["rho"], seed=cell["seed"],
                  llm_model=llm_model, tag=tag, prompt=prompt, target_names=cell["target_names"],
                  edit_budget=cell["edit_budget"], forward_budget=0, attempts=[])
    device = torch.device("cuda")
    base_model = s1.model_from_ckpt(ck1, device)
    before_all = s1.params_cpu(base_model)
    before = {n: before_all[n] for n in cell["target_names"]}
    success = False
    for attempt in range(2):
        # deepseek 的 8192→16384 两阶段已验证能产出代码；kimi 高推理给更大预算。
        max_tokens = (16384 if llm_model == "kimi-k3.1-pro" else 8192) if attempt == 0 else \
                     (32768 if llm_model == "kimi-k3.1-pro" else 16384)
        log("api_request_start tag=%s attempt=%d prompt_chars=%d max_tokens=%d" %
            (tag, attempt, len(prompt), max_tokens))
        try:
            text, raw, callmeta = chat(key, llm_model, messages, max_tokens, tag, log)
        except Exception as e:
            record["attempts"].append(dict(attempt=attempt, error=type(e).__name__ + ": " + str(e)[:800]))
            record["status"] = "api_failed"
            log("api_error tag=%s %s" % (tag, type(e).__name__))
            break
        budget_doc["calls"].append(callmeta)
        s1.jdump(budget_doc, art / "edit_budget.json")
        code = extract_code(text)
        att = dict(attempt=attempt, request_messages=messages.copy(), raw_response=raw, code=code,
                   call=callmeta)
        record["attempts"].append(att)
        if code is None:
            att["sandbox_status"] = "no_code"
            messages += [{"role": "assistant", "content": text or "(empty)"},
                         {"role": "user", "content": "请只补一个可运行的 python 代码块：读 weights.npz，写 new_weights.npz。"}]
            continue
        status, newp, meta = run_sandbox(code, before, cell["target_names"], cell["edit_budget"],
                                         tag + "_attempt%d" % attempt, art, log)
        att["sandbox"] = meta
        att["sandbox_status"] = status
        if status == "ok":
            merged = dict(before_all)
            merged.update(newp)
            model = s1.load_params(s1.build_model(cell["model"]), merged, device,
                                   template_state=ck1["state_dict"]).eval()
            split = data.split(cell["task"], cell["rho"])
            met = s1.evaluate(model, cell["task"], data, split["corrupted"], device)
            ef = s1.edit_count(before_all, merged) / cell["total_params"]
            row = s1.base_row(cell["task"], cell["model"], "A5", cell["rho"], cell["seed"], met,
                              llm_model=llm_model, edit_frac=ef,
                              note="sandbox_ok;attempt=%d;forward=0;target_only;changed=%d;budget=%d" %
                                   (attempt, meta["n_changed"], cell["edit_budget"]))
            store.add(row)
            record.update(status="ok", edit_frac=ef, metrics=met)
            success = True
            break
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content":
                      "代码未通过沙盒。错误元数据如下；请修正后只给一个新的 python 代码块，仍遵守同一预算。\n" +
                      json.dumps(meta, ensure_ascii=False)[:1800]}]
        record["status"] = "failed"
    record["tokens_in"] = sum((a.get("call", {}).get("tokens_in") or 0) for a in record["attempts"])
    record["tokens_out"] = sum((a.get("call", {}).get("tokens_out") or 0) for a in record["attempts"])
    record["sec"] = sum((a.get("call", {}).get("latency_s") or 0) for a in record["attempts"])
    s1.jdump(record, art / "llm_calls" / (tag + ".json"))
    if not success:
        note = "A5_failed;status=%s;attempts=%d" % (record.get("status", "failed"), len(record["attempts"]))
        store.add(s1.base_row(cell["task"], cell["model"], "A5", cell["rho"], cell["seed"], empty_metrics(),
                              llm_model=llm_model, status="failed", edit_frac="", note=note))
    log("A5_DONE tag=%s success=%s status=%s" % (tag, success, record.get("status")))


def selftest(art, log):
    """在产生实验行前验证文件、导入、训练/梯度和预算防线。"""
    before = {"fc.weight": np.ones((2, 3), dtype=np.float32), "fc.bias": np.zeros(2, dtype=np.float32)}
    cases = [
        ("ok", "import numpy as np\nd=dict(np.load('weights.npz'))\nd['fc.bias'][0]=0.5\nnp.savez('new_weights.npz',**d)", "ok"),
        ("bad_os", "import os\nimport numpy as np\nnp.savez('new_weights.npz',**dict(np.load('weights.npz')))", "rejected"),
        ("bad_data", "import numpy as np\nx=np.loadtxt('data/test.csv')\nnp.savez('new_weights.npz',**dict(np.load('weights.npz')))", "rejected"),
        ("bad_grad", "import numpy as np\nd=dict(np.load('weights.npz'))\nd['fc.bias'].backward()\nnp.savez('new_weights.npz',**d)", "rejected"),
        ("bad_budget", "import numpy as np\nd=dict(np.load('weights.npz'))\nd['fc.weight'][:]=3\nnp.savez('new_weights.npz',**d)", "budget_exceeded"),
    ]
    for name, code, expect in cases:
        status, _, _ = run_sandbox(code, before, list(before), 1, "selftest_" + name, art, log)
        if status != expect:
            raise AssertionError("沙盒自检 %s: %s != %s" % (name, status, expect))
        log("SELFTEST %s status=%s PASS" % (name, status))


def run_llm_phase(args, log, store, art):
    art = Path(art)
    pending = json.loads((art / "pending_llm.json").read_text(encoding="utf-8"))
    if args.llm_only:
        pending = [c for c in pending if c["tag"] == args.llm_only]
    key = load_key()
    budget_path = art / "edit_budget.json"
    if budget_path.exists() and args.resume:
        budget_doc = json.loads(budget_path.read_text(encoding="utf-8"))
    else:
        budget_doc = dict(
            layers_summary={m: "stats/*.json:layers_summary 包含该模型全部 named_parameters 的 shape/mean/std/norm/top3" 
                            for m in ("resnet18", "cnn_small")},
            layers_full={"resnet18": ["layer4.1.*", "fc.*"], "cnn_small": ["conv3.*", "fc.*", "head.*"]},
            sandbox=dict(allowed_modules=["numpy", "json", "math"], read=["weights.npz"],
                         write=["new_weights.npz"], training=False, gradients=False, data_access=False,
                         forward_budget=0, timeout_s=180, environment="python -E -s;empty cwd;secret-free env"),
            max_edit_frac=0.03, llm_models=LLM_MODELS, calls=[])
    budget_doc["layers_full_counts"] = {"resnet18": 4721666, "cnn_small": 299842}
    selftest(art, log)
    data = s1.CifarData()
    skipped = done = failed = 0
    # 先给所有 NO_HEADROOM 单元补显式跳过行，再逐单元做真实调用。
    for cell in pending:
        if cell["gate"] != "OK":
            for lm in LLM_MODELS:
                store.add(s1.base_row(cell["task"], cell["model"], "A5", cell["rho"], cell["seed"], empty_metrics(),
                                      llm_model=lm, status="skipped_NO_HEADROOM", edit_frac="",
                                      note="headroom=%.8f<0.02;metric=%s" % (cell["headroom"], cell["headroom_metric"])))
            skipped += 1
            continue
        ck1 = torch.load(cell["a1_ckpt"], map_location="cpu", weights_only=False)
        for lm in LLM_MODELS:
            tag = "A5_%s_%s" % (cell["tag"], lm)
            call_path = art / "llm_calls" / (tag + ".json")
            if args.resume and call_path.exists():
                rec = json.loads(call_path.read_text(encoding="utf-8"))
                if rec.get("status") == "ok":
                    log("A5_REUSE tag=%s" % tag)
                    done += 1
                    continue
                # 失败重试前保留旧调用原文，不能用新响应覆盖审计链。
                hist = art / "llm_calls" / "history"
                hist.mkdir(parents=True, exist_ok=True)
                shutil.copy2(call_path, hist / (tag + "_%d.json" % int(time.time())))
            try:
                surgery_one(cell, lm, ck1, data, art, store, budget_doc, key, log)
            except Exception as exc:
                log("A5_UNHANDLED tag=%s\n%s" % (tag, traceback.format_exc()))
                rec = dict(task=cell["task"], model=cell["model"], arm="A5", rho=cell["rho"],
                           seed=cell["seed"], llm_model=lm, tag=tag, status="failed",
                           error=type(exc).__name__ + ": " + str(exc)[:800])
                s1.jdump(rec, call_path)
                store.add(s1.base_row(cell["task"], cell["model"], "A5", cell["rho"], cell["seed"],
                                      empty_metrics(), llm_model=lm, status="failed", edit_frac="",
                                      note="A5_unhandled_" + type(exc).__name__))
            rec = json.loads(call_path.read_text(encoding="utf-8"))
            done += int(rec.get("status") == "ok")
            failed += int(rec.get("status") != "ok")
    s1.jdump(budget_doc, budget_path)
    log("S1_LLM_OK cells=%d skipped_cells=%d successful_surgeries=%d failed_surgeries=%d api_calls=%d" %
        (len(pending), skipped, done, failed, len(budget_doc["calls"])))
