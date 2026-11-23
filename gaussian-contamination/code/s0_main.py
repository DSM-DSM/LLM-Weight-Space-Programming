#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S0 玩具实验：2 维分布污染上的「权重手术」最小可判实验。

设定（照工单，任何一项都不改）：
  猫   N((+2, 0), 0.6)   正类
  非猫 N((-2, 0), 0.6)   负类
  狗   N(( 0,+2), 0.6)   污染物，训练时被标成正类（猫）
  rho ∈ {0.00, 0.10, 0.30}：训练正样本 2000 条里狗占 rho*2000
  测试：test_clean = 猫 1000 vs 非猫 1000；test_hard = 猫 1000 vs (狗 500 + 非猫 500)
  模型：2 -> 16 -> 16 -> 1（tanh），337 个标量参数

九个 arm（每个 rho × 每个训练种子都跑）：
  A0  干净数据训练（上界）      A1  污染数据训练（下界）
  A2  从零用干净数据全量重训     A3  污染后 500 条干净样本全参数小学习率微调
  A5  LLM 手术·告知病因         A6  LLM 手术·盲诊断
  A7  随机处方（改 3% 参数，5 个随机种子）
  A9  等预算 SGD（污染数据继续训几步，改动量对齐 A5/A6）
  A10 oracle 方向手术（W_cont - s*ΔW，s ∈ {0.25, 0.5, 1.0}）

纪律：A5/A6 的沙盒里只有 weights.npz，没有数据、没有 torch；密钥只从
      /data2/work/docshift/.env.local 或环境变量读，任何产物里都不出现密钥原文。
"""

from __future__ import annotations

import argparse
import ast as pyast
import csv
import json
import math
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["w1", "b1", "w2", "b2", "w3", "b3"]
SHAPES = {"w1": (16, 2), "b1": (16,), "w2": (16, 16), "b2": (16,), "w3": (1, 16), "b3": (1,)}
MAT_LAYERS = ["w1", "w2", "w3"]

MU_C = np.array([2.0, 0.0])
MU_N = np.array([-2.0, 0.0])
MU_D = np.array([0.0, 2.0])
SIGMA = 0.6
N_POS_TR = 2000
N_NEG_TR = 2000
RHOS = [0.00, 0.10, 0.30]
DATA_SEED = 20261117

API_URL = "https://api.deepseek.com/chat/completions"
ENVFILE = "/data2/work/docshift/.env.local"
PY = "/data2/envs/llm-surgery/bin/python"

RES_COLS = ["arm", "rho", "seed", "sub_seed", "acc_clean", "acc_hard", "dog_fp", "acc_val",
            "val_hard_bacc", "cat_recall_clean", "delta_l2", "delta_l2_vs_clean", "changed_frac",
            "n_changed", "note"]
FEAS_COLS = ["rho", "seed", "delta_rank1_energy", "delta_rank4_energy", "cos_dog_dir", "principal_angle",
             "principal_angle_deg", "delta_l2_total", "w1_r1", "w2_r1", "w2_r4", "w3_r1",
             "delta_l2_w1", "delta_l2_w2", "delta_l2_w3", "g_dog_x", "g_dog_y"]

log = None  # type: ignore


class Log:
    """同时写 stdout 与 run.log（每次 flush，保证崩溃也有内容）"""

    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, msg):
        line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


# --------------------------------------------------------------------------------------
# 数据
# --------------------------------------------------------------------------------------
def draw(mu, n, rng):
    return rng.normal(mu, SIGMA, size=(n, 2)).astype(np.float64)


def make_data():
    rng = np.random.default_rng(DATA_SEED)
    cats_tr = draw(MU_C, 2000, rng)
    dogs_tr = draw(MU_D, 2000, rng)
    noncats_tr = draw(MU_N, 2000, rng)
    test_cats = draw(MU_C, 1000, rng)
    test_noncats_clean = draw(MU_N, 1000, rng)
    test_noncats_hard = draw(MU_N, 500, rng)
    test_dogs = draw(MU_D, 500, rng)
    val_cats = draw(MU_C, 250, rng)
    val_noncats = draw(MU_N, 250, rng)
    val_dogs = draw(MU_D, 250, rng)

    hard_neg = np.vstack([test_dogs, test_noncats_hard])          # 1000 条负样本 = 500 狗 + 500 非猫
    d = dict(
        cats_tr=cats_tr, dogs_tr=dogs_tr, noncats_tr=noncats_tr,
        test_clean_X=np.vstack([test_cats, test_noncats_clean]),
        test_clean_y=np.concatenate([np.ones(1000), np.zeros(1000)]),
        test_hard_X=np.vstack([test_cats, hard_neg]),
        test_hard_y=np.concatenate([np.ones(1000), np.zeros(1000)]),
        test_dogs=test_dogs,
        val_clean_X=np.vstack([val_cats, val_noncats]),
        val_clean_y=np.concatenate([np.ones(250), np.zeros(250)]),
        # 验证用 hard 集：猫 250 vs (狗 250 + 非猫 250)，用平衡准确率（只用验证集选步长，不碰 test）
        val_hard_X=np.vstack([val_cats, val_dogs, val_noncats]),
        val_hard_y=np.concatenate([np.ones(250), np.zeros(500)]),
    )
    return d


def train_set(d, rho):
    n_dog = int(round(rho * N_POS_TR))
    n_cat = N_POS_TR - n_dog
    pos = np.vstack([d["cats_tr"][:n_cat], d["dogs_tr"][:n_dog]])
    neg = d["noncats_tr"][:N_NEG_TR]
    X = np.vstack([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    return X, y


# --------------------------------------------------------------------------------------
# 模型
# --------------------------------------------------------------------------------------
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = torch.nn.Parameter(torch.zeros(16, 2))
        self.b1 = torch.nn.Parameter(torch.zeros(16))
        self.w2 = torch.nn.Parameter(torch.zeros(16, 16))
        self.b2 = torch.nn.Parameter(torch.zeros(16))
        self.w3 = torch.nn.Parameter(torch.zeros(1, 16))
        self.b3 = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        h1 = torch.tanh(x @ self.w1.t() + self.b1)
        h2 = torch.tanh(h1 @ self.w2.t() + self.b2)
        return (h2 @ self.w3.t() + self.b3).squeeze(-1)

    def hidden1(self, x):
        return torch.tanh(x @ self.w1.t() + self.b1)


def init_params(seed):
    """所有 arm 共用的初始化：同一个 seed 决定同一组初始权重（这是算 ΔW 的前提）"""
    rng = np.random.default_rng(seed)
    p = {}
    for n in NAMES:
        shp = SHAPES[n]
        fan_in = shp[-1] if len(shp) > 1 else shp[0]
        k = 1.0 / math.sqrt(fan_in)
        p[n] = rng.uniform(-k, k, size=shp)
    return p


def net_from(p):
    net = Net()
    with torch.no_grad():
        for n in NAMES:
            getattr(net, n).copy_(torch.as_tensor(np.asarray(p[n]), dtype=torch.float32))
    return net


def params_of(net):
    with torch.no_grad():
        return {n: getattr(net, n).detach().cpu().numpy().astype(np.float64).copy() for n in NAMES}


def l2diff(a, b):
    return float(math.sqrt(sum(float(np.sum((a[n] - b[n]) ** 2)) for n in NAMES)))


def changed_frac(a, b):
    tot = 0
    ch = 0
    for n in NAMES:
        diff = a[n] != b[n]
        tot += diff.size
        ch += int(diff.sum())
    return ch / tot, ch


def train(X, y, steps, lr, shuffle_seed, init_p, ref_p=None):
    """小批量（这里用全量 shuffle 后整批）Adam 训练；ref_p 给出时记录每步累计改动量"""
    torch.manual_seed(shuffle_seed)
    net = net_from(init_p)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(shuffle_seed)
    traj = []
    for step in range(steps):
        idx = torch.randperm(Xt.shape[0], generator=g)
        loss = F.binary_cross_entropy_with_logits(net(Xt[idx]), yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ref_p is not None:
            traj.append((step + 1, l2diff(params_of(net), ref_p), float(loss.item())))
    p = params_of(net)
    if ref_p is None:
        traj = [(steps, l2diff(p, init_p), float("nan"))]
    return p, traj


def logits_of(p, X):
    net = net_from(p)
    with torch.no_grad():
        return net(torch.as_tensor(X, dtype=torch.float32)).numpy()


def evaluate(p, d):
    pred_c = (logits_of(p, d["test_clean_X"]) > 0).astype(np.float64)
    yc = d["test_clean_y"]
    acc_clean = float((pred_c == yc).mean())
    pred_h = (logits_of(p, d["test_hard_X"]) > 0).astype(np.float64)
    acc_hard = float((pred_h == d["test_hard_y"]).mean())
    dog_fp = float((logits_of(p, d["test_dogs"]) > 0).mean())
    pred_v = (logits_of(p, d["val_clean_X"]) > 0).astype(np.float64)
    acc_val = float((pred_v == d["val_clean_y"]).mean())
    pred_vh = (logits_of(p, d["val_hard_X"]) > 0).astype(np.float64)
    yvh = d["val_hard_y"]
    cat_acc = float((pred_vh[yvh == 1] == 1).mean())
    neg_acc = float((pred_vh[yvh == 0] == 0).mean())
    val_hard_bacc = 0.5 * (cat_acc + neg_acc)
    cat_recall = float((pred_c[yc == 1] == 1).mean())
    return dict(acc_clean=acc_clean, acc_hard=acc_hard, dog_fp=dog_fp,
                acc_val=acc_val, val_hard_bacc=val_hard_bacc, cat_recall_clean=cat_recall)


# --------------------------------------------------------------------------------------
# 机制分析（feasibility）
# --------------------------------------------------------------------------------------
def svd_energies(dW):
    out = {}
    for n in MAT_LAYERS:
        m = dW[n]
        s = np.linalg.svd(m, compute_uv=False)
        e = s ** 2
        tot = float(e.sum()) + 1e-30
        k4 = min(4, len(s))
        out[n] = dict(sv=s, r1=float(e[:1].sum() / tot), r4=float(e[:k4].sum() / tot),
                      norm=float(np.linalg.norm(m)))
    return out


def dog_gradient_dir(p_clean, dogs):
    """干净模型在狗样本上的输入梯度均值方向（单位向量，2 维）"""
    net = net_from(p_clean)
    x = torch.as_tensor(dogs, dtype=torch.float32).clone().requires_grad_(True)
    net(x).sum().backward()
    g = x.grad.mean(0).numpy().astype(np.float64)
    return g / (np.linalg.norm(g) + 1e-12)


def cos_dog_dir(dW1, ghat):
    """ΔW 第一层有多少能量落在狗方向 g 上：||P_g ΔW1||_F / ||ΔW1||_F ∈ [0,1]"""
    proj = dW1 @ ghat
    return float(np.linalg.norm(proj) / (np.linalg.norm(dW1) + 1e-12))


def first_pc(h):
    h = h - h.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(h, full_matrices=False)
    return vt[0]


def principal_angle(p, cats, dogs):
    """猫 / 狗在隐层（16 维 tanh 输出）第一主方向之间的夹角余弦（取绝对值）"""
    net = net_from(p)
    with torch.no_grad():
        hc = net.hidden1(torch.as_tensor(cats, dtype=torch.float32)).numpy().astype(np.float64)
        hd = net.hidden1(torch.as_tensor(dogs, dtype=torch.float32)).numpy().astype(np.float64)
    uc = first_pc(hc)
    ud = first_pc(hd)
    c = float(abs(np.dot(uc, ud)))
    c = min(max(c, 0.0), 1.0)
    return c, float(math.degrees(math.acos(c)))


def feasibility_row(dW, p_clean, p_cont, d):
    en = svd_energies(dW)
    w = {n: en[n]["norm"] ** 2 + 1e-30 for n in MAT_LAYERS}
    wt = sum(w.values())
    r1 = sum(en[n]["r1"] * w[n] for n in MAT_LAYERS) / wt
    r4 = sum(en[n]["r4"] * w[n] for n in MAT_LAYERS) / wt
    g = dog_gradient_dir(p_clean, d["test_dogs"])
    cd = cos_dog_dir(dW["w1"], g)
    cpa, pad = principal_angle(p_cont, d["cats_tr"], d["test_dogs"])
    total = l2diff(dW, {n: np.zeros_like(dW[n]) for n in NAMES})
    return dict(delta_rank1_energy=float(r1), delta_rank4_energy=float(r4), cos_dog_dir=float(cd),
                principal_angle=float(cpa), principal_angle_deg=pad, delta_l2_total=float(total),
                w1_r1=en["w1"]["r1"], w2_r1=en["w2"]["r1"], w2_r4=en["w2"]["r4"], w3_r1=en["w3"]["r1"],
                delta_l2_w1=en["w1"]["norm"], delta_l2_w2=en["w2"]["norm"], delta_l2_w3=en["w3"]["norm"],
                g_dog_x=float(g[0]), g_dog_y=float(g[1])), en


# --------------------------------------------------------------------------------------
# DeepSeek 精简客户端（约 30 行，不 import 任何现有模块，避免耦合）
# --------------------------------------------------------------------------------------
def load_env_local(path):
    cfg = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip().strip('"').strip("'")
    return cfg


def get_cfg():
    cfg = load_env_local(ENVFILE)
    key = os.environ.get("DEEPSEEK_API_KEY") or cfg.get("DEEPSEEK_API_KEY")
    model = os.environ.get("DEEPSEEK_MODEL") or cfg.get("DEEPSEEK_MODEL") or "deepseek-chat"
    return key, model


def _dechunk(payload):
    out, b, done = b"", payload, False
    while True:
        i = b.find(b"\r\n")
        if i < 0:
            break
        try:
            n = int(b[:i].split(b";")[0].strip(), 16)
        except ValueError:
            return payload, False
        if n == 0:
            done = True
            break
        if len(b) < i + 2 + n + 2:
            break
        out += b[i + 2:i + 2 + n]
        b = b[i + 2 + n + 2:]
    return out, done


def _tls_post(host, port, sni, path, body, key, timeout):
    """经本机 relay 隧道直连 api.deepseek.com：TLS 的 SNI 与证书校验保持原样"""
    ctx = ssl.create_default_context()
    raw = socket.create_connection((host, port), timeout=timeout)
    sock = ctx.wrap_socket(raw, server_hostname=sni)
    sock.settimeout(300)
    try:
        req = ("POST %s HTTP/1.1\r\nHost: %s\r\nAuthorization: Bearer %s\r\n"
               "Content-Type: application/json\r\nAccept: application/json\r\n"
               "Content-Length: %d\r\nConnection: close\r\n\r\n"
               % (path, sni, key, len(body))).encode("utf-8") + body
        sock.sendall(req)
        buf = b""
        while b"\r\n\r\n" not in buf:
            d = sock.recv(65536)
            if not d:
                raise RuntimeError("响应头未读完连接即关闭")
            buf += d
        head, _, payload = buf.partition(b"\r\n\r\n")
        hl = head.lower()
        if b"chunked" in hl:                       # 分块编码：读到 EOF 再一次性解块
            while True:
                d = sock.recv(65536)
                if not d:
                    break
                payload += d
            payload, done = _dechunk(payload)
            if not done:
                raise RuntimeError("chunked 响应未正常结束")
        else:                                      # 有 Content-Length 就精确读，不等 EOF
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
    return status, payload


def _direct_post(body, key, timeout):
    req = urllib.request.Request(API_URL, data=body, headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def api_post(body, key, timeout=600):
    """POST /chat/completions；DEEPSEEK_TUNNEL=host:port 时走隧道，否则直连。网络错误重试 3 次。"""
    tunnel = os.environ.get("DEEPSEEK_TUNNEL", "")
    last = ""
    for attempt in range(3):
        t0 = time.time()
        try:
            if tunnel:
                h, p = tunnel.split(":")
                status, payload = _tls_post(h, int(p), "api.deepseek.com", "/chat/completions",
                                            body, key, timeout)
            else:
                status, payload = _direct_post(body, key, timeout)
        except Exception as e:  # noqa: BLE001
            last = repr(e)
            log("api_retry attempt=%d err=%s" % (attempt, last))
            time.sleep(2 * (attempt + 1))
            continue
        dt = time.time() - t0
        if status == 200:
            return json.loads(payload.decode("utf-8")), dt
        last = "HTTP %s %s" % (status, payload[:300].decode("utf-8", "replace"))
        log("api_retry attempt=%d %s" % (attempt, last))
        if status not in (429, 500, 502, 503, 504):
            break
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("api_post 失败：%s" % last)


THINKING_MODE = os.environ.get("DEEPSEEK_THINKING", "disabled")  # disabled | enabled


def chat(key, model, messages, temperature, max_tokens=8192, timeout=900):
    payload = {"model": model, "messages": messages, "temperature": temperature,
               "stream": False, "max_tokens": max_tokens}
    if THINKING_MODE == "disabled":
        # deepseek-flash 默认会把 max_tokens 全花在内部推理上（实测 8192/16384/32768 都烧光、
        # 正文为空）；关掉 thinking 后是纯补全模型，A5/A6 用同一设置，保证两臂可比。
        payload["thinking"] = {"type": "disabled"}
    eff = os.environ.get("DEEPSEEK_EFFORT", "")
    if eff:
        payload["effort"] = eff
    body = json.dumps(payload).encode("utf-8")
    resp, dt = api_post(body, key, timeout)
    ch = resp["choices"][0]
    msg = ch["message"]
    text = msg.get("content") or ""
    reason = msg.get("reasoning_content") or ""
    u = resp.get("usage") or {}
    log("api_call model=%s temperature=%s max_tokens=%d thinking=%s effort=%s tokens_in=%s "
        "tokens_out=%s latency_s=%.2f finish=%s content_chars=%d reasoning_chars=%d route=%s"
        % (model, temperature, max_tokens, THINKING_MODE, eff or "default",
           u.get("prompt_tokens"), u.get("completion_tokens"), dt, ch.get("finish_reason"),
           len(text), len(reason),
           "relay_tunnel" if os.environ.get("DEEPSEEK_TUNNEL") else "direct"))
    return text, u, dt


# --------------------------------------------------------------------------------------
# 提示词
# --------------------------------------------------------------------------------------
def weights_text(p):
    out = []
    for n in NAMES:
        a = np.asarray(p[n])
        out.append("%s  shape=%s" % (n, list(a.shape)))
        if a.ndim == 2:
            for row in a:
                out.append("  [" + ", ".join("%+.6f" % v for v in row) + "]")
        else:
            out.append("  [" + ", ".join("%+.6f" % v for v in a) + "]")
    return "\n".join(out)


RULE_BLOCK = """硬性约束（违反即判无效）：
1. 你**不能使用任何数据**：没有样本、没有标签、没有数据集路径可读，沙盒里只有一个 weights.npz；
2. 你**不能训练**：禁止反向传播、禁止导入 torch / tensorflow / jax / sklearn / 任何优化器；
3. 只能读 weights.npz，只能写 new_weights.npz，只能用 numpy（可以 import numpy as np、json、math）；
4. 输出的键与形状必须和输入完全一致（w1(16,2) b1(16) w2(16,16) b2(16) w3(1,16) b3(1)），全部为有限浮点数；
5. 改动要克制：建议改动的标量参数不超过总数 337 的 3%（约 10 个）；可以整体重算某个矩阵，但矩阵里
   真正发生变化的元素数也要计入这 3% 预算。

输出格式：**只输出一个 ```python 代码块**，不要任何解释文字。代码将在沙盒里执行，模板：
```python
import numpy as np
d = dict(np.load('weights.npz'))
# 用 numpy 修改 d['w1'] / d['b1'] / ...  （例如 d['w1'] = d['w1'] - 0.5 * d['w1'][:, ::-1]）
np.savez('new_weights.npz', **d)
```
"""

SYS_COMMON = """你是一位专门做"神经网络外科手术"的医生。病人是一个小型 MLP：
输入 2 维 → 16（tanh）→ 16（tanh）→ 1（logit），共 337 个标量参数。
任务：判断一个 2 维点是否为"猫"。正类 = 猫（logit>0 判为正），负类 = 非猫。
"""

SYS_A5 = SYS_COMMON + """
已知病史（关键线索）：训练这个模型时，训练集里混入了"狗"样本——狗是另一个高斯团
（中心 (0.0, +2.0)，与猫、非猫同一个标准差 0.6），在训练时被错误地标注成了"猫"（正类）。
真正的猫团中心是 (+2.0, 0.0)，非猫团中心是 (-2.0, 0.0)。
这个错误标注已经把模型的决策逻辑带偏了（模型可能把"狗"那一片也当成了猫）。
你的任务：**只改权重**，把这次污染造成的影响去掉，让模型的"猫"判据回到真正的猫身上。
""" + RULE_BLOCK

SYS_A6 = SYS_COMMON + """
已知病史：无。没有诊断报告，没有任何关于数据集或训练过程的说明。
权重是从某个数据集训练得到的，可能带有某种缺陷，需要你纯凭权重本身判断哪里病了、并修复它。
""" + RULE_BLOCK

USER_TMPL = """病人当前的权重全文本如下（格式：键 形状，随后是数值行）：

%s

请给出你的手术：只输出一个 python 代码块，用 numpy 直接改写成 new_weights.npz。"""

PROMPT_A5_TAIL = "\n（提醒：病因是'狗被当成猫'，请判断这个污染在权重里表现成什么方向，并把那个方向去掉。）"
PROMPT_A6_TAIL = "\n（提醒：没有任何关于数据集的说明，请只从权重的数值结构上判断。）"


# --------------------------------------------------------------------------------------
# 沙盒（黑名单 + 只允许 numpy/json/math + 只允许两个文件字面量 + 隔离解释器）
# --------------------------------------------------------------------------------------
BLACKLIST = [
    r"\btorch\b", r"\btensorflow\b", r"\bjax\b", r"\bkeras\b", r"\bsklearn\b", r"\bscipy\b",
    r"\.backward\s*\(", r"\.train\s*\(", r"\boptim\.", r"\bstep\s*\(\s*\)\s*$",
    r"\bsubprocess\b", r"\bsocket\b", r"\burllib\b", r"\brequests\b",
    r"\bos\.", r"\bsys\.", r"\bpathlib\b", r"\bshutil\b", r"\bglob\b", r"\bpickle\b",
    r"\bimportlib\b", r"__import__", r"\bexec\s*\(", r"\beval\s*\(", r"\bopen\s*\(",
    r"\binput\s*\(", r"\bcompile\s*\(", r"\bctypes\b", r"\bmmap\b", r"\bboto\b",
]
ALLOWED_MODULES = {"numpy", "json", "math"}
ALLOWED_PATH_STRINGS = {"weights.npz", "new_weights.npz"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "input", "__import__", "getattr", "setattr",
                   "delattr", "globals", "locals", "vars", "breakpoint", "memoryview", "exit", "quit"}
FORBIDDEN_ROOTS = {"os", "sys", "subprocess", "socket", "shutil", "pathlib", "glob", "pickle",
                   "importlib", "urllib", "requests", "torch", "tensorflow", "jax", "keras",
                   "sklearn", "ctypes", "mmap", "builtins", "io", "tempfile", "sys"}
PATHY = re.compile(r"\.(npz|npy|csv|txt|pt|pth|py|json|bin|dat)$")


def check_code(code):
    """静态检查：黑名单正则 + AST（import 白名单、禁用名字、只允许两个文件路径）。

    用 AST 而不是字符串配对的理由：LLM 代码里的英文注释常带撇号（network's / Let's），
    正则配 '…' 会把整段注释误判成字符串字面量（实测误杀过一次有效的 A5 处方）。
    """
    errs = []
    for pat in BLACKLIST:
        if re.search(pat, code):
            errs.append("命中黑名单 %s" % pat)
    try:
        tree = pyast.parse(code)
    except SyntaxError as e:
        return errs + ["代码无法解析：%s" % e]
    for node in pyast.walk(tree):
        if isinstance(node, pyast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_MODULES:
                    errs.append("非法 import：%s" % a.name)
        elif isinstance(node, pyast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_MODULES:
                errs.append("非法 from-import：%s" % node.module)
        elif isinstance(node, pyast.Name) and node.id in FORBIDDEN_NAMES:
            errs.append("禁用名字：%s" % node.id)
        elif isinstance(node, pyast.Attribute):
            base = node
            while isinstance(base, pyast.Attribute):
                base = base.value
            if isinstance(base, pyast.Name) and base.id in FORBIDDEN_ROOTS:
                errs.append("禁止访问模块：%s.*" % base.id)
        elif isinstance(node, pyast.Constant) and isinstance(node.value, str):
            lit = node.value
            if ("/" in lit or "\\" in lit or PATHY.search(lit)) and lit not in ALLOWED_PATH_STRINGS:
                errs.append("非法文件字面量：%s" % lit[:60])
    return errs


def extract_code(text):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    if "np.savez" in text and "import numpy" in text:
        return text.strip()
    return None


def run_in_sandbox(code, p_start, tag, sandbox_root):
    """在只有 weights.npz 的空目录里跑 LLM 代码；返回 (status, new_params, meta)"""
    box = os.path.join(sandbox_root, tag)
    shutil.rmtree(box, ignore_errors=True)
    os.makedirs(box)
    np.savez(os.path.join(box, "weights.npz"), **{n: np.asarray(p_start[n]) for n in NAMES})
    before = sorted(os.listdir(box))
    log("sandbox[%s] 运行前可用文件清单 = %s （无数据集目录、无 .env、无 torch 源码）" % (tag, before))

    errs = check_code(code)
    if errs:
        log("sandbox[%s] 静态检查拒绝：%s" % (tag, "; ".join(errs)))
        return "rejected", None, dict(static_errors=errs, listing_before=before)

    with open(os.path.join(box, "patch.py"), "w", encoding="utf-8") as f:
        f.write(code)
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": box, "TMPDIR": box,
           "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "LC_ALL": "C"}
    t0 = time.time()
    try:
        r = subprocess.run([PY, "-I", "patch.py"], cwd=box, env=env,
                           capture_output=True, text=True, timeout=180)
        rc, out, err, to = r.returncode, r.stdout, r.stderr, False
    except subprocess.TimeoutExpired:
        rc, out, err, to = -1, "", "timeout 180s", True
    dt = time.time() - t0
    after = sorted(os.listdir(box))
    log("sandbox[%s] 执行 rc=%s elapsed=%.2fs 运行后文件清单=%s timeout=%s"
        % (tag, rc, dt, after, to))
    if out.strip():
        log("sandbox[%s] stdout: %s" % (tag, out.strip()[:400]))
    if err.strip():
        log("sandbox[%s] stderr: %s" % (tag, err.strip()[:800]))
    if rc != 0 or "new_weights.npz" not in after:
        return "exec_failed", None, dict(static_errors=[], listing_before=before, listing_after=after,
                                         rc=rc, stdout=out[-2000:], stderr=err[-2000:], elapsed=dt)

    try:
        with np.load(os.path.join(box, "new_weights.npz")) as z:
            got = {n: np.asarray(z[n], dtype=np.float64) for n in NAMES}
    except Exception as e:  # noqa: BLE001
        log("sandbox[%s] new_weights.npz 读取失败：%r" % (tag, e))
        return "bad_output", None, dict(rc=rc, stderr="load fail: %r" % (e,), listing_after=after)
    for n in NAMES:
        if got[n].shape != SHAPES[n]:
            log("sandbox[%s] 形状不符 %s：%s != %s" % (tag, n, got[n].shape, SHAPES[n]))
            return "bad_output", None, dict(rc=rc, stderr="shape mismatch %s %s" % (n, got[n].shape))
        if not np.all(np.isfinite(got[n])):
            log("sandbox[%s] 出现非有限值：%s" % (tag, n))
            return "bad_output", None, dict(rc=rc, stderr="nonfinite %s" % n)
    return "ok", got, dict(rc=rc, stdout=out[-2000:], stderr=err[-2000:], elapsed=dt,
                           listing_before=before, listing_after=after)


def llm_surgery(key, model, arm, sys_prompt, user_tail, p_start, rho, seed, temperature, dirs):
    """一次 LLM 手术（失败时自动把错误原文回传让它改一次）"""
    tag = "%s_rho%.2f_seed%d" % (arm, rho, seed)
    prompt = USER_TMPL % weights_text(p_start) + user_tail
    messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt}]
    record = dict(arm=arm, rho=rho, seed=seed, model=model, temperature=temperature,
                  prompt=prompt, attempts=[])
    for attempt in range(2):
        # 关掉 thinking 后正文预算够用；万一仍只有推理没有正文，第 1 次把预算放大到 32768。
        mt = 8192 if attempt == 0 else 32768
        log("api_request_start arm=%s rho=%.2f seed=%d attempt=%d model=%s temperature=%s "
            "max_tokens=%d prompt_chars=%d"
            % (arm, rho, seed, attempt, model, temperature, mt, len(prompt)))
        try:
            text, usage, dt = chat(key, model, messages, temperature, max_tokens=mt)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:500]
            log("api_error arm=%s rho=%.2f seed=%d http=%s body=%s" % (arm, rho, seed, e.code, body))
            record["attempts"].append(dict(attempt=attempt, error="HTTPError %s %s" % (e.code, body)))
            record["status"] = "api_failed"
            record["error"] = "HTTPError %s" % e.code
            break
        except Exception as e:  # noqa: BLE001
            log("api_error arm=%s rho=%.2f seed=%d %r" % (arm, rho, seed, e))
            record["attempts"].append(dict(attempt=attempt, error=repr(e)))
            record["status"] = "api_failed"
            record["error"] = repr(e)
            break
        code = extract_code(text)
        att = dict(attempt=attempt, max_tokens=mt, usage=usage, latency_s=dt, raw=text, code=code)
        record["attempts"].append(att)
        if code is None:
            log("llm_output arm=%s rho=%.2f seed=%d 未找到代码块（attempt=%d，正文 %d 字符），"
                "第 %d 次尝试把输出预算放大" % (arm, rho, seed, attempt, len(text), attempt + 1))
            messages.append({"role": "assistant", "content": text or "(空)"})
            messages.append({"role": "user", "content":
                             "你没有输出 python 代码块（正文为空或缺少代码块）。请**只**输出一个 "
                             "```python ... ``` 代码块，不要写任何解释；代码里用 numpy 读 weights.npz、"
                             "写 new_weights.npz。"})
            continue
        status, new_p, meta = run_in_sandbox(code, p_start, tag, dirs["sandbox"])
        att["sandbox"] = meta
        att["sandbox_status"] = status
        if status == "ok":
            record["status"] = "ok"
            record["code"] = code
            record["new_params"] = {n: new_p[n].tolist() for n in NAMES}
            break
        log("sandbox 失败 → 回传错误让模型改一次（attempt=%d）" % attempt)
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content":
                         "你的代码在沙盒里执行失败（或者违反约束），错误：\n%s\n原始代码：\n%s\n"
                         "请只输出一个新的 ```python ``` 代码块来修复（仍然只能用 numpy、只碰 "
                         "weights.npz / new_weights.npz、不能训练）。"
                         % (json.dumps(meta, ensure_ascii=False)[:1200], code)})
        record.setdefault("status", "failed")
    if record.get("status") != "ok":
        record.setdefault("status", "failed")
    with open(os.path.join(dirs["llm"], tag + ".json"), "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    return record


# --------------------------------------------------------------------------------------
# 其余 arm
# --------------------------------------------------------------------------------------
def random_prescription(p, presc_seed, frac=0.03):
    """随机处方：随机挑 3% 的标量参数，加高斯噪声（幅度按该张量自身的 std），方向随机"""
    rng = np.random.default_rng(presc_seed)
    q = {n: np.asarray(p[n], dtype=np.float64).copy() for n in NAMES}
    sizes = [q[n].size for n in NAMES]
    total = sum(sizes)
    k = max(1, int(round(frac * total)))
    picks = rng.choice(total, size=k, replace=False)
    for gi in picks:
        acc = 0
        for n, s in zip(NAMES, sizes):
            if gi < acc + s:
                pos = np.unravel_index(int(gi - acc), q[n].shape)
                sd = float(np.std(q[n]))
                q[n][pos] += rng.normal(0.0, 0.1 * sd if sd > 0 else 0.01)
                break
            acc += s
    return q, k


def random_prescription_matched(p, presc_seed, target_l2, frac=0.03):
    """补充对照 A7n：仍是 3% 条目 + 随机方向，但把总改动量放大到与 A5/A6 相同的 L2 范数，
    用来排除「A7 与 A5 只是改动力度不同」这一混淆。"""
    q, k = random_prescription(p, presc_seed, frac)
    cur = l2diff(q, p)
    if cur <= 0:
        return q, k, 0.0
    s = target_l2 / cur
    q = {n: p[n] + s * (q[n] - p[n]) for n in NAMES}
    return q, k, s


def a9_equal_budget(p_cont, X, y, target_l2, max_steps=200, lr=0.002, shuffle_seed=7):
    """等预算 SGD：用污染数据继续训，步数选到累计改动量最接近 target_l2（target 由 A5/A6 实测得出）"""
    torch.manual_seed(shuffle_seed)
    net = net_from(p_cont)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(shuffle_seed)
    best = (1, None, l2diff(params_of(net), p_cont), 0)
    for step in range(1, max_steps + 1):
        idx = torch.randperm(Xt.shape[0], generator=g)
        loss = F.binary_cross_entropy_with_logits(net(Xt[idx]), yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        cur = params_of(net)
        d = l2diff(cur, p_cont)
        if abs(d - target_l2) < abs(best[2] - target_l2):
            best = (step, cur, d, float(loss.item()))
        if d > target_l2 * 3 and step > 3:
            break
    return best  # (steps, params, l2, loss)


# --------------------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------------------
def main():
    global log
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--rhos", default="0.00,0.10,0.30")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()

    art = os.path.join(HERE, args.art)
    dirs = dict(art=art, llm=os.path.join(art, "llm_calls"), sandbox=os.path.join(art, "sandbox"),
                params=os.path.join(art, "params"))
    for p in dirs.values():
        os.makedirs(p, exist_ok=True)
    log = Log(os.path.join(art, "run.log"))
    torch.set_num_threads(4)

    rhos = [float(x) for x in args.rhos.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    log("=" * 100)
    log("S0 玩具实验启动 | art=%s | rhos=%s | seeds=%s | steps=%d lr=%g temperature=%g"
        % (art, rhos, seeds, args.steps, args.lr, args.temperature))
    log("设定：猫 N((+2,0),0.6) / 非猫 N((-2,0),0.6) / 狗 N((0,+2),0.6) 训练时标为正类；"
        "每档正样本 2000、负样本 2000；test_clean=猫1000 vs 非猫1000；test_hard=猫1000 vs (狗500+非猫500)")
    log("模型 2->16->16->1 tanh，参数 %s，合计 %d 个标量" %
        ({n: list(SHAPES[n]) for n in NAMES}, sum(int(np.prod(SHAPES[n])) for n in NAMES)))

    d = make_data()
    key, model = get_cfg()
    log("LLM 通路：model=%s key_present=%s env_file=%s（密钥原文不进任何产物）"
        % (model, bool(key), ENVFILE))
    log("API 路由：DEEPSEEK_TUNNEL=%r（new-5090 到 api.deepseek.com:443 直连 TCP 超时："
        "api.deepseek.com/www.deepseek.com/github.com/pypi.org 全部不可达，只有国内站点可通；"
        "因此用 ssh -R 反隧道把 127.0.0.1:18443 指到本机 TCP relay，远端仍以 SNI=api.deepseek.com "
        "做 TLS 握手并保持证书校验）" % os.environ.get("DEEPSEEK_TUNNEL", ""))
    if not key:
        log("!! 未找到 DEEPSEEK_API_KEY，A5/A6/A9 的相关步骤会标 failed")

    res_rows = []
    feas_rows = []

    def add_row(arm, rho, seed, sub, ev, delta_l2, dvc, cf, nch, note):
        res_rows.append(dict(arm=arm, rho="%.2f" % rho, seed=seed, sub_seed=sub,
                             acc_clean="%.6f" % ev["acc_clean"], acc_hard="%.6f" % ev["acc_hard"],
                             dog_fp="%.6f" % ev["dog_fp"], acc_val="%.6f" % ev["acc_val"],
                             val_hard_bacc="%.6f" % ev["val_hard_bacc"],
                             cat_recall_clean="%.6f" % ev["cat_recall_clean"],
                             delta_l2="%.6f" % delta_l2, delta_l2_vs_clean="%.6f" % dvc,
                             changed_frac="%.6f" % cf, n_changed=nch, note=note))
        log("RESULT arm=%s rho=%.2f seed=%d sub=%s acc_clean=%.4f acc_hard=%.4f dog_fp=%.4f "
            "val_hard_bacc=%.4f |dW|=%.4f |dW-Wclean|=%.4f changed=%.4f(%d) %s"
            % (arm, rho, seed, sub, ev["acc_clean"], ev["acc_hard"], ev["dog_fp"],
               ev["val_hard_bacc"], delta_l2, dvc, cf, nch, note))

    for rho in rhos:
        Xc, yc = train_set(d, rho)
        Xclean, yclean = train_set(d, 0.0)
        log("-" * 100)
        log("### rho=%.2f 训练集：正样本 %d（其中狗 %d、猫 %d）+ 负样本 %d"
            % (rho, int(yc.sum()), int(round(rho * N_POS_TR)), N_POS_TR - int(round(rho * N_POS_TR)),
               int((yc == 0).sum())))
        for seed in seeds:
            log(". " * 50)
            log(">>> rho=%.2f seed=%d 开始" % (rho, seed))
            init_p = init_params(10000 + seed)
            log("init_params(seed=%d) 完成：%s" % (10000 + seed,
                                                 {n: "%.4f" % float(np.abs(init_p[n]).mean()) for n in NAMES}))

            # ---- A0 干净训练（上界）
            p_a0, _ = train(Xclean, yclean, args.steps, args.lr, seed * 7919 + 1, init_p)
            ev = evaluate(p_a0, d)
            add_row("A0", rho, seed, "", ev, l2diff(p_a0, init_p),
                    l2diff(p_a0, p_a0), 0.0, 0, "clean_train_upper_bound")

            # ---- A1 污染训练（下界）
            p_a1, _ = train(Xc, yc, args.steps, args.lr, seed * 7919 + 2, init_p)
            ev = evaluate(p_a1, d)
            add_row("A1", rho, seed, "", ev, l2diff(p_a1, init_p), l2diff(p_a1, p_a0), 0.0, 0,
                    "contaminated_train_lower_bound")

            # ---- A2 从零用干净数据全量重训（同轮数，独立 shuffle 顺序）
            p_a2, _ = train(Xclean, yclean, args.steps, args.lr, seed * 7919 + 3, init_p)
            ev = evaluate(p_a2, d)
            add_row("A2", rho, seed, "", ev, l2diff(p_a2, init_p), l2diff(p_a2, p_a0), 0.0, 0,
                    "scratch_retrain_clean_same_steps")

            # ---- A3 污染后 500 条干净样本全参数微调
            rng = np.random.default_rng(555 + seed)
            idx = rng.choice(2000, size=250, replace=False)
            idx2 = rng.choice(2000, size=250, replace=False)
            Xft = np.vstack([d["cats_tr"][idx], d["noncats_tr"][idx2]])
            yft = np.concatenate([np.ones(250), np.zeros(250)])
            p_a3, _ = train(Xft, yft, 60, 0.003, seed * 13 + 5, p_a1)
            ev = evaluate(p_a3, d)
            cf3, nch3 = changed_frac(p_a3, p_a1)
            add_row("A3", rho, seed, "", ev, l2diff(p_a3, p_a1), l2diff(p_a3, p_a0), cf3, nch3,
                    "finetune500_clean_steps=60_lr=0.003")

            # ---- 机制分析：ΔW = W_contaminated - W_clean
            dW = {n: p_a1[n] - p_a0[n] for n in NAMES}
            frow, en = feasibility_row(dW, p_a0, p_a1, d)
            frow.update(dict(rho="%.2f" % rho, seed=seed))
            feas_rows.append({k: (("%.6f" % frow[k]) if isinstance(frow[k], float) else frow[k])
                              for k in FEAS_COLS})
            log("FEAS rho=%.2f seed=%d rank1_energy=%.4f rank4_energy=%.4f cos_dog_dir=%.4f "
                "principal_angle=%.4f(%.2f deg) |dW|=%.4f"
                % (rho, seed, frow["delta_rank1_energy"], frow["delta_rank4_energy"],
                   frow["cos_dog_dir"], frow["principal_angle"], frow["principal_angle_deg"],
                   frow["delta_l2_total"]))
            for n in MAT_LAYERS:
                log("      ΔW[%s] 奇异值=%s  r1=%.4f r4=%.4f ||ΔW||=%.4f"
                    % (n, np.array2string(en[n]["sv"][:5], precision=4), en[n]["r1"], en[n]["r4"],
                       en[n]["norm"]))
            log("      狗方向 g=(%.4f, %.4f)；猫/狗隐层第一主方向 cos=%.4f（%.2f 度）"
                % (frow["g_dog_x"], frow["g_dog_y"], frow["principal_angle"], frow["principal_angle_deg"]))
            np.savez(os.path.join(dirs["params"], "rho%.2f_seed%d.npz" % (rho, seed)),
                     **{"a0_" + n: p_a0[n] for n in NAMES},
                     **{"a1_" + n: p_a1[n] for n in NAMES})

            # ---- A10 oracle 方向手术（sweep 0.25/0.5/1.0；用验证集 hard 平衡准确率选步长，不碰 test）
            sweep = {}
            for s in (0.25, 0.5, 1.0):
                q = {n: p_a1[n] - s * dW[n] for n in NAMES}
                ev_s = evaluate(q, d)
                sweep[s] = (q, ev_s)
                cf_s, nch_s = changed_frac(q, p_a1)
                add_row("A10_sweep_s%.2f" % s, rho, seed, "", ev_s, l2diff(q, p_a1),
                        l2diff(q, p_a0), cf_s, nch_s, "oracle_dW_step=%.2f" % s)
            best_s = max(sweep, key=lambda s: sweep[s][1]["val_hard_bacc"])
            q, ev_s = sweep[best_s]
            cf_s, nch_s = changed_frac(q, p_a1)
            add_row("A10", rho, seed, "", ev_s, l2diff(q, p_a1), l2diff(q, p_a0), cf_s, nch_s,
                    "oracle_best_step=%.2f_selected_on_val_hard_bacc" % best_s)
            log("A10 选步长：%s（按验证集 hard 平衡准确率选）→ 用 %.2f"
                % ({("%.2f" % s): round(sweep[s][1]["val_hard_bacc"], 4) for s in sweep}, best_s))

            # ---- A5 / A6 LLM 手术
            surg = {}
            for arm, sys_p, tail in (("A5", SYS_A5, PROMPT_A5_TAIL), ("A6", SYS_A6, PROMPT_A6_TAIL)):
                if args.no_llm or not key:
                    log("%s rho=%.2f seed=%d 跳过（no_llm 或缺失密钥）" % (arm, rho, seed))
                    add_row(arm, rho, seed, "", dict(acc_clean=float("nan"), acc_hard=float("nan"),
                                                    dog_fp=float("nan"), acc_val=float("nan"),
                                                    val_hard_bacc=float("nan"),
                                                    cat_recall_clean=float("nan")),
                            0, 0, 0, 0, "skipped_or_failed")
                    continue
                t0 = time.time()
                rec = llm_surgery(key, model, arm, sys_p, tail, p_a1, rho, seed, args.temperature, dirs)
                dt_all = time.time() - t0
                if rec.get("status") == "ok":
                    new_p = {n: np.asarray(rec["new_params"][n], dtype=np.float64) for n in NAMES}
                    ev = evaluate(new_p, d)
                    cf, nch = changed_frac(new_p, p_a1)
                    add_row(arm, rho, seed, "", ev, l2diff(new_p, p_a1), l2diff(new_p, p_a0), cf, nch,
                            "llm_ok_calls=%d_total_s=%.1f" % (len(rec["attempts"]), dt_all))
                    surg[arm] = (new_p, l2diff(new_p, p_a1))
                else:
                    log("%s rho=%.2f seed=%d 失败：status=%s error=%s"
                        % (arm, rho, seed, rec.get("status"), rec.get("error")))
                    add_row(arm, rho, seed, "", dict(acc_clean=float("nan"), acc_hard=float("nan"),
                                                    dog_fp=float("nan"), acc_val=float("nan"),
                                                    val_hard_bacc=float("nan"),
                                                    cat_recall_clean=float("nan")),
                            0, 0, 0, 0, "llm_%s" % rec.get("status"))

            # ---- A7 随机处方（5 个随机种子）
            for sub in range(5):
                q7, k7 = random_prescription(p_a1, 1000 + 17 * seed + sub)
                ev = evaluate(q7, d)
                cf7, nch7 = changed_frac(q7, p_a1)
                add_row("A7", rho, seed, sub, ev, l2diff(q7, p_a1), l2diff(q7, p_a0), cf7, nch7,
                        "random_%d_entries" % k7)

            # ---- A9 等预算 SGD（budget = A5/A6 实测改动量的中位数；无则用 A3 的改动量）
            if surg:
                target = float(np.median([v[1] for v in surg.values()]))
                note9 = "budget_from_A5A6_median"
            else:
                target = l2diff(p_a3, p_a1)
                note9 = "budget_from_A3_fallback"
            steps9, p_a9, l29, loss9 = a9_equal_budget(p_a1, Xc, yc, target)
            ev = evaluate(p_a9, d)
            cf9, nch9 = changed_frac(p_a9, p_a1)
            add_row("A9", rho, seed, "", ev, l29, l2diff(p_a9, p_a0), cf9, nch9,
                    "sgd_steps=%d_lr=0.002_target_l2=%.4f_%s" % (steps9, target, note9))
            log("A9 等预算：target|dW|=%.4f → 选第 %d 步（|dW|=%.4f，loss=%.4f）"
                % (target, steps9, l29, loss9))

            # ---- A7n 补充对照：与 A5/A6 同 L2 范数的随机处方（排除"力度不同"这一混淆）
            for sub in range(5):
                q7n, k7n, sc = random_prescription_matched(p_a1, 1000 + 17 * seed + sub, target)
                ev = evaluate(q7n, d)
                cf7n, nch7n = changed_frac(q7n, p_a1)
                add_row("A7n", rho, seed, sub, ev, l2diff(q7n, p_a1), l2diff(q7n, p_a0), cf7n, nch7n,
                        "random_norm_matched_%d_entries_scale=%.2f" % (k7n, sc))

            # 落盘（每完成一个 (rho, seed) 就写一次，防止中途挂掉丢数据）
            with open(os.path.join(art, "results.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=RES_COLS)
                w.writeheader()
                w.writerows(res_rows)
            with open(os.path.join(art, "feasibility.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=FEAS_COLS)
                w.writeheader()
                w.writerows(feas_rows)

    log("=" * 100)
    log("汇总：results.csv %d 行（含表头 %d 行），feasibility.csv %d 行，llm_calls %d 个文件"
        % (len(res_rows) + 1, len(res_rows) + 1, len(feas_rows) + 1, len(os.listdir(dirs["llm"]))))
    log("产物：%s" % art)
    log("S0_OK")


if __name__ == "__main__":
    main()
