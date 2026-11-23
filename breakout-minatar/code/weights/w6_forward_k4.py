#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w6_dsh_k4 的最终前向自检：用 MinAtar Breakout 的真实合法 state 跑一遍 600→32→32→6。

为什么不 import minatar：本机没有装 minatar 包（`python -c "import minatar"` 报
ModuleNotFoundError，Anaconda 全部 env 与 site-packages 里都没有），但仓库里有作者原版
`code/env/minatar_breakout.py`（Kenny Young / Tian Tian 的 Env 实现，未改动，脚本会打印它的 md5）。
这里按文件路径加载该 Env 生成合法 state，再用未修改的 `code/env/encode6.py` 编码成 600 维。

输出：w6_forward_check.json（w6_build_k4.py 会把它回填进 diag 与过程日志）。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CODE = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\code")
NPZ = ROOT / "w6_dsh_k4.npz"
OUT = ROOT / "w6_forward_check.json"
N_STATES = 200


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    mb = load_module("minatar_breakout_vendored", CODE / "minatar_breakout.py")
    enc = load_module("encode6_unmodified", CODE / "encode6.py")
    md5_mb = hashlib.md5((CODE / "minatar_breakout.py").read_bytes()).hexdigest()
    md5_enc = hashlib.md5((CODE / "encode6.py").read_bytes()).hexdigest()

    z = np.load(NPZ)
    w1, b1, w2, b2, w3, b3 = (z[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3"))
    n_param = w1.size + b1.size + w2.size + b2.size + w3.size + b3.size
    param_check = {
        "w1": list(w1.shape), "b1": list(b1.shape), "w2": list(w2.shape),
        "b2": list(b2.shape), "w3": list(w3.shape), "b3": list(b3.shape),
        "n_param": int(n_param), "n_param_expected": 20486,
        "all_float64": bool(all(a.dtype == np.float64 for a in (w1, b1, w2, b2, w3, b3))),
        "ok": bool(n_param == 20486 and all(a.dtype == np.float64
                                            for a in (w1, b1, w2, b2, w3, b3))),
    }

    # ---- 用作者原版 Env 生成合法 state ----
    states, ball_cols, pad_cols = [], [], []
    seed = 0
    while len(states) < N_STATES and seed < 400:
        env = mb.Env()
        env.random = np.random.RandomState(seed)
        env.reset()
        rng = np.random.RandomState(10000 + seed)
        while not env.terminal and len(states) < N_STATES:
            s = env.state()
            states.append(s.copy())
            ball = np.argwhere(s[:, :, 1])
            pad = np.argwhere(s[:, :, 0])
            ball_cols.append(int(ball[0][1]) if len(ball) else -1)
            pad_cols.append(int(pad[0][1]) if len(pad) else -1)
            env.act(int(rng.randint(6)))
        seed += 1

    X = np.stack([enc.flatten(enc.encode(s)) for s in states])
    h1 = np.tanh(X @ w1.T + b1)
    h2 = np.tanh(h1 @ w2.T + b2)
    logits = h2 @ w3.T + b3
    L = np.asarray(logits, dtype=np.float64)
    delta = np.asarray(ball_cols) - np.asarray(pad_cols)

    diff = L[:, 3] - L[:, 1]          # 右 − 左
    corr = float(np.corrcoef(diff, delta)[0, 1]) if diff.std() > 0 and delta.std() > 0 else 0.0
    nonzero = delta != 0
    sign_agree = float((np.sign(diff[nonzero]) == np.sign(delta[nonzero])).mean()) if nonzero.any() else 0.0
    pick = np.argmax(L, axis=1)
    hist = {str(a): int((pick == a).sum()) for a in range(6)}

    out = {
        "state_source": ("MinAtar Breakout 作者原版 Env（%s，md5=%s）随机动作采样；"
                         "编码用 code/env/encode6.py（md5=%s，未修改）"
                         % (str(CODE / 'minatar_breakout.py'), md5_mb, md5_enc)),
        "n_states": int(L.shape[0]),
        "logit_std": round(float(L.std()), 6),
        "logit_std_per_action": [round(float(L[:, a].std()), 6) for a in range(6)],
        "logit_mean_per_action": [round(float(L[:, a].mean()), 6) for a in range(6)],
        "left_right_response": {
            "corr": round(corr, 6),
            "sign_agree": round(sign_agree, 6),
            "mean_diff_ball_right": round(float(diff[delta > 0].mean()), 4) if (delta > 0).any() else 0.0,
            "mean_diff_aligned": round(float(diff[delta == 0].mean()), 4) if (delta == 0).any() else 0.0,
            "mean_diff_ball_left": round(float(diff[delta < 0].mean()), 4) if (delta < 0).any() else 0.0,
            "n_ball_right": int((delta > 0).sum()),
            "n_aligned": int((delta == 0).sum()),
            "n_ball_left": int((delta < 0).sum()),
        },
        "action_hist": hist,
        "param_check": param_check,
        "h1_abs_mean": round(float(np.abs(h1).mean()), 6),
        "h1_saturated_frac": round(float((np.abs(h1) > 0.99).mean()), 6),
        "h2_abs_mean": round(float(np.abs(h2).mean()), 6),
        "h2_saturated_frac": round(float((np.abs(h2) > 0.99).mean()), 6),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("state 数：%d（seed 0..%d）" % (out["n_states"], seed - 1))
    print("参数核对：%d / 20486，全 float64：%s"
          % (n_param, param_check["all_float64"]))
    print("logit_std：%.6f（阈值 0.01）" % out["logit_std"])
    print("每个动作 logit 均值：%s" % out["logit_mean_per_action"])
    print("左右响应：corr=%.4f 符号一致率=%.4f" % (corr, sign_agree))
    r = out["left_right_response"]
    print("logit[3]−logit[1]：球在右 %.3f／对齐 %.3f／球在左 %.3f（n=%d/%d/%d）"
          % (r["mean_diff_ball_right"], r["mean_diff_aligned"], r["mean_diff_ball_left"],
             r["n_ball_right"], r["n_aligned"], r["n_ball_left"]))
    print("贪心动作分布：%s" % hist)
    print("h1 |mean|=%.4f 饱和比 %.4f；h2 |mean|=%.4f 饱和比 %.4f"
          % (out["h1_abs_mean"], out["h1_saturated_frac"],
             out["h2_abs_mean"], out["h2_saturated_frac"]))


if __name__ == "__main__":
    main()
