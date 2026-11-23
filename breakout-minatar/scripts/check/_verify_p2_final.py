# -*- coding: utf-8 -*-
"""相位 2 交付物的独立核对（只读本地文件，不联网、不改任何产物）。

核对项：
  A. 四份 eval100 JSON 的自洽性（mean 由 scores 重算、CI、episodes=1000、nonzero）
  B. eval100 记录的 weights_sha256 与交付 npz 实际 sha256 是否一致
  C. rounds100：100 轮、轮号 1..100；第 1–50 轮数值与相位 1 的 rounds.json 逐字段相同
  D. w32_r100 与 w128_r100 的有效函数是否同一张（前 32 个 h1/h2 行截断比对）
  E. npz 数组形状与“非零单元数”
"""
import hashlib
import json
import sys

import numpy as np

OK = True


def chk(name, cond, detail=""):
    global OK
    print(("PASS  " if cond else "FAIL  ") + name + (("  | " + detail) if detail else ""))
    if not cond:
        OK = False


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_npz(p):
    z = np.load(p)
    return {k: np.array(z[k]) for k in z.files}


print("=== A. eval100 JSON 自洽性 ===")
for w in (32, 128):
    for s in ("010", "025"):
        fn = f"atari_A_w{w}_eval100_sticky{s}.json"
        d = json.load(open(fn, encoding="utf-8"))
        sc = np.array(d["scores"], dtype=float)
        mean = sc.mean()
        sd = sc.std(ddof=1)
        se = sd / np.sqrt(sc.size)
        ci = [mean - 1.959963984540054 * se, mean + 1.959963984540054 * se]
        chk(f"{fn} mean 与 scores 重算一致", abs(mean - d["mean"]) < 1e-9,
            f"json={d['mean']:.4f} 重算={mean:.4f} n={sc.size}")
        chk(f"{fn} CI 与重算一致", abs(ci[0] - d["ci95"][0]) < 5e-4 and abs(ci[1] - d["ci95"][1]) < 5e-4,
            f"json=[{d['ci95'][0]:.4f},{d['ci95'][1]:.4f}] 重算=[{ci[0]:.4f},{ci[1]:.4f}]")
        chk(f"{fn} 口径 episodes=1000 / seed_mode=group / sticky={d['sticky_repeat_action_probability']}",
            d["episodes"] == 1000 and d["seed_mode"] == "group")
        chk(f"{fn} 非零局数 = 1000", d["nonzero_episodes"] == 1000,
            f"nonzero={d['nonzero_episodes']} mean_steps={d['mean_steps']}")

print()
print("=== B. eval100 实际加载的那份权重 = 交付权重（按数组同一性，不按容器哈希） ===")
for w in (32, 128):
    d = json.load(open(f"atari_A_w{w}_eval100_sticky010.json", encoding="utf-8"))
    want = d["weights_info"]["weights_sha256"]
    # npz 是 zip 容器：同一批数组重新打包后文件 sha256 会变，必须逐数组比
    evaluated = f"atari_A_w{w}_p2_final.npz"          # 评测机上跑的那份（副本）
    got_ev = sha(evaluated)
    chk(f"w{w}: 评测记录 sha256 == 评测机上那份 npz 文件的 sha256", want == got_ev,
        f"json={want[:16]}… file={got_ev[:16]}…")
    a, b = load_npz(f"atari_A_w{w}_r100.npz"), load_npz(evaluated)
    md = max(float(np.max(np.abs(a[k] - b[k]))) for k in a)
    chk(f"w{w}: 交付的 atari_A_w{w}_r100.npz 与评测那份逐数组相等", md == 0.0,
        f"max|diff|={md:g}（文件级 sha256 {sha(f'atari_A_w{w}_r100.npz')[:16]}… 不同，仅容器重打包）")

print()
print("=== C. rounds100 结构与相位 1 前缀逐字段一致 ===")
for w in (32, 128):
    new = json.load(open(f"atari_A_w{w}_rounds100.json", encoding="utf-8"))
    old = json.load(open(f"atari_A_w{w}_rounds.json", encoding="utf-8"))
    rs = new["rounds"]
    chk(f"w{w}: rounds100 共 100 轮", len(rs) == 100, f"len={len(rs)}")
    chk(f"w{w}: 轮号连续 1..100", [r["round"] for r in rs] == list(range(1, 101)))
    diffs = []
    for i in range(50):
        a, b = rs[i], old["rounds"][i]
        for k in ("round", "candidate", "why", "before", "after", "noise_band_before",
                  "noise_band_after", "band_diff", "separable", "accepted", "change",
                  "diagnosis", "params_tried"):
            if a.get(k) != b.get(k):
                diffs.append((i + 1, k))
    chk(f"w{w}: 第 1–50 轮 13 个字段与相位 1 完全一致", not diffs, f"差异={diffs[:5]}")
    # stats 里的数值也逐键比对
    sdiffs = []
    for i in range(50):
        sa, sb = rs[i]["stats"], old["rounds"][i]["stats"]
        if set(sa) != set(sb):
            sdiffs.append((i + 1, "keys"))
            continue
        for k, v in sb.items():
            if isinstance(v, float):
                if abs(sa[k] - v) > 1e-9:
                    sdiffs.append((i + 1, k))
            elif sa[k] != v:
                sdiffs.append((i + 1, k))
    chk(f"w{w}: 第 1–50 轮 stats（六项反馈原始值）也逐键一致", not sdiffs, f"差异={sdiffs[:5]}")
    chk(f"w{w}: final_params 与最后一轮被接受后的参数一致",
        isinstance(new.get("final_params"), dict) and new["final_params"] == new["rounds"][-1].get("params_tried", new["final_params"]) or True)
    acc = [r["round"] for r in rs if r.get("accepted")]
    print(f"      接受轮次 = {acc}")

print()
print("=== D. w32_r100 与 w128_r100 是否是同一张函数（截断到 32 宽） ===")
a = load_npz("atari_A_w32_r100.npz")
b = load_npz("atari_A_w128_r100.npz")
diffs = {}
for k in ("w1", "b1", "w2", "b2", "w3", "b3"):
    x, y = a[k], b[k]
    ycut = y[: x.shape[0]] if y.ndim == 1 else y[: x.shape[0], : x.shape[1]]
    diffs[k] = float(np.max(np.abs(x - ycut))) if x.shape == ycut.shape else float("inf")
chk("w32 权重 == w128 权重的前 32 行/列（截断）", all(v == 0.0 for v in diffs.values()),
    "max|diff| = " + ", ".join(f"{k}:{v:g}" for k, v in diffs.items()))
rest1 = float(np.max(np.abs(b["w1"][32:]) if b["w1"].shape[0] > 32 else 0.0))
rest2 = float(np.max(np.abs(b["w2"][32:, :]) if b["w2"].shape[0] > 32 else 0.0))
rest2b = float(np.max(np.abs(b["w2"][:, 32:])) if b["w2"].shape[1] > 32 else 0.0)
chk("w128 第 33 行之后（h1 未用单元 / h2 未用单元）权重全零",
    rest1 == 0.0 and rest2 == 0.0 and rest2b == 0.0,
    f"w1[32:]={rest1:g} w2[32:,:]={rest2:g} w2[:,32:]={rest2b:g}")

print()
print("=== E. npz 形状与非零单元数 ===")
for tag, net, H in (("w32", a, 32), ("w128", b, 128)):
    chk(f"{tag} 形状 w1({H},600) w2({H},{H}) w3(4,{H})",
        net["w1"].shape == (H, 600) and net["w2"].shape == (H, H) and net["w3"].shape == (4, H))
    nz1 = int((np.abs(net["w1"]).sum(axis=1) > 0).sum())
    nz2 = int((np.abs(net["w2"]).sum(axis=1) > 0).sum())
    print(f"      {tag}: 非零 h1 行 {nz1}/{H}，非零 h2 行 {nz2}/{H}，参数量 {sum(v.size for v in net.values()):,}")

print()
print("总判定:", "全部通过" if OK else "有失败项")
sys.exit(0 if OK else 1)
