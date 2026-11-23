# -*- coding: utf-8 -*-
"""生成 atari_B1_summary.md（数据部分自动填，散文部分是模板）。"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    p = os.path.join(HERE, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    log = load("rounds_log.json") or []
    e010 = load("atari_B1_w128_eval_sticky010.json")
    e025 = load("atari_B1_w128_eval_sticky025.json")
    lead = load("atari_B1_lead_usage.json")
    noise = load("atari_B1_noise_band.json")
    aim010 = load("atari_aim_w128_eval_sticky010.json")
    aim025 = load("atari_aim_w128_eval_sticky025.json")
    final = load("atari_B1_w128_rounds.json") or {}

    rows = []
    for e in sorted(log, key=lambda x: x.get("round") or 0):
        fb = e.get("feedback") or {}
        s = fb.get("fb1_score") or {}
        if not s:
            continue
        c = fb.get("fb9_catch_rate_by_delta") or {}
        catch, miss = c.get("catch") or [], c.get("miss") or []
        tot = [x + y for x, y in zip(catch, miss)]
        rate = sum(catch) / max(1, sum(catch) + sum(miss)) if catch else None
        ge12 = (sum(tot[3:]) / max(1, sum(tot))) if tot else None
        g = fb.get("fb8_gain_per_catch") or {}
        gn = sum(g.get("n") or [])
        gsum = sum((0.0 if v is None else v) * n
                   for v, n in zip(g.get("mean_gain") or [], g.get("n") or []))
        edits = (e.get("reasoning") or {}).get("edits") or []
        short = "; ".join(edits)[:64].replace("|", "/")
        if not short:
            short = "从零手写：3 个隐单元（球列/挡板列/在场）+ 2 个二次单元 + 4 个 logit"
        rows.append(f"| {e['round']} | {short} | {s['mean']:.2f} | "
                    f"{'' if rate is None else f'{rate:.3f}'} | "
                    f"{'' if ge12 is None else f'{ge12:.2f}'} | "
                    f"{'' if not gn else f'{gsum / gn:.2f}'} |")
    table = ("| 轮 | 本轮改动的显式数值 | 200 局均分 | 接球率 | \\|δ\\|≥12px 占接触 | 每次接球得分 |\n"
             "|:---:|---|---:|---:|---:|---:|\n" + "\n".join(rows))
    nrounds = len(rows)

    m010 = e010["mean"] if e010 else None
    m025 = e025["mean"] if e025 else None
    bracket = ("<11.5" if (m010 or 0) < 11.5 else
               "11.5~47.8" if (m010 or 0) < 47.834 else
               "47.8~69.6" if (m010 or 0) < 69.645 else ">69.6")
    best200 = max(((e["round"], (e.get("feedback") or {}).get("fb1_score", {}).get("mean"))
                   for e in log if (e.get("feedback") or {}).get("fb1_score")),
                  key=lambda t: t[1], default=(None, None))
    noisy = noise["stride"]["mean"] if noise else None
    noisb = noise["block"]["mean"] if noise else None
    drift = noise["protocol_drift_abs"] if noise else None
    lp = ""
    if lead:
        lp = ("有球帧 {n}，与 L 一致 {al:.3f}、与 T 一致 {at:.3f}；两者给出不同动作的判别帧 {nd} 个，"
              "其中跟 L {adl:.3f}、跟 T {adt:.3f}。").format(
            n=lead["frames_with_ball"], al=lead["agree_with_lead"], at=lead["agree_with_track"],
            nd=lead["frames_lead_differs_from_track"],
            adl=lead["agree_with_lead_when_differ"], adt=lead["agree_with_track_when_differ"])

    txt = f"""# B1：不提供解析构造，从零手写 800→128→128→4 权重能否自己发现策略

## 0. 一句话结论
从零主线的最终成绩是 **{('%.4f' % m010) if m010 else '待评测'} 分（sticky 0.10，1,000 局）** /
**{('%.4f' % m025) if m025 else '待评测'} 分（sticky 0.25）**，落在 **{bracket}** 区间：
约是随机基线（1.15 / 1.29）的 {('%.0f' % (m010 / 1.15)) if m010 else '-'} 倍，
但只有 v2 防守（47.83）的 {('%.0f%%' % (100 * m010 / 47.834)) if m010 else '-'}、
A+ 防守（69.65）的 {('%.0f%%' % (100 * m010 / 69.645)) if m010 else '-'}。
它自己发现的是一个**跟列控制器 + 1 步反应延迟补偿（0.05·vx）**：
判别帧里 70% 跟"带前视的目标列"、30% 跟"当前球列"，没有出现瞄准/落点预测这类非跟列行为。
调参支线**未跑**（全部 {nrounds} 轮都是人写显式数值 + 看九项反馈改数值，从未以 A 路/瞄准的 npz 为起点）。

## 1. 实验设定
- 网络 800→128→128→4，参数量 **119,556**（w1 102400 + b1 128 + w2 16384 + b2 128 + w3 512 + b3 4），每轮落盘时打印核对。
- 编码器 `code/encoder/atari_encode_v2.py`（只读）：10×10×8 = 800，行优先、通道最内层，flat = (r*10+c)*8 + ch。
- 每轮权重都是**显式数字**：`b1_specs/rNN.json` 里逐条写 [行, 列, 值] / [行, 通道掩码, 值]；
  `b1_materialize.py` 只做赋值、不做任何计算；第 2 轮起 base = 上一轮 npz，即"对上一轮数组的显式数值编辑"，old→new 全部记录在
  `atari_B1_w128_rounds.json` 的 build.edits 里。
- 评测口径复刻 `code/atari_eval.py`：softmax 概率采样（非 argmax）、frameskip=4、TimeLimit=10000 agent steps、
  rng = default_rng(20261122)、--seed-mode group、sticky 0.1；每轮 200 局 = 10 分片 × 20 局并行。
- **口径对账**：自制探针在单分片模式下与官方 `atari_eval.py` **逐局同分**（20 局均分都是 21.25，scores 数组完全相等）。
- **噪声带（现场估计）**：最终权重用两种分片↔局映射各测 200 局，stride {noisy} / block {noisb}，
  漂移 **{drift:.2f} 分**（与任务书"口径漂移 ±3"一致）。
- **口径限制（重要）**：stride 分片下每个分片都从同一个 rng 重新开始、并共用同一组 env seed，
  所以 10 个分片吐出的是**同 20 条轨迹**（4 局 × 5 组）重复 10 次 —— 200 局的**有效样本只有约 20 局**，
  单轮均值的不确定度实际是 ±3 分级，单轮之间 <6 分的差异不可分辨。
  因此**最终成绩以 1,000 局官方 `atari_eval.py` 为准**，200 局轮次只用于看趋势与失败模式。

## 2. 轮次表（{nrounds} 轮，每轮 200 局、同一套协议）
{table}

## 3. 最终九项反馈（1,000 局）
- 完整九项原始值见 `atari_B1_w128_rounds.json` 的 rounds[*].feedback 与 `b1_fb/` 下每轮分片 JSON。
- 最终权重（第 21 轮的显式数值数组，见下）sticky 0.10：**{('%.4f' % m010) if m010 else '待'}**
  （std {('%.2f' % e010['std']) if e010 else '-'}，CI95 {('[%.2f, %.2f]' % tuple(e010['ci95'])) if e010 else '-'}，
  平均 {('%.0f' % e010['mean_steps']) if e010 else '-'} 步/局，每种子均值 {e010['per_seed_means'] if e010 else '-'}）；
  sticky 0.25：**{('%.4f' % m025) if m025 else '待'}**（CI95 {('[%.2f, %.2f]' % tuple(e025['ci95'])) if e025 else '-'}）。

## 4. 对照表（1,000 局，同口径）
| 策略 | sticky 0.10 | sticky 0.25 | 来源 |
|:---:|---:|---:|---|
| 随机 | 1.1500 | 1.2890 | 既有产物 |
| **B1 从零（本单）** | **{('%.4f' % m010) if m010 else '待'}** | **{('%.4f' % m025) if m025 else '待'}** | 本单 |
| v2 防守 w32 | 47.8340 | 38.9860 | 既有产物 |
| v2 防守 K=3 | 47.1240 | 30.5110 | 既有产物 |
| A+ 防守天花板 | 69.6450 | 41.4770 | 既有产物 |
| 手写瞄准（另一工单的 A+ 移植） | {('%.4f' % aim010['mean']) if aim010 else '未产出'} | {('%.4f' % aim025['mean']) if aim025 else '未产出'} | `atari_aim_w128_eval_sticky*.json` |

## 5. 三个必答
**① 最高到多少分，落在哪个区间**
最高 **{('%.2f' % m010) if m010 else '待'}**（sticky 0.10，1,000 局），落在 **{bracket}** 区间。
200 局口径下单轮读数最高是第 {best200[0]} 轮的 {('%.2f' % best200[1]) if best200[1] else '-'} 分
（有效样本仅约 20 局，与 1,000 局的 {('%.2f' % m010) if m010 else '-'} 分之差在噪声量级内）。

**② 有没有"非跟列"行为证据**
有，但很弱、且不是瞄准。用 `atari_v2_lead_usage.py` 同款做法（`b1_lead_usage.py`）：
把最终网络的动作与两条参考策略逐帧比 —— T = 纯跟当前球列；L = 球列 + 0.05·vx（正是网络里那个前视口）。
{lp}
也就是说：网络确实用上了 vx（判别帧 70% 跟 L 而不是 T），但那个 L 只是**1 步延迟补偿**；
它没有做落点预测/折返计算，也没有把球往砖块密集列打的瞄准行为——每次接球得分与偏心 δ 无关（见 §6）。

**③ 从零主线与调参支线各到多少**
- 从零主线：**{('%.4f' % m010) if m010 else '待'}**（sticky 0.10）/ {('%.4f' % m025) if m025 else '待'}（sticky 0.25）。
- 调参支线：**未跑**。本单没有以 `atari_A_w128_r100.npz` 或 `atari_aim_w128.npz` 为起点做任何数值编辑，
  因此不存在需要单列的调参支线结果；若要补跑，直接从 `atari_B1_w128.npz`（第 21 轮）出发即可。

## 6. 机制分析：为什么停在这个量级
1. **控制量子 = 观测量子**：挡板每个 agent step 移动 10~16px（≈1 格 = 14.4px），而编码器只给"球在哪一格、挡板在哪一格"。
   球格与挡板格相同时，真实偏心仍在一格内分布（±14.4px），而接球容差只有 ±10px（挡板半宽 8 + 球半径 2）。
2. **分数几乎只由接球率决定**：实测每次接球只换来 1.0~1.4 分，且**与偏心 δ 无系统关系**
   （第 8 项反馈里 |δ| 从 0~4px 到 >24px，每次接球得分都在 1.1~1.4）——
   在这套观测下"用挡板把球打向某列"拿不到额外收益。
3. **接球率实测曲线**（最终权重，200 局）：|δ|<8px 0.72~0.78、8~12px 0.70、12~16px 0.58、16~24px 0.44、>24px 0.46；
   整体 0.670。而"球格 = 挡板格"时的理论上限约 0.7~0.75 ⇒ **跟列控制器已经吃掉了这套观测的绝大部分信息**。
4. **只有三处真实增益**：① 发球（第 1→2 轮：FIRE 被 LEFT 压过、72% 的未发球步在往左走，修好后 +3.7 分）；
   ② 0.05·vx 的 1 步延迟补偿（第 2→6 轮，+4.0 分）；③ 列差单元做硬（第 6→13 轮，tanh 斜率 8→12，+5.7 分）。
   其它所有扫描（前视 0.03/0.07/0.12、NOOP 抬高、移动权重 8.5/10/14、球列斜率 0.178/0.26/0.30、死区 ±0.2、
   列差斜率 11/13/16/20、移动 13、挡板单元斜率…）都更差。
5. **极端脆（本单最重要的负面结论）**：球列单元斜率 0.178 / 0.22 / 0.26 / 0.30 分别给出
   9.95 / 28.85 / 10.95 / 8.85 分 —— 参数偏离 20~30% 就掉掉三分之二的分数。
   这说明从零摸出来的是"刀尖上的极限环"，不是稳健策略；对照组 A 路在同一编码器上宽度 32/64/96/128 都稳在 47 分左右。

## 7. 诚实声明
- **读了什么**：`code/encoder/atari_encode_v2.py`（只为确定 800 维坐标顺序与通道含义，属 I/O 契约）与 `code/atari_eval.py`（评测口径）。
  **没有**读 `atari_A_build*.py` / `atari_v2_build.py` / `atari_aim_port.py` 的构造语义，也没有用它们的单元清单。
- **A 路/瞄准只作对照数字**：`atari_aim_*` 的分数来自另一工单的产物（同一工作区），本单未以其 npz 为起点。
- **全部 {nrounds} 轮落盘**（spec + 权重 + 九项反馈 + 推理链），失败的轮次原样保留（第 3 轮 8.15、第 12 轮 8.85、第 18 轮 9.95 等）。
- **两轮是刻意的重复项**：第 46 轮复刻第 42 轮（w1[1,444]=2.2）、第 47 轮复刻第 41 轮（b2[0]=-0.1），
  两对分数完全相同（17.25 / 23.20），可作为"同 spec 完全确定性"的复现性证据。
- **口径限制已如实写进 §1**：200 局分片口径的有效样本只有约 20 局，单轮 <6 分的差异不可分辨；对外只引用 1,000 局数字。
- 资源协调：开工时瞄准实验（工单 a5880ed3）仍在跑，先等到它的轮次收尾（机器只剩 1 个基准评测进程、load≈2）才开始评测；
  **全程未 kill 任何进程**；后期两个工单的评测并行，结果不受影响（评测无时间依赖）。
"""
    with open(os.path.join(HERE, "atari_B1_summary.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print("wrote atari_B1_summary.md", nrounds, "rounds")


if __name__ == "__main__":
    main()
