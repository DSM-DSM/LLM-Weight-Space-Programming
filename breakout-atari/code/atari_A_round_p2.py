#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A 路 w32 档第 51–100 轮续跑器（p2）：把「撞墙折返落点镜像族」塞进 32 个单元。

与 atari_A_round.py 的关系
--------------------------
评测口径**完全复用** atari_A_round.evaluate（同一 frameskip=4、TimeLimit(10000)、
5 组 × 40 局、seed=1000..1004、sticky=0.1、rng=default_rng(20261122)、softmax 采样），
所以第 51 轮起的均分与第 1–50 轮、与 atari_eval.py --episodes 200 逐位可比。
不复制、不重写评测代码，只 import。

起点
----
atari_A_w32_rounds.json 的 final_params（第 50 轮定稿），**不重新初始化、不重跑前 50 轮**；
开跑前先用这些参数重建权重并与 atari_A_w32.npz 逐数组比对（必须全等，否则拒绝开跑）。

每轮决策
--------
候选按计划表逐个尝试（每轮只改一处）：
    band = 1.96·sqrt(se_before² + se_after²)
    after − before > band 才接受，否则回滚；band 每轮由该轮实测 sd 现场估计。

用法（远端）
    /data2/envs/atari/bin/python atari_A_round_p2.py \
        --base-rounds /data2/atari_work/a/out50/atari_A_w32_rounds.json \
        --base-npz   /data2/atari_work/a/out50/atari_A_w32.npz \
        --start 51 --end 100 --episodes 200 --sticky 0.1 \
        --outdir /data2/atari_work/a/p2out
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

import atari_A_build as AB
import atari_A_build_p2 as P2
import atari_A_round as AR

Z95 = AR.Z95


# ------------------------------------------------------------------ 计划表
def plan_fold():
    """镜像族打开后的 50 个候选（每轮一处）。"""
    C = []

    def add(name, why, **kv):
        C.append(dict(name=name, why=why, set=kv))

    # —— 0. 结构悬案：32 单元装不装得下 ——
    add("w128_fold_cfg", "把 w64/96/128 的镜像族配置整份移植到 32 档（族表 + k_s=16 + lead_const=0，"
                         "三者是同一套构造常数）：32 档用 24/32 个 h1 单元",
        use_folds=True, k_s=16.0, lead_const=0.0)
    add("folds_on", "隔离探针：只开镜像族，k_s/lead_const 保持 w32 原值（看单开镜像族值多少）",
        use_folds=True)
    add("k_s=16", "隔离探针：只把阈值软化提到 16，不开镜像族", k_s=16.0)
    add("lead_const=0.0", "隔离探针：只把领先常数归零，不开镜像族", lead_const=0.0)
    # —— 2. 折返族的几何与权重 ——
    add("fold_margin=-0.5", "越界选通提前 0.5 列触发：球贴墙前就把折返族接管", fold_margin=-0.5)
    add("fold_margin=+0.25", "越界选通推后 0.25 列：避免边界抖动时两族同时开", fold_margin=0.25)
    add("w_fold=0.5", "折返族读数减半：折返预测本身误差大，压低它的票", w_fold=0.5)
    add("w_fold=1.25", "折返族票权抬高：若折返预测准，就该压过跟列", w_fold=1.25)
    add("fold_phase=False", "折返族去掉 DESC 闸门：接球帧（低区上升）也允许用折返落点", fold_phase=False)
    add("K_r_mult=1.0", "越界选通斜率降一半：边界附近过渡更软", K_r_mult=1.0)
    add("K_r_mult=3.0", "越界选通斜率加半：只在线真正越界时开折返族", K_r_mult=3.0)
    # —— 3. 折返几何依赖的 α ——
    add("alpha=1.25", "折返落点随 α 线性变化，重扫 α=1.25", alpha=1.25)
    add("alpha=1.875", "重扫 α=1.875", alpha=1.875)
    add("alpha=1.0", "重扫 α=1.0（格子级最平的端点）", alpha=1.0)
    add("alpha=2.1", "重扫 α=2.1", alpha=2.1)
    add("alpha=1.4", "细化 α=1.4", alpha=1.4)
    add("alpha=1.7", "细化 α=1.7", alpha=1.7)
    # —— 4. 死区 / 高低区分界 ——
    add("dz=0.55", "死区收窄：折返预测误差变小后可以更积极", dz=0.55)
    add("dz=0.9", "死区放宽：抑制折返族与跟列族交替时的抖动", dz=0.9)
    add("dz=0.4", "死区回到 0.4", dz=0.4)
    add("dz=1.1", "死区放到 1.1（对照）", dz=1.1)
    add("dz=0.65", "细化 dz=0.65", dz=0.65)
    add("row_split=6.0", "高低区分界上移：低区更窄，折返族用得少", row_split=6.0)
    add("row_split=5.0", "高低区分界下移：低区更宽", row_split=5.0)
    add("row_split=6.5", "row_split=6.5", row_split=6.5)
    add("row_split=5.75", "细化 row_split=5.75", row_split=5.75)
    # —— 5. 领先常数（折返落点的整体偏置） ——
    add("lead_const=0.0", "领先常数归零（去掉 −1 行的补偿）", lead_const=0.0)
    add("lead_const=2.0", "领先常数加到 2.0", lead_const=2.0)
    add("lead_const=-0.5", "领先常数 −0.5", lead_const=-0.5)
    add("lead_const=1.5", "领先常数 1.5", lead_const=1.5)
    # —— 6. 族权重与闸门 ——
    add("w_track=0.5", "跟列族权重降到 0.5，让领先/折返更强势", w_track=0.5)
    add("w_track=1.0", "跟列族与领先族等权", w_track=1.0)
    add("w_track=0.6", "跟列权重 0.6", w_track=0.6)
    add("w_track=0.9", "跟列权重 0.9", w_track=0.9)
    add("w_lead=0.8", "领先族（含折返）整体降权", w_lead=0.8)
    add("w_lead=1.2", "领先族整体升权", w_lead=1.2)
    # —— 7. 方向判别 / 墙端偏置 ——
    add("K_g=4.0", "方向判别更陡：撞墙帧更愿意判成折返方向", K_g=4.0)
    add("K_g=8.0", "方向判别更陡到 8", K_g=8.0)
    add("K_g=2.0", "方向判别更软：亚格子速度下更容易判出方向", K_g=2.0)
    add("wall_kick=False", "去掉墙端偏置（折返族已覆盖撞墙帧）", wall_kick=False)
    add("K_w=2.0", "墙端偏置减半", K_w=2.0)
    add("K_w=6.0", "墙端偏置加大", K_w=6.0)
    # —— 8. 相位例外结构（28 单元方案） ——
    add("track_always=False", "回到相位例外构造（HI_TRACK+LO_TRACK，需 28 单元，仍 ≤32）",
        track_always=False)
    add("use_over=False", "关掉越界选通：折返族与直飞族同时开（读数互相抵消，作对照）", use_over=False)
    # —— 9. 读数刻度 ——
    add("C_out=12", "读数斜率加大：动作更硬", C_out=12.0)
    add("K_c=10", "合取斜率加大", K_c=10.0)
    add("k_s=16", "阈值软化更陡", k_s=16.0)
    add("k_s=6", "阈值软化更软", k_s=6.0)
    add("K_f=10", "球在场判别更陡", K_f=10.0)
    add("C_fire=3.0", "FIRE 投票减弱", C_fire=3.0)
    add("noop_bias=1.0", "NOOP 偏置 +1：减少左右抖动", noop_bias=1.0)
    add("noop_bias=-1.0", "NOOP 偏置 −1：更积极", noop_bias=-1.0)
    add("fold_margin=+0.5", "越界选通推后 0.5 列", fold_margin=0.5)
    add("noop_control", "空操作对照：参数不变重测一次，用来标定本轮噪声带",
        __noop__=True)
    return C


def plan_nofold():
    """若 r51 的 folds_on 被回滚，改走不依赖镜像族的压缩方案。"""
    C = []

    def add(name, why, **kv):
        C.append(dict(name=name, why=why, set=kv))

    # 镜像族复测：一次被回滚不等于装不进去 —— 换几种几何/票权再试，避免「只试一次就下结论」
    add("w128_fold_cfg", "镜像族复测：整份移植 w64/96/128 的镜像族配置（族表 + k_s=16 + lead_const=0）",
        use_folds=True, k_s=16.0, lead_const=0.0)
    add("folds_on+w_fold=0.5", "镜像族复测：读数票权减半（折返预测误差大时压低它）",
        use_folds=True, w_fold=0.5)
    add("folds_on+fold_margin=-0.5", "镜像族复测：越界选通提前 0.5 列触发",
        use_folds=True, fold_margin=-0.5)
    add("folds_on+K_g=4.0", "镜像族复测：方向判别更陡（撞墙帧更容易判成折返方向）",
        use_folds=True, K_g=4.0)
    add("folds_on+alpha=1.25", "镜像族复测：折返几何换 α=1.25", use_folds=True, alpha=1.25)
    add("folds_on+fold_phase=False", "镜像族复测：折返族去掉 DESC 闸门",
        use_folds=True, fold_phase=False)
    add("lead_shrink_a1.25", "没有镜像族时，缩小领先量让落点尽量不出界（α 降）", alpha=1.25)
    add("lead_shrink_c-1.0", "领先常数 −1：把落点往场地内拉", lead_const=-1.0)
    add("lead_shrink_c-2.0", "领先常数 −2", lead_const=-2.0)
    add("lead_shrink_c-3.0", "领先常数 −3（强制不出界）", lead_const=-3.0)
    add("alpha=1.0", "α=1.0", alpha=1.0)
    add("alpha=1.875", "α=1.875", alpha=1.875)
    add("alpha=1.4", "α=1.4", alpha=1.4)
    add("alpha=1.7", "α=1.7", alpha=1.7)
    add("alpha=2.1", "α=2.1", alpha=2.1)
    add("dz=0.55", "死区收窄", dz=0.55)
    add("dz=0.9", "死区放宽", dz=0.9)
    add("dz=0.4", "死区 0.4", dz=0.4)
    add("dz=0.65", "死区 0.65", dz=0.65)
    add("dz=1.1", "死区 1.1", dz=1.1)
    add("row_split=6.0", "高低区分界 6.0", row_split=6.0)
    add("row_split=5.0", "高低区分界 5.0", row_split=5.0)
    add("row_split=6.5", "高低区分界 6.5", row_split=6.5)
    add("row_split=5.75", "高低区分界 5.75", row_split=5.75)
    add("w_track=0.5", "跟列权重 0.5", w_track=0.5)
    add("w_track=1.0", "跟列权重 1.0", w_track=1.0)
    add("w_track=0.6", "跟列权重 0.6", w_track=0.6)
    add("w_track=0.9", "跟列权重 0.9", w_track=0.9)
    add("w_lead=0.8", "领先族降权", w_lead=0.8)
    add("w_lead=1.2", "领先族升权", w_lead=1.2)
    add("K_g=4.0", "方向判别更陡", K_g=4.0)
    add("K_g=8.0", "方向判别 8", K_g=8.0)
    add("K_g=2.0", "方向判别 2", K_g=2.0)
    add("wall_kick=False", "去墙端偏置", wall_kick=False)
    add("K_w=2.0", "墙端偏置 2", K_w=2.0)
    add("K_w=6.0", "墙端偏置 6", K_w=6.0)
    add("track_always=False", "相位例外构造（16 单元）", track_always=False)
    add("C_out=12", "读数斜率 12", C_out=12.0)
    add("K_c=10", "合取斜率 10", K_c=10.0)
    add("k_s=16", "阈值软化 16", k_s=16.0)
    add("k_s=6", "阈值软化 6", k_s=6.0)
    add("K_f=10", "球在场判别 10", K_f=10.0)
    add("C_fire=3.0", "FIRE 投票 3", C_fire=3.0)
    add("noop_bias=1.0", "NOOP 偏置 +1", noop_bias=1.0)
    add("noop_bias=-1.0", "NOOP 偏置 −1", noop_bias=-1.0)
    add("row_split=7.5", "高低区分界 7.5", row_split=7.5)
    add("row_split=4.5", "高低区分界 4.5", row_split=4.5)
    add("lead_const=2.0", "领先常数 2", lead_const=2.0)
    add("lead_const=1.5", "领先常数 1.5", lead_const=1.5)
    add("alpha=1.55", "α 回 1.55", alpha=1.55)
    add("dz=0.75", "dz 回 0.75", dz=0.75)
    add("w_track=0.75", "跟列权重回 0.75", w_track=0.75)
    add("K_g=3.0", "方向判别回 3", K_g=3.0)
    add("lead_const=1.0", "领先常数回 1", lead_const=1.0)
    add("noop_control", "空操作对照（标定噪声带）", __noop__=True)
    return C


# ------------------------------------------------------------------ 构建/自检
def build_net(params):
    fams = P2.FAMS_32_FOLD if params.get("use_folds") else P2.FAMS_32_NOFOLD
    return P2.build_p2(params, fams_allowed=fams)


def check_base(params, base_npz):
    net, meta = build_net(params)
    z = np.load(base_npz)
    same = {k: bool(np.array_equal(z[k], net[k])) for k in ("w1", "b1", "w2", "b2", "w3", "b3")}
    if not all(same.values()):
        raise SystemExit(f"起点不自洽：重建的权重与 {base_npz} 不同 {same}")
    return net, meta, same


# ------------------------------------------------------------------ 主循环
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-rounds", required=True)
    ap.add_argument("--base-npz", required=True)
    ap.add_argument("--start", type=int, default=51)
    ap.add_argument("--end", type=int, default=100)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--sticky", type=float, default=0.1)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--enc", default="/data2/atari_work/code/atari_encode.py")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    spec = importlib.util.spec_from_file_location("atari_encode", a.enc)
    enc_mod = importlib.util.module_from_spec(spec)
    sys.modules["atari_encode"] = enc_mod
    spec.loader.exec_module(enc_mod)

    base = json.load(open(a.base_rounds, encoding="utf-8"))
    params = dict(base["final_params"])
    # 关键口径：第 1–50 轮里 w32 档的 use_folds 参数是**惰性**的（容量表 WIDTH_FAMS[32] 里没有
    # 镜像族，build() 直接按无镜像构造），所以落盘的 12 单元权重 = use_folds=False 的构造。
    # 这里显式对齐成 False，第 51 轮的 folds_on 才是真正的「把镜像族装进去」。
    params["use_folds"] = False
    # 起点补上 p2 专用参数的默认值，保证最终 params 自洽可复现
    params.setdefault("K_r_mult", 2.0)
    params.setdefault("fold_phase", True)
    net, meta, same = check_base(params, a.base_npz)
    print(f"[起点] 与第 50 轮完全相同 {same}；参数量 {AB.n_params(net)}；"
          f"h1 {meta['n_units_used']}/32，h2 {meta['n_h2_used']}/32；族 {meta['fams']}",
          flush=True)
    print(f"[起点] 第 50 轮均值（记录值）= {base['rounds'][-1]['after']}", flush=True)

    pool_fold = plan_fold()
    pool_nofold = plan_nofold()
    used_fold, used_nofold = 0, 0
    rounds_path = os.path.join(a.outdir, "atari_A_w32_rounds_p2.json")
    recs, t_all = [], time.time()
    # 基线 = 第 50 轮**实测**值与其 sd（不重跑前 50 轮，直接沿用记录里的 stats），
    # 这样第 51 轮的 folds_on 就要真正和第 50 轮的 49.2260 比。之后每次接受才更新基线。
    last = base["rounds"][-1]
    before = float(last["after"])
    before_st = last["stats"]
    print(f"[基线] 第 50 轮 after={before:.4f}  se={before_st['se']:.4f}", flush=True)
    mode = "fold"  # 51 轮起先测镜像族；若被回滚，自动切到 nofold 池

    for k in range(a.start, a.end + 1):
        pool, used = (pool_fold, used_fold) if mode == "fold" else (pool_nofold, used_nofold)
        if used >= len(pool):
            pool, used = (pool_nofold, used_nofold) if mode == "fold" else (pool_fold, used_fold)
            mode = "nofold" if mode == "fold" else "fold"
        cand = pool[used]
        if mode == "fold":
            used_fold += 1
        else:
            used_nofold += 1

        trial = dict(params)
        for kk, vv in cand["set"].items():
            if kk != "__noop__":
                trial[kk] = vv
        net_t, meta_t = build_net(trial)
        npz = os.path.join(a.outdir, f"atari_A_w32_r{k}_p2.npz")
        np.savez(npz, **net_t)
        st = AR.evaluate(net_t, enc_mod, episodes=a.episodes, sticky=a.sticky)
        after = st["mean"]
        band = Z95 * float(np.hypot(st["se"], before_st["se"]))
        accepted = bool(after - before > band)
        diag = AR.diagnose(st, before_st, trial)
        chk = AB.synth_check(net_t, meta_t, trial)
        if accepted:
            change = f'{cand["name"]}：接受（{before:.4f} → {after:.4f}，超过噪声带 {band:.4f}）'
            params = trial
        else:
            change = (f'{cand["name"]}：回滚（{before:.4f} → {after:.4f}，差值小于噪声带 '
                      f'{band:.4f}）')
        rec = dict(round=k, sticky=float(a.sticky), candidate=cand["name"], why=cand["why"],
                   params_tried=trial,
                   before=round(float(before), 4),
                   after=round(float(after), 4),
                   noise_band_before=round(Z95 * before_st["se"], 4),
                   noise_band_after=round(Z95 * st["se"], 4),
                   band_diff=round(float(band), 4),
                   separable=bool(abs(after - before) > band),
                   accepted=accepted, change=change, diagnosis=diag,
                   folds_on=bool(trial.get("use_folds")),
                   n_h1=int(meta_t["n_units_used"]), n_h2=int(meta_t["n_h2_used"]),
                   fams=list(meta_t["fams"]),
                   synth_agree=round(float(chk["agree_all"]), 4),
                   stats={kk: vv for kk, vv in st.items()},
                   wall_seconds=round(time.time() - t_all, 1))
        recs.append(rec)
        with open(rounds_path, "w", encoding="utf-8") as f:
            json.dump(dict(width=32, sticky=a.sticky, episodes=a.episodes,
                           seeds=list(AR.SEEDS), start_round=a.start, end_round=a.end,
                           protocol="与 atari_A_round.py 的 evaluate 同一函数（import 复用），"
                                    "与 atari_eval.py --episodes 200 逐位一致",
                           baseline="第 51 轮基线 = 第 50 轮实测 after 与其 se；"
                                    "此后只在候选被接受时更新基线（被回滚不移动基线）",
                           base_rounds=a.base_rounds, base_npz=a.base_npz,
                           base_params=base["final_params"],
                           final_params=params, rounds=recs), f, ensure_ascii=False, indent=1)
        print(f"[w32 r{k:03d}] {cand['name']:20s} before={rec['before']} after={rec['after']:.4f} "
              f"band={rec['band_diff']:.4f} {'接受' if accepted else '回滚'} | "
              f"h1={rec['n_h1']} h2={rec['n_h2']} | {diag}", flush=True)
        if accepted:
            before, before_st = after, st
        mode = "fold" if params.get("use_folds") else "nofold"

    net, meta = build_net(params)
    np.savez(os.path.join(a.outdir, "atari_A_w32_p2_final.npz"), **net)
    with open(os.path.join(a.outdir, "atari_A_w32_p2_final_params.json"), "w",
              encoding="utf-8") as f:
        json.dump(dict(params=params, n_h1=meta["n_units_used"], n_h2=meta["n_h2_used"],
                       fams=meta["fams"], last_mean=before), f, ensure_ascii=False, indent=1)
    print(f"[w32] 完成 {a.start}-{a.end} 轮，最终均值 {before:.4f}", flush=True)


if __name__ == "__main__":
    main()
