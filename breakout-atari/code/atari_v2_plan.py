#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2 四档 50 轮的候选改动表（每轮一处）。**顺序按实测收益排序**，不按参数类别排。

排序依据（同一 evaluate_parallel 口径下的短探针，w64/K=3、60 局与 40 局各一轮）：
    P0 30.98 → C_out=12 33.27（+2.3）→ 再 +lead_const=1.0 35.73（+2.5）
    lead_const=1.5 → 30.18（过大）、alpha_scale=1.55 → 28.25（几何斜率 1.25 才是对的）
    alpha_scale=1.35 → 35.38（与 P0+C_out12+lc1 持平）
A 路 w32 的第 51–100 轮续跑里唯一被接受的改动也是 C_out=12（60.165 → 69.21），两者互相印证。

所以前 11 轮先把 C_out=12 与 lead_const=+1.0 吃到并扫邻域；12–31 扫判别斜率、权重、死区、
高低区分界与 v2 专用的触板行口径；32–39 做容量交易（速度类别数 vs 折返族）；40–50 收数值细节。
"""


def build_plan():
    P = []

    def add(name, why, K=None, **kv):
        P.append(dict(name=name, why=why, set=kv, K=K))

    # 1-11：基线与两个已测出正收益的改动及其邻域
    add("lead_on", "第 1 轮是恒等探测（不改参数），把本档 200 局基线钉在同口径上", use_lead=True)
    add("C_out=12", "短探针 +2.3；A 路第 51–100 轮唯一被接受的改动（60.165→69.21）", C_out=12.0)
    add("lead_const=+1.0", "短探针再 +2.5：补偿挡板必须提前动（球到的时候挡板不能停在原地）",
        lead_const=1.0)
    add("C_out=16", "读数再硬一档：看是否还有余量", C_out=16.0)
    add("lead_const=+1.5", "领先常数 1.5（短探针里偏大）", lead_const=1.5)
    add("lead_const=+0.5", "领先常数 0.5", lead_const=0.5)
    add("lead_const=0", "领先常数回 0（对照）", lead_const=0.0)
    add("lead_const=+1.0", "恢复 +1.0", lead_const=1.0)
    add("alpha_scale=1.15", "斜率换算系数下调 15%", alpha_scale=1.15)
    add("alpha_scale=1.35", "斜率换算系数上调 35%（短探针里与 P0 持平）", alpha_scale=1.35)
    add("alpha_scale=1.25", "斜率换算系数回到几何值 1.25（18 px/行 ÷ 14.4 px/列）", alpha_scale=1.25)
    # 12-15：方向/类别判别斜率
    add("K_g=3.0", "A 路定稿斜率 3.0", K_g=3.0)
    add("K_g=4.0", "斜率 4.0", K_g=4.0)
    add("K_g=2.0", "更软", K_g=2.0)
    add("K_g=6.0", "回到 P0 的 6.0（硬合取精确）", K_g=6.0)
    # 16-24：跟列/领先权重与死区
    add("w_track=0.5", "跟列族降权：让领先/折返更强势", w_track=0.5)
    add("w_track=0.6", "跟列权重 0.6", w_track=0.6)
    add("w_track=0.9", "跟列权重 0.9", w_track=0.9)
    add("w_track=0.75", "回到 A 路定稿比值 0.75:1.0", w_track=0.75)
    add("dz=0.6", "死区 0.6：更积极跟落点", dz=0.6)
    add("dz=0.9", "死区放宽：抑制左右抖动", dz=0.9)
    add("dz=0.55", "死区 0.55", dz=0.55)
    add("dz=0.4", "死区 0.4", dz=0.4)
    add("dz=0.75", "死区回到 A 路定稿 0.75", dz=0.75)
    # 25-31：高低区分界与触板行口径
    add("row_split=4.5", "低区分界下移：低区更宽，折返族用得更早", row_split=4.5)
    add("row_split=6.5", "低区分界上移：低区更窄", row_split=6.5)
    add("row_split=5.0", "低区分界 5.0", row_split=5.0)
    add("r2c=9.5", "触板行口径回到 A 路的 9.5（球行按整格算）", row_to_contact=9.5)
    add("r2c=9.2", "触板行口径 9.2（折中）", row_to_contact=9.2)
    add("r2c=8.944", "回到球格中心值 8.9444", row_to_contact=8.9444)
    add("row_split=5.5", "回到 P0 的 5.5", row_split=5.5)
    # 32-39：容量交易（速度类别数 vs 折返族）
    add("K+1", "多买一个速度类别（装不下则跳过）", K=+1)
    add("K-1", "少买一个速度类别（装不下则跳过）", K=-1)
    add("nofold_K+2", "结构性交易：放弃 3 组折返族（每类省 8 单元）换 2 个速度类别",
        K=+2, use_folds=False)
    add("nofold_K+1", "只换 1 个类别（折返族全关）", K=+1, use_folds=False)
    add("use_folds=False", "只关折返族（类别数不变）：看折返族本身值多少", use_folds=False)
    add("use_folds=True", "恢复折返族", use_folds=True)
    add("fold_phase=False", "折返族去掉 DESC 闸门（接球帧也用折返落点）", fold_phase=False)
    add("fold_phase=True", "恢复折返族 DESC 闸门", fold_phase=True)
    # 40-50：越界选通与数值细节
    add("fold_margin=-0.5", "越界选通提前 0.5 列触发", fold_margin=-0.5)
    add("fold_margin=+0.5", "越界选通推后 0.5 列", fold_margin=0.5)
    add("K_r=4.0", "越界选通更软：边界附近过渡更平缓", K_r=4.0)
    add("K_r=10.0", "越界选通更陡：只在线真正越界时开折返族", K_r=10.0)
    add("K_c=4.0", "合取斜率变软", K_c=4.0)
    add("K_c=10.0", "合取斜率变陡", K_c=10.0)
    add("k_s=24", "族阈值软化更陡：死区边界更硬", k_s=24.0)
    add("k_s=8", "族阈值软化更软", k_s=8.0)
    add("C_fire=3.0", "FIRE 投票减弱", C_fire=3.0)
    add("noop_bias=1.0", "NOOP 偏置 +1：减少左右抖动", noop_bias=1.0)
    add("K_off=100", "选通惩罚降到 100（仍 > K_c·max|Σh1|）", K_off=100.0)
    return P[:50]
