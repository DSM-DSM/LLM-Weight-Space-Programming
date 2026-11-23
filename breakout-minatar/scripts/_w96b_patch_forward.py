# -*- coding: utf-8 -*-
"""w96b 前向器：支持 freeze_calib（跳过 calibrate），并给 analyze_death 接上实际执行动作。"""
import pathlib

p = pathlib.Path('w96b_forward.py')
s = p.read_text(encoding='utf-8')

reps = [
    # params_for_round 支持 freeze_calib
    ('''def params_for_round(k):
    plan = plan_load()
    entry = plan.get("rounds", {}).get(str(k), {})
    p = dict(BUILD.P0)
    for key, val in entry.get("params", {}).items():
        p[key] = tuple(val) if isinstance(val, list) else val
    p, cal = BUILD.calibrate(ENC, p)
    p["calib"] = tuple(cal["calib"])
    return p, cal, entry''',
     '''def params_for_round(k):
    plan = plan_load()
    entry = plan.get("rounds", {}).get(str(k), {})
    p = dict(BUILD.P0)
    for key, val in entry.get("params", {}).items():
        p[key] = tuple(val) if isinstance(val, list) else val
    if p.get("freeze_calib"):
        # 冻结校准：直接采用给定系数（不重解），否则方向感知偏置会被校准整块吸收掉
        p["calib"] = tuple(p["freeze_calib"])
        cal = {"calib": list(p["calib"]), "frozen": True, "probe_resid": None}
    else:
        p, cal = BUILD.calibrate(ENC, p)
        p["calib"] = tuple(cal["calib"])
    return p, cal, entry'''),
    # analyze_death：数据源加 ae
    ('''def analyze_death(T, n):
    """掉球局：最后一段下降起点的可达性 + 回弹行 + 是否停在 b=3 上升目标上。"""
    by, bx, ty, tx, px, a = (T["by"], T["bx"], T["ty"], T["tx"], T["px"], T["a"])''',
     '''def analyze_death(T, n):
    """掉球局：最后一段下降起点的可达性 + 末帧死因（用实际执行动作）。"""
    by, bx, ty, tx, px, a, ae = (T["by"], T["bx"], T["ty"], T["tx"], T["px"], T["a"], T["ae"])'''),
    ('''    s = np.zeros(n, dtype=np.int8)
    last = 1
    for i in range(n):
        d = int(bx[i]) - int(tx[i])
        if d > 0:
            last = 1
        elif d < 0:
            last = -1
        s[i] = last''',
     '''    s = np.zeros(n, dtype=np.int8)
    last = 1
    for i in range(n):
        d = int(bx[i]) - int(tx[i])
        if d > 0:
            last = 1
        elif d < 0:
            last = -1
        elif int(bx[i]) == 0:
            last = 1
        elif int(bx[i]) == 9:
            last = -1
        s[i] = last'''),
    ('''    toward = sum(1 for i in range(i0, i_end + 1)
                 if (L > px[i] and a[i] == 3) or (L < px[i] and a[i] == 1))
    away = sum(1 for i in range(i0, i_end + 1)
               if (L > px[i] and a[i] == 1) or (L < px[i] and a[i] == 3))''',
     '''    toward = sum(1 for i in range(i0, i_end + 1)
                 if (L > px[i] and ae[i] == 3) or (L < px[i] and ae[i] == 1))
    away = sum(1 for i in range(i0, i_end + 1)
               if (L > px[i] and ae[i] == 1) or (L < px[i] and ae[i] == 3))'''),
    ('''    return dict(r0=r0, c0=c0, paddle0=p0, land=L, frames=frames, d0=d0,
                unreachable=bool(d0 > frames), b_true=b_true, at_b3=at_b3,
                toward=toward, away=away)''',
     '''    available = max(9 - r0, 0)
    needed = abs(L - p0)
    travel = abs(int(px[i_end]) - p0)
    # 末帧死因：安全列 = {球列, 球列+球水平方向}（游戏先结算挡板动作再判落点）
    ae_end = int(ae[i_end])
    delta = -1 if ae_end == 1 else (1 if ae_end == 3 else 0)
    p_after = int(px[i_end]) + delta
    dx_end = int(s[i_end])
    c_end = int(bx[i_end])
    safe_before = (int(px[i_end]) == c_end) or (int(px[i_end]) == c_end + dx_end)
    safe_after = (p_after == c_end) or (p_after == c_end + dx_end)
    if safe_after:
        cause = "no_death"
    elif safe_before:
        cause = "sticky_kill" if ae_end != int(a[i_end]) else "act_err"
    elif abs(int(px[i_end]) - c_end) == 1:
        cause = "pos_err_side"
    else:
        cause = "pos_err_far"
    return dict(r0=r0, c0=c0, paddle0=p0, land=L, frames=available, d0=d0,
                available=available, needed=needed, travel=travel,
                unreachable=bool(needed > available), b_true=b_true, at_b3=at_b3,
                toward=toward, away=away, cause=cause,
                sticky_frames=int(sum(1 for i in range(i0, i_end + 1) if ae[i] != a[i])))'''),
    ('''    T = {k: np.zeros(MAX_STEPS, dtype=np.int16)
         for k in ("by", "bx", "ty", "tx", "px", "a")}''',
     '''    T = {k: np.zeros(MAX_STEPS, dtype=np.int16)
         for k in ("by", "bx", "ty", "tx", "px", "a", "ae")}'''),
    ('''            r, done = env.act(a)
            tot += r
            steps += 1''',
     '''            r, done = env.act(a)
            T["ae"][steps] = env.last_action      # 实际执行的动作（sticky 会替换采样动作）
            tot += r
            steps += 1'''),
    ('''            "n_reachable_died": len(deaths) - len(unreach),''',
     '''            "n_reachable_died": len(deaths) - len(unreach),
            "cause_hist": {c: sum(1 for d in deaths if d["cause"] == c)
                           for c in ("sticky_kill", "act_err", "pos_err_side",
                                     "pos_err_far", "no_death")},
            "n_sticky_kill": sum(1 for d in deaths if d["cause"] == "sticky_kill"),
            "needed_mean": round(float(np.mean([d["needed"] for d in deaths])), 2) if deaths else None,
            "travel_mean": round(float(np.mean([d["travel"] for d in deaths])), 2) if deaths else None,
            "sticky_frames_mean": round(float(np.mean([d["sticky_frames"] for d in deaths])), 2)
            if deaths else None,'''),
    ('''             {k: v for k, v in d["b_true_hist"].items() if v}))''',
     '''             {k: v for k, v in d["b_true_hist"].items() if v}))
    print("     死因：sticky 挪出安全列 %d / 站错侧 %d / 太远 %d / 非 sticky 一帧之误 %d "
          "（平均需 %.2f 列、实走 %.2f 列）"
          % (d["cause_hist"]["sticky_kill"], d["cause_hist"]["pos_err_side"],
             d["cause_hist"]["pos_err_far"], d["cause_hist"]["act_err"],
             d["needed_mean"] or 0, d["travel_mean"] or 0))'''),
]
for old, new in reps:
    if old not in s:
        raise SystemExit("未找到片段：\n" + old[:120])
    s = s.replace(old, new, 1)
p.write_text(s, encoding='utf-8')
print("forward patched OK")
