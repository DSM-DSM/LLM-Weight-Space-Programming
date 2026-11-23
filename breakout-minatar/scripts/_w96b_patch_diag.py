# -*- coding: utf-8 -*-
"""把 w96b_stall_diag.py 改成记录「实际执行动作」（sticky 会替换采样动作）。"""
import pathlib

p = pathlib.Path('w96b_stall_diag.py')
s = p.read_text(encoding='utf-8')

reps = [
    ("""    toward = sum(1 for i in moves if (L > px[i] and a[i] == 3) or (L < px[i] and a[i] == 1))
    away = sum(1 for i in moves if (L > px[i] and a[i] == 1) or (L < px[i] and a[i] == 3))""",
     """    toward = sum(1 for i in moves if (L > px[i] and ae[i] == 3) or (L < px[i] and ae[i] == 1))
    away = sum(1 for i in moves if (L > px[i] and ae[i] == 1) or (L < px[i] and ae[i] == 3))
    sticky_frames = int(sum(1 for i in moves if ae[i] != a[i]))"""),
    ("""                         ty=int(ty[i]), tx=int(tx[i]), px=int(px[i]), a=int(a[i]),""",
     """                         ty=int(ty[i]), tx=int(tx[i]), px=int(px[i]), a=int(a[i]),
                         ae=int(ae[i]),"""),
    ("""        T = {k: np.zeros(MAX_STEPS, dtype=np.int16)
             for k in ("by", "bx", "ty", "tx", "px", "a", "sc")}""",
     """        T = {k: np.zeros(MAX_STEPS, dtype=np.int16)
             for k in ("by", "bx", "ty", "tx", "px", "a", "ae", "sc")}"""),
    ("""            r, done = env.act(a)
            tot += r
            steps += 1""",
     """            r, done = env.act(a)
            T["ae"][steps] = env.last_action      # 实际执行的动作（sticky 会替换采样动作）
            tot += r
            steps += 1"""),
    ("""                moves_toward=toward, moves_away=away,""",
     """                moves_toward=toward, moves_away=away, sticky_frames=sticky_frames,"""),
]
for old, new in reps:
    if old not in s:
        raise SystemExit("未找到片段：\n" + old[:80])
    s = s.replace(old, new, 1)
p.write_text(s, encoding='utf-8')
print("patched OK")
