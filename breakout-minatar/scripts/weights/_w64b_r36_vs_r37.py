import importlib.util, sys, json, numpy as np
from pathlib import Path
spec = importlib.util.spec_from_file_location("w64b_build", "w64b_build.py")
b = importlib.util.module_from_spec(spec); sys.modules["w64b_build"]=b; spec.loader.exec_module(b)
enc = b.load_enc()
def net_of(k):
    r = json.loads(Path("w64b_round_data/w64b_round%d_record.json" % k).read_text(encoding="utf-8"))
    return b.build(r["params_after"]), r
n36, r36 = net_of(36); n37, r37 = net_of(37)
print("R36 params:", {k:v for k,v in r36["params_after"].items() if k in ("bottom_boost","bot_row","K_b","align_nudge","dz")})
print("R37 params:", {k:v for k,v in r37["params_after"].items() if k in ("bottom_boost","bot_row","K_b","align_nudge","dz")})
for k in ("w1","b1","w2","b2","w3","b3"):
    d = float(np.max(np.abs(n36[k]-n37[k])))
    print("  %-3s max|Δ| = %.3e" % (k, d))
# 合成网格上的 argmax 是否一致
same = tot = 0; maxd = 0.0
for (r,c,tr,tc,s,dyv) in b.state_grid():
    for pad in range(10):
        x = enc.flatten(enc.encode(b.make_state(r,c,tr,tc,pad))).astype(np.float64)
        la,_,_ = b.forward(n36,x); lb,_,_ = b.forward(n37,x)
        same += int(np.argmax(la)==np.argmax(lb)); tot += 1
        maxd = max(maxd, float(np.max(np.abs(la-lb))))
print("合成网格 argmax 一致率 %.6f（n=%d），logit 最大差 %.3e" % (same/tot, tot, maxd))
# 只看底两行
same2=tot2=0
for (r,c,tr,tc,s,dyv) in b.state_grid():
    if r < 8: continue
    for pad in range(10):
        x = enc.flatten(enc.encode(b.make_state(r,c,tr,tc,pad))).astype(np.float64)
        la,_,_ = b.forward(n36,x); lb,_,_ = b.forward(n37,x)
        same2 += int(np.argmax(la)==np.argmax(lb)); tot2 += 1
print("只球行≥8：argmax 一致率 %.6f（n=%d）" % (same2/tot2, tot2))
