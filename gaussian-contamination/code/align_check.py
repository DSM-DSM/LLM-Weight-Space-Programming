# 事后诊断：A5/A6 的改动 E = W_surgery - W_contaminated 与真实 ΔW = W_cont - W_clean 的对齐度
import json, os
import numpy as np
NAMES = ["w1", "b1", "w2", "b2", "w3", "b3"]
def flat(p):
    return np.concatenate([np.asarray(p[n], dtype=np.float64).ravel() for n in NAMES])
rows = []
for rho in ("0.00", "0.10", "0.30"):
    for seed in (42, 43, 44):
        pf = "artifacts/params/rho%s_seed%d.npz" % (rho, seed)
        if not os.path.exists(pf):
            continue
        z = np.load(pf)
        a0 = {n: z["a0_" + n] for n in NAMES}
        a1 = {n: z["a1_" + n] for n in NAMES}
        dW = flat({n: a1[n] - a0[n] for n in NAMES})
        nd = np.linalg.norm(dW)
        for arm in ("A5", "A6"):
            jf = "artifacts/llm_calls/%s_rho%s_seed%d.json" % (arm, rho, seed)
            if not os.path.exists(jf):
                continue
            rec = json.load(open(jf, encoding="utf-8"))
            if rec.get("status") != "ok":
                rows.append((rho, seed, arm, "failed", "", "", "", ""))
                continue
            ws = {n: np.asarray(rec["new_params"][n], dtype=np.float64) for n in NAMES}
            E = flat({n: ws[n] - a1[n] for n in NAMES})
            ne = np.linalg.norm(E)
            cos = float(E @ dW / (ne * nd + 1e-30))
            # E 在 ΔW 方向上的投影占 ΔW 的比例（想完美修好应为 1.0）
            proj = float((E @ dW) / (nd ** 2 + 1e-30))
            # 残差 = E - proj*ΔW 的模，以及修好之后离 W_clean 还有多远
            res = float(np.linalg.norm(E - proj * dW))
            left = float(np.linalg.norm(flat({n: ws[n] - a0[n] for n in NAMES})))
            rows.append((rho, seed, arm, "%.4f" % cos, "%.4f" % (ne / (nd + 1e-30)),
                         "%.4f" % proj, "%.4f" % res, "%.4f" % left))
with open("artifacts/alignment.csv", "w", encoding="utf-8") as f:
    f.write("rho,seed,arm,cos_E_dW_relnorm,proj_frac,resid,dist_to_Wclean\n")
    for r in rows:
        f.write(",".join([str(x) for x in (r[0], r[1], r[2])] + list(r[3:])) + "\n")
print(open("artifacts/alignment.csv", encoding="utf-8").read())
