#!/bin/bash
# 跨游戏对照：把 Breakout 最优权重搬到 Asterix，并与随机基线比较
cd "$HOME/wsp_breakout" || exit 1

BEST=v2/B_c12_d08_g+02.npz
echo "=== 权重 $BEST 在 Breakout 上 ==="
python3 eval_any.py "$BEST" breakout --episodes 200 2>&1 | grep -E 'mean_score|max_score|mean_steps'

echo
echo "=== 同一权重原样搬到 Asterix ==="
python3 eval_any.py "$BEST" asterix --episodes 200 2>&1 | grep -E 'mean_score|max_score|mean_steps|error'

echo
echo "=== Asterix 随机基线 ==="
python3 - <<'PY'
import numpy as np
from minatar import Environment
rng = np.random.default_rng(0)
env = Environment("asterix", sticky_action_prob=0.1)
sc, ln = [], []
for _ in range(200):
    env.reset()
    t, s, done = 0.0, 0, False
    while not done and s < 10000:
        a = int(rng.integers(env.num_actions()))
        r, done = env.act(a)
        t += r
        s += 1
    sc.append(t); ln.append(s)
sc = np.array(sc)
print("random asterix mean=%.3f max=%.1f steps=%.1f" % (sc.mean(), sc.max(), np.mean(ln)))
PY

echo
echo "=== 上一版权重（13.10 那套）也搬到 Asterix ==="
python3 eval_any.py sweep/pd_c08_d15.npz asterix --episodes 200 2>&1 | grep -E 'mean_score|max_score|mean_steps|error'
