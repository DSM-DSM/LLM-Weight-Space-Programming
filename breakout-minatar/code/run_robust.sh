#!/bin/bash
# 稳健评估：对若干净候选做 5 seed × 200 回合，看真实差异是否超出置信区间
cd "$HOME/wsp_breakout" || exit 1

for w in \
  "v2/B_c12_d08_g+02.npz" \
  "sweep/pd_c08_d15.npz" \
  "sweep/pd_c10_d12.npz" \
  "v2/A_c08_d12.npz" \
  "v2/C_c12_d15_k-01.npz"
do
  [ -f "$w" ] || { echo "MISSING $w"; continue; }
  echo "=== $w ==="
  python3 eval_robust.py "$w" breakout --seeds 5 --episodes 200 2>&1 | grep -E 'per_seed_means|seed_mean_spread|"mean"|"std"|se_95ci'
done
