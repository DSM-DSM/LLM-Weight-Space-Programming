#!/bin/bash
# 统一重测：全部关键候选在修复 seed 后重跑，5 seed × 200 回合
cd "$HOME/wsp_breakout" || exit 1
python3 retest_all.py 2>&1 | tail -30
