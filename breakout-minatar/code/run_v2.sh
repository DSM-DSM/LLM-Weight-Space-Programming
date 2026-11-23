#!/bin/bash
cd "$HOME/wsp_breakout" || exit 1
python3 eval_sweep.py v2 100 2>&1 | head -30
