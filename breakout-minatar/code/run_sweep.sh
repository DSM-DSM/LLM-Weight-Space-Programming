#!/bin/bash
cd "$HOME/wsp_breakout" || exit 1
python3 eval_sweep.py sweep 100 2>&1 | head -25
