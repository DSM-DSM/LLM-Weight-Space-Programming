#!/bin/bash
# S0 完整实验：3 档 rho × 3 个训练种子，400 步
export DEEPSEEK_TUNNEL=127.0.0.1:18443
cd /data2/work/docshift/s0
exec /data2/envs/llm-surgery/bin/python -u s0_main.py --art artifacts --rhos 0.00,0.10,0.30 --seeds 42,43,44 --steps 400 --lr 0.02 --temperature 0.3
