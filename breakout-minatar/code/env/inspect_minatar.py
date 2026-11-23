#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""核对 MinAtar Breakout 的真实接口，为重写提示词提供事实依据。

要回答四件事：
1. minatar 装在哪个目录、Breakout 的实现文件是哪个；
2. state() 张量的形状、(行/列/通道) 的排列顺序、取值是二值还是浮点；
3. 6 个动作分别是什么（从源码里的分支读，不靠猜）；
4. 每帧能观察到的信息里，球的坐标和挡板坐标分别落在哪一段下标上。
"""
from __future__ import annotations

import inspect
import os
import sys

import numpy as np


def main():
    print("=" * 70)
    print("1. minatar 安装位置")
    print("=" * 70)
    try:
        import minatar
    except ImportError:
        print("minatar 未安装")
        return
    pkg = os.path.dirname(minatar.__file__)
    print("包目录:", pkg)
    for f in sorted(os.listdir(pkg)):
        if f.endswith(".py"):
            print("   ", f)

    print()
    print("=" * 70)
    print("2. Environment 的 state / reshape 行为")
    print("=" * 70)
    from minatar import Environment
    env = Environment("breakout", sticky_action_prob=0.0)
    env.reset()
    s = env.state()
    print("state 类型:", type(s).__name__, " shape:", s.shape, " dtype:", s.dtype)
    print("取值集合:", np.unique(s))
    flat = s.reshape(-1)
    print("reshape(-1) 得到长度:", flat.size, "（这是评估代码实际用的展平方式）")
    # 找出非零位置，反推 (行,列,通道)
    nz = np.argwhere(s != 0)
    print("非零格子的 (行,列,通道) :", [tuple(int(v) for v in x) for x in nz])
    print("num_actions:", env.num_actions())

    print()
    print("=" * 70)
    print("3. 每个动作做完之后状态怎么变（逐个试）")
    print("=" * 70)
    for a in range(env.num_actions()):
        env2 = Environment("breakout", sticky_action_prob=0.0)
        env2.reset()
        before = np.argwhere(env2.state() != 0).tolist()
        r, done = env2.act(a)
        after = np.argwhere(env2.state() != 0).tolist()
        print("动作 %d: reward=%.1f done=%s  状态变化 %s -> %s"
              % (a, r, done, len(before), len(after)))

    print()
    print("=" * 70)
    print("4. Breakout 类源码（用于确认动作语义与物理规则）")
    print("=" * 70)
    src = inspect.getsource(env.__class__)
    # 只打印 act 与 _action 相关部分，避免刷屏
    lines = src.splitlines()
    for i, ln in enumerate(lines):
        if "def act" in ln or "def _action" in ln or "if action ==" in ln:
            lo = max(0, i - 2)
            hi = min(len(lines), i + 34)
            print("\n".join(lines[lo:hi]))
            print("-" * 60)


if __name__ == "__main__":
    main()
