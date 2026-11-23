#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""查 MinAtar 各游戏的状态形状、通道含义与动作表，判断 Breakout 手写权重能否直接搬运。

评估权重是按输入维度展开的常量数组，维度一变就不能复用，
所以跨游戏对照前必须先确认 state_shape 与通道顺序。
"""
from __future__ import annotations

import numpy as np
from minatar import Environment


def main():
    for name in ["breakout", "seaquest", "asterix"]:
        print("=" * 60)
        print("游戏:", name)
        try:
            env = Environment(name, sticky_action_prob=0.0)
            env.reset()
            s = env.state()
            print("  state_shape:", env.state_shape())
            print("  state.shape:", s.shape, " dtype:", s.dtype)
            print("  num_actions:", env.num_actions())
            print("  展平长度:", s.reshape(-1).size)
            # 取内部 Env 的通道字典与动作表
            inner = getattr(env, "env", None)
            if inner is not None:
                ch = getattr(inner, "channels", None)
                am = getattr(inner, "action_map", None)
                if ch is not None:
                    print("  channels:", ch)
                if am is not None:
                    print("  action_map:", am)
                try:
                    print("  minimal_action_set:", env.minimal_action_set())
                except Exception as exc:                        # noqa: BLE001
                    print("  minimal_action_set 取不到:", exc)
            nz = np.argwhere(s != 0)
            print("  初始非零格子数:", len(nz))
            if len(nz) <= 12:
                print("  非零坐标:", [tuple(int(v) for v in x) for x in nz])
        except Exception as exc:                                # noqa: BLE001
            print("  失败:", type(exc).__name__, exc)


if __name__ == "__main__":
    main()
