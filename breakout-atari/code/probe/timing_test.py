# -*- coding: utf-8 -*-
"""Atari Breakout(ALE) 计时测试：装好 gymnasium + ale-py(>=0.9, 自带 ROM) 之后跑。

不是训练，只推进环境：1000 随机步 + 10 个完整局。
用法：
    python timing_test.py                # 默认 ALE/Breakout-v5, frameskip 默认(4), episode 上限 10000
    python timing_test.py --env ALE/Pong-v5 --episodes 5
输出：控制台摘要 + timing_<host>.json（与 atari_probe.json 的 timing 段同结构）
"""
import argparse
import json
import platform
import socket
import time

import gymnasium as gym


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="ALE/Breakout-v5")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--burn", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import ale_py  # 必须在 gym.make 之前 register_envs

    gym.register_envs(ale_py)
    env = gym.make(args.env, max_episode_steps=args.max_steps)
    print("env:", args.env, "| obs:", env.observation_space, "| act:", env.action_space)

    env.reset(seed=args.seed)
    env.action_space.seed(args.seed)

    # 1) 1000 随机步（预热 + 单步耗时）
    t0 = time.perf_counter()
    for _ in range(args.burn):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            env.reset()
    burn_s = time.perf_counter() - t0
    random_step_ms = burn_s / args.burn * 1000.0
    print(f"随机推进 {args.burn} 步: {burn_s:.3f} s => {random_step_ms:.3f} ms/step")

    # 2) 若干完整局
    episodes = []
    for i in range(args.episodes):
        env.reset(seed=args.seed + i + 1)
        steps = 0
        score = 0.0
        t0 = time.perf_counter()
        while True:
            _, r, term, trunc, _ = env.step(env.action_space.sample())
            steps += 1
            score += float(r)
            if term or trunc:
                break
        sec = time.perf_counter() - t0
        episodes.append({"steps": steps, "seconds": round(sec, 4), "return": round(score, 3)})
        print(f"  局 {i + 1}: {steps} 步 / {sec:.3f} s / return {score:.1f}")

    avg_steps = sum(e["steps"] for e in episodes) / len(episodes)
    avg_sec = sum(e["seconds"] for e in episodes) / len(episodes)
    out = {
        "host": socket.gethostname() if hasattr(socket, "gethostname") else platform.node(),
        "python": platform.python_version(),
        "env": args.env,
        "measured": True,
        "random_step_ms": round(random_step_ms, 4),
        "episodes": episodes,
        "avg_episode_steps": round(avg_steps, 2),
        "avg_episode_seconds": round(avg_sec, 3),
        # 与 MinAtar 实验同口径的 1000 局外推
        "projected_1000ep_minutes": round(avg_sec * 1000 / 60.0, 1),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open("timing_result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    env.close()


if __name__ == "__main__":
    main()
