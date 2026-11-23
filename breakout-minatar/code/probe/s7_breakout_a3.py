#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 阶段十三（A 方案 v3）：按 MinAtar 源码逐条核对后重写提示词。

v1/v2 的提示词有四处与源码不符（均已核对 minatar 1.0.15 的 environments/breakout.py）：
  1. 通道 1 是 ball、通道 3 是 brick，v1 写反了；
  2. 动作 2 是 up、动作 3 是 right，v1 写反了；且真正有效的只有 n/l/r 即 0/1/3；
  3. state 是 (10,10,4) 的 bool 张量，reshape(-1) 是行优先，索引 = row*40+col*4+ch，
     v1 写成"通道优先"；
  4. 没说球只沿对角线运动、也没说第 9 行的两种接球判定。

本版把上面四点全部按源码写进提示词，并附上关键源码片段。
网络仍用 400 -> 2 -> 6（820 个参数），以便一次输出完。
"""
from __future__ import annotations

import json
import re
import ssl
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen")
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s3_obstacle") / "code"))

URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"
D_IN, D_H, D_OUT = 400, 2, 6
N_PAR = D_IN * D_H + D_H + D_H * D_OUT + D_OUT     # 820
REPS = 3
LOG = ROOT / "run_s7_breakout_a3.log"
OUT = ROOT / "breakout_weights"

SOURCE_SNIPPET = '''\
class Env:
    def __init__(self):
        self.channels = {'paddle':0, 'ball':1, 'trail':2, 'brick':3}
        self.action_map = ['n','l','u','r','d','f']

    def act(self, a):
        r = 0
        a = self.action_map[a]
        # 挡板只能左右各移一格
        if(a=='l'): self.pos = max(0, self.pos-1)
        elif(a=='r'): self.pos = min(9, self.pos+1)

        # 球每一步沿对角线走一格（dx=±1, dy=±1）
        self.last_x, self.last_y = self.ball_x, self.ball_y
        if(self.ball_dir == 0):   new_x, new_y = self.ball_x-1, self.ball_y-1   # 左上
        elif(self.ball_dir == 1): new_x, new_y = self.ball_x+1, self.ball_y-1   # 右上
        elif(self.ball_dir == 2): new_x, new_y = self.ball_x+1, self.ball_y+1   # 右下
        elif(self.ball_dir == 3): new_x, new_y = self.ball_x-1, self.ball_y+1   # 左下

        if(new_x<0 or new_x>9):              # 撞左右墙
            new_x = max(0, min(9, new_x))
            self.ball_dir = [1,0,3,2][self.ball_dir]
        if(new_y<0):                          # 撞顶
            new_y = 0
            self.ball_dir = [3,2,1,0][self.ball_dir]
        elif(self.brick_map[new_y,new_x]==1): # 撞砖块
            r += 1
            self.brick_map[new_y,new_x] = 0
            new_y = self.last_y
            self.ball_dir = [3,2,1,0][self.ball_dir]
        elif(new_y == 9):                     # 到达最后一行
            if(self.ball_x == self.pos):      # 正好落在挡板所在列
                self.ball_dir = [3,2,1,0][self.ball_dir]
                new_y = self.last_y
            elif(new_x == self.pos):          # 落在挡板旁边一列
                self.ball_dir = [2,3,0,1][self.ball_dir]
                new_y = self.last_y
            else:
                self.terminal = True          # 没接到，回合结束
        self.ball_x, self.ball_y = new_x, new_y
        return r, self.terminal

    def state(self):
        state = np.zeros((10,10,4), dtype=bool)
        state[self.ball_y, self.ball_x, 1] = 1        # 球
        state[9, self.pos, 0] = 1                     # 挡板（永远在第 9 行）
        state[self.last_y, self.last_x, 2] = 1        # 轨迹（上一帧球的位置）
        state[:,:,3] = self.brick_map                 # 砖块（初始时第 1-3 行全 1）
        return state

    def reset(self):
        self.ball_y = 3
        self.ball_x, self.ball_dir = [(0,2),(9,3)][self.random.randint(2)]
        self.pos = 4
        self.brick_map = np.zeros((10,10)); self.brick_map[1:4,:] = 1
'''


def log(msg):
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")
    print(msg, flush=True)


def build_prompt():
    p = "【任务】\n"
    p += (
        "为一个强化学习网络手写全部权重，使它能够玩 MinAtar 的 Breakout。\n"
        "不允许训练、不允许梯度、不允许试错、不允许联网。写完直接评测，"
        "评测前它没有玩过一局。\n\n"
    )
    p += "【观测的精确结构（这一节务必逐字理解，v1 就错在这里）】\n"
    p += (
        "每帧观测是一个 10x10x4 的**布尔**张量（取值只有 0 和 1，不是灰度）。\n"
        "四个通道的编号与含义是固定的：\n"
        "  通道 0 = 挡板：整张图只有一格为 1，位于第 9 行、列号等于挡板当前位置（0-9）\n"
        "  通道 1 = 球：只有一格为 1，位于 (ball_y, ball_x)\n"
        "  通道 2 = 轨迹：只有一格为 1，是球上一帧的位置\n"
        "  通道 3 = 砖块：第 1-3 行整行为 1（共 30 格），被打掉后变 0\n\n"
        "送入网络的顺序：把 (10,10,4) 张量按 **行优先** 展平成 400 维，即\n"
        "  **索引 = 行号*40 + 列号*4 + 通道号**\n"
        "例如：挡板所在格在通道 0，若挡板在第 9 行第 4 列，则它的输入下标是 9*40+4*4+0 = 376；\n"
        "球的通道是 1，若球在第 y 行第 x 列，则它的下标是 y*40+x*4+1。\n"
        "注意：通道号是最内层（变化最快的那一位），不是最外层。\n\n"
    )
    p += "【动作的精确编号】\n"
    p += (
        "action_map = ['n','l','u','r','d','f']，即：\n"
        "  0 = n（不动）\n  1 = l（挡板左移一格）\n  2 = u（上，在本游戏中无效）\n"
        "  3 = r（挡板右移一格）\n  4 = d（下，在本游戏中无效）\n  5 = f（发射，在本游戏中无效）\n"
        "**本游戏真正有用的动作只有 0、1、3**，即不动、左移、右移。\n"
        "特别注意：**右移是编号 3，不是 2**；编号 2 是无效的「上」。\n"
        "网络输出 6 个 logit，评测时按 softmax 采样动作。"
        "如果这个分布在 1 和 3 上没有明显倾斜，挡板就基本不会动，球很快就会漏接。\n\n"
    )
    p += "【球的运动规律】\n"
    p += (
        "球**只沿对角线运动**，每一帧固定走一格：ball_dir 取 0/1/2/3 分别对应\n"
        "左上 / 右上 / 右下 / 左下。撞到左右墙、顶部或砖块时按源码里的置换表反弹。\n"
        "球到达最后一行（第 9 行）时：\n"
        "  若球的列号正好等于挡板列号 → 反射回去；\n"
        "  若球的列号等于挡板列号相邻的一侧 → 以另一角度反射；\n"
        "  否则回合结束（失一命）。\n"
        "也就是说，**把球拖到挡板正上方是最优的；球每帧水平移动一格，"
        "挡板每帧也能移动一格，所以它追得上。**\n\n"
    )
    p += "【计分】\n"
    p += "每打掉一块砖得 1 分；砖块全清后第 1-3 行重新补满。没接住球则本回合结束。\n\n"
    p += "【参考实现（原样摘自 minatar/environments/breakout.py）】\n"
    p += "```python\n" + SOURCE_SNIPPET + "```\n\n"
    p += "【网络架构】\n"
    p += (
        "单隐层全连接 400 -> %d -> 6，隐藏层 tanh，输出层不加激活：\n"
        "  h_j = tanh( sum_i w1[j][i]*x_i + b1[j] ),  j = 1..%d\n"
        "  o_k = sum_j w2[k][j]*h_j + b2[k],           k = 1..6\n"
        "参数共 %d 个：w1 为 %d 行 x 400 列，b1 为 %d 个，w2 为 6 行 x %d 列，b2 为 6 个。\n\n"
        % (D_H, D_H, N_PAR, D_H, D_H, D_H)
    )
    p += "【输出格式】\n"
    p += (
        "只输出一行 JSON，不要解释、不要省略号：\n"
        "{\"w1\": [[400 个数], 共 %d 行], \"b1\": [%d 个数], "
        "\"w2\": [[%d 个数], 共 6 行], \"b2\": [6 个数]}\n\n" % (D_H, D_H, D_H)
    )
    p += "【硬性要求】\n"
    p += (
        "第一，%d 个权重里非零值要占绝大多数，**不要用 0 填充凑长度**。\n"
        "第二，w1 的每一行是一个「感受野」，应当在通道 0（挡板）和通道 1（球）的"
        "相关下标上取正负号，从而对「球在挡板左侧/右侧」这类局面做出响应。\n"
        "第三，b2 与 w2 要让动作 1（左移）和动作 3（右移）的 logit 随局面变化，"
        "六个动作给相同值等于随机策略。\n" % N_PAR
    )
    return p


def call(prompt, tag):
    import s3_main as M
    key = M.read_key("DEEPSEEK_API_KEY")
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 8192, "temperature": 0.0, "stream": False,
            "thinking": {"type": "disabled"}}
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    t0 = time.time()
    txt = fr = err = ""
    try:
        req = urllib.request.Request(
            URL, data=raw, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + key, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=300,
                                    context=ssl.create_default_context()) as r:
            p = json.loads(r.read().decode("utf-8"))
        ch = (p.get("choices") or [{}])[0]
        txt = ((ch.get("message") or {}).get("content") or "")
        fr = ch.get("finish_reason") or ""
    except Exception as exc:                                    # noqa: BLE001
        err = "%s: %s" % (type(exc).__name__, str(exc)[:120])
    log("  %-8s %6.1fs finish=%-7s 正文=%6d字 %s"
        % (tag, time.time() - t0, fr or "ERR", len(txt), err[:60]))
    return txt


def parse(txt):
    m = re.search(r"\{.*\}", txt or "", re.S)
    if m:
        try:
            o = json.loads(m.group(0))
            w1 = np.array(o["w1"], dtype=float)
            b1 = np.array(o["b1"], dtype=float)
            w2 = np.array(o["w2"], dtype=float)
            b2 = np.array(o["b2"], dtype=float)
            if w1.shape == (D_H, D_IN) and w2.shape == (D_OUT, D_H):
                return w1, b1, w2, b2
        except Exception:                                       # noqa: BLE001
            pass
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt or "")]
    if len(nums) >= N_PAR:
        nums = nums[:N_PAR]
        i = 0
        w1 = np.array(nums[i:i + D_IN * D_H]).reshape(D_H, D_IN); i += D_IN * D_H
        b1 = np.array(nums[i:i + D_H]); i += D_H
        w2 = np.array(nums[i:i + D_H * D_OUT]).reshape(D_OUT, D_H); i += D_H * D_OUT
        b2 = np.array(nums[i:i + D_OUT])
        return w1, b1, w2, b2
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log("\n" + "=" * 80)
    log("A 方案 v3：按源码核对后重写提示词（400-%d-6，%d 个参数）" % (D_H, N_PAR))
    log("=" * 80)
    prompt = build_prompt()
    log("提示词 %d 字符" % len(prompt))
    (ROOT / "breakout_prompt_v3.txt").write_text(prompt, encoding="utf-8")

    ok = 0
    for r in range(REPS):
        txt = call(prompt, "rep%d" % r)
        res = parse(txt)
        if res is None:
            log("    解析失败")
            continue
        w1, b1, w2, b2 = res
        np.savez(OUT / ("a3_k%d_rep%d.npz" % (D_H, r)), w1=w1, b1=b1, w2=w2, b2=b2)
        # 关键诊断：挡板权重（通道0）与球权重（通道1）分开了吗？
        ch0 = np.abs(w1[:, 0::4]).mean()
        ch1 = np.abs(w1[:, 1::4]).mean()
        ch3 = np.abs(w1[:, 3::4]).mean()
        log("    已存 a3_k%d_rep%d.npz；非零 %d/%d" %
            (D_H, r, int((np.abs(w1) > 1e-9).sum()), w1.size))
        log("      通道平均|w|: 挡板(ch0)=%.4f 球(ch1)=%.4f 砖块(ch3)=%.4f" %
            (ch0, ch1, ch3))
        log("      w2[:,0]=%s  w2[:,1]=%s  b2=%s" %
            (np.round(w2[:, 0], 3).tolist(), np.round(w2[:, 1], 3).tolist(),
             np.round(b2, 3).tolist()))
        ok += 1
    log("\n成功 %d/%d 份" % (ok, REPS))


if __name__ == "__main__":
    main()
