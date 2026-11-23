"""sprite 剧情数据集生成器（域 B，全自研、零版权依赖）。

每段 12 帧灰度 64x64：前 4 帧作为模型输入、后 8 帧为预测目标。
- 角色：程序化像素小人（hero 圆头 + villain 方块），各带两帧走路动画；
- 背景：4 种低强度底纹（平底/渐变/竖条纹/星点），保证角色前景高对比；
- 运动：走/跑/跳/停/转场五种模式，反弹边界；
- 所有随机性来自显式种子的 numpy Generator，完全可复现。

为什么要自研，而不是直接用 MovingMNIST
--------------------------------------
1. 零版权依赖：全部像素由代码画出来，数据可以随仓库一起分发、也可以随时重建；
2. 可控：角色形状、背景强度、运动模式都是显式可枚举的，出问题时能一路追到
   "这次抽到的是哪种背景、哪种动作"；
3. 可复现：所有随机性都走 default_rng(seed)，同一 seed 重建的数据逐字节一致。

为什么是 4 + 8 的切分、64×64 灰度
---------------------------------
输入 4 帧、预测 8 帧是本项目模型（MiniSimVP）的固定接口，全仓库共用同一口径
（neurosurg/train.load_sprite_npz 里写死了 [:, :4] / [:, 4:12]），所以这里必须一致；
64×64 灰度则让"形状/运动"成为主要学习信号，而不是颜色和纹理。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

H = W = 64
# 12 = 4 + 8 是本项目任务定义的一部分：改这两个数等于换一个任务，
# 下游的 load_sprite_npz、模型输入帧数、所有已发布的指标都会随之失效，
# 所以它们被写成模块级常量、只在这里定义一次
FRAMES = 12          # 总帧数 = 4 输入 + 8 目标
N_INPUT = 4
N_TARGET = 8


# ---------------------------------------------------------------------------
# 角色 sprite（1 = 实体像素，绘制时乘高强度）
# ---------------------------------------------------------------------------

def hero_sprite(frame_phase: int) -> np.ndarray:
    """主角：圆头带眼、身体手臂、两帧交替腿（9x10）。

    用"逐块写 1"而不是画圆：64px 画布上抗锯齿的圆会引入中间灰度，
    反而让"前景=1.0、背景≈0.1"这个干净的对比度假设失效。
    10x9 这个尺寸是让身体（3 行）+ 手臂 + 腿都有位置可放的最小尺寸，
    再大就占掉太多画布、小到看不出"头/身/腿"的结构。
    frame_phase 决定腿的落点：两帧交替恰好形成最低限度的走路动画，
    单帧静止的角色在视频预测任务里几乎产生不了可学的运动信号。
    """
    m = np.zeros((10, 9), dtype=np.uint8)
    m[0:3, 2:7] = 1
    m[0, 3:6] = 0          # 头顶修圆
    m[1, 3] = 0
    m[1, 5] = 0            # 眼睛留洞
    m[3:7, 3:6] = 1        # 身体
    m[4:6, 1] = 1          # 左臂
    m[4:6, 7] = 1          # 右臂
    if frame_phase == 0:
        m[7:10, 2] = 1
        m[7:10, 6] = 1     # 腿位 A
    else:
        m[7:10, 3] = 1
        m[7:10, 5] = 1     # 腿位 B
    return m


def villain_sprite(frame_phase: int) -> np.ndarray:
    """反派：方块身体带眼、两帧交替底脚（9x9）。

    做成方块而不是另一个圆头小人：64px 下细节不可靠，两个角色只能靠**轮廓**区分，
    "圆头 vs 方块"是分辨率再低也读得出来的差别；脚部缺口交替提供同样的两帧动画。
    """
    m = np.zeros((9, 9), dtype=np.uint8)
    m[1:9, 1:9] = 1
    m[2, 3] = 0
    m[2, 5] = 0            # 眼睛
    if frame_phase == 0:
        m[8, 2] = 0
        m[8, 6] = 0
    else:
        m[8, 3] = 0
        m[8, 5] = 0        # 脚部缺口交替
    return m


# 角色注册表：把"名字"映射到"绘制函数"。上层（generate / make_seed / 短剧剧本）
# 只认名字，所以新增一个角色只需要在这里加一行，不必改动生成流程
SPRITES = {"hero": hero_sprite, "villain": villain_sprite}


# ---------------------------------------------------------------------------
# 背景与运动
# ---------------------------------------------------------------------------

def make_background(kind: int, rng: np.random.Generator) -> np.ndarray:
    """四种低强度背景（值域约 [0, 0.15]，前景 sprite 为 1.0）。

    强度上限压到 0.15 而不是随手取 0.5：背景与前景必须拉开一个数量级以上，
    模型才会去学"角色怎么动"，而不是去拟合"底纹本身怎么变"。
    四种底纹轮换则是防止走捷径——如果每段数据的背景都一样，
    模型完全可以靠记住背景来降低 loss，看起来"预测很准"，实际没学会运动。
    """
    bg = np.zeros((H, W), dtype=np.float32)
    if kind == 0:
        bg[:] = 0.05
    elif kind == 1:
        bg += np.linspace(0.02, 0.12, W, dtype=np.float32)[None, :]
    elif kind == 2:
        bg[:, ::8] = 0.10
    else:  # 星点
        ys = rng.integers(0, H, 12)
        xs = rng.integers(0, W, 12)
        bg[ys, xs] = 0.15
    return bg


# 动作表放在数据层（而不是写死在生成逻辑里）：save_split 会把它原样写进 manifest.json，
# 于是"这批数据到底含哪些动作"是可查的事实，而不是靠人记代码
MOTIONS = ["walk", "run", "jump", "pause", "teleport"]


class _Actor:
    """单个角色的运动状态与绘制。

    下划线前缀是因为它是生成器的内部状态机：外部只需要 generate / make_seed 这类
    "给我一批帧"的接口，不该直接操作某个角色的 x/vx。状态（位置、速度、跳幅）
    全部在 __init__ 里用传入的 rng 抽定，之后 step 只做确定性推进，
    这样"同一 seed 重建 = 同一条轨迹"。
    """

    def __init__(self, name: str, rng: np.random.Generator):
        """按名字取 sprite，并用 rng 抽初始位置、速度方向与幅度。

        位置上限写成 W - w + 1 / H - h + 1：保证 sprite **完整**落在画布内，
        否则一开场就被裁掉一角，模型会先学到"边界缺块"这种无关特征。
        纵向速度幅度（0.5~1.5）刻意小于横向（1.0~2.0）：横向是主运动方向，
        纵向只是轻微起伏；两者相等会让角色在大范围上下漂移，看起来更像抖动而不是走路。
        """
        self.name = name
        self.sprite = SPRITES[name]
        # 尺寸从 sprite 本身量出来：两个角色尺寸不同（9x10 与 9x9），
        # 写死任何一边都会让另一个角色的绘制/边界判断错位
        h, w = self.sprite(0).shape
        self.x = float(rng.integers(0, W - w + 1))
        self.y = float(rng.integers(0, H - h + 1))
        self.vx = float(rng.choice([-1, 1]) * rng.uniform(1.0, 2.0))
        self.vy = float(rng.choice([-1, 1]) * rng.uniform(0.5, 1.5))
        # 记下 sprite 的实际尺寸：位置边界（反弹判断）与逐像素绘制都要用它，
        # 而从实测形状取而不是把 9x10 写死，才能让两个不同尺寸的角色共用同一套逻辑
        self.w, self.h = w, h
        # 跳幅 6~12 px：既要在 64 高的画布里看出明显腾空，又不能跳出画面
        # （jump 模式的 y 偏移直接拿它乘 sin，幅度大了角色会长期停在画布外）
        self.jump_amp = float(rng.uniform(6.0, 12.0))

    def step(self, motion: str, t: int) -> None:
        """按运动模式推进一帧；teleport 在中段跳到新位置（剧情"转场"）。

        五种模式的差别集中在"速度"与"轨迹形状"两个维度上：
        walk 慢速 + 轻微起伏、run 双倍速 + 更高频起伏、jump 每 4 帧一个抛物线、
        pause 只做纵向微动、teleport 正常平移但在中段瞬移一次。
        pause 之所以不干脆完全静止：完全静止的片段会奖励"直接复制最后一帧"这种退化
        策略，留一点微动才能让模型学到"这一段的运动量很小"而不是"不用预测"。
        step 只依赖 (motion, t) 与自身状态，不读任何全局随机数，
        所以重放同一段序列一定得到同一条轨迹。
        """
        if motion == "walk":
            # 0.3*sin(t) 让轨迹不是纯直线：纯水平移动太容易被"复制上一帧"骗过
            self.x += self.vx
            self.y += 0.3 * np.sin(t)
        elif motion == "run":
            self.x += 2.0 * self.vx
            self.y += 0.5 * np.sin(2 * t)
        elif motion == "jump":
            # (t % 4)/4 走完半个 sin 周期，即每 4 帧完成一次"起跳—落地"；
            # 取负号是因为图像坐标 y 向下为正，"向上跳"要减
            self.x += 0.5 * self.vx
            self.y += -self.jump_amp * np.sin(np.pi * ((t % 4) / 4.0))
        elif motion == "pause":
            self.y += 0.2 * np.sin(t)
        elif motion == "teleport":
            self.x += 0.3 * self.vx
            if t == FRAMES // 2:  # 中段瞬移 = 场景切换
                # 新位置用"当前位置 + 帧号"派生一个独立种子，而不是用外部 rng：
                # 这样瞬移落点只取决于当时的轨迹，与抽样顺序无关，重放逐位一致。
                # 注意 t=6 落在目标段（输入只有 t=0..3），所以模型必须在没见过瞬移的
                # 情况下把它续写出来——这类样本是刻意保留的"外推"压力
                self.x = float(np.random.default_rng(int(self.x) * 1000 + t).integers(0, W - self.w + 1))
                self.y = float(np.random.default_rng(int(self.y) * 1000 + t).integers(0, H - self.h + 1))
        # 边界反弹：撞边后把位置夹回并反转速度方向，而不是直接夹住不动。
        # 贴边静止会让运动信号消失（模型会学到"到边上就不动"这种伪规律），
        # 反弹则让每个角色在整段序列里都保持"在动"
        if self.x < 0:
            self.x = 0.0
            self.vx = abs(self.vx)
        if self.x > W - self.w:
            self.x = float(W - self.w)
            self.vx = -abs(self.vx)
        if self.y < 0:
            self.y = 0.0
        if self.y > H - self.h:
            self.y = float(H - self.h)

    def draw(self, canvas: np.ndarray, t: int) -> None:
        """把 sprite 盖到画布上（整数像素对齐，越界裁剪）。

        前景直接写成 1.0（覆盖而不是叠加）：这样无论下面是什么底纹，
        角色像素的强度都严格相同，"角色在哪里"就是一个干净的二值事实。
        越界裁剪是最后一道保险——位置边界已经在 step 里处理过，
        但 teleport 是直接赋值新位置，这里再判一次才不会写越数组。
        """
        # 用帧号取模选动画相位，而不是维护一个内部状态位：
        # 同一段序列重放时相位必然一致，不依赖此前画过几帧
        m = self.sprite(t % 2)  # 两帧走路动画
        # round 而不是 int：int 向零截断（-3.7 → -3），角色向左移动时会出现"少走一格"
        x0, y0 = int(round(self.x)), int(round(self.y))
        for dy in range(self.h):
            for dx in range(self.w):
                yy, xx = y0 + dy, x0 + dx
                if 0 <= yy < H and 0 <= xx < W and m[dy, dx]:
                    canvas[yy, xx] = 1.0


# ---------------------------------------------------------------------------
# 序列生成
# ---------------------------------------------------------------------------

def generate(n: int, seed: int) -> np.ndarray:
    """生成 n 段 12 帧序列，uint8 (n, 12, 64, 64)，固定种子完全可复现。

    每段序列随机抽三件事：背景种类、是否让反派登场、整段共用哪种运动。
    随机性一律来自同一个 default_rng(seed)，抽的顺序就是代码顺序，
    所以"同一 seed 生成的数据集"可以逐字节复现——这是后面所有对比实验的前提。
    """
    rng = np.random.default_rng(seed)
    out = np.zeros((n, FRAMES, H, W), dtype=np.uint8)
    for i in range(n):
        # 背景在一段序列里保持不变：逐帧换背景会让模型去预测背景跳变，
        # 那是个比"角色怎么动"更容易拟合的目标，会把学习信号抢走
        bg = make_background(int(rng.integers(0, 4)), rng)
        # 主角必在场，再以 50% 概率加一个反派：这样数据里既有单人也有双人场景，
        # 模型不能只学会"盯住一个目标"，得处理遮挡与多目标
        actors = [ _Actor("hero", rng) ]
        if rng.random() < 0.5:  # 一半片段有反派登场（剧情感）
            actors.append(_Actor("villain", rng))
        # 整段共用一个动作：动作因此是可以从序列里"读出来"的属性，
        # 而不是逐帧混合出来的模糊状态（后者让定性分析无法归因）
        motion = MOTIONS[int(rng.integers(0, len(MOTIONS)))]
        for t in range(FRAMES):
            canvas = bg.copy()
            for a in actors:
                # 第 0 帧不做位移：初始位置本身就是"起点"。
                # 这里必须与 make_seed 保持同一写法——若一边推进、另一边不推进，
                # 短剧 demo 的种子帧就与训练数据的第 0 帧不再同构，
                # 模型等于在没见过的输入分布上续写（现象是"模型变差了"，很难归因）
                if t > 0:
                    a.step(motion, t)
                a.draw(canvas, t)
            # clip 是防御性的：前景覆盖写 1.0、背景 ≤0.15，理论上不会超过 1，
            # 但保留它能让 uint8 转换在任何情况下都不发生回绕（越界会变成黑点）
            out[i, t] = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
    return out


def generate_split(seed: int, n_train: int, n_val: int, n_test: int) -> dict:
    """三个切分用互不相同且远离的种子，保证样本独立。

    偏移量取 1e6 / 2e6 而不是 seed+1 / seed+2：让 manifest 与日志里的三个 seed
    一眼就能看出"这是三个独立切分"，而不是"同一个实验的 seed 递增"。
    真正保证独立性的其实是下一件事——三个切分各自独立生成。
    所以**不要改成"同一 seed 生成一大段、再前后切片"**：相邻样本往往来自
    同一段轨迹的附近，验证集会与训练集高度相似，等于把验证集泄漏进训练，
    指标会虚高得离谱，而且从报表上完全看不出问题。
    """
    return {
        "train": generate(n_train, seed),
        "val": generate(n_val, seed + 1_000_000),
        "test": generate(n_test, seed + 2_000_000),
    }


def save_split(out_dir: str | Path, seed: int, n_train: int, n_val: int, n_test: int) -> dict:
    """落盘 npz + manifest，返回路径信息。

    npz 只装数组、manifest.json 装"这些数据是怎么来的"：seed、帧数口径、
    每切分样本数、文件路径、动作与角色清单。分开的理由是 manifest 要给人读、
    要能进报告附录、要能在 diff 里看出变化；把元信息塞进 npz 就查不动了。

    返回的 manifest 与写盘内容一致，调用方可以直接拿它做核对或打印。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = generate_split(seed, n_train, n_val, n_test)
    paths = {}
    for name, arr in splits.items():
        p = out_dir / f"sprite_{name}.npz"
        # 键名固定为 frames：这是下游 load_sprite_npz 的硬约定，
        # 换成别的名字会在训练脚本里以 KeyError 的形式炸出来
        np.savez_compressed(p, frames=arr)
        paths[name] = str(p)
    manifest = {
        "seed": seed,
        "frames": FRAMES,
        "n_input": N_INPUT,
        "n_target": N_TARGET,
        "size": [H, W],
        # 各切分实际样本数：写进 manifest 是为了让"切分是否按预期生成"成为可核对的事实，
        # 而不是只能靠重新跑一遍 generate 去数
        "counts": {k: len(v) for k, v in splits.items()},
        "files": paths,
        "motions": MOTIONS,
        "characters": list(SPRITES),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def preview(out_dir: str | Path, split: str = "train", k: int = 4, scale: int = 3) -> Path:
    """导出前 k 段序列的 12 帧网格图，供人工快速质检。

    版式是"段 = 一行"：每段 12 帧横向拼成一行、k 段纵向堆叠，
    这样一眼就能看出"角色有没有动""背景是否恒定""动作是不是抽到了想要的哪种"。
    放大用 NEAREST，避免插值糊出灰边让人误判"画面变糊了"。
    这个函数只产出 PNG，不参与训练与评测。
    """
    out_dir = Path(out_dir)
    arr = np.load(out_dir / f"sprite_{split}.npz")["frames"][:k]
    rows = []
    for seq in arr:
        row = np.concatenate(list(seq), axis=1)  # 12 帧横向拼接
        rows.append(row)
    grid = np.concatenate(rows, axis=0)
    img = Image.fromarray(grid).resize((grid.shape[1] * scale, grid.shape[0] * scale), Image.NEAREST)
    p = out_dir / f"preview_{split}.png"
    img.save(p)
    return p


def make_seed(motion: str = "walk", character: str = "hero", bg_kind: int = 0,
              seed: int = 0, n: int = 4) -> np.ndarray:
    """按指定运动/角色/背景生成 n 帧"种子片段"（短剧 demo 的场景条件）。

    返回 uint8 (n, 64, 64)。

    为什么复用 make_background / _Actor / step / draw 而不另写一套"造种子帧"的代码：
    demo 的输入必须与训练数据同分布。只要这里和 generate 的实现分叉一点
    （背景强度、位移公式、初速范围），模型就是在没见过的输入上续写，
    短片会失真，而现象是"模型变差了"——极难归因的假象。

    n 默认 4，正好是模型的输入帧数（N_INPUT）。
    """
    rng = np.random.default_rng(seed)
    bg = make_background(bg_kind, rng)
    actor = _Actor(character, rng)
    frames = []
    for t in range(n):
        canvas = bg.copy()
        if t > 0:
            actor.step(motion, t)
        actor.draw(canvas, t)
        frames.append(canvas)
    return np.clip(np.array(frames) * 255.0, 0, 255).astype(np.uint8)
