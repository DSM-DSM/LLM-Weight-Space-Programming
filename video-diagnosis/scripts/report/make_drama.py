"""短剧 demo 管线（M6）：剧本 -> 场景条件 -> 术后模型自回归生成 -> 拼接成片。

用法：
    python scripts/report/make_drama.py --ckpt checkpoints/movingmnist_seed0/best.pt \
        --script demo/drama/script.json --out demo/drama/out --upscale 4

为什么单独写一条管线
--------------------
这条管线**不产生任何论文指标**，它只负责把"模型真的会续写画面"变成一个能直接播
的短片：拿术后模型一直接龙 rollout 出几十帧，从 64×64 灰度序列拼成 gif/mp4。
成绩好不好由 aggregate.py 汇总数字；"看起来像不像一段戏"只能用这个脚本证明。

为什么剧本是外部 JSON 而不是写死在代码里
----------------------------------------
剧本（谁、在哪、做什么动作、几帧、配什么字幕）是给人改的，模型只是执行者。
剧本外置之后，同一份 ckpt 可以反复换剧情出片，既不用改代码，也不会引入回归风险。

产物与降级策略
--------------
1. <tag>.gif       —— 一定产出，不依赖任何外部程序；
2. <tag>.mp4       —— 只有系统装了 ffmpeg 才产出；
3. <tag>_sheet.png —— 8 格关键帧拼图，给报告/幻灯片直接引用。
缺 mp4 不算失败：demo 的价值在于"能看"，不该因为某台机器没装编码器就整条跑不完。
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# 把仓库根塞进 sys.path：脚本经常被从别的 cwd 调用（比如在 results/ 里执行），
# 这样 import neurosurg 不依赖 PYTHONPATH，也不必非要站在仓库根启动
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neurosurg.data import sprite_drama
from neurosurg.models import MiniSimVP


@torch.no_grad()
def rollout(model: torch.nn.Module, seed_frames: torch.Tensor, n_frames: int,
            device: torch.device) -> torch.Tensor:
    """自回归生成：用最后 4 帧滚动预测，输出 (n_frames,64,64) in [0,1]。

    模型一次只吃 4 帧、吐 8 帧，所以要循环"取窗口 -> 预测 -> 挪窗口"：
    - 输出帧数不必是 8 的整数倍，因此最后一轮按剩余帧数 take 截断，
      避免为了对齐而多生成几帧（那会改变 script 里写的时长）；
    - 窗口固定为最后 4 帧，这是 MiniSimVP 的输入帧数（硬约定），
      用 [-4:] 而不是 [-8:] 才能让下一轮的前向合法。
    """
    model.eval()
    # 生成缓冲区放在显存/设备上滚动：每轮只做一次前向，不必每帧来回搬数据
    buf = seed_frames.to(device)  # (4,64,64)
    # 已生成帧存在 CPU 上：短片有几十帧，占显存没有意义，也方便最后统一转 PIL
    out = [buf[i].cpu() for i in range(buf.shape[0])]
    while len(out) < n_frames:
        # pred 是模型对"接下来 8 帧"的预测；只取还需要的 take 帧
        pred = model(buf.unsqueeze(0))[0]  # (8,64,64)
        take = min(8, n_frames - len(out))
        out.extend([pred[i].cpu() for i in range(take)])
        # 滑动窗口：拼上新帧后只留最后 4 帧，供下一轮预测使用
        buf = torch.cat([buf, pred[:take]])[-4:]
    return torch.stack(out)


def _font(size: int):
    """优先用系统中文字体（PIL 默认字体不含 CJK，字幕会变方块）。

    逐个候选 try/except 而不是先探测文件存在性：不同 Windows 版本的字体集合不同
    （msyh=微软雅黑、simhei=黑体、simsun=宋体），直接尝试加载最省事，
    加载失败会抛 OSError，吞掉它继续试下一个即可。
    全都失败时退回 Pillow 的内置位图字体——字幕变方块，但整条管线不会因此崩掉。
    """
    for name in ("msyh.ttc", "msyhl.ttc", "simhei.ttf", "simsun.ttc"):
        try:
            return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # 旧版 Pillow 不支持 size 参数
        return ImageFont.load_default()


def _to_pil(frame: torch.Tensor, upscale: int, caption: str, t: int) -> Image.Image:
    """把一帧 (64,64) 浮点张量变成可直接进 gif/mp4 的 PIL 图（可带字幕条）。

    t 是**全片**帧号而不是场景内帧号：字幕上的 "t=" 因此跨场景连续，
    观众能看出"这一段是第几秒"，也方便对着 JSONL 日志定位某一帧。
    """
    # clamp 之后再转 uint8：模型输出理论上在 [0,1]，但自回归滚动会累积轻微越界，
    # 不 clamp 的话乘 255 会溢出成乱码像素
    arr = (frame.clamp(0, 1).numpy() * 255).astype(np.uint8)
    # NEAREST 放大：这是像素风格的 sprite 画面，双线性/双三次会把方块糊成灰边
    img = Image.fromarray(arr).resize((64 * upscale, 64 * upscale), Image.NEAREST)
    if caption:
        # 只在有字幕时才加高 28px 的深色底条：
        # 1) 深底保证浅色字幕在任何画面上都能读；
        # 2) 同一批帧的字幕条高度一致，后面拍平成拼图时才能整齐对齐
        canvas = Image.new("RGB", (img.width, img.height + 28), (16, 16, 16))
        canvas.paste(img.convert("RGB"), (0, 0))
        d = ImageDraw.Draw(canvas)
        d.text((6, img.height + 4), f"{caption}  t={t}", fill=(230, 230, 230), font=_font(14))
        return canvas
    return img


def build_drama(model, script: dict, device, out_dir: Path, upscale: int = 4,
                tag: str = "film") -> dict:
    """按剧本逐场景 rollout，并落盘 gif / mp4 / 关键帧拼图三件产物。

    返回产物路径与场景元信息（scenes 里的 caption / frames / motion）：
    main() 会把它打成 JSON 输出，方便脚本化核对"这一次到底出了什么"。

    每个场景的种子帧由 make_seed 现场生成，种子来自 scene["seed"]（缺省用场景序号），
    因此同一份 script.json 反复跑得到的种子帧完全一致——模型是确定性的，
    整段短片也就可复现。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    all_frames: list[Image.Image] = []
    scene_meta = []
    # 全局帧号：跨场景累加，字幕上的 t= 因此是全片时间轴而不是每场归零
    t_global = 0
    for si, scene in enumerate(script["scenes"]):
        # 场景条件（动作/角色/背景/种子）全部来自剧本：模型只负责"往下续"，
        # 所以剧情可控；换成别的臂的 ckpt 时剧情不变，只有画质变，对比才干净
        seed = sprite_drama.make_seed(
            motion=scene.get("motion", "walk"),
            character=scene.get("character", "hero"),
            bg_kind=scene.get("bg", 0),
            seed=scene.get("seed", si),
            n=4,
        )
        # uint8[0,255] -> float[0,1]：与训练时的输入量纲严格一致，
        # 模型从没见过 0-255 的输入，直接喂会得到一片噪声
        seed_t = torch.from_numpy(seed.astype(np.float32) / 255.0)
        # 每场默认 24 帧：按 10fps 播约 2.4 秒，够看清一段动作又不至于太长
        n_frames = int(scene.get("frames", 24))
        frames = rollout(model, seed_t, n_frames, device)
        caption = scene.get("caption", f"scene {si + 1}")
        for i, fr in enumerate(frames):
            all_frames.append(_to_pil(fr, upscale, caption, t_global + i))
        t_global += n_frames
        scene_meta.append({"scene": si + 1, "caption": caption, "frames": n_frames,
                           "motion": scene.get("motion", "walk")})
    # 先出 GIF：它是唯一不依赖外部程序的产物，即使 ffmpeg 缺失，demo 依然可看。
    # duration=100 即 10fps；loop=0 表示无限循环播放
    gif_path = out_dir / f"{tag}.gif"
    all_frames[0].save(gif_path, save_all=True, append_images=all_frames[1:],
                       duration=100, loop=0)
    mp4_path = None
    # 没有 ffmpeg 就静默跳过 mp4：demo 管线不该因为机器缺编码器而整体失败
    if shutil.which("ffmpeg"):
        frames_dir = out_dir / f"{tag}_frames"
        frames_dir.mkdir(exist_ok=True)
        # ffmpeg 的 image2 序列输入要求磁盘上存在连续编号的图片文件，
        # 所以必须先把整段帧落成 PNG 再交给它，不能直接把内存里的 PIL 对象喂进去
        for i, fr in enumerate(all_frames):
            fr.save(frames_dir / f"{i:05d}.png")
        mp4_path = out_dir / f"{tag}.mp4"
        # -framerate 10 与 gif 的 100ms 对齐，两种格式看起来速度一致；
        # -pix_fmt yuv420p 是播放器/VoD 平台最通用的像素格式（缺了它 PowerPoint
        # 与部分手机播放器可能打不开视频）；-y 覆盖旧文件，便于反复重跑
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                        str(frames_dir / "%05d.png"), "-pix_fmt", "yuv420p",
                        str(mp4_path)], check=True, capture_output=True)
    title_path = out_dir / f"{tag}_sheet.png"
    # 一张关键帧拼图，方便报告/幻灯片直接引用
    # 少于 8 帧（剧本太短）时按实际帧数出图，避免切出空格子
    k = min(8, len(all_frames))
    # 等距抽帧而不是取前 8 帧：拼图要覆盖整片的时间跨度，才能体现"越演越远"
    picks = [all_frames[int(i * (len(all_frames) - 1) / max(1, k - 1))] for i in range(k)]
    # 所有帧尺寸一致（同 upscale、同字幕条高度），所以量第一张就能排版
    w = picks[0].width
    h = picks[0].height
    # 固定 4 列 × 2 行：8 格刚好放一屏，宽高比与 16:9 幻灯片接近
    sheet = Image.new("RGB", (w * 4, h * 2), (10, 10, 10))
    for i, p in enumerate(picks):
        sheet.paste(p.convert("RGB"), ((i % 4) * w, (i // 4) * h))
    sheet.save(title_path)
    return {"gif": str(gif_path), "mp4": str(mp4_path) if mp4_path else None,
            "sheet": str(title_path), "scenes": scene_meta,
            "total_frames": len(all_frames)}


def main() -> None:
    """命令行入口：读 ckpt + 剧本，出片，最后把产物清单打成 JSON 打到 stdout。"""
    ap = argparse.ArgumentParser(description="短剧 demo 管线")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--script", default="demo/drama/script.json")
    ap.add_argument("--out", default="demo/drama/out")
    ap.add_argument("--upscale", type=int, default=4)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    # utf-8-sig 容忍 BOM：剧本是人工编辑的文件，Windows 编辑器常悄悄加 BOM
    script = json.loads(Path(args.script).read_text(encoding="utf-8-sig"))
    # 自回归出片本身很轻（一次 4→8 帧），有卡用卡、没卡用 CPU 都能跑完
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 先读到 CPU 再决定放到哪：map_location 写 cpu 才能在没卡的机器上打开 ckpt。
    # weights_only=False 是因为 ckpt 里除了权重还有 cfg/arm/"final" 指标等普通对象
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    # from_state_dict 只按权重形状反推结构、并不装入权重，所以紧接着必须 load_state_dict；
    # 这样"结构以权重为准"，不会出现配置里的 base/帧数与实际 ckpt 不一致的加载错误
    model = MiniSimVP.from_state_dict(ckpt["model_state"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    # 默认用 ckpt 所在目录名当产物前缀（如 movingmnist_seed0）：
    # 连续跑多个臂时产物名天然不同，不会互相覆盖
    tag = args.tag or Path(args.ckpt).parent.name
    meta = build_drama(model, script, device, Path(args.out), args.upscale, tag)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
