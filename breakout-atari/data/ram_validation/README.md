# Atari Breakout 像素编码器：RAM 真值校验原始记录

本目录是 `code/atari_encode.py` 的校验留档：**哪一局、哪一步错了，错成什么样**，全部可复查。
汇总结论写在上级目录的 `atari_encoder.json`（`validation` / `random_baseline` 两段就是从这里汇总的）。

## 文件

|:---:|:---|
| `validate_random.json` / `.npz` | **主口径**：200 局随机策略（sticky=0.25、seed 7000..7199、39,192 帧）的逐帧汇总 + 失败案例（含像素字符画）。与 `f_random.json` 内容逐字节相同（同一份远端文件的两个名字） |
| `validate_random_pre_fix.json` / `.npz` | 同一口径的**上一版检测器**记录（23:57 跑的），保留它是因为 6 张失败截图正是从这份 npz 重放出来的；它比现在差（球 (x,y) 全对率 0.9958、y 方向最大误差 3 px），差异全部来自后来加入的遮挡推断，见下方“修复前后” |
| `validate_tracker.json` / `.npz` | 30 局「跟球策略」难例集（专把球打进砖块带：随机策略 200 局只有 109 帧进带，难例集有 619 帧） |
| `rand1000_sticky010.json` | 随机基线 1,000 局，sticky=0.1，**任务书口径**（5 组 x 200 局，`env.reset(seed=1000+k)`） |
| `rand1000_sticky025.json` | 随机基线 1,000 局，sticky=0.25，同一口径 |
| `rand1000_sweep_sticky010.json` / `rand1000_sweep_sticky025.json` | 补充口径（非任务书要求）：1,000 局各用不同 seed 1000..1199，用来看“同 seed 重复 200 次”对均值/方差的影响 |
| `failure_frames.json` | 6 个失败帧按原动作序列重放的完整记录（RAM 全 128 字节、检测结果、像素字符画） |
| `frames/*.png` | 上面 6 帧的截图（3 倍放大，带行列坐标） |
| `band_diag.json` | 砖块带渲染标定的证据（`dy=-1` 的 132 帧、37 帧 straddle、下方区域 9,136 帧 `dy=0`） |
| `ram_offset_scan.json` | RAM 偏移标定证据：570 步里 RAM[72]/[99]/[101] 与像素量的最大一致率（100% / 99.76% / 100%，其余字节 < 20%） |
| `README.md` | 本文件 |
| `encoder_selfcheck.log` | 编码器输出形状/类型/各通道语义的实测（4 局 x 120 步真实轨迹；ch0 只出现第 9 行、ch2 取值 0..1、ch4/ch5 斜面灰度 = 列号/9） |
| `verify_encoder_spec.log` | `code/verify_encoder_spec.py` 的 21 项规格校验（合成帧已知位置球/挡板、轨迹通道、灰阶平面、行列映射），21/21 PASS |
| `geometry_check.log` | 直接实测几何常量：墙宽 8 列、挡板行 189..192、砖块第 2 行占 63..68（=57+6） |
| `remote_state_probe.log` | 接手时远端 /data2/atari_work 的原样现状（上一单留了什么、缺什么） |

`.npz` 逐帧原始记录的字段：`ep/step/action/pad_det/ram72/ball_det_left/ball_det_top/ball_det_w/ball_det_h/`
`ram99/ram101/ball_in_band/ball_clipped/truth_grid_row/truth_grid_col/det_grid_row/det_grid_col/`
`truth_pad_grid/det_pad_grid`，以及失败索引 `fail_kind/fail_ep/fail_step`。

## RAM 布局（经验标定，非查表）

```
RAM[72]  (0x48) 挡板 x：像素左沿 = RAM[72] - 47     （55..191 -> 8..144）
RAM[99]  (0x63) 球   x：像素左沿 = RAM[99] - 49     （55..201 -> 6..152）
RAM[101] (0x65) 球   y：像素上沿 = RAM[101] + 9     （84..177 -> 93..186）
球是否在场：8 <= RAM[101] <= 179（不在场时为 0 或 180..208）
```

## 失败帧一览（对照 `frames/*.png`）

|:---:|:---|:---|
| 帧 | RAM 真值 | 现象与原因 |
|:---:|:---:|:---|
| `ep6_step119` | 球 (24,90) | 球在砖块带内，上方 3 行被仍存在的砖块盖住，只露出第 93 行 2 px；旧版报 (24,93)，**现已修好**（靠遮挡推断补回 3 行） |
| `ep9_step89` | 球 (59,92) | 同上，被盖 1 行；旧版报 (59,93)，现已修好 |
| `ep21_step195` | 球 (12,88) | 球整个压在砖块下面：像素上只剩 8 个「砖色」点，肉眼与砖块无区别（球与场地共用颜色寄存器）→ 不可恢复类 |
| `ep14_step110` | 球 (6,177) | 球 2 px 全在左侧 8 px 宽的墙后，像素上一个前景点都没有 → 不可恢复类 |
| `ep48_step235` | 球 (152,133) | 球 2 px 全在右侧墙后，同上 → 不可恢复类 |
| `ep15_step221` | 挡板 136 | 球黏在挡板左端（未发球），同色使挡板游程变 17 px，左沿多算 1 px → 现只剩 2 帧/39,192 |

## 修复前后（同一 200 局口径）

|:---:|:---:|:---:|
| 指标 | `validate_random_pre_fix` | `validate_random`（现行检测器） |
|:---:|:---:|:---:|
| 挡板左沿全对率 | 0.9998724 | 0.9999490 |
| 球可见帧 (x,y) 全对率 | 0.9958076 | **1.0**（28,373/28,373） |
| 球 y 最大误差 | 3 px | **0 px** |
| 球在场帧保守全对率 | 0.9958076 | 0.9995772 |
| 失败帧数 | 124 | 14 |

差值全部来自两处改动：①「可见高度 < 4 行且相邻行被砖块覆盖」时按遮挡方向补回缺失行；② 球矩形整体落在砖块带内时渲染比 RAM 高 1 行，检测补 +1（依据 `band_diag.json` 的 132/132 帧）。

## 复现方式

```
/data2/envs/atari/bin/python code/atari_validate_ram.py --episodes 200 --policy random \
    --out validate_random.json --npz validate_random.npz
/data2/envs/atari/bin/python code/atari_validate_ram.py --episodes 30 --policy tracker \
    --out validate_tracker.json --npz validate_tracker.npz

# 随机基线（任务书口径：5 组 x 200 局，env.reset(seed=1000+k)）
/data2/envs/atari/bin/python code/atari_eval.py --policy random --episodes 1000 \
    --sticky 0.1 --encoder code/atari_encode.py --seed-mode group --out rand1000_sticky010.json

# 补充口径（1,000 局各用不同 seed）
/data2/envs/atari/bin/python code/atari_eval.py --policy random --episodes 1000 \
    --sticky 0.1 --encoder code/atari_encode.py --seed-mode sweep --out rand1000_sweep_sticky010.json
```

失败帧重放：`code/replay_failures.py <npz> <ep> <step> --outdir DIR --seed0 7000`
（按 npz 里存的动作序列原样重放，保证复现的是同一帧）。
