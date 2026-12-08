# report/figures 图件索引

本目录只放报告 \includegraphics 直接引用的图件与一个生成脚本；每张图的来源、内容与数据出处如下（原文图片均为逐字节复制，未重绘、未缩放）。

| 文件 | 来源 | 内容 | 数据出处 |
|:---:|:---:|:---:|:---:|
| `fig_w128b_50rounds.png` | `breakout-minatar/figs/` | 600→128→128→6 网络 50 轮前向的得分轨迹，叠同配置 PPO 20.120 与候选 A 重复读数均值 | `results/weights/w128b_rounds.json`、`results/baseline/ppo_600_wide.json` |
| `fig_minatar_landing.png` | `breakout-minatar/figs/` | “落点读数 = 球列 + 剩余帧数（撞墙先折返）”示意（第 1 列撞左墙折返落第 1 列） | 真实 `act('n')` 在 `code/env/minatar_breakout.py` 上逐帧推进 |
| `fig_minatar_deadzone.png` | `breakout-minatar/figs/` | “死区”示意：读数偏 0.36 列后 0.64 < 死区半宽 0.75，判为不动 | 死区半宽取自 `docs/forward_log/w128b_forward_log.md` 原文 |
| `fig_trial_025.png` | `breakout-minatar/figs/` | 第 1/2/3 轮试错—崩—撤回三点折线（325.935 / 33.060 / 351.805） | `w128b_rounds.json` 第 1/2/3 轮 |
| `fig_ablation_wall.png` | `breakout-minatar/figs/` | 左：同容量消融四柱（349.288 / 119.540 / 64.330 / 3.320）；右：球撞左墙掉头的真实三帧 | 左读 `w128b_rounds.json` 第 9/10/25 轮，参照 349.288 为 1,000 局终评；右图由真实 `act('n')` 逐帧推进 |
| `fig_demo_strip.png` | 本目录 `make_demo_strip.py` 生成 | 演示动图第 0/99/199/299 帧的横向拼接（第 1 局第 10/1000/2000/3000 步，得分 0/84/168/251） | `breakout-minatar/slides/demo_breakout.gif`（由 `w128b_dsh.npz` 权重直接跑出） |
| `fig_video_contact.png` | `breakout-minatar/figs/` | 视频预测模型 clean / damaged（GN 增益 ×0.1）/ llm 修后 的逐帧对比，walk / run / jump / teleport 四动作 | `video-diagnosis/v1/demo/gn_scale_contact.png` 原图（未重新截帧） |

重新生成演示帧条带：在仓库根运行 `python report/figures/make_demo_strip.py`（需要 Pillow）。
