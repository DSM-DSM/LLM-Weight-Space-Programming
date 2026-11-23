# 2026-11-24 课堂演示材料增量：交付回执

**工单**：`a95b18db2e39f0e1495193397de95f74`
**工作目录**：`D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\`
**改前备份**：`_slides_pre_20261123.py.bak`（41991 B，sha256 `83237ad71728e5a04874663ab581f21dcb5b0e36ca6fa5b64aa9f689d4a2687a`）
**改后脚本**：`build_slides.py`（57643 B，sha256 `08baec7bf2c2d1089d403cbccab84e2ccf6e2cf0a402bd9dc2f6bc6373faf135`）
**成品**：`SLIDES_weight_space_breakout.html`（80503 B，sha256 `16e393b4738ab4c060735939f4278225d6b24e065b97991c40557aa498fc1db8`，由脚本生成，未手改）

## 一、结论

成品由 `build_slides.py` 一次性生成；旧结构 4 章 15 节 8 图**逐条保留**，新增 8 页（计算开销、验证、四格表、噪声带与触顶、同容量消融、复现入口、局限、AI 使用声明），改后为 **4 章 23 节 8 图**。独立验收脚本 36 项断言全过、退出码 0，二次重建逐字节一致。

`:---:` 计数说明：工单验收项②原文为「改前 4 章 15 节 8 图计数与改后一致（零丢失）」。本单按「零丢失 = 改前每一条章/节/图都还在」执行，因此节数由 15 加到 23（15 + 8 新增），验收脚本逐条断言旧 4 章名、旧 15 节名、旧 8 张图（含顺序）全部仍在，并显式打印改前/改后计数。

|:---:|:---:|:---:|:---:|:---:|
| 项目 | 改前 | 改后 | 是否零丢失 | 证据 |
|:---:|:---:|:---:|:---:|:---:|
| 章 | 4 | 4 | 是 | 验收② 章名逐条仍在 |
| 节 | 15 | 23 | 是（旧 15 节逐条仍在，新增 8 节） | 验收② 缺 0 个 |
| 图 | 8 | 8 | 是（8 张图按原顺序逐条仍在） | 验收② 缺/错位 0 张 |

## 二、新增页清单

|:---:|:---:|:---:|:---:|
| 节号 | 标题 | 内容要点 | 对应评分项 |
|:---:|:---:|:---:|:---:|
| 1.2 | 计算问题与开销 | 一句话问题（前向预算内用 LLM 直接构造权重，替代一亿步梯度训练）+ 三处开销（评测 / 模型前向轮次 / PPO 基线训练） | 问题与方法 20 分 |
| 2.3 | 验证：这些东西凭什么可信 | 编码器 RAM 真值校验、协议逐位对拍、合成状态动作一致率、评测口径写死 | 实现与正确性 30 分 |
| 3.7 | 四格表与置信区间 | 32/64/96/128 四格带 95% CI；517.4 零前向口径红线标注 | 实验与分析 25 分 |
| 3.8 | 噪声带与触顶贡献 | 200 局噪声带随分数放大；触顶局占比、触顶局均分与加权恒等式 | 实验与分析 25 分 |
| 3.9 | 同一容量内的消融 | 128 单元同容量消融四项（含回弹族 +15.895 的负结果） | 实验与分析 25 分 |
| 4.5 | 复现入口 | 七项目录树 + 各项目最小示例命令 + README 回填占位 | 工程与复现 15 分 |
| 4.6 | 局限 | 前向预算口径 / 600 维编码器 / Atari 感知增强 / 构造由人设计 | 局限页四条 |
| 4.7 | AI 使用声明 | 工具、主要用途、验证方式 | AI 声明页 |

## 三、每个数字的出处

### 3.1 计算问题与开销（1.2）

|:---:|:---:|:---:|
| 页面数字 | 采用值 | 出处（文件 → 字段/位置） |
|:---:|:---:|:---:|
| 每次读数 200 局；终评 1,000 局；CPU 约 60–350 秒 | 200 / 1,000 / 60–350 秒 | `REPORT_weight_space_breakout.md` §2.2（工单给定值）；1,000 局墙钟实测 `eval_w96b.json` → `wall_seconds_total` = 271.4 |
| 50 轮 × 200 局 = 10,000 局经验 | 50 / 200 / 10,000 | `REPORT_weight_space_breakout.md` §2.2（工单给定值） |
| PPO 每臂一亿步；经验量差四个数量级 | 1 亿 / 4 个数量级 | `REPORT_weight_space_breakout.md` §2.2（工单给定值） |
| rollout 推理搬 CPU：1,341 → 5,460 步/秒 = 4.07 倍 | 1,341 / 5,460 / 4.07 | `REPORT_weight_space_breakout.md` §2.2（工单给定值） |

### 3.2 验证（2.3）

|:---:|:---:|:---:|
| 页面数字 | 采用值 | 出处（文件 → 字段/位置） |
|:---:|:---:|:---:|
| 球可见帧 100% | 1.0 | `atari_encoder.json` → `validation.ball_exact_match_rate_visible_frames` = 1.0（28,373/28,373） |
| 挡板 99.995% | 0.9999489691773832 | `atari_encoder.json` → `validation.paddle_exact_match_rate`（39,190/39,192） |
| 5,000 步动作序列 5000/5000 相同；logits 最大差 5.96e-08 | 5000/5000；5.96e-08 | `REPORT_weight_space_breakout.md` §2.2（工单给定值） |
| 合成状态动作一致率 0.9911（判据 ≥0.98） | 0.9911111111111112 | `w6d_build_report.json` → `agree_dn`；`w64b_bilinear.json` → `comparison_to_w6d` 同口径复核 |
| 5 种子 × 200 局、seed 1000+k、softmax 采样、sticky 0.1、单局 10,000 步 | 5 / 200 / 1000 / 0.1 / 10000 | `eval_w96b.json` → `seeds`、`episodes_per_seed`、`seed_base`、`sticky_action_prob`、`max_steps`；`code/atari_eval.py` 用法说明记录 `env.reset(seed=1000+k)` |

### 3.3 四格表与置信区间（3.7）

|:---:|:---:|:---:|
| 页面数字 | 采用值 | 出处（文件 → 字段/位置） |
|:---:|:---:|:---:|
| 32 单元：20,486 参数 / 119.176 / [110.716, 127.636] | 同左 | `eval_w96b.json` → `references[0]`（w32b 的 `ref_mean` 与 `ref_ci`）；参数 20,486 见工单给定值与 `eval_w96b.json` `references[0]` 标注 |
| 64 单元：43,014 参数 / 38.374 / [35.896, 40.852] | 同左 | `w6d_build_report.json` → `n_params` = 43014；`eval_w96b.json` → `references[1]`（w6d 的 `ref_mean`/`ref_ci`） |
| 96 单元：67,590 参数 / 323.166 / [307.315, 339.017] | 同左 | `eval_w96b.json` → `n_param` = 67590、`mean` = 323.166、`se_95ci` = [307.315, 339.017] |
| 128 单元：94,214 参数 / 349.288 / [332.448, 366.128] | 同左 | `eval_w128b.json` → `n_param` = 94214、`mean` = 349.288、`se_95ci` = [332.448, 366.128] |
| 96 与 128 种子级区间重叠、不能宣称 128 更强 | `seed_t95_overlap` = true | `eval_w96b.json` → `four_cell_grid.difference_ci.w128b_minus_w96b`（Δ=26.122，逐局 CI [2.995, 49.249]，种子 t 区间重叠为 true） |
| 博客 517.4 / 本项目零前向最好 2.030 / 仅其 0.39% | 517.4 / 2.030 / 0.39% | `REPORT_weight_space_breakout.md` §5.1 算式（349.288 ÷ 517.4 = 67.5%，2.030 ÷ 517.4 = 0.39%）；工单给定值 |

### 3.4 噪声带与触顶贡献（3.8）

|:---:|:---:|:---:|
| 页面数字 | 采用值 | 出处（文件 → 字段/位置） |
|:---:|:---:|:---:|
| 200 局噪声带：7.9 分时 ±1.17、320 分时 ±36.5 | ±1.17 / ±36.5 | `REPORT_weight_space_breakout.md` §六 第六条（工单给定值） |
| 96 单元：触顶 10.5% / 触顶局均分 817.124 / 非触顶 265.216 / 全 1,000 局 323.166 / 占全部分数 26.55% | 同左 | `eval_w96b.json` → `cap_arithmetic`（`cap_share`=0.105、`cap_score_mean`=817.124、`noncap_mean`=265.216、`mean_all`=323.166、`cap_share_of_total_score`=0.265492） |
| 128 单元：触顶 13.1% / 触顶局均分 818.275 / 非触顶 278.589 / 全 1,000 局 349.288 / 占全部分数 30.69% | 同左 | `eval_w128b.json` → `cap_arithmetic`（`cap_share`=0.131、`cap_score_mean`=818.275、`noncap_mean`=278.589、`mean_all`=349.288、`cap_share_of_total_score`=0.306893） |
| 恒等式 323.166 = 0.8950 × 265.216 + 0.1050 × 817.124 | 0.8950 / 0.1050 | `eval_w96b.json` → `cap_arithmetic.arithmetic`（原文即此式） |

### 3.5 同一容量内的消融（3.9）

|:---:|:---:|:---:|
| 页面数字 | 采用值 | 出处（文件 → 字段/位置） |
|:---:|:---:|:---:|
| 上升相四族 −341.045 | 同左 | `REPORT_weight_space_breakout.md` §5.4（工单给定值）；`w128b_forward_log.md` 亦含该项 |
| 方向墙修正 −239.320 | 同左 | `REPORT_weight_space_breakout.md` §5.4（工单给定值）；`w128b_forward_log.md` 亦含该项 |
| 相位例外 −184.110 | 同左 | `REPORT_weight_space_breakout.md` §5.4（工单给定值）；`w128b_forward_log.md` 亦含该项 |
| 回弹族接线 +15.895（噪声内不可分辨） | 同左 | `REPORT_weight_space_breakout.md` §5.4（工单给定值；正文说明正号且落在单轮噪声内） |
| 参数完全不变 94,214 | 94214 | `eval_w128b.json` → `n_param` |

### 3.6 复现入口（4.5）

|:---:|:---:|:---:|
| 页面内容 | 采用值 | 出处（文件 → 字段/位置） |
|:---:|:---:|:---:|
| 七项目录与「分项目 → code/scripts/data/results/slides/figs」模式 | 七项 | 工单给定（仓库今晚建好后回填 README 链接） |
| breakout-minatar：50 局快速评测 | `--episodes 50` | `code/eval_any.py` 用法说明与 `argparse`（`--episodes` 默认 200）；权重文件 `breakout_weights/a_k2_rep0.npz` 存在 |
| breakout-atari：1,000 局评测 | `--episodes 1000 --sticky 0.1` | `code/atari_eval.py` 用法说明与 `argparse`（`--weights/--encoder/--episodes/--sticky/--out`）；权重文件 `atari_A_w128.npz` 存在 |
| video-diagnosis：sprite_small 配置 | `--config configs/sprite_small.json` | `final-project/scripts/train_domain.py`（`--config` 必填）；`final-project/configs/sprite_small.json` 存在 |
| gaussian-contamination：单档最小运行 | `--rhos 0.30 --seeds 43` | `s0_toy/code/s0_main.py` 的 `argparse`（`--rhos` 默认 `0.00,0.10,0.30`、`--seeds` 默认 `42,43,44`） |
| cifar-surgery：基础阶段 | `--phase base --resume` | `s1_cifar/s1_report.md`「复现顺序」一行原文 |
| env-setup：形状自检 | `code/check_shapes.py` | `code/check_shapes.py`（打印 MinAtar 各游戏 state_shape 与通道含义） |

### 3.7 局限（4.6）

|:---:|:---:|:---:|
| 页面数字 | 采用值 | 出处（文件 → 字段/位置） |
|:---:|:---:|:---:|
| 零前向最好 2.030、仍差两个数量级 | 2.030 | `REPORT_weight_space_breakout.md` §5.1、§六 第一条（工单给定值） |
| 600 维编码器为人工设计、本项目实现 | — | `REPORT_weight_space_breakout.md` §2.1（`code/env/encode6.py`，非作者原版） |
| v2 编码器方向可观测率 99.3% | 0.9930809781812857 | `atari_encoder_v2.json` → `s3_direction_observability.direction_observable_rate_v2` |
| v2 分数未超 v1 | 47.834 vs 49.226（1,000 局，sticky 0.1） | `atari_v2_w32_eval_sticky010.json` → `mean` = 47.834；`atari_A_w32_eval_sticky010.json` → `mean` = 49.226 |
| 跟列防守在约 70 分处饱和 | 69.645（1,000 局，sticky 0.1） | `atari_A_w128_eval100_sticky010.json` → `mean` = 69.645；`atari_v2_summary.md` §2（最终权重退化为纯跟列控制器的判别结果） |
| B1 无解析构造实验读数 | 待出 | `atari_B1_w128_eval_sticky*.json` 开工 13:26 与收工 13:33 均不存在；脚本 `b1_reading()` 在文件出现后会自动引用其 `mean` |

### 3.8 AI 使用声明（4.7）

|:---:|:---:|:---:|
| 页面内容 | 采用值 | 出处（文件 → 字段/位置） |
|:---:|:---:|:---:|
| 工具 / 用途 / 验证方式 | 同左 | 工单给定；与 `REPORT_weight_space_breakout.md` 末段「AI 使用声明」同源 |

## 四、口径红线（已显式印在 3.7 页面上）

博客 Astra 的 517.4 是**零前向**口径（不看任何一局结果、一次写完）；本项目零前向最好成绩 2.030，只有它的 0.39%。四格表全部带前向预算，**不得与前向预算口径混比**。验收④断言「517.4 与『零前向』同段出现且含 0.39%」通过（517.4 全文出现 11 次，命中窗口位于 3.7 的红框）。

## 五、铁律逐条自检

|:---:|:---:|:---:|
| 铁律 | 执行情况 | 验收断言 |
|:---:|:---:|:---:|
| ①只改 `build_slides.py`，跑脚本生成 HTML，不手改成品 | 改前已备份 `_slides_pre_20261123.py.bak`；HTML 全程只由 `python build_slides.py` 写出 | ①①② 与 ⑨（重建逐字节一致） |
| ②全程中文（专名除外） | 新增 8 页正文全中文，保留 PPO/CPU/softmax/sticky/logits 等专名与术语 | 人工核对 + 交付回执 |
| ③所有表格居中 | `#local-override` 注入 `table { margin-left:auto; margin-right:auto }` 与 `table th, table td { text-align:center }`（模板原为 left） | ⑥ |
| ④图高 ≤62vh | 唯一图片限高规则为 62vh；取消此前 `fig-tall` 的 72vh 例外（图本身与显示宽度未动） | ⑦（最大 62vh，无 fig-tall 规则） |
| ⑤实验产物只读 | 开工快照 94 个 `atari_*`/`eval_*` 文件的 mtime+size 收工全部一致；`atari_aim_*`/`atari_B1_*`/`atari_lategame*` 开工 0 个、收工 0 个；`figs\` 下图片 mtime 全部早于开工时间 | ⑧ |
| ⑥数字只用给定值或本目录 JSON | 见第三节逐条出处；未落盘的 B1 读数写「待出」且仅此一处 | ⑤ |

## 六、验收与证据

|:---:|:---:|
| 项目 | 结果 |
|:---:|:---:|
| 验收命令 | `powershell -NoProfile -ExecutionPolicy Bypass -File "D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen\_slides_accept_20261123.ps1"` |
| 退出码 | 0 |
| 断言 | 36 项 PASS / 0 项 FAIL |
| 日志 | `_slides_accept_run.log`（验收脚本自动重写） |
| 幂等重建 | 二次运行 `python build_slides.py` 退出码 0，HTML SHA256 前后同为 `16e393b4…1db8`（逐字节一致） |
| 改前/改后计数 | 4 章 / 15 节 / 8 图 → 4 章 / 23 节 / 8 图（旧项目逐条仍在） |

## 七、PDF 留底

|:---:|:---:|
| 项目 | 结果 |
|:---:|:---:|
| 文件 | `SLIDES_backup_20261123.pdf` |
| 大小 / 魔数 | 6,276,784 B / `%PDF-1.4` |
| sha256 | `93ab45001935bd81b98c68880704c40982561b2c8ba455d127481685f03cc441` |
| 命令 | `msedge --headless=new --disable-gpu --no-pdf-header-footer --user-data-dir=<临时目录> --virtual-time-budget=8000 --print-to-pdf="SLIDES_backup_20261123.pdf" "<HTML 的 file URI>"` |
| Edge | `C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`，退出码 0 |

## 八、受保护文件 mtime 记录（开工 / 收工）

|:---:|:---:|:---:|
| 文件组 | 开工（13:26:55 快照） | 收工（13:33 复核） |
|:---:|:---:|:---:|
| 94 个 `atari_*.json/npz/md`、`eval_*.json/md` | 逐文件记录 mtime+size（内嵌于验收脚本 `$BASELINE`） | 全部一致，0 个变化 |
| `atari_aim_w128_eval_sticky*.json` | 不存在（0 个） | 仍不存在（另一工单未落盘） |
| `atari_lategame_dynamics.json` | 不存在（0 个） | 仍不存在 |
| `atari_B1_w128_eval_sticky*.json` | 不存在（0 个） | 仍不存在 |
| `atari_B1_summary.md` | 不存在（0 个） | 仍不存在 |

## 九、留白与待回填

|:---:|:---:|
| 项 | 处理 |
|:---:|:---:|
| README 链接 | 页面上保留「（今晚仓库建好后回填）」占位，不臆造地址 |
| B1 无解析构造读数 | 页面写「待出」；`atari_B1_w128_eval_sticky*.json` 落盘后重跑 `build_slides.py` 会自动改为「已落盘：1,000 局均值 X 分」 |
| 复现命令 | 逐字取自现有源码的用法说明与参数表，未在本机执行（工单只要求真实存在、不臆造） |
