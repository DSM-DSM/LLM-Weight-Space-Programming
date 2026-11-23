# 回执：图 2 补 3 对 8 / 6 对 9 + 重建演示网页（工单 e1c0778d）

时间：2026-11-22 17:41–17:58
目标工作区（交付物）：`D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen`
会话工作区（验收命令在此执行）：`D:\AI-Company\AI-Company-s7_weightgen`

## 一、一句话结论

`figs/fig_mnist_pairs.png` 由「0v1 + 十类」重画为**三对并列 + 十类**四组柱同框，三对 LLM 均值
**0.4949 / 0.6802 / 0.6206** 全部由 csv 现算（与工单表逐位一致）；`build_slides.py` 里 4.2 的
三张图图注按实际内容重写后重建 `SLIDES_weight_space_breakout.html`，三处「（图待补）」归零、
图号顺延为 1–8，`_check_numbering.py` 6 组 30 项全 OK，校徽规则仍在 `local-override` 段内。

## 二、读了什么（先行确认列名与数值）

| 文件 | 读到的东西 |
|:---|:---|
| `s7_mnist_pairs.csv` | 12 行，表头 `task,cond,rep,acc,acc_rand,acc_lda,acc_lr,status,w_mean,w_absmax`（与 `s7_mnist.csv` 完全一致）；`T8_3v8` 6 行、`T9_6v9` 6 行，各 = 三条件 × 两重复 |
| `s7_mnist_pairs.md` | 同口径说明：LLM = 6 行 `acc` 算术平均，基线取同 task 的 `acc_rand`/`acc_lda`/`acc_lr` |
| `s7_mnist.csv` | `T6_0v1` 6 行（0 对 1）+ `T7_ten` 6 行 |
| `s7_mnist10.csv` | 十类 7 种方法：0.1022 / 0.7404 / 0.3873 / 0.4989 / 0.4989 / 0.3740 / 0.8792 |
| `run_s7_mnist_pairs.log` | 远端跑批日志，与 csv 的 12 行逐行对应（只读，未重跑） |

## 三、任务一：重画 `figs/fig_mnist_pairs.png`

生成脚本 `_figs_build/make_fig2.py` 整个重写：**运行时从 csv 现算，脚本里不写死任何 acc 数值**；
`acc_rand`/`acc_lda`/`acc_lr` 取任一行的同时断言「同 task 各行必须一致」，不一致直接 SystemExit。

现算结果（脚本 stdout + `_figs_build/fig2_values.json`）：

| 任务 | 行数 | LLM 均值（6 行 acc 平均） | acc_rand | acc_lda | acc_lr | 单行 acc 区间 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| T6_0v1（0 对 1） | 6 | 0.4949（0.4948999999…） | 0.4949 | 0.9864 | 0.9965 | 0.4949 ~ 0.4949 |
| T8_3v8（3 对 8） | 6 | 0.6802（0.6801833333…） | 0.5066 | 0.8810 | 0.9524 | 0.5066 ~ 0.9230 |
| T9_6v9（6 对 9） | 6 | 0.6206（0.6206166666…） | 0.4893 | 0.9668 | 0.9913 | 0.4893 ~ 0.8682 |

版式：**上排三对并列**（同一坐标轴、同一 y 轴 0–1.30，每组四根柱）+ **下排十类横条**（保留原图独立结论）。
风格沿用上一版：人大红 `#971f30`、底色 `#fdf8f8`、Microsoft YaHei、dpi=150、成品 **1599×1116 px**（≤1600）。

三件必须表达的事实，图上都直读得到：

1. **0 对 1 落在随机水平**：LLM 柱与随机柱之间画双向箭头，上方红字「LLM = 随机 = 0.4949 / 完全落在随机水平」；
   每组还有一条与 `acc_rand` 同高的灰色虚线横贯整组，并逐组标出「高于随机线 ±0.0000 / +0.1736 / +0.1313」。
2. **三对都在 LDA 与逻辑回归之下**：顶部注释带逐对给出「LLM 比 LDA 低 0.4915 / 0.2008 / 0.3462、
   LLM 比 LR 低 0.5016 / 0.2722 / 0.3707」（脚本按 `acc_lda − llm`、`acc_lr − llm` 现算）。
3. **难度差异**：图下方两行小字——「按逻辑回归 acc_lr 排，3 对 8 最难（比 0 对 1 还低 0.0441）——
   而 LLM 恰在最难的 3 对 8 上最高（0.6802 > 0.6206 > 0.4949）」，并说明「0 对 1 的 LLM 最低 ≠ 它最容易」。
   难度排序与「LLM 最高的一对」都是脚本从 csv 排序得出（`hardest_pair_by_acc_lr`、`llm_order_desc` 写在 json 里）。

成品已同时写入两处 `figs/`（目标工作区与会话工作区），md5 `F302E8AE3F455C245C22F2317476396C`，
旧图备份在 `_bak_20261122_fig2/fig_mnist_pairs.png`（md5 `00EECC26556C555A543697266A38F5BE`）。

## 四、任务二：重建演示网页

1. `figs/` 下三张图核对：`fig_gauss_boundary.png` / `fig_mnist_pairs.png` / `fig_video_repair.png` 全部存在（True/True/True）。
2. `python build_slides.py` → exit 0，`written: SLIDES_weight_space_breakout.html 48280 bytes`（字符数；文件 62,981 字节）；
   自述「章 4 个 / 节 14 个（1.1 → 4.3）」「**图注 8 条：图 1 … 图 8**」「6 张图全部已插入」「slide 15 处 / table 13 个」。
3. `python _check_numbering.py` → **exit 0**，6 组 30 项全 OK：章头 4、带号 h3 14/14、节号逐条匹配 1.1→4.3、
   图号连续 `[1,2,3,4,5,6,7,8]`、**待补占位 0 = 缺文件数 0**、`div.slide` 15、`table` 13、`act-header` 4。
4. **校徽规则复核**：`html[data-theme="14"] .slide::before` 全文出现 1 次，且**确实在 `<style id="local-override">` 段内**
   （用正则把该 style 段切出来单独匹配得到 True）；`ruc_beamer_templates/pic/中国人民大学-logo.svg` 路径未变。
5. 重建幂等：目标工作区连跑两次 `build_slides.py`，sha256 均为 `BC53B797EFAB869D…`；
   会话工作区补上两张缺图后再跑，产物与目标工作区**逐字节相同**（同 sha256）。

## 五、任务三：4.2 节三张图的图注（写进 `build_slides.py` 的 `FIGS`，不手改 HTML）

| 图 | 图号 | 新图注点明的事实 |
|:---|:---:|:---|
| `fig_gauss_boundary.png` | 图 6 | 污染让狗的整团被划进「猫」（dog_fp 0.4600 → 0.9920，acc_hard 0.8845 → 0.7500）；oracle 精确切回（‖ΔW‖ = 0.000000，dog_fp 回 0.4600）；LLM 只挪动一点（0.8080），**只补回 34.6%**，算式 (0.9920−0.8080)/(0.9920−0.4600) 写在注里；**A5 权重未留档，该格底色是实算的 A1、红虚线是实算的 A0**，只有角标指标是 A5 实测 |
| `fig_mnist_pairs.png` | 图 7 | 三对数字的 LLM vs 随机/LDA/LR 逐对给数：0 对 1 **完全落在随机**（0.4949 = 0.4949，对 0.9864 / 0.9965）；3 对 8 与 6 对 9 **高于随机（+0.1736 / +0.1313）但仍远低于监督基线**（低 0.2008/0.2722 与 0.3462/0.3707）；并写明难度差（3 对 8 的 acc_lr 最低 0.9524 而 LLM 恰最高）；下排十类方向余弦 0.8792 但准确率 0.4989 |
| `fig_video_repair.png` | 图 8 | clean **0.007581** / damaged **0.040315** / random **0.040325** / LLM **0.007581** / oracle **0.007581**，并点明「**LLM 修后与 clean 只差 4e-10**」 |

顺带改的一处：`render_fig()` 现在会把图注里的 `<strong>` 从 `alt` 属性中剥掉（`alt` 只留纯文字），
正文 `.fig-cap` 里仍保留加粗——这是为了让图注能标重点，同时不乱 HTML 属性。

## 六、渲染复核（headless Edge 截图）

`_shots/20_full.png` 为整页 1600×14000 截图；4.2 节按 y 切三段：
`21_slide42.png`（正文+表格）、`22_slide42b.png`（图 5/6/7）、`23_slide42c.png`（图 8 + 三条要点 + 警示框）。
四张图都在位、图注全文可读、卡片右上角校徽水印正常，4.3 节紧随其后，版式未破。

## 七、硬约束自查

| 约束 | 结果 |
|:---|:---|
| 不改 `s7_mnist.csv` / `s7_mnist_pairs.csv` / `s7_mnist10.csv` / `v1_video/MERGE_local_min.md` / `s0_toy/results.csv` | mtime 仍为 11-18 20:58 / 11-22 17:33 / 11-18 21:20 / 11-17 17:37 / 11-17 10:10（均早于本单开工 17:41） |
| 不删/不覆盖 figs 下其他图 | `fig_video_repair.png`(17:40:20) / `fig_video_contact.png`(11-17) / `fig_wsp_map.png`(13:32) / `exp1_games.png`、`exp5_minatar.png`(11-16) mtime 全未变；**`fig_gauss_boundary.png` 在 17:48:03 被另一个并发工单改过（见第八节第 4 条），不是我改的** |
| 只改 `fig_mnist_pairs.png` 这一张 | 本单写进 `figs/` 的只有 `fig_mnist_pairs.png`（17:44:42）与 `FIG_CAPTIONS.md`（17:47:01） |
| 4 章 14 节 / 15 处 slide / 13 个 table | 15 / 15 / 13，未减少 |
| 改模板主样式与主题包 | `theme-pack.js`、`<style id="theme-css">` 未动 |

## 八、如实说明（三处需要知道的事）

1. **会话工作区的 `figs/` 原本缺 `exp5_minatar.png` 与 `exp1_games.png`**，直接在会话目录跑 `build_slides.py`
   会把这两张退化成占位（第一次试跑确实这样，产物被我自己覆盖过一次）。已把这两张图从目标工作区补进会话
   `figs/`（纯新增，未覆盖任何文件），随后两处重建结果逐字节一致。交付物为准的是目标工作区那份。
2. **4.2 节现在很长**（4 张图叠加，单页约 3000px）。这是「把三张图正式插进 4.2」的必然结果，工单未要求改版式，
   未擅自调整图片尺寸或拆分章节；如需压缩，改 `FIGS` 里三行宽度的第三个元素（现均 760）即可，一处改动。
3. 三对单行 acc 波动很大（3 对 8 从 0.5066 到 0.9230），图上用的是 6 行均值，因此图注与 `FIG_CAPTIONS.md`
   都写明「只能连同同一行的 acc_lda / acc_lr 一起读」，没有把均值当成稳定结论。
4. **目标工作区里还有一个并发工单在动同一批文件（重要）**。我在 17:48 复核时发现
   `figs/fig_gauss_boundary.png` 已被改过：423,583 B / 1293×1576（2×2 版）→ 266,422 B / 1610×897
   （1×4 平排版），mtime 17:48:03，同目录里同时出现了 `_layout_audit/make_fig1_flat.py`、
   `_layout_audit/fig1_flat_check.json`、`_layout_audit/measure.py`、`_layout_audit/measurements_baseline.json`、
   `_bak_20261122_layout/`（含 `fig_gauss_boundary.before.png` 与我这单的 `build_slides.py`/HTML 备份）。
   这些都不是我创建的，我的写操作只落在 `fig_mnist_pairs.png` 与 `FIG_CAPTIONS.md` 两处。
   **影响**：那张新的 gauss 图仍是同一批四个面板（A0 / A1 / A5 / A10），指标（acc_hard 0.8845 / 0.7500 /
   0.7970 / 0.8845、dog_fp 0.4600 / 0.9920 / 0.8080 / 0.4600、A5 只补回 34.6%、底色=实算 A1、A5 权重未留档）
   与我的图 6 图注逐条一致，所以图注不必改；但**若那个工单随后重跑 `build_slides.py`、用的是它自己那份脚本，
   图 6 的图注可能被它的版本覆盖**，本单交付时的状态是 17:47:07 那一版（sha256 `BC53B797…`）。
   建议由主控确认「4.2 压平/图 1 改版」那单收尾后，再回放本单的两条验收命令确认图注仍在。

## 九、改动文件清单

| 文件 | 动作 |
|:---|:---|
| `figs/fig_mnist_pairs.png` | 重画（1599×1116，md5 `F302E8AE…`） |
| `_figs_build/make_fig2.py` | 重写（读 3 个 csv、三对并列 + 十类、差值现算、写 `fig2_values.json`、双写 figs/） |
| `build_slides.py` | 4.2 三张图的图注重写（`FIGS` 三项）；`render_fig()` 的 alt 去标签 |
| `SLIDES_weight_space_breakout.html` | 重新生成（sha256 `BC53B797…`，两处工作区一致） |
| `figs/FIG_CAPTIONS.md` | 只重写「图 2」一节（上一版说 3v8/6v9 未执行，已过时）；图 1、图 3 两节未动 |
| `_check_numbering.py` | 未改，仅复跑（并复制到会话工作区便于复验） |
| `_bak_20261122_fig2/` | 备份：旧 `fig_mnist_pairs.png`、改前 `build_slides.py`、改前 HTML、改前 `FIG_CAPTIONS.md` |
| `_shots/20_*`、`_shots/21..23_*` | 渲染证据 |

## 十、证据文件

- `evidence/10_fig2_mnist_pairs_new.png`（新图原件）
- `evidence/11_slide42_render_fig6_7.png`、`evidence/12_slide42_render_fig8.png`（4.2 渲染截图）
- `evidence/13_fig2_values.json`（脚本现算的全部数值 + 难度排序 + 像素尺寸）
- `evidence/14_check_numbering_output.txt`（`_check_numbering.py` 完整输出，exit 0）
