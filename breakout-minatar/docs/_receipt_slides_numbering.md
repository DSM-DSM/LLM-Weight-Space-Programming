# 回执：演示网页两级章节号 + 三张插图（工单 1c08ecd3）

时间：2026-11-22 17:29–17:40
目标工作区：`D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\s7_weightgen`
会话工作区（验收命令在此执行）：`D:\AI-Company\AI-Company-s7_weightgen`

## 一、一句话结论

章节号已在**生成侧**（`build_slides.py`）实现，重跑后左侧导航自动带「1 / 1.1 … 4.3」；
三张新图已插入对应页面（1.1 实验五截图、1.2 实验一三栏截图、4.2 视频修复联络表）；
三张待补图（gauss / mnist / video_repair）当前一律显示「（图待补）」，另一单交图后重跑脚本即自动补上并顺延图号。

## 二、编号怎么落地的（改脚本，不手改 HTML）

`build_slides.py` 新增：

| 部件 | 作用 |
|:---|:---|
| `OUTLINE` | 工单给的两级编号方案（4 章 / 14 节）写成一张表 |
| `number_sections()` | **一遍**扫过 body：遇 `.act-header` 的 `h2` 加章号「1 」；遇 `.slide` 的 `h3` 加节号「1.1　」（全角空格）。章号写在 `span.no` **之前**，`span.no`（壹/贰/叁/肆，data-decor="07"，只有主题 07 显示）一字未动 |
| `check_numbering()` | 自检：章名/节名必须与 OUTLINE 逐条对上，`h3` 总数必须等于 14，否则直接 `SystemExit` |

导航为什么自动带号：模板自带的侧边导航 JS 是 `d.innerHTML = h2.innerHTML` / `title = c.innerHTML`，
号写在正文里，导航必然跟着出现（`_check_numbering.py` 第 6 项专门断言这两行 JS 未被改）。

> 踩过的坑：最初写成两次 `re.sub`（先章后节），节号里的章号恒为 4（4.1…4.14）。
> 已改为单条正则一遍扫，靠 `m.group(1) is None` 区分章头/幻灯片。

## 三、插图与占位

`FIGS` 登记表 + `<!--FIG:文件名-->` 标记 + `stitch_figs()`：

- 文件存在 → `<div class="fig-block"><img … style="max-width:760px;"></div>` + `.fig-cap` 图注
- 文件不存在 → `<div class="fig-block fig-pending">（图待补）</div>`
- 图号**不写死**：所有图注先写成「图　」，最后由 `number_figs()` 按文档顺序统一编号，保证全文唯一递增

| 位置 | 文件 | 状态 |
|:---|:---|:---|
| 1.1 训练之外，还有一条路（表格下、要点上） | `figs/exp5_minatar.png` | 已插入 |
| 1.2 那篇报告还试了哪些事（表格下、要点上） | `figs/exp1_games.png` | 已插入 |
| 4.2 结果：一次成功，两次失败（表格下） | `figs/fig_video_contact.png` | 已插入（竖图，最大宽 420px） |
| 4.2 表格下方 | `figs/fig_gauss_boundary.png` | **（图待补）** |
| 4.2 表格下方 | `figs/fig_mnist_pairs.png` | **（图待补）** |
| 4.2 联络图下方 | `figs/fig_video_repair.png` | **（图待补）** |

三张源图复制后 md5 双端一致：

```
exp5_minatar.png        110CC226DFDF36BF085878148E3BB216   SAME
exp1_games.png          AD68CFD91F013276F3721B92325563A3   SAME
fig_video_contact.png   986FF3D2843F24C26D969386FA2E2939   SAME   (源 gn_scale_contact.png)
```

## 四、图号口径（与工单唯一的一处偏差，请核）

工单给的图注是「图 1 / 图 2 / 图 3」。1.1、1.2 正好是全文第 1、2 张图，**与工单完全一致**；
但 4.2 那张按文档顺序排在 3.5 脉络图、3.6 实录音之后，是第 5 张，所以它现在写**图 5**。
若照字面写「图 3」，全文会出现两个「图 1」、两个「图 2」（3.5/3.6 原有图注），故按文档顺序统一重编：
3.5 图 1→**图 3**、3.6 图 2→**图 4**、4.2 联络表→**图 5**（图注正文与工单逐字一致，只差前导号）。
要改回字面口径：`build_slides.py` 的 `number_figs()` 换成不编号、在 `FIGS` 里直接写死「图 3」，一处改动即可。

## 五、核对

| 项 | 结果 |
|:---|:---|
| `python build_slides.py` | exit 0；45,467 字符 / 58,272 字节；sha256 `0673C3C1B0E666A3C5130287FB5147C272A20141F044B4B4C6E606B7257CEDAF` |
| 重建幂等 | 连跑两次 sha256 完全相同 |
| `_check_numbering.py` | exit 0，6 组 30 项全 OK（章 4 / 节 14 / 图号 1–5 / 占位 3） |
| 结构计数 | `div.slide` 15 处（正文 14 张 + 模板用法注释 1 处，与改前一致）、`table` 13 个、`act-header` 4 个 |
| 硬约束 | `<style id="theme-css">`、`theme-pack.js` 未动；校徽规则 `html[data-theme="14"] .slide::before` 从成品**回填进脚本**（原脚本里没有，直接重跑会丢校徽）|
| 渲染 | headless Edge 截图：导航「1 / 1.1…4.3」、h2「1 缘起…」、1.1/1.2 两图与图注、4.2 联络表与三处「（图待补）」均在位 |
| 待补图机制 | 临时目录塞三张 1×1 PNG 后重跑：图号自动变 1–8，占位清零 |

## 六、改动文件

- `build_slides.py`：+OUTLINE/FIGS/number_sections/stitch_figs/number_figs/check_numbering，local-override 补回校徽规则与 `.fig-pending` 样式
- `SLIDES_weight_space_breakout.html`：重新生成（两处工作区 sha256 相同）
- `figs/`：新增 `exp5_minatar.png`、`exp1_games.png`、`fig_video_contact.png`
- `_check_numbering.py`：只读核对脚本（本次新增，供复跑）
- `_shots/`：渲染证据（01_top / 08_tall / 10_full / 11_mid / 12_42 / _check_output.txt）
- 备份：`_bak_20261122_slides/`（改前的 `build_slides.py` 与 HTML 原件）

## 七、如实说明

1. 工单说「15 个 .slide」——实际正文卡片是 14 张，第 15 处是模板头部那句「按幕复制 `<div class="slide">`」的用法注释；改前改后都是 15，未减少。
2. 4.2 三张待补图的图注文字工单未给，我按兄弟工单的图名写了中性描述（高斯判别边界 / MNIST 数字对 / 视频修复前后），图到后如要改口径，改 `FIGS` 里对应一行即可。
3. 成品保留了模板带来的 UTF-8 BOM（3 字节），与改前一致。
