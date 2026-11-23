# -*- coding: utf-8 -*-
"""把《基于LLM的小模型权重空间编程探索》填进 slide_deck_template 骨架。

精简版：全中文，去掉所有英文对照；每页只保留一个核心信息、一张小表、两三条要点。
"""
import io
import json
import os
import re

TPL = "SLIDES_src_template.html"
OUT = "SLIDES_weight_space_breakout.html"
# 成品 HTML 在 slides\ 下、图在 ..\figs\ 下，所以页面里的图引用前缀必须是 ../figs/。
# 2026-11-24 修：生成器此前写 figs/，与成品（此前断链修复时改成 ../figs/）不一致，
# 一重跑就把全部配图断链。这里把生成器与成品对齐，并在文件末尾加了资源自查，
# 生成后逐个核对 src/href 指向的本地文件是否真的存在。
FIG_DIR = "../figs"

# 约定在 slides\ 目录下运行（TPL/OUT 是相对该目录的路径）；万一从别处跑，
# 退到「本文件所在目录的 ../slides/」，输出内容一个字节都不变。
_SLIDES_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "slides"))
if not os.path.isfile(TPL):
    TPL = os.path.join(_SLIDES_DIR, TPL)
if not os.path.isfile(OUT):
    OUT = os.path.join(_SLIDES_DIR, OUT)
# 图片是否存在用绝对路径判断（与页面里的 ../figs 指向同一个目录）
FIG_PATH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(OUT)), "..", "figs"))

with io.open(TPL, encoding="utf-8") as fh:
    tpl = fh.read()

i_end_header = tpl.index("</header>")
i_start = tpl.rindex("<header>", 0, i_end_header)
i_end = tpl.index("</footer>") + len("</footer>")
head_part = tpl[:i_start]
tail_part = tpl[i_end:]

head_part = head_part.replace(
    "<title>{项目名} · {讲演主题} — 演示讲演</title>",
    "<title>基于LLM的小模型权重空间编程探索</title>",
)
head_part = re.sub(
    r'<div class="nav-title">.*?</div>',
    '<div class="nav-title">📋 讲演目录</div>',
    head_part,
    count=1,
    flags=re.S,
)
head_part = head_part.replace(
    "</head>",
    """<style id="local-override">
    body::before { display: none !important; }
    body { background-color: #fdf8f8; }
    .fig-block { text-align: center; margin: 16px 0; }
    /* 配图统一尺寸约束：单张图在视口里不超过 62vh（宽高比与原始像素都不改，只限显示尺寸） */
    .fig-block img, .video-wrap img {
        max-width: 100%;
        max-height: 62vh;
        width: auto;
        height: auto;
        object-fit: contain;
        display: block;
        margin: 0 auto;
    }
    .fig-block img { border: 1px solid #e8d8da; border-radius: 6px; }
    /* 2026-11-23 工单铁律④：图高一律 ≤62vh。此前给视频联络表开过 72vh 例外，
       本单按今天的铁律取消该例外；图本身与显示宽度都不动，只把显示高度收回到 62vh。 */
    /* 点图看原图（并排后单张变小，点开是全分辨率） */
    .fig-zoom { display: block; }
    .fig-zoom img { cursor: zoom-in; }
    .fig-cap { font-size: 0.86em; color: #6b5a5d; margin-top: 6px; }
    /* 图注统一 0.82em。原来这里还有一个「并排两列」容器（4.2 拿它塞 MNIST 与视频修复），
       现在图 7 图 8 各占一行、不再并排，容器整体取消，也就不留那份 grid 样式了。 */
    .fig-block .fig-cap { font-size: 0.82em; }
    /* 引导语：放在图上方的一句短话（图 7 图 8 各一句，20 字以内） */
    .fig-lead {
        color: #971f30;
        font-weight: 700;
        font-size: 0.95em;
        text-align: center;
        margin: 12px 0 8px;
    }
    .video-wrap { text-align: center; margin: 14px 0; }
    .video-wrap img { border: 2px solid #971f30; border-radius: 8px; }
    ul.pts { margin: 8px 0 8px 24px; }
    ul.pts li { margin: 6px 0; }
    .lead-in { color: #6b5a5d; font-size: 0.95em; margin: 4px 0 10px; }
    .fig-block.fig-pending { color: #9a8a8d; font-size: 0.9em; padding: 12px 0; }

    /* 2026-11-23 工单铁律③：所有表格居中。
       模板自带的 th, td 是 text-align:left，这里用更高特异性覆盖，
       表头（th）与数据单元格（td）都居中；表格块本身水平居中。 */
    table { margin-left: auto; margin-right: auto; }
    table th, table td { text-align: center; }

    /* 章节号：只把数字部分（<b>）加粗到 800，标题文字仍是标题自身字重 */
    h2 b, h3 b { font-weight: 800; }

    /* ===== 左侧导航折叠（纯外观，不改模板生成目录的那段 JS） =====
       展开：按钮在导航右上角「◀」。折叠：导航左移 180px，留 28px 竖条，
       按钮变满高一竖条「▶」，点它展开；状态存 localStorage 的
       lecture-nav-collapsed，刷新后保持。移动端（<1100px）导航本来就隐藏，
       这段只在 min-width:1100px 生效，两边不打架。 */
    .side-nav { transition: transform 0.22s ease; }
    #navToggle {
        position: fixed;
        left: 178px;
        top: 6px;
        width: 28px;
        height: 26px;
        padding: 0;
        z-index: 60;                     /* 高于 .side-nav 的 50，不被导航遮住 */
        display: none;
        align-items: center;
        justify-content: center;
        font: 700 12px/1 "Microsoft YaHei", "PingFang SC", sans-serif;
        color: #7a2b38;
        background: #fff;
        border: 1px solid #e0c9cd;
        border-radius: 6px;
        cursor: pointer;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.10);
        transition: left 0.22s ease, top 0.22s ease, width 0.22s ease, height 0.22s ease;
    }
    #navToggle:hover { background: #fdf3f4; }
    @media (min-width: 1100px) { #navToggle { display: flex; } }
    html.nav-collapsed .side-nav { transform: translateX(-180px); }
    /* 折叠后只留 28px 白竖条：导航内容整体藏起来，不露出半截目录文字 */
    html.nav-collapsed .side-nav > * { visibility: hidden; }
    html.nav-collapsed #navToggle {
        left: 0;
        top: 0;
        width: 28px;
        height: 100vh;
        border-radius: 0;
        border-left: 0;
        align-items: flex-start;
        padding-top: 8px;
    }
    @media (min-width: 1100px) {
        html.nav-collapsed body { padding-left: 44px; }   /* 正文自动吃下腾出的宽度 */
    }

    /* 人大校徽 logo（原模板每张卡片右上角的水印，写死一份本地兜底）：
       theme-pack 主题 14 本来就用 .slide::before 画它，但那段 url 写的是
       "../ruc_beamer_templates/pic/..."，要靠运行时把 url(../ 去掉一层才生效。
       这里直接指向工作区内的相对路径，主题 14 下永远取到真实文件，不依赖那一步替换。
       注意：这段是上一单的修复，重新生成时必须保留，否则校徽会消失。 */
    html[data-theme="14"] .slide::before {
        content: "";
        position: absolute;
        top: 14px;
        right: 16px;
        width: 64px;
        height: 64px;
        background: url("ruc_beamer_templates/pic/中国人民大学-logo.svg") center / contain no-repeat;
        opacity: 0.10;
        pointer-events: none;
        z-index: 0;
    }
    /* ===== 2026-11-24 第二轮改动②：3.1 的八条信息改成小组件卡片 =====
       4 列 × 2 行的自适应网格；每卡 = 加粗小标签 + 一句短语（数字照抄会话初始任务书原文）。
       浅底 + 细边框 + 圆角 + 小内边距，文字垂直居中；窄屏（<900px）自动降成 2 列。
       纯 CSS，不引外部样式表、图标库或 CDN，风格与 key-box / warn-box / success-box 一致。 */
    .info-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 8px 10px;
        margin: 10px 0 6px;
    }
    .info-card {
        background: #fdf6f7;
        border: 1px solid #e8d8da;
        border-radius: 6px;
        padding: 6px 9px;
        font-size: 0.9em;
        line-height: 1.45;
        color: #3f3335;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .info-card b { display: block; color: #971f30; font-size: 0.98em; margin-bottom: 2px; }
    /* 3.4 的三个小块并排时用 3 列 */
    .info-grid.cols-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    @media (max-width: 900px) {
        .info-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .info-grid.cols-3 { grid-template-columns: minmax(0, 1fr); }
    }
</style>
</head>""",
    1,
)
head_part = head_part.replace('src="../a4r-bridge.js"', 'src="a4r-bridge.js"')


# ===================== 插图登记表 =====================
# 图注文字里不写图号，统一用「图　」占位，最后由 number_figs() 按文档出现顺序编号，
# 这样增删一张图不会留下重复号或断号。
# 每项：文件名 -> (图注正文, img 的 max-width/px)
FIGS = {
    "exp5_minatar.png": (
        "原报告 Experiment 5 的页面截图：同一套提示词让模型从零写出三个游戏的权重，"
        "Breakout 拿到 517.4 分，而同尺寸的强化学习基线是 15.8 与 25.3。",
        760,
    ),
    "exp1_games.png": (
        "原报告 Experiment 1 的三栏截图：同一个权重空间接口既能用来读（判断网络是在哪个游戏上训的）、"
        "也能用来修（贿赂一次成功率从 0 到 100%）、还能用来改（数学正确率从 7.9% 到 48.1%）。",
        760,
    ),
    "fig_video_contact.png": (
        "视频生成模型修复前后的逐帧对比，2 行 6 列：walk / run / jump / teleport 四个动作各占三格一组——"
        "左为原始模型，中为把某层缩放系数改小十倍之后，右为把权重交给模型诊断再改回来。"
        "中格整片发灰是图像生成崩坏的典型形态，右格与左格肉眼已难以区分。",
        None,
        "fig-tall",
    ),
    "fig_gauss_boundary.png": (
        "四格横排（ρ = 0.30，seed 43，边界现场重算）：①<strong>干净训练</strong>；②<strong>污染训练</strong>——"
        "狗整团被划进「猫」（dog_fp 0.4600 → 0.9920，acc_hard 0.8845 → 0.7500）；③<strong>LLM 手术</strong>——"
        "dog_fp 只拉回 0.8080，<strong>只补回这处伤害的 34.6%</strong>（(0.9920 − 0.8080)/(0.9920 − 0.4600)）；"
        "④<strong>oracle</strong>——权重精确还原（‖ΔW‖ = 0.000000），边界与①重合。A5 权重未留档：③底色为实算 A1、"
        "红虚线为实算 A0，而<strong>③面板下方横带里的 acc_hard 0.7970 / dog_fp 0.8080 才是 A5 的实测值</strong>。",
        None,
    ),
    "fig_mnist_pairs.png": (
        "MNIST 三对数字（0v1 / 3v8 / 6v9，各 6 行现算）的 LLM 均值 0.4949 / 0.6802 / 0.6206，随机线 "
        "0.4949 / 0.5066 / 0.4893：<strong>0v1 与随机重合</strong>，另两对<strong>高于随机但仍低于监督基线</strong>"
        "（最近类均值 0.9864 / 0.8810 / 0.9668，逻辑回归 0.9965 / 0.9524 / 0.9913）。下排十类：方向余弦 0.8792，准确率仅 0.4989。",
        None,
    ),
    "fig_video_repair.png": (
        "视频生成（GN 增益 × 0.1）的 MSE：clean 0.007581 / damaged 0.040315 / 随机 0.040325 / "
        "<strong>LLM 0.007581</strong> / oracle 0.007581；SSIM 0.9229 / 0.2515 / 0.2515 / 0.9229 / 0.9229。"
        "<strong>LLM 修后与 clean 只差 4e-10</strong>。",
        None,
    ),
    "fig_w128b_50rounds.png": (
        "w128b（600→128→128→6，94,214 参数）50 轮前向的得分轨迹。"
        "横轴 = 前向轮次（第 0 轮 = 补全版初建，第 49 轮 = 定案），纵轴 = 该轮 200 局平均得分，"
        "带引线的标注 = 该轮的主要修改；"
        "蓝色虚线为<strong>严格同配置 PPO</strong>（600→128→128→6、94,214 参数、1 亿步、3 个训练 seed 取最优）"
        "的 1,000 局评测均值 {CH3_PPO128}；"
        "灰色虚线为末段候选 A 的 {CH3_PLATEAU_N} 次重复读数均值 {CH3_PLATEAU_MEAN}，"
        "这些端点读数落在 {CH3_PLATEAU_MIN}~{CH3_PLATEAU_MAX} 之间，标准 1,000 局终评 {CH3_LLM128}（大表口径）；"
        "黑色三角 = 三处对照消融轮（关掉一项构造看掉多少分）。"
        "数据读自 results/weights/w128b_rounds.json 与 results/baseline/ppo_600_wide.json，"
        "图由 code/make_fig_line_chart.py 生成（同数据重跑字节级一致）。",
        None,
    ),
}
FIG_MARK = re.compile(r"<!--(FIGS?):([^>]+?)-->")
FIG_CAP_PLACEHOLDER = '<div class="fig-cap">图　'


def fig_spec(name):
    """登记表取值：返回 (图注, 显示上限宽度或 None=吃满整列, 额外 class)。"""
    if name not in FIGS:
        raise SystemExit("BODY 里出现了未登记的插图标记: " + name)
    spec = FIGS[name]
    cap, wpx = spec[0], spec[1]
    cls = spec[2] if len(spec) > 2 else ""
    return cap, wpx, cls


def render_cell(name):
    """图 + 图注（图注里的 <strong> 允许保留，alt 里要去掉标签）。

    图外面套一层链接指向原图：并排后单张变小时，点一下即可看全分辨率原图。
    """
    cap, wpx, cls = fig_spec(name)
    if not os.path.isfile(os.path.join(FIG_PATH, name)):
        return '<div class="fig-block fig-pending">（图待补）</div>'
    alt = re.sub(r"<[^>]+>", "", cap)
    style = ' style="max-width:%dpx;"' % wpx if wpx else ""
    block = "fig-block" + ((" " + cls) if cls else "")
    return (
        '<div class="%s">'
        '<a class="fig-zoom" href="%s/%s" target="_blank" title="点击查看原图（%s）">'
        '<img src="%s/%s" alt="%s"%s></a>'
        '<div class="fig-cap">图　%s</div>'
        '</div>' % (block, FIG_DIR, name, name, FIG_DIR, name, alt, style, cap)
    )


def render_fig(name):
    """单张图：文件存在就插 <img>，不存在就留一行「（图待补）」等重跑自动补上。"""
    return render_cell(name)


def render_grid(names):
    """并排两列容器：已取消（4.2 拆过之后全篇不再有并排图），留着只为给出明确报错。"""
    raise SystemExit("已取消并排两列（.fig-grid）：请改成两张图各占一行，"
                     "即两个独立的 <!--FIG:名字--> 标记。收到的是: %s" % "|".join(names))


def stitch_figs(body):
    """把 <!--FIG:名-->（单图）与 <!--FIGS:名1|名2-->（并排两列）换成真正的插图片段。"""
    def repl(m):
        if m.group(1) == "FIGS":
            names = [n.strip() for n in m.group(2).split("|") if n.strip()]
            if len(names) != 2:
                raise SystemExit("FIGS 标记必须是两张图（用 | 分开）: " + m.group(2))
            for n in names:
                fig_spec(n)      # 未登记直接报错
            return render_grid(names)
        return render_fig(m.group(2))
    return FIG_MARK.sub(repl, body)


def number_figs(html):
    """按文档顺序给所有「图　…」图注编号：图 1、图 2 ……（全文唯一、递增）。"""
    parts = html.split(FIG_CAP_PLACEHOLDER)
    out = [parts[0]]
    for i, tail in enumerate(parts[1:], 1):
        out.append('<div class="fig-cap">图 %d　%s' % (i, tail))
    return "".join(out)


# ===================== Atari 结果读数（只读 JSON 原文，构建时核对） =====================
# 2026-11-23 回填：B1（无解析构造、从零 50 轮）与瞄准（在 A+ 防守上加偏心瞄准）两组实验的
# 读数已由实验工单落盘。页面上不再有「待出」占位——下列数字全部在构建时从同目录 JSON 原文
# 读出，只做格式化（不改精度、不做二次运算），实验文件一律只读，绝不修改。
#
# 预期值（工单给定，仅用于核对；不符时以 JSON 为准，构建输出告警并记入回执）：
#   B1 sticky 0.10 = 29.2930（atari_B1_w128_eval_sticky010.json → mean）
#   B1 sticky 0.25 = 26.5030（atari_B1_w128_eval_sticky025.json → mean）
#   A+ 解析构造锚点 = 69.6450 / 41.4770（atari_aim_numbers.json → anchor010 / anchor025）
#   瞄准 50 轮、0 轮被接受（atari_aim_numbers.json → n_rounds / n_accepted）
#   随机基线 1.1500 / 1.2890（atari_encoder.json → random_baseline.sticky_0.1 / sticky_0.25）
ATARI_EXPECT = {
    "B1_MEAN010": 29.293,
    "B1_MEAN025": 26.503,
    "B1_STD010": 17.82,
    "AIM_ANCHOR010": 69.645,
    "AIM_ANCHOR025": 41.477,
    "AIM_ROUNDS": 50,
    "AIM_ACCEPTED": 0,
    "RAND010": 1.15,
    "RAND025": 1.289,
}


def _atari_json(name):
    """读 Atari 实验 JSON（只读）。缺文件直接报错：页面不允许再出现「待出」。

    2026-11-24 修：重组把各项目的实验结果统一收到 <项目>/results/ 下，这四份 Atari
    读数实际住在 breakout-atari/results/，而本函数原来只在 code/ 同目录找，导致生成器
    一跑就退出（无法重新生成成品）。这里按「code/ 同目录 → 仓库根的 breakout-atari/
    results/」顺序找，后者是现行唯一位置；只改查找路径，读的值不变，所以页面数字不受影响。

    2026-11-24 再修：results/ 下面又按实验方向分了子目录——B1 的读数在 results/b1/、
    瞄准在 results/aim/、编码器在 results/encoder/（另有 route_a / v2 / probe 三组）。
    候选列表因此逐个补上方向子目录；顺序固定为「code/ 同目录 → results 根 → b1 → aim →
    encoder → route_a → v2 → probe」，谁先命中用谁。仍是纯查找路径改动，不碰任何读数逻辑。
    """
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(os.path.dirname(here))          # code → breakout-minatar → 仓库根
    atari_results = os.path.join(repo_root, "breakout-atari", "results")
    atari_subdirs = ["", "b1", "aim", "encoder", "route_a", "v2", "probe"]
    candidates = [os.path.join(here, name)]
    for sub in atari_subdirs:
        candidates.append(os.path.join(atari_results, sub, name) if sub
                          else os.path.join(atari_results, name))
    for path in candidates:
        if os.path.isfile(path):
            with io.open(path, encoding="utf-8") as fh:
                return json.load(fh)
    raise SystemExit("缺实验 JSON，无法回填 Atari 结果页: %s（找过 %s）"
                     % (name, " / ".join(candidates)))


def atari_numbers():
    """把 B1 与瞄准两组实验的读数格式化成页面文字，并返回页面用不到的两个算式。"""
    b1a = _atari_json("atari_B1_w128_eval_sticky010.json")
    b1b = _atari_json("atari_B1_w128_eval_sticky025.json")
    aim = _atari_json("atari_aim_numbers.json")
    rand = _atari_json("atari_encoder.json")["random_baseline"]
    rand010 = rand["sticky_0.1"]["mean"]
    rand025 = rand["sticky_0.25"]["mean"]
    m010 = b1a["mean"]
    m025 = b1b["mean"]
    anchor010 = aim["anchor010"]
    anchor025 = aim["anchor025"]
    nums = {
        "B1_MEAN010": "%.4f" % m010,
        "B1_MEAN025": "%.4f" % m025,
        "B1_STD010": "%.2f" % b1a["std"],
        "B1_CI010": "[%.2f, %.2f]" % (b1a["ci95"][0], b1a["ci95"][1]),
        "B1_CI025": "[%.2f, %.2f]" % (b1b["ci95"][0], b1b["ci95"][1]),
        "B1_EPISODES": "{0:,}".format(int(b1a["episodes"])),
        "AIM_ANCHOR010": "%.4f" % anchor010,
        "AIM_ANCHOR025": "%.4f" % anchor025,
        "AIM_ROUNDS": "%d" % int(aim["n_rounds"]),
        "AIM_ACCEPTED": "%d" % int(aim["n_accepted"]),
        "AIM_D010": "%.4f" % aim["d010"],
        "AIM_BAND010": "%.4f" % aim["band010"],
        "RAND010": "%.4f" % rand010,
        "RAND025": "%.4f" % rand025,
        "RATIO_RAND": "%.2f" % (m010 / rand010),
        "RATIO_AIM": "%.1f%%" % (100.0 * m010 / anchor010),
    }
    for key, expect in ATARI_EXPECT.items():
        got = float(nums[key].rstrip("%"))
        if abs(got - expect) > 1e-4 * max(1.0, abs(expect)):
            print("!! 告警：%s 的 JSON 原文 %s 与工单预期 %s 不符，页面以 JSON 为准" %
                  (key, nums[key], expect))
    return nums


# ===================== 第三章（w128b 主角版）读数（只读 JSON 原文，构建时核对） =====================
# 2026-11-24 第二轮改动：第三章主角从 w32b（32 单元）换成 w128b（600→128→128→6，94,214 参数）。
# 换主角的唯一理由是「同配置对照」：results/baseline/ppo_600_wide.json 里只有 width=128 这一条
# （同结构、同参数量 94,214、1 亿步、3 个训练 seed 取最优、1,000 局评测 20.120）与 w128b 严格同配置，
# 折线图上那条「同配置 PPO」水平虚线才站得住。3.3 的动图本来就是这个 94,214 参数的实录。
# 下列数字全部在构建时从 JSON 原文读出，只做格式化（不改精度、不做二次运算），实验文件一律只读。
_CH3_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))    # breakout-minatar
_CH3_FILES = {
    "rounds": ("results", "weights", "w128b_rounds.json"),
    "ppo": ("results", "baseline", "ppo_600_wide.json"),
    "eval32": ("results", "eval", "eval_w32b.json"),
    "eval64": ("results", "eval", "eval_w6d.json"),
    "eval96": ("results", "eval", "eval_w96b.json"),
    "eval128": ("results", "eval", "eval_w128b.json"),
    "eval_zero": ("results", "eval", "eval_w6b.json"),
}
# 预期值（工单给定，仅用于核对；不符时以 JSON 为准，构建输出告警并记入回执）
_CH3_EXPECT = {
    "CH3_ROUND0": 11.94,        # w128b_rounds.json R0（补全版初建，软合取）
    "CH3_ROUND1": 325.935,      # R1 硬化合取 K_c 6 / K_off 150
    "CH3_ABL_PHASE": 119.540,   # R9 关掉相位例外
    "CH3_ABL_WALL": 64.330,     # R10 关掉方向墙修正
    "CH3_ABL_ASC": 3.320,       # R25 关掉上升相四族
    "CH3_PPO128": 20.12,        # ppo_600_wide.json width=128 顶层 eval_mean
    "CH3_PPO96": 47.42,
    "CH3_PPO64": 25.883,
    "CH3_LLM32": 119.176,       # eval_w32b.json
    "CH3_LLM64": 38.374,        # eval_w6d.json
    "CH3_LLM96": 323.166,       # eval_w96b.json
    "CH3_LLM128": 349.288,      # eval_w128b.json
    "CH3_RAND": 0.512,          # eval_w6b.json → reference_points.random_uniform_1000eps
    "CH3_ZERO": 2.030,          # eval_w6b.json → modes[C_zero].mean
}


def _ch3_json(key):
    """读第三章用到的实验 JSON（只读，缺文件直接报错，页面不允许再出现「待出」）。"""
    path = os.path.join(_CH3_PROJ, *_CH3_FILES[key])
    if not os.path.isfile(path):
        raise SystemExit("缺实验 JSON，无法回填第三章读数: %s" % path)
    with io.open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _ch3_ppo_width(rows, width):
    """取 PPO 某一宽度的交付行（每个宽度一个条目，顶层 eval_mean）。"""
    hit = [r for r in rows if int(r.get("width", -1)) == width]
    if len(hit) != 1:
        raise SystemExit("ppo_600_wide.json 里 width=%d 的条目不是恰好 1 条（%d 条）"
                         % (width, len(hit)))
    return hit[0]


def ch3_numbers():
    """把第三章的读数格式化成页面文字；同时核对工单给的预期值，不符只告警不改数。"""
    rounds = sorted(_ch3_json("rounds"), key=lambda r: r["round"])
    if [r["round"] for r in rounds] != list(range(len(rounds))):
        raise SystemExit("w128b_rounds.json 的 round 不是 0..N 连续整数，拒绝回填读数")
    by_round = {r["round"]: r for r in rounds}
    ppo = _ch3_json("ppo")
    p128 = _ch3_ppo_width(ppo, 128)
    p96 = _ch3_ppo_width(ppo, 96)
    p64 = _ch3_ppo_width(ppo, 64)
    e32, e64 = _ch3_json("eval32"), _ch3_json("eval64")
    e96, e128 = _ch3_json("eval96"), _ch3_json("eval128")
    zero = _ch3_json("eval_zero")
    # 末段候选 A 的重复读数：按标题自己挑（「候选 A」开头的端点读数 A1–A4 + 第 5–10 次独立读数）
    candA = [r for r in rounds if r.get("title", "").startswith("候选 A")]
    if len(candA) != 10:
        raise SystemExit("候选 A 的重复读数应为 10 条，实际 %d 条，请核对 w128b_rounds.json"
                         % len(candA))
    av = [float(r["score_mean"]) for r in candA]
    nums = {
        "CH3_ROUND0": "%.3f" % by_round[0]["score_mean"],
        "CH3_ROUND1": "%.3f" % by_round[1]["score_mean"],
        "CH3_ABL_PHASE": "%.3f" % by_round[9]["score_mean"],
        "CH3_ABL_WALL": "%.3f" % by_round[10]["score_mean"],
        "CH3_ABL_ASC": "%.3f" % by_round[25]["score_mean"],
        "CH3_PLATEAU_MEAN": "%.1f" % (sum(av) / len(av)),
        "CH3_PLATEAU_MIN": "%.1f" % min(av),
        "CH3_PLATEAU_MAX": "%.1f" % max(av),
        "CH3_PLATEAU_N": "%d" % len(av),
        "CH3_PPO128": "%.3f" % p128["eval_mean"],
        "CH3_PPO96": "%.3f" % p96["eval_mean"],
        "CH3_PPO64": "%.3f" % p64["eval_mean"],
        "CH3_LLM32": "%.3f" % e32["mean"],
        "CH3_LLM64": "%.3f" % e64["mean"],
        "CH3_LLM96": "%.3f" % e96["mean"],
        "CH3_LLM128": "%.3f" % e128["mean"],
        "CH3_RAND": "%.3f" % zero["reference_points"]["random_uniform_1000eps"],
        "CH3_ZERO": "%.3f" % [m for m in zero["modes"] if m["mode"] == "C_zero"][0]["mean"],
    }
    for key, expect in _CH3_EXPECT.items():
        got = float(nums[key])
        if abs(got - expect) > 1e-4 * max(1.0, abs(expect)):
            print("!! 告警：%s 的 JSON 原文 %s 与工单预期 %s 不符，页面以 JSON 为准"
                  % (key, nums[key], expect))
    # 同配置的两个前提也当场核对：PPO 128 与 w128b 参数量必须都是 94,214
    if int(p128.get("params", -1)) != 94214 or int(e128.get("n_param", -1)) != 94214:
        raise SystemExit("PPO width=128 与 w128b 的参数量不是同一个 94,214，「同配置」前提不成立")
    return nums


def fill_numbers(body):
    """把 {B1_MEAN010} 这类读数占位换成 JSON 读出的值；有没填的占位一律报错。"""
    nums = atari_numbers()
    nums.update(ch3_numbers())
    for key, val in nums.items():
        body = body.replace("{" + key + "}", val)
    left = re.findall(r"\{[A-Z][A-Z0-9_]*\}", body)
    if left:
        raise SystemExit("BODY 里还有没替换的读数占位: " + ", ".join(sorted(set(left))))
    return body, nums


# ===================== 两级章节号 =====================
# 编号方案（工单给定，改这里就等于改全文的章/节号）：
#   章：act-header 的 h2 最前面写「1 」..「4 」，节：slide 的 h3 文字前写「1.1　」..「4.3　」。
# 模板的侧边导航 JS 直接取 h2.innerHTML / h3.innerHTML 生成目录，所以号写进正文，导航就自动带号；
# span.no 是幕号装饰（data-decor="07"，只有主题 07 会显示），原样保留，不删不改。
OUTLINE = [
    ("缘起：语言模型能不能直接写出权重", [
        "训练之外，还有一条路",
        "那篇报告还试了哪些事",
        "这件事有什么用",
    ]),
    ("场地：游戏、网络与我们用的工具", [
        "这个游戏到底在考什么",
        "我们用什么来写权重",
    ]),
    ("实例：50 轮前向如何一步步改好权重", [
        "会话的起点：初始给了模型什么",
        "50 轮完整轨迹",
        "写出来的权重真的会打球",
        "关键几轮：模型在想什么",
        "汇总：一亿步 PPO vs LLM 直写",
    ]),
    ("拓展：把同一把尺子用到别的模型上", [
        "三个更贴近实际的问题",
        "结果：一次成功，两次失败",
        "三张图看清三次诊断",
        "这些结论靠什么工具支撑",
        "复现入口",
        "Atari 结果",
        "局限",
        "AI 使用声明",
    ]),
]


def number_sections(body):
    """给章头 h2 加「<b>N</b> 」、「给每张幻灯片的 h3 加「<b>N.M</b>　」（全角空格分隔）。

    只把数字包进 <b>，标题文字不动（字体权重由 local-override 的 h2 b / h3 b 定为 800）。
    模板侧栏导航直接取 h2.innerHTML / h3.innerHTML 生成目录，所以 <b> 会自动带进导航项。

    必须一遍扫过（章头与节标题同一条正则），否则两遍 re.sub 会先跑完全部章头，
    节号里拿到的章号就恒为最后一章。
    """
    act = [0]
    sec = [0]
    pat = re.compile(r'<h2>(?=<span class="no")|(<div class="slide"[^>]*>\s*)<h3>')

    def repl(m):
        if m.group(1) is None:          # 章头：.act-header 的 h2（span.no 前面加章号）
            act[0] += 1
            sec[0] = 0
            return "<h2><b>%d</b> " % act[0]
        sec[0] += 1                     # 幻灯片：h3 文字前加节号
        return "%s<h3><b>%d.%d</b>　" % (m.group(1), act[0], sec[0])

    return pat.sub(repl, body)


def check_numbering(body):
    """自检：章名/节名必须与 OUTLINE 逐一对应，且没有漏号的 h3。"""
    chaps = re.findall(
        r'<h2><b>\d+</b> <span class="no"[^>]*>[^<]*</span>([^<]+)', body)
    expect_chaps = [c for c, _ in OUTLINE]
    if chaps != expect_chaps:
        raise SystemExit("章名与编号方案不一致:\n  实际 %s\n  期望 %s" % (chaps, expect_chaps))
    total = 0
    for ci, (_, sections) in enumerate(OUTLINE, 1):
        for si, sec in enumerate(sections, 1):
            token = "<h3><b>%d.%d</b>　%s<span class=\"q\">" % (ci, si, sec)
            if token not in body:
                raise SystemExit("缺节号或标题不符: " + token)
            total += 1
    n_h3 = len(re.findall(r"<h3>", body))
    if n_h3 != total:
        raise SystemExit("h3 数量 %d 与编号方案 %d 不一致（有幻灯片没编号）" % (n_h3, total))
    return total


BODY = r"""
<header>
    <div class="tab" data-decor="09">丙-科研-探索</div>
    <div class="bar-title" data-decor="10">权重空间编程 — 数据终端</div>
    <span class="tick x" data-decor="11">X — 权重</span>
    <span class="tick y" data-decor="11">Y — 构造</span>
    <span class="constellation" data-decor="12">MinAtar 星区</span>
    <span class="coord" data-decor="12">RA 12h 34m · DEC +08°</span>
    <div class="num-block" data-decor="13">01</div>
    <div class="kicker" data-decor="13">权重空间 — 科研探索</div>
    <h1>基于LLM的小模型权重空间编程探索</h1>
    <div class="sub">不训练、不梯度，让语言模型直接写出能打游戏的网络权重</div>
    <div class="meta">2026 年 11 月 24 日</div>
    <div class="stamp" data-decor="09">已解密</div>
    <div class="status" data-decor="10"><span class="prompt">$</span> <span class="path">~/权重实验</span> --运行 演示</div>
    <div class="titleblock" data-decor="11">
        <span><b>图号</b> / 001</span>
        <span><b>比例</b> / 1:1</span>
        <span><b>版本</b> / v1.0</span>
    </div>
    <div class="ra" data-decor="12">✦ 观测历元 2026-11-22 · 最高读数 349.29 ✦</div>
</header>

<!-- ==================== 壹 ==================== -->
<div class="act-header" data-act="I">
<h2><span class="no" data-decor="07">壹</span>缘起：语言模型能不能直接写出权重</h2>
    <div class="sub">从一个反常识的实验讲起</div>
</div>

<div class="slide" id="s1">
    <h3>训练之外，还有一条路<span class="q">网络里的那些数字，除了靠梯度算出来，还能怎么来？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>2026 年 11 月，一项工作报告了一个反常识的结果：让大语言模型阅读网络结构、直接写出全部权重，中间不经过任何一次梯度计算，在打砖块游戏上可以打出 517.4 分。</div>
    <p class="lead-in">这个数字需要对照才能体会。同一篇报告里，他们自己训练的强化学习基线是：</p>
    <table>
        <tr><th>方法</th><th>经验量</th><th>打砖块得分</th></tr>
        <tr><td>强化学习训练一亿步</td><td>1 亿步</td><td>15.8</td></tr>
        <tr><td>强化学习训练五亿步</td><td>5 亿步</td><td>25.3</td></tr>
        <tr class="row-pos"><td>语言模型直接写权重</td><td><strong>0</strong></td><td><strong>517.4</strong></td></tr>
    </table>
    <!--FIG:exp5_minatar.png-->
    <ul class="pts">
        <li>写权重时，模型只看得到网络结构和游戏源码，看不到任何一局结果，也没有梯度。</li>
        <li>网络很小：600 维输入、两个 32 单元隐层、6 个输出，共 20,486 个参数。</li>
    </ul>
    <div class="success-box"><strong>这就是本报告要复现的对象：</strong>不是「模型能不能写出像权重的数字」，而是「写出来的权重能不能真的把游戏打好」。</div>
</div>

<div class="slide" id="s2">
    <h3>那篇报告还试了哪些事<span class="q">这只是个单点结论，还是一类通用方法？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>它并不是只做了一局游戏，而是把「直接读写权重」当成通用手段，在好几个完全不同的任务上各试了一遍，结论很不一致——有的漂亮，有的干脆失败。</div>
    <table>
        <tr><th>实验</th><th>做了什么</th><th>结果</th></tr>
        <tr><td>小游戏</td><td>逐一写出小网络的权重</td><td>打砖块 517.4，另两个游戏平平</td></tr>
        <tr><td>前向预算</td><td>允许先跑若干局再改权重</td><td>跑 50 次时能打赢同尺寸、训了两千万步的基线</td></tr>
        <tr><td>权重分析</td><td>把微调前后的权重差交给模型读</td><td>读出了与任务相关的结构</td></tr>
    </table>
    <!--FIG:exp1_games.png-->
    <ul class="pts">
        <li><strong>同一种能力，在不同任务上差别极大</strong>。关键不在「会不会写数字」，而在任务本身的结构。</li>
        <li>那份报告公开后一个多月内出现了上百个复现，但没有一条明确复现出 517.4。</li>
    </ul>
    <div class="success-box"><strong>所以我们决定自己复现一次：</strong>看国产模型能走到哪一步，差在哪里。</div>
</div>

<div class="slide" id="s3">
    <h3>这件事有什么用<span class="q">就算能写出小网络权重，它对实际工作有什么价值？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>这项技术的落点不在「替代训练」，而在<strong>把权重当成可读可写的数据</strong>。一旦权重能被读懂，很多原本只能靠重训解决的问题就有了新解法。</div>
    <table>
        <tr><th>方向</th><th>要解决的问题</th><th>为什么可行</th></tr>
        <tr><td>小模型诊断</td><td>模型训坏了，但不知道坏在哪一层</td><td>权重本身就是证据，不必重跑数据</td></tr>
        <tr><td>批量知识插入</td><td>想给模型补一批事实，重训太贵</td><td>直接改权重，比微调便宜几个量级</td></tr>
        <tr><td>理解网络构造</td><td>知道某层在算什么，但说不清怎么写出来</td><td>能写出来，才证明真的看懂了</td></tr>
        <tr><td>构造初始值</td><td>训练初期大量时间在学基础结构</td><td>把已知结构直接写进初值</td></tr>
    </table>
    <div class="success-box"><strong>为什么先做游戏：</strong>它的规则能用一句话说清，对错也能用一个分数直接量。如果连这里都写不好，别的方向就无从谈起。</div>
</div>

<!-- ==================== 贰 ==================== -->
<div class="act-header" data-act="II">
<h2><span class="no" data-decor="07">贰</span>场地：游戏、网络与我们用的工具</h2>
    <div class="sub">先把实验条件说清楚</div>
</div>

<div class="slide" id="s4">
    <h3>这个游戏到底在考什么<span class="q">为什么选这个游戏，而不是更复杂的任务？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>全部规则一句话：挡板左右移动，把球弹回去打砖块，没接住就结束。<strong>规则越简单，权重里该有什么就越明确</strong>，我们才能判断模型是「写对了」还是「碰巧像」。</div>
    <table>
        <tr><th>项目</th><th>取值</th><th>说明</th></tr>
        <tr><td>画面状态</td><td>10 × 10 格</td><td>挡板、球、轨迹、砖块四层</td></tr>
        <tr><td>输入维度</td><td>400 或 600</td><td>原生四层，或重编码成六层</td></tr>
        <tr><td>动作</td><td>6 个，有效 3 个</td><td>不动、左、右</td></tr>
        <tr class="row-pos"><td>目标网络</td><td>600→32→32→6</td><td><strong>20,486 个参数</strong></td></tr>
    </table>
    <ul class="pts">
        <li>评测时动作<strong>按概率抽样</strong>，不是取最大。所以同一份权重换个随机种子，分数会差出十来分。</li>
        <li>另有 10% 的随机动作概率。接近一半的掉球源自这一项，而不是策略算错——这是规则给的上限。</li>
    </ul>
</div>

<div class="slide" id="s5">
    <h3>我们用什么来写权重<span class="q">换掉原报告的模型和框架，这条路还走得通吗？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>原报告用的是国外模型。我们把生成端换成 <strong>DeepSeek 的模型</strong>，编排端换成 <strong>DeepSeek Harness</strong>，其余设定尽量对齐。这是一次「换个模型还能不能成立」的检验。</div>
    <table>
        <tr><th>角色</th><th>本项目</th><th>作用</th></tr>
        <tr><td>生成端</td><td>DeepSeek-V4.1-Flash</td><td>写出权重与每轮的修改方案</td></tr>
        <tr><td>编排端</td><td>DeepSeek Harness</td><td>分块写、跑对局、汇总反馈</td></tr>
        <tr><td>前向预算</td><td>10 次或 50 次</td><td>每轮跑若干局，看统计结果再改</td></tr>
        <tr><td>评测</td><td>1,000 局</td><td>与训练反馈分开，避免自证</td></tr>
    </table>
    <ul class="pts">
        <li>整个流程里<strong>没有任何梯度计算</strong>：每一个数字都是模型自己算的，不是优化器算的。</li>
        <li>两条参照线：随机策略 0.512 分，手工设计的控制律 11.04 分。它们划定了「什么都没学到」和「人已经想明白」的位置。</li>
    </ul>
    <div class="warn-box"><strong>必须分开说的两件事：</strong>允许模型跑对局看结果，与完全不给反馈，是两个难度差很多的设定。原报告的 517.4 属于后者；我们大部分结果属于前者，后文会逐处标注。</div>
</div>

<!-- ==================== 叁 ==================== -->
<div class="act-header" data-act="III">
<h2><span class="no" data-decor="07">叁</span>实例：50 轮前向如何一步步改好权重</h2>
    <div class="sub">一次真实会话的逐轮记录</div>
</div>

<div class="slide" id="s6">
    <h3>会话的起点：初始给了模型什么<span class="q">模型动手改权重之前，任务书里先写死了什么？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>这一章的会话主角是 <strong>600→128→128→6（94,214 参数）</strong>，起点是一份一次性给全的任务书：八条信息写死了做什么、怎么量、怎么记，<strong>唯独没给任何一局的分数</strong>。</div>
    <div class="info-grid">
        <div class="info-card"><b>① 任务定位</b>补全 w128 缺的三处构造（相位例外、方向墙修正、回弹族接线），看 128 单元能否超过 96 单元的 287.894</div>
        <div class="info-card"><b>② 诊断起点</b>w128 只有 58.593，三条原因都是构造缺失不是容量：缺相位例外 −183.445、缺方向墙修正 −214.900、回弹族建了没接进输出层</div>
        <div class="info-card"><b>③ 网络与输入</b>600→128→128→6，94,214 参数</div>
        <div class="info-card"><b>④ 评测口径</b>50 次前向 × 每次 200 局，seed 1000+k，sticky 0.1，上限 10,000 步，噪声带按当轮分数现场估计</div>
        <div class="info-card"><b>⑤ 逐轮记录</b>六项 before / after / noise_band / diagnosis / change / separable，另加第八项触顶统计</div>
        <div class="info-card"><b>⑥ 自证四项</b>落点 R² &gt; 0.5、回弹 R² &gt; 0.4、w3 回弹 L1 &gt; 0、一致率 &gt; 0.9</div>
        <div class="info-card"><b>⑦ 单元分配建议</b>下降相 40 + 挡板 9 + 方向 2 + 相位 1 + 上升相 24 + 回弹 12 + 判别 9 + 常数 1</div>
        <div class="info-card"><b>⑧ 硬纪律</b>不训练不梯度不搜索、不改既有 npz 与 encode6.py、前向 ≤ 50 次留痕、没超过 287.894 如实报</div>
    </div>
    <div class="lead-in">八条逐字取自该会话的初始任务书（results\w128b_initial_task.md 原文）。</div>
</div>

<div class="slide">
    <h3>50 轮完整轨迹<span class="q">50 轮前向，分数是一步步涨上去的吗？</span></h3>
    <!--FIG:fig_w128b_50rounds.png-->
    <ul class="pts">
        <li><strong>只有一次大跃迁</strong>：第 1 轮把合取从软改硬（K_c 1.0 → 6、K_off 40 → 150），{CH3_ROUND0} → <strong>{CH3_ROUND1}</strong>。诊断出第 0 轮 <strong>94.5% 的掉球只差一列</strong>、88% 掉在 0 列——软合取在折返边界只饱和到 −0.95，读数偏 0.36 列，正好被死区吞掉。此后 49 轮都在这个台阶上精修。</li>
        <li><strong>一次弯路，模型自己撤回</strong>：第 2 轮瞄准领先 0.25 列直接崩到 33.060（200 局全部掉球、98 次掉在 0 列），第 3 轮撤回后回到 351.805。高分区同一份权重的重复读数本身就会差二三十到五十分，而当轮噪声带就有 ±32 到 ±40——所以这张图上「差三十多分」不能当改进读。</li>
        <li><strong>消融三连证明每项构造都在扛分</strong>：关相位例外 256.130 → {CH3_ABL_PHASE}、再关方向墙修正 → {CH3_ABL_WALL}、关上升相四族 328.460 → {CH3_ABL_ASC}，每一项都塌。末段不再改结构，只重复读数，定版候选 A 的 {CH3_PLATEAU_N} 次读数均值 <strong>{CH3_PLATEAU_MEAN}</strong>，1,000 局终评 <strong>{CH3_LLM128}</strong>。</li>
    </ul>
</div>

<div class="slide">
    <h3>写出来的权重真的会打球<span class="q">说了这么多结构，落到画面上是什么样？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>下面这段动图，是用模型写出的权重<strong>直接跑出来的对局</strong>，中间没有训练、没有微调、没有额外搜索。每一帧的动作都是那 94,214 个数字算出来的。</div>
    <div class="video-wrap">
        <img src="demo_breakout.gif" alt="权重直接打游戏的实录">
    </div>
    <div class="fig-cap">图　600→128→128→6（94,214 参数）的实录。红色为挡板，黑色为球，浅色为轨迹，砖块在顶部。左上角实时显示得分与步数。</div>
    <table>
        <tr><th>项目</th><th>值</th></tr>
        <tr><td>网络规模</td><td>600→128→128→6，94,214 个参数</td></tr>
        <tr><td>经验来源</td><td>50 次前向，共一万局</td></tr>
        <tr class="row-pos"><td>千局评测均值</td><td><strong>349.29</strong></td></tr>
    </table>
    <ul class="pts">
        <li>能看出挡板会提前往落点方向移动，而不是追着球跑——这正是「落点 = 球列 + 帧数」那个结构在起作用。</li>
        <li>也会看到偶尔接不住。约一半失误源自那个 10% 的随机动作，这是规则给的上限。</li>
    </ul>
</div>

<div class="slide" id="s9a2">
    <h3>关键几轮：模型在想什么<span class="q">分数为什么会跳、为什么会塌，每一轮它到底依据什么下的手？</span></h3>
    <div class="lead-in">三块文字全部转写自该轮的 diagnosis 记录（docs/forward_log/w128b_forward_log.md 与 results/weights/w128b_rounds.json），不是事后给模型补的内心独白。</div>
    <div class="info-grid cols-3">
        <div class="info-card">
            <b>第 1 轮：软合取改硬合取（11.940 → {CH3_ROUND1}）</b>
            它看到：第 0 轮 200 局只有 11.940，200 局全部掉球，其中 176 次掉在 0 列（88%）。<br>
            它怎么判断：94.5% 的掉球都是「差 1 列没动」，而落点读数在折返边界上偏了 +0.36 列——0.36 加死区半宽 0.75 已经超过 1 列，正确的「差 1 列」修正正好被死区吃掉；偏的源头是合取太软（沿用 w128 的 1.0，折返边界只饱和到 −0.95，24 个单元累积出这 0.36）。<br>
            它改了什么：合取尺度 1.0 → 6.0、选通 40 → 150，同一批折返帧的读数偏差降到 0.00 列，读数 {CH3_ROUND0} → {CH3_ROUND1}。
        </div>
        <div class="info-card">
            <b>第 2–3 轮：瞄准领先 0.25 列，加了又撤（351.805 → 33.060 → 351.805）</b>
            它看到：掉球归因里「挡板已经在接球集合内、却因最后一帧的动作走开」占 34.8%，而最后一帧粘性生效占 47.2%。<br>
            它怎么判断：决策裕度太薄——10% 的粘性重复就能把已经到位的那一帧踢出接球集合，于是想让瞄准点按方向偏 0.25 列，给粘性留余量。<br>
            它改了什么：偏 0.25 之后直接崩到 33.060（200 局全部掉球、98 次掉在 0 列）；下一轮的诊断给出原因——这个旋钮只抬一侧、只压另一侧，等于整体偏右，左墙附近的左移修正被抑制。第 3 轮撤回，读数回到 351.805。
        </div>
        <div class="info-card">
            <b>第 9 / 10 / 25 轮：三处对照消融（{CH3_ABL_PHASE} / {CH3_ABL_WALL} / {CH3_ABL_ASC}）</b>
            它看到：分数已经到 250–350 一带，但每个 200 局读数自带 ±32 到 ±40 的分辨极限，「涨了三十分」根本不算涨。<br>
            它怎么判断：与其追着噪声调参数，不如把已经补上的构造一件件关掉——真在扛分的，关掉就该塌；关掉不塌，说明那一项是白接的。<br>
            它改了什么：关相位例外 256.130 → {CH3_ABL_PHASE}，再关方向墙修正 → {CH3_ABL_WALL}，关上升相四族（48 个单元读数归零、参数仍是 94,214）328.460 → {CH3_ABL_ASC}。
        </div>
    </div>
</div>

<div class="slide" id="s9b">
    <h3>汇总：一亿步 PPO vs LLM 直写<span class="q">同一把尺子上，梯度训练与直接写权重各值多少分、各花多少时间？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>十行读数同一口径并排：一亿步 PPO 三档宽度都没到 50 分；LLM 直写在前向预算内随宽度爬升，128 宽拿到 <strong>{CH3_LLM128}</strong>——同配置 PPO 只有 {CH3_PPO128}。</div>
    <table>
        <tr><th>方法</th><th>宽度</th><th>经验量</th><th>1,000 局平均得分</th><th>耗时</th></tr>
        <tr><td>随机策略</td><td>—</td><td>0</td><td>{CH3_RAND}</td><td>分钟级（一次千局评测）</td></tr>
        <tr><td>LLM 零前向</td><td>32</td><td>0</td><td>{CH3_ZERO}</td><td>分钟级（一次千局评测）</td></tr>
        <tr><td>PPO 1 亿步</td><td>32</td><td>1 亿步</td><td>无（未训练）</td><td>—</td></tr>
        <tr><td>PPO 1 亿步</td><td>64</td><td>1 亿步</td><td>{CH3_PPO64}</td><td>每臂约 5.24 小时（3 臂并发）</td></tr>
        <tr><td>PPO 1 亿步</td><td>96</td><td>1 亿步</td><td>{CH3_PPO96}</td><td>每臂约 5.24 小时（3 臂并发）</td></tr>
        <tr><td>PPO 1 亿步</td><td>128</td><td>1 亿步</td><td>{CH3_PPO128}</td><td>每臂约 5.24 小时（3 臂并发）</td></tr>
        <tr><td>LLM 前向直写</td><td>32</td><td>50 轮 × 200 局 = 1 万局</td><td>{CH3_LLM32}</td><td rowspan="4">四档并发墙钟约 44.1 分钟</td></tr>
        <tr><td>LLM 前向直写</td><td>64</td><td>50 轮 × 200 局 = 1 万局</td><td>{CH3_LLM64}</td></tr>
        <tr class="row-pos"><td>LLM 前向直写</td><td>96</td><td>50 轮 × 200 局 = 1 万局</td><td>{CH3_LLM96}</td></tr>
        <tr class="row-pos"><td>LLM 前向直写</td><td>128</td><td>50 轮 × 200 局 = 1 万局</td><td><strong>{CH3_LLM128}</strong></td></tr>
    </table>
    <div class="warn-box"><strong>统计口径：</strong>1,000 局 = 5 个 seed × 200 局，env.reset(seed=1000+k)、softmax 采样、sticky 0.1、单局上限 10,000 步；PPO 为 1 亿步训练后按同口径评测、每档 3 个训练 seed 取最优；LLM 直写为 50 轮前向（每轮 200 局）后的终评；随机与零前向不跑任何对局。<strong>博客 517.4 属零前向口径，与前向预算结果不得混比。</strong></div>
    <ul class="pts">
        <li>耗时列口径：PPO 每臂约 5.24 小时（3 臂并发）与 LLM 四档并发墙钟约 44.1 分钟（台账 15:04→15:48）取自实验台账，没有对应的 JSON 字段；随机与零前向各是一次 1,000 局评测，分钟级。</li>
        <li>算式（从表里两行直接做）：{CH3_LLM128} ÷ {CH3_PPO128} = 17.4 倍；{CH3_LLM96} ÷ {CH3_PPO96} = 6.8 倍。经验量却是 1 万局 对 1 亿步——差四个数量级。</li>
        <li>宽度不是单调的：LLM 直写 32 宽 {CH3_LLM32} 明显高于 64 宽 {CH3_LLM64}；PPO 96 宽 {CH3_PPO96} 反而高于 128 宽 {CH3_PPO128}。决定分数的不是容量大小，而是权重里装了哪种构造。</li>
    </ul>
</div>

<!-- ==================== 肆 ==================== -->
<div class="act-header" data-act="IV">
<h2><span class="no" data-decor="07">肆</span>拓展：把同一把尺子用到别的模型上</h2>
    <div class="sub">游戏之外，读写权重还能做什么</div>
</div>

<div class="slide">
    <h3>三个更贴近实际的问题<span class="q">如果只会写游戏权重，这项技术就没什么用。换成真实模型呢？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>我们把同一个思路用到三个场景：<strong>训练数据被污染后能不能查出并修好</strong>、<strong>真实图像分类模型被污染后能不能修</strong>、<strong>视频生成模型坏掉后能不能诊断并修复</strong>。</div>
    <table>
        <tr><th>场景</th><th>怎么弄坏的</th><th>规模</th></tr>
        <tr><td>二维数据</td><td>把一部分「狗」标成了「猫」</td><td>337 个参数</td></tr>
        <tr><td>真实图像</td><td>同样把一类错标成另一类</td><td>1,117 万 / 32 万</td></tr>
        <tr class="row-pos"><td>视频生成</td><td>把某层的缩放系数改小十倍</td><td>完整生成模型</td></tr>
    </table>
    <ul class="pts">
        <li>难度递增：参数从三百多个到上千万，从合成数据到真实图像再到视频。</li>
        <li>每个场景都设了<strong>三条对照线</strong>：什么都不做、随机改、以及「知道正确答案能到多好」。中间那条最关键——它排除「改了就有用」的错觉。</li>
    </ul>
</div>

<div class="slide">
    <h3>结果：一次成功，两次失败<span class="q">模型在这三个场景里，表现一致吗？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>很不一致。<strong>视频修好了，二维数据部分有效但不稳定，真实图像基本失败。</strong>这个分布本身就是结论：能不能修，取决于模型能否从权重里读出「哪个方向是坏的」。</div>
    <table>
        <tr><th>场景</th><th>什么都不做</th><th>随机改</th><th>模型诊断</th><th>知道答案</th><th>结论</th></tr>
        <tr class="row-neg"><td>二维数据</td><td>0.75</td><td>0.75</td><td>0.61 ~ 0.82</td><td>0.88</td><td>部分有效、极不稳定</td></tr>
        <tr class="row-neg"><td>真实图像</td><td>—</td><td>—</td><td>胜率 2/10</td><td>—</td><td>基本失败</td></tr>
        <tr class="row-pos"><td>视频生成</td><td>0.0403</td><td>0.0403</td><td><strong>0.00758</strong></td><td>0.00758</td><td>完全修好</td></tr>
    </table>
    <!--FIG:fig_video_contact.png-->
    <!--FIG:fig_gauss_boundary.png-->
    <ul class="pts">
        <li><strong>视频那一格最干净</strong>：损坏时误差 0.0403，什么都不做还是 0.0403，随机改也是 0.0403，而模型诊断后改到 0.00758——与「知道答案」的结果完全相同。</li>
        <li><strong>二维那一格暴露了本质</strong>：模型确实找对了症状，压掉了一条响应，分数动了一点；但它改的方向与真正需要减掉的方向<strong>几乎不相关</strong>，有一次还用力过猛把模型打坏了。</li>
        <li><strong>真实图像那一格说明这不是「玩具太简单」</strong>：换成真实图像与真实网络之后，模型反而不如「花五百条干净样本微调」这种朴素做法。</li>
    </ul>
    <div class="warn-box"><strong>三行怎么读：</strong>成功那次是因为<strong>损坏的方式是一个可读的标量</strong>——某层缩放系数变小了，把量级调回来就行。失败那两次需要的是一次方向性的权重手术，而模型给不出正确的方向。</div>
</div>

<div class="slide">
    <h3>三张图看清三次诊断<span class="q">一次成功、两次失败，差别究竟落在哪一步？</span></h3>
    <div class="fig-lead">MNIST：方向对了，准确率还是随机</div>
    <!--FIG:fig_mnist_pairs.png-->
    <div class="fig-lead">视频生成：坏得干净，也修得干净</div>
    <!--FIG:fig_video_repair.png-->
</div>

<div class="slide">
    <h3>这些结论靠什么工具支撑<span class="q">怎么把「像不像」变成「对不对」？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>四件事贯穿全部实验：<strong>用强化学习做对照基线</strong>、<strong>用奇异值分解判断权重差是否低秩</strong>、<strong>用消融把功能逐个关掉</strong>、<strong>用重复读数把噪声量出来</strong>。</div>
    <table>
        <tr><th>技术</th><th>用在哪</th><th>解决什么问题</th></tr>
        <tr><td>强化学习基线</td><td>游戏权重</td><td>给出「训练一亿步能到多少」的参照线</td></tr>
        <tr><td>奇异值分解</td><td>污染诊断</td><td>判断污染造成的权重差是否集中在少数方向</td></tr>
        <tr><td>逐项消融</td><td>全部实验</td><td>关掉一项看掉多少分，判断它是否在扛分</td></tr>
        <tr><td>重复读数</td><td>全部实验</td><td>量出噪声，避免把偶然当改进</td></tr>
    </table>
    <ul class="pts">
        <li>奇异值分解的作用很具体：把污染前后的权重差拆成若干方向，看前几个方向占了多少能量。若前一个方向就占九成以上，说明污染是<strong>可分离的低秩结构</strong>，理论上可以直接减掉。二维数据上确实如此。</li>
        <li>但低秩只说明「理论上可修」，不说明「模型能找到那个方向」。这两件事在数据上被反复区分。</li>
        <li>重复读数最容易被忽视，却是全部结论的地基：7.9 分时重复跑只差一分多，320 分时同样跑法能差三十多分。</li>
    </ul>
    <div class="success-box"><strong>回到最开头那个问题：</strong>语言模型能不能直接写出有效的权重？<strong>能，但前提是它得找对计算结构。</strong>游戏里它找到了，视频里找到了，真实图像的污染修复里没找到。这条分界线的位置，比任何一个单独的分数都更有价值。</div>
</div>

<div class="slide" id="s12a">
    <h3>复现入口<span class="q">想自己跑一遍，从哪个目录进、先跑哪条命令？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>仓库按项目分目录，每个项目内部统一模式：<strong>code / scripts / data / results / slides / figs</strong>。README 链接：仓库 LLM-Weight-Space-Programming（本地 D:\LLM-Weight-Space-Programming 已就绪 14 提交，GitHub 链接推送后生效）。</div>
    <table>
        <tr><th>项目目录</th><th>内容</th><th>内部模式</th></tr>
        <tr><td>breakout-minatar</td><td>MinAtar 上的权重构造、前向与评测</td><td>code / scripts / data / results / slides / figs</td></tr>
        <tr><td>breakout-atari</td><td>Atari 版编码器、构造与 1,000 局评测</td><td>code / scripts / data / results / slides / figs</td></tr>
        <tr><td>video-diagnosis</td><td>视频生成模型的诊断与手术</td><td>code / scripts / data / results / slides / figs</td></tr>
        <tr><td>gaussian-contamination</td><td>二维高斯数据污染的权重手术</td><td>code / scripts / data / results / slides / figs</td></tr>
        <tr><td>cifar-surgery</td><td>真实图像模型被污染后的修复</td><td>code / scripts / data / results / slides / figs</td></tr>
        <tr><td>env-setup</td><td>环境、依赖与形状自检</td><td>code / scripts / data / results / slides / figs</td></tr>
        <tr><td>docs</td><td>报告、讲演材料与索引</td><td>code / scripts / data / results / slides / figs</td></tr>
    </table>
    <table>
        <tr><th>项目</th><th>最小示例命令（取自各自源码）</th></tr>
        <tr><td>breakout-minatar</td><td>python code/eval_any.py breakout_weights/a_k2_rep0.npz breakout --episodes 50</td></tr>
        <tr><td>breakout-atari</td><td>python code/atari_eval.py --weights atari_A_w128.npz --encoder atari_encode --episodes 1000 --sticky 0.1 --out eval.json</td></tr>
        <tr><td>video-diagnosis</td><td>python scripts/train_domain.py --config configs/sprite_small.json</td></tr>
        <tr><td>gaussian-contamination</td><td>python code/s0_main.py --rhos 0.30 --seeds 43</td></tr>
        <tr><td>cifar-surgery</td><td>python -u code/s1_main.py --phase base --resume</td></tr>
        <tr><td>env-setup</td><td>python code/check_shapes.py</td></tr>
        <tr><td>docs</td><td>（文档目录，无运行命令）</td></tr>
    </table>
    <ul class="pts">
        <li>命令逐字取自现有源码的用法说明与参数表，本页只列入口，不代表已在本机跑过；路径按各项目根目录书写。</li>
        <li>MinAtar 那条是 50 局快速入口（默认 200 局），用来先确认权重能不能跑通；要复现论文里的分数，必须走 1,000 局那套固定口径。</li>
    </ul>
</div>

<div class="slide" id="s12atari">
    <h3>Atari 结果<span class="q">不给人写的解析构造，模型从零迭代 50 轮能走到哪一步？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>两组 Atari 实验把「构造由人设计、模型只调参」这句话量化了：<strong>不提供任何解析构造、让模型从零迭代 50 轮</strong>，1,000 局只到 <strong>{B1_MEAN010}</strong> 分；同一套评测口径下，<strong>人设计的解析构造是 {AIM_ANCHOR010} 分</strong>。</div>
    <table>
        <tr><th>策略</th><th>sticky 0.10（{B1_EPISODES} 局）</th><th>sticky 0.25（{B1_EPISODES} 局）</th><th>说明</th></tr>
        <tr><td>随机基线</td><td>{RAND010}</td><td>{RAND025}</td><td>动作均匀采样，同口径 {B1_EPISODES} 局</td></tr>
        <tr class="row-pos"><td><strong>B1 从零</strong>（无解析构造，50 轮）</td><td><strong>{B1_MEAN010}</strong></td><td>{B1_MEAN025}</td><td>模型自己发现「跟列 + 1 步延迟补偿」；1,000 局标准差 {B1_STD010}，95% 置信区间 {B1_CI010}</td></tr>
        <tr><td>A+ 解析构造（人设计）</td><td>{AIM_ANCHOR010}</td><td>{AIM_ANCHOR025}</td><td>瞄准实验的防守锚点</td></tr>
    </table>
    <ul class="pts">
        <li>算式一（对随机基线）：{B1_MEAN010} ÷ {RAND010} = <strong>{RATIO_RAND} 倍</strong>。</li>
        <li>算式二（对 A+ 防守）：{B1_MEAN010} ÷ {AIM_ANCHOR010} = <strong>{RATIO_AIM}</strong>——从零迭代 50 轮，只走到人设计构造的四成。</li>
        <li>B1 自己找到的三处真实增益：修发球 <strong>+3.7</strong>（第 1→2 轮 21.25→24.90）、0.05·vx 的 1 步延迟补偿 <strong>+4.0</strong>（第 2→6 轮）、列差单元做硬 <strong>+5.7</strong>（第 6→13 轮 28.85→34.55）。</li>
        <li>但它同时「极度脆」：球列单元斜率 0.178 / 0.22 / 0.26 / 0.30 分别给出 9.95 / 28.85 / 10.95 / 8.85 分，参数偏 20–30% 就掉掉三分之二的分数。</li>
    </ul>
    <table>
        <tr><th>瞄准实验（在 A+ 防守上加偏心瞄准）</th><th>实测</th><th>怎么读</th></tr>
        <tr><td>前向调优轮次</td><td><strong>{AIM_ROUNDS} 轮 {AIM_ACCEPTED} 接受</strong></td><td>每轮都越不过噪声带，最终权重仍是「瞄准关」的构造</td></tr>
        <tr><td>终评 sticky 0.10</td><td>{AIM_ANCHOR010}，与锚点差 {AIM_D010}</td><td>噪声带 ±{AIM_BAND010}，差值不显著 ⇒ 没有突破 {AIM_ANCHOR010}</td></tr>
        <tr><td>为什么推不动</td><td>1 列 = 14.4 px &gt; 挡板半宽 8 px</td><td>容差一半的 |δ| ≤ 0.3 列，在 10 列编码器上不可实现</td></tr>
    </table>
    <div class="success-box"><strong>一句话定位：</strong>从零 29.29 对解析构造 69.65——模型能把权重调好、也能自己摸到跟列结构，但构造本身仍由人设计。这一页就是「构造由人设计、模型只调参」的实测依据。</div>
</div>

<div class="slide" id="s12b">
    <h3>局限<span class="q">这套结果在什么条件下成立，出了这个条件还剩下什么？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>四条必须先说的边界。任何一条被读者忽略，结论都会被读大一圈。</div>
    <table>
        <tr><th>局限</th><th>事实</th><th>影响</th></tr>
        <tr><td>前向预算口径</td><td>高分全部来自「给了前向预算」的设定；零前向最好只有 2.030</td><td>零前向仍差两个数量级，不能用 349.288 论证零前向能力</td></tr>
        <tr><td>600 维编码器</td><td>六通道语义布局是人工设计的，由本项目实现</td><td>不是原版布局，与 517.4 只能读作「布局相似条件下的复刻」</td></tr>
        <tr><td>Atari 感知增强</td><td>v2 编码器方向可观测率 99.3%，分数未超 v1；跟列防守在约 70 分处饱和，瞄准实验 {AIM_ROUNDS} 轮 {AIM_ACCEPTED} 接受、未突破 {AIM_ANCHOR010}</td><td>换更好的感知、再给瞄准旋钮，都换不到更高的分数</td></tr>
        <tr><td>构造由人设计</td><td>模型只负责按反馈调参；不给解析构造、从零迭代 50 轮（B1）实测 {B1_MEAN010} 分，同口径 A+ 解析构造 {AIM_ANCHOR010} 分，只有后者的 {RATIO_AIM}</td><td>从零能自己摸出跟列控制器，但离人设计的解析构造差一半以上——构造仍由人设计</td></tr>
    </table>
    <ul class="pts">
        <li>第一条是根：517.4 与本项目的高分不在同一口径上。把两者并排读，会得出完全相反的结论。</li>
        <li>第三、第四条现在都有实测答案：换更好的感知、让模型从零自发现结构，都没能把分数推过 {AIM_ANCHOR010}。瓶颈不在容量，在「构造」本身仍要由人设计。</li>
    </ul>
</div>

<div class="slide" id="s12c">
    <h3>AI 使用声明<span class="q">这份工作里，哪些是 AI 做的，又是怎么核验的？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>工具是 DeepSeek Harness 平台加 GLM / DeepSeek 系模型；用途集中在权重构造迭代与诊断、手术方案生成、实验脚本与页面工程；每一条结论都有可重跑的核验手段。</div>
    <table>
        <tr><th>项目</th><th>说明</th></tr>
        <tr><td>工具</td><td>DeepSeek Harness 平台 + GLM / DeepSeek 系模型</td></tr>
        <tr><td>主要用途</td><td>权重构造迭代与诊断；手术方案生成（video-diagnosis 的 doctor 模块）；实验脚本与页面工程</td></tr>
        <tr><td>验证方式</td><td>独立评测脚本逐位对拍、RAM 真值校验、双端 MD5、噪声带判定</td></tr>
    </table>
    <ul class="pts">
        <li>权重的具体数值由模型生成；实验设计、派发与结果核验由作者完成。所有数字都能在工作区的 JSON 与 Markdown 交付件里追溯。</li>
        <li>页面本身也是脚本生成的：本文件由 build_slides.py 生成，不手工编辑成品。</li>
    </ul>
</div>
"""

FOOTER = """
<footer>
    <p class="brand" data-decor="13">基于LLM的小模型权重空间编程探索</p>
    <p style="margin-top:10px;" class="exit" data-decor="10">[ 会话结束 ] — 感谢观看</p>
    <p>
        <strong>报告时间：</strong>2026 年 11 月 24 日 ·
        <strong>主讲：</strong>俞锦越 ·
        <strong>学号：</strong>2026001411
    </p>
</footer>
"""

# 2026-11-24 调整：先把 <!--FIG:名--> 换成真正的插图片段，再回填读数占位。
# 这样插图登记表里的图注也能用 {CH3_…} 这类占位（否则图注里的占位永远填不上），
# 而 fill_numbers 末尾那句「还有没替换的读数占位就退出」现在也覆盖到图注。
body_src, ATARI = fill_numbers(stitch_figs(BODY))
body = number_sections(body_src)
n_sections = check_numbering(body)

out = head_part + body + FOOTER + tail_part

# 兜底：模板里残留的英文对照一并剔除（BODY 已不写 data-en，这里只清 head 模板部分）
out = re.sub(r"<span data-en[^>]*>[^<]*</span>", "", out)

# ===================== 左侧导航折叠按钮 + 一小段脚本 =====================
# 只加外观：不改模板那段「按 .act-header / .slide 填 #navList」的 JS。
NAV_BUTTON = ('<button id="navToggle" type="button" aria-controls="sideNav" '
              'aria-expanded="true" title="折叠左侧导航">◀</button>')
NAV_SCRIPT = """
<!-- 侧栏折叠（纯外观）：状态存在 localStorage 的 lecture-nav-collapsed，刷新后保持 -->
<script>
(function () {
    var KEY = 'lecture-nav-collapsed';
    var root = document.documentElement;
    var nav = document.getElementById('sideNav');
    var btn = document.getElementById('navToggle');
    if (!nav || !btn) return;
    function apply(collapsed) {
        if (collapsed) { root.classList.add('nav-collapsed'); }
        else { root.classList.remove('nav-collapsed'); }
        btn.textContent = collapsed ? '\\u25B6' : '\\u25C0';   /* ▶ / ◀ */
        btn.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
        btn.title = collapsed ? '展开左侧导航' : '折叠左侧导航';
    }
    var saved = false;
    try { saved = localStorage.getItem(KEY) === 'true'; } catch (e) {}
    apply(saved);
    btn.addEventListener('click', function () {
        var collapsed = !root.classList.contains('nav-collapsed');
        apply(collapsed);
        try { localStorage.setItem(KEY, collapsed ? 'true' : 'false'); } catch (e) {}
    });
})();
</script>
</body>"""
out = out.replace('<nav class="side-nav" id="sideNav">',
                  NAV_BUTTON + '\n<nav class="side-nav" id="sideNav">', 1)
if out.count("</body>") != 1:
    raise SystemExit("模板里 </body> 不是 1 个，折叠脚本插入位置需人工确认")
out = out.replace("</body>", NAV_SCRIPT, 1)
if 'id="navToggle"' not in out or "lecture-nav-collapsed" not in out:
    raise SystemExit("折叠按钮或状态脚本没插进去")

# 图号放最后统一编：按文档出现顺序 图 1 … 图 N（全文唯一、递增）
out = number_figs(out)

if "<!--FIG:" in out or "<!--FIGS:" in out:
    raise SystemExit("还有插图标记没被替换，检查 BODY 里的 <!--FIG:...--> / <!--FIGS:a|b--> 拼写")

with io.open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write(out)

# 生成时自述：章/节号、插图有无、结构计数（便于每次重跑后直接核对）
print("written:", OUT, len(out), "bytes")
print("章 %d 个 / 节 %d 个（1.1 → %d.%d，h3 全部带号）"
      % (len(OUTLINE), n_sections, len(OUTLINE), len(OUTLINE[-1][1])))
n_fig = out.count('<div class="fig-cap">图 ')
print("图注 %d 条：图 1 … 图 %d" % (n_fig, n_fig))
for name in FIGS:
    ok = os.path.isfile(os.path.join(FIG_PATH, name))
    print("  %-24s %s" % (name, "已插入" if ok else "缺文件 → 占位「（图待补）」"))
print("结构：slide 标记 %d 处 / table %d 个"
      % (out.count('class="slide"'), out.count("<table")))
print("版面：并排容器 fig-grid %d 处（应为 0）/ 图上方引导语 %d 处 / 折叠按钮 %d 个 / 限高规则 max-height:%s / 章号 <b> %d 处"
      % (out.count('<div class="fig-grid">'), out.count('<div class="fig-lead">'),
         out.count('id="navToggle"'),
         "62vh" if "max-height: 62vh" in out else "缺失",
         len(re.findall(r"<h2><b>\d+</b> ", out))))

# 铁律③表格居中 / 铁律④图高 ≤62vh：每次重跑都把自检结果打出来
print("表格居中：表头与单元格居中 %s / 表格块水平居中 %s"
      % ("已注入" if "table th, table td { text-align: center; }" in out else "缺失",
         "已注入" if "table { margin-left: auto; margin-right: auto; }" in out else "缺失"))
_vh = [float(x) for x in re.findall(r"max-height:\s*([\d.]+)vh", out)]
print("图高上限：%d 条 max-height 规则，最大 %svh（须 ≤62vh）"
      % (len(_vh), max(_vh) if _vh else "无"))
print("待出占位：%d 处（应为 0：B1 与瞄准读数均已落盘）" % out.count("待出"))
print("Atari 结果页读数（读自 JSON 原文）：B1 %s（95%% CI %s）/ %s；A+ 锚点 %s；瞄准 %s 轮 %s 接受；随机 %s"
      % (ATARI["B1_MEAN010"], ATARI["B1_CI010"], ATARI["B1_MEAN025"],
         ATARI["AIM_ANCHOR010"], ATARI["AIM_ROUNDS"], ATARI["AIM_ACCEPTED"], ATARI["RAND010"]))
print("两算式：%s ÷ %s = %s 倍 / %s ÷ %s = %s"
      % (ATARI["B1_MEAN010"], ATARI["RAND010"], ATARI["RATIO_RAND"],
         ATARI["B1_MEAN010"], ATARI["AIM_ANCHOR010"], ATARI["RATIO_AIM"]))
