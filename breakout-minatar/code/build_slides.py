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
FIG_DIR = "figs"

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
    if not os.path.isfile(os.path.join(FIG_DIR, name)):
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
    """读同目录的 Atari 实验 JSON（只读）。缺文件直接报错：页面不允许再出现「待出」。"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    if not os.path.isfile(path):
        raise SystemExit("缺实验 JSON，无法回填 Atari 结果页: " + name)
    with io.open(path, encoding="utf-8") as fh:
        return json.load(fh)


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


def fill_numbers(body):
    """把 {B1_MEAN010} 这类读数占位换成 JSON 读出的值；有没填的占位一律报错。"""
    nums = atari_numbers()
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
        "计算问题与开销",
        "那篇报告还试了哪些事",
        "这件事有什么用",
    ]),
    ("场地：游戏、网络与我们用的工具", [
        "这个游戏到底在考什么",
        "我们用什么来写权重",
        "验证：这些东西凭什么可信",
    ]),
    ("实例：50 轮前向如何一步步改好权重", [
        "会话的起点",
        "模型自己找到的第一个错误",
        "先试错、再回到正确的方向",
        "后 32 轮：从改权重转向量清楚",
        "整个过程压成一张图",
        "写出来的权重真的会打球",
        "四格表与置信区间",
        "噪声带与触顶贡献",
        "同一容量内的消融",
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

<div class="slide" id="s1b">
    <h3>计算问题与开销<span class="q">这件事到底要花多少算力，钱和时间花在哪三处？</span></h3>
    <div class="key-box"><strong>一句话问题：</strong>在前向预算之内（允许模型先跑若干局、看统计结果再改权重），用大语言模型直接构造网络权重，替代一亿步梯度训练。</div>
    <table>
        <tr><th>开销项</th><th>规模</th><th>说明</th></tr>
        <tr><td>评测开销</td><td>每次读数 200 局；终评 1,000 局</td><td>1,000 局终评在 CPU 上约 60–350 秒</td></tr>
        <tr><td>模型前向轮次</td><td>50 轮 × 200 局 = 10,000 局经验</td><td>对照 PPO 每臂一亿步，经验量差四个数量级</td></tr>
        <tr><td>PPO 基线训练</td><td>每臂一亿步</td><td>rollout 推理搬 CPU 后 1,341 → 5,460 步/秒 = 4.07 倍</td></tr>
    </table>
    <ul class="pts">
        <li>整个流程<strong>没有反向传播、没有梯度累积、没有优化器状态</strong>；算力主要花在「跑对局读数」和「模型读写权重」两件事上。</li>
        <li>最该记住的对比是经验量：一万局 对 一亿步。分数却更高，这是这条路线反常识的地方。</li>
    </ul>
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

<div class="slide" id="s5b">
    <h3>验证：这些东西凭什么可信<span class="q">编码器、评测协议、构造本身，各自怎么证明自己没错？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>四件事互相独立地兜底：<strong>编码器对游戏内存真值</strong>、<strong>新老协议逐位对拍</strong>、<strong>合成状态下的动作一致率</strong>、<strong>把评测口径写死</strong>。任何一条不过，后面的分数都不作数。</div>
    <table>
        <tr><th>校验项</th><th>读数</th><th>判据</th></tr>
        <tr><td>编码器对内存真值</td><td>球可见帧 100%、挡板 99.995%</td><td>逐帧与游戏自身的内存真值比对</td></tr>
        <tr><td>协议对拍</td><td>5,000 步动作序列 5000/5000 相同，logits 最大差 5.96e-08</td><td>同初始权重、同随机数生成器，逐步比对</td></tr>
        <tr><td>合成状态动作一致率</td><td>0.9911</td><td>≥ 0.98 才算这条构造成立</td></tr>
    </table>
    <ul class="pts">
        <li>评测口径固定为：<strong>5 个种子 × 200 局、环境重置到 seed 1000+k、动作从 softmax 采样、sticky 0.1、单局 10,000 步上限</strong>。跨版本比较必须都在这套口径下做。</li>
        <li>动作序列逐位对拍要证明的是「把 rollout 推理搬到 CPU」没有改变策略行为——不是平均分接近，而是每一步都相同；logits 的最大差 5.96e-08 只是浮点误差。</li>
    </ul>
    <div class="success-box"><strong>为什么要专门做验证页：</strong>这套方法的全部证据就是「分数的差」。如果读数工具本身有偏，所有关于「哪一轮有效」的判断都会跟着错。</div>
</div>

<!-- ==================== 叁 ==================== -->
<div class="act-header" data-act="III">
<h2><span class="no" data-decor="07">叁</span>实例：50 轮前向如何一步步改好权重</h2>
    <div class="sub">一次真实会话的逐轮记录</div>
</div>

<div class="slide" id="s6">
    <h3>会话的起点<span class="q">模型第一次写出来的权重，长什么样？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>模型并不是「写不出数字」。它写出的权重结构完整、数值正常、输出随局面变化，但一局一局打下来只有 <strong>7.70 分</strong>——比手工控制律还低。<strong>问题出在权重里没有正确的计算结构，而不是数字本身。</strong></div>
    <table>
        <tr><th>检查项</th><th>读数</th><th>说明</th></tr>
        <tr><td>参数个数</td><td>20,486</td><td>与设计一致</td></tr>
        <tr><td>非零比例</td><td>91.5%</td><td>没有靠零凑数</td></tr>
        <tr class="row-neg"><td>千局实测</td><td><strong>7.70</strong></td><td>低于手工控制律 11.04</td></tr>
    </table>
    <ul class="pts">
        <li>自检只能回答「输入变了输出跟着变吗」，回答不了「跟着变的方向对不对」。<strong>看起来像权重，和真的会打，是两件事。</strong></li>
        <li>于是给模型开一条反馈通路：每轮跑 200 局，把统计结果回给它，让它自己诊断。</li>
    </ul>
</div>

<div class="slide" id="s7">
    <h3>模型自己找到的第一个错误<span class="q">拿到反馈之后的第一次修改，它改了什么？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>它的诊断是：<strong>落点位置要由「球现在在哪」加上「球还要飞多少帧」共同决定，而它原来把两者当成互不相干的两项加权相加</strong>。它把相加改成了四情形分段——球在挡板左边还是右边，与还剩几帧，组合成四种情况分别处理。分数从 7.70 跳到 <strong>38.27</strong>。</div>
    <table>
        <tr><th>轮次</th><th>做了什么</th><th>200 局读数</th></tr>
        <tr><td>第 0 轮</td><td>起点：连续比例控制</td><td>7.70</td></tr>
        <tr class="row-pos"><td>第 1 轮</td><td>换成四情形分段 + 撞墙折返修正</td><td><strong>38.27</strong></td></tr>
        <tr><td>第 2–3 轮</td><td>不改权重，只重复读数</td><td>40.07 / 36.01</td></tr>
    </table>
    <ul class="pts">
        <li>第 2 到 3 轮它做了一件关键的事：<strong>故意不改权重，先跑两次，量出这个分数区间的噪声有多大</strong>。后面每次改动都要跟这个噪声比。</li>
        <li>这次改动不是调参数，是<strong>换掉了读数的组织方式</strong>。参数个数一个没变。</li>
    </ul>
</div>

<div class="slide" id="s8">
    <h3>先试错、再回到正确的方向<span class="q">50 轮里它一直往前走吗？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>不是。它走过两次明显的弯路，而且两次都<strong>自己发现并主动退回</strong>。退回之后，它在新的死区设置下重试同一个参数，才拿到真正的跃迁。</div>
    <table>
        <tr><th>轮次</th><th>尝试</th><th>读数</th><th>结局</th></tr>
        <tr class="row-neg"><td>第 5–6 轮</td><td>瞄准点提前 4 帧、6 帧</td><td>34.88 / 32.51</td><td>越低，退回</td></tr>
        <tr class="row-pos"><td>第 7–8 轮</td><td>先压死区，再调判向力度</td><td>35.38 → <strong>64.17</strong></td><td>有效</td></tr>
        <tr class="row-neg"><td>第 11 轮</td><td>瞄准点挪到最底一行</td><td>27.07</td><td>停滞，退回</td></tr>
        <tr class="row-pos"><td>第 17 轮</td><td>重试提前 2 帧（这次对）</td><td><strong>116.83</strong></td><td>跃迁</td></tr>
    </table>
    <ul class="pts">
        <li>第 11 轮特别值得记：分数掉到 27，真正原因不是算错，而是<strong>游戏被打成了原地往返</strong>——200 局里有 124 局跑满一万步却几乎不得分。模型正确识别了这个现象并退回。</li>
        <li>同一个参数「提前 2 帧」，第 4 轮无效，第 17 轮却是跃迁。<strong>差别不在参数值，而在前面已经把死区和判向力度修好了。</strong></li>
    </ul>
</div>

<div class="slide" id="s9">
    <h3>后 32 轮：从改权重转向量清楚<span class="q">跃迁之后，剩下的轮次都在做什么？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>从第 18 轮起它不再急着涨分，而是<strong>逐个关掉自己写进权重的功能，看分数掉多少</strong>。如果关掉某项几乎不变，说明这项其实是摆设。</div>
    <table>
        <tr><th>关掉什么</th><th>读数</th><th>损失</th></tr>
        <tr class="row-neg"><td>上升相分段</td><td>3.3 / 3.4</td><td><strong>−113</strong></td></tr>
        <tr class="row-neg"><td>撞墙方向修正</td><td>25.3 / 27.3</td><td><strong>−91</strong></td></tr>
        <tr class="row-neg"><td>折返族</td><td>61.6 / 67.1</td><td><strong>−52</strong></td></tr>
        <tr><td>度量单元（零对照）</td><td>109.5 / 127.8</td><td>≈ 0</td></tr>
    </table>
    <ul class="pts">
        <li>前三行是<strong>正面证据</strong>：关掉任何一项都塌回 3 到 67，说明各自扛着一大块。</li>
        <li>第四行是<strong>负面对照</strong>：那组单元关掉后分数几乎不变，说明模型写了一组根本没人读的单元。它如实记了下来。</li>
        <li>最后 16 轮没有再改权重，只是把同一份权重反复跑，把均值量到 <strong>119.5</strong>，给结论一个可靠的误差范围。</li>
    </ul>
</div>

<div class="slide">
    <h3>整个过程压成一张图<span class="q">50 轮的脉络能不能一眼看清？</span></h3>
    <div class="fig-block">
        <img src="figs/fig_wsp_map_nature.png" alt="50 轮思路脉络图（紧凑版）">
        <div class="fig-cap">图　50 次前向预算下的权重生成脉络（紧凑版）。上排是主链，分数为该轮 200 局读数；中排是同一容量下的逐项消融；下排是三条结论。</div>
    </div>
    <ul class="pts">
        <li>绿色三个节点是全部增益的来源：第 1、8、17 轮。其余 47 轮加起来没有超过这三轮的任何一轮。</li>
        <li>中排消融之所以排在跃迁之后，是因为分数不够高时，关掉一项带来的下降会被噪声淹没，根本测不出来。</li>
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

<div class="slide" id="s9b">
    <h3>四格表与置信区间<span class="q">四个容量放在同一把尺子上，谁真的比谁强？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>四个容量档在同一口径（1,000 局 = 5 个种子 × 200 局）下的终评均值与 95% 置信区间。区间重叠的两档，<strong>不能宣称谁更强</strong>。</div>
    <table>
        <tr><th>隐层宽度</th><th>参数量</th><th>1,000 局均值</th><th>95% 置信区间</th></tr>
        <tr class="row-pos"><td>32</td><td>20,486</td><td>119.176</td><td>[110.716, 127.636]</td></tr>
        <tr><td>64</td><td>43,014</td><td>38.374</td><td>[35.896, 40.852]</td></tr>
        <tr class="row-pos"><td>96</td><td>67,590</td><td>323.166</td><td>[307.315, 339.017]</td></tr>
        <tr class="row-pos"><td>128</td><td>94,214</td><td>349.288</td><td>[332.448, 366.128]</td></tr>
    </table>
    <div class="warn-box"><strong>口径红线，必须写在页面上：</strong>博客的 517.4 是<strong>零前向</strong>口径（不看任何一局结果，一次写完）；本项目零前向最好成绩是 2.030，只有它的 0.39%。上表四格<strong>全部带前向预算</strong>，与 517.4 不是同一件事，<strong>不得混比</strong>。</div>
    <ul class="pts">
        <li>96 与 128 的区间大段重叠。把 5 个种子当独立重复单位（按 t 分布）时，两者的种子级区间仍然重叠，所以<strong>不能说 128 更强</strong>——只能说它们在同一水平带上。</li>
        <li>32 与 64 不是单调关系：32 的 119.176 明显高于 64 的 38.374。决定分数的不是容量大小，而是权重里装了哪种构造。</li>
    </ul>
</div>

<div class="slide" id="s9c">
    <h3>噪声带与触顶贡献<span class="q">分数越高读数越不可靠，那这些分数里又有多少来自触顶？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>两件必须量出来的事：200 局读数的<strong>噪声带随分数放大</strong>；高分权重又有相当比例的局<strong>打满 10,000 步上限</strong>。不把这两条摆出来，任何「这一轮涨了多少」都会被读大。</div>
    <table>
        <tr><th>分数水平</th><th>200 局读数的 95% 噪声带</th><th>怎么读</th></tr>
        <tr><td>7.9 分</td><td>±1.17</td><td>低分区能分辨一分多的差别</td></tr>
        <tr><td>320 分</td><td>±36.5</td><td>高分区差三十多分仍可能只是噪声</td></tr>
    </table>
    <table>
        <tr><th>版本</th><th>触顶局占比</th><th>触顶局均分</th><th>非触顶局均分</th><th>全 1,000 局均值</th><th>触顶局占全部分数</th></tr>
        <tr><td>96 单元</td><td>10.5%</td><td>817.124</td><td>265.216</td><td>323.166</td><td>26.55%</td></tr>
        <tr><td>128 单元</td><td>13.1%</td><td>818.275</td><td>278.589</td><td>349.288</td><td>30.69%</td></tr>
    </table>
    <ul class="pts">
        <li>加权恒等式核对（96 单元）：323.166 = 0.8950 × 265.216 + 0.1050 × 817.124。触顶局只占一成，却贡献了约 26.55% 的总分。</li>
        <li>触顶不是空转，是「打得太好被上限截断」；但它的占比也说明策略在部分状态下会长时间维持对局，和「快速得分」的形态不同。</li>
    </ul>
</div>

<div class="slide" id="s9d">
    <h3>同一容量内的消融<span class="q">128 单元的分数里，每一项构造各扛多少？</span></h3>
    <div class="key-box"><strong>核心信息：</strong>参数完全不变（94,214 个），只逐个关掉各构造，看分数掉多少。前三项是<strong>正面证据</strong>：关掉就塌。最后一项是<strong>负结果</strong>，且落在噪声内不可分辨。</div>
    <table>
        <tr><th>关掉什么</th><th>同容量消融变化</th><th>判定</th></tr>
        <tr class="row-neg"><td>上升相四族</td><td>−341.045</td><td>正面证据，扛分最多</td></tr>
        <tr class="row-neg"><td>方向墙修正</td><td>−239.320</td><td>正面证据，撞墙后落点镜像必须修</td></tr>
        <tr class="row-neg"><td>相位例外</td><td>−184.110</td><td>正面证据，接球帧行差为零需单独判</td></tr>
        <tr><td>回弹族接线</td><td>+15.895</td><td>负结果，正号且在噪声内不可分辨</td></tr>
    </table>
    <ul class="pts">
        <li>变化量 = 关掉后读数 − 参照读数。三族的关掉方式与参照读数并不相同，所以<strong>只能看「关掉就塌」这一件事，不能按数值大小排重要性</strong>。</li>
        <li>回弹族不换分是有原因的：固定回弹深度时，它和落点族仿射等价，接不接线都读同一个量。要让回弹深度真正换分，得按砖块缺口逐格选深度，这已经超出当前容量。</li>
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

body_src, ATARI = fill_numbers(BODY)
body = number_sections(stitch_figs(body_src))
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
    ok = os.path.isfile(os.path.join(FIG_DIR, name))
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
