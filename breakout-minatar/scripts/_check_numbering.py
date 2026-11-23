# -*- coding: utf-8 -*-
"""核对 SLIDES_weight_space_breakout.html 的两级章节号、插图、版面约束与结构计数。

只读脚本：不生成、不改文件。任何一项不符即 exit 1。

相比上一版，正则跟着「章号/节号用 <b> 包数字」改了口径（<h2><b>1</b> … / <h3><b>1.1</b>　…），
并新增第七节「版面与折叠」的检查（62vh 限高、并排网格、折叠按钮与 localStorage 键、章号加粗）。
"""
import io
import os
import re
import sys

HTML = "SLIDES_weight_space_breakout.html"
FIG_DIR = "figs"

EXPECT = [
    ("1", "缘起：语言模型能不能直接写出权重", [
        "1.1 训练之外，还有一条路",
        "1.2 那篇报告还试了哪些事",
        "1.3 这件事有什么用",
    ]),
    ("2", "场地：游戏、网络与我们用的工具", [
        "2.1 这个游戏到底在考什么",
        "2.2 我们用什么来写权重",
    ]),
    ("3", "实例：50 轮前向如何一步步改好权重", [
        "3.1 会话的起点",
        "3.2 模型自己找到的第一个错误",
        "3.3 先试错、再回到正确的方向",
        "3.4 后 32 轮：从改权重转向量清楚",
        "3.5 整个过程压成一张图",
        "3.6 写出来的权重真的会打球",
    ]),
    ("4", "拓展：把同一把尺子用到别的模型上", [
        "4.1 三个更贴近实际的问题",
        "4.2 结果：一次成功，两次失败",
        "4.3 三张图看清三次诊断",
        "4.4 这些结论靠什么工具支撑",
    ]),
]

FAIL = []


def check(cond, msg):
    print(("  OK   " if cond else "  FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


html = io.open(HTML, encoding="utf-8").read()

print("== 1. 章号（act-header 的 h2，<b> 只包数字）==")
chaps = re.findall(
    r'<h2><b>(\d+)</b> <span class="no" data-decor="07">([^<]*)</span>([^<]*)</h2>', html)
check(len(chaps) == 4, "章头 4 个，实际 %d 个" % len(chaps))
for (num, no, title), (exp_num, exp_title, _) in zip(chaps, EXPECT):
    check(num == exp_num, "章号 %s 出场顺序正确（h2 文字=%r）" % (num, (num + " " + title).strip()))
    check(title == exp_title, "章名 #%s = %r" % (num, title))
    check(no in "壹贰叁肆", "span.no 装饰保留：%r" % no)

print("== 2. 节号（每张 slide 的 h3，<b> 只包数字 + 全角空格）==")
h3s = re.findall(r"<h3><b>(\d+)\.(\d+)</b>\u3000([^<]*)<span class=\"q\">", html)
check(len(h3s) == 15, "带号 h3 共 15 条，实际 %d 条" % len(h3s))
h3_all = len(re.findall(r"<h3>", html))
check(h3_all == 15, "h3 总数 15（无漏号），实际 %d" % h3_all)
got = ["%s.%s %s" % (c, s, t) for c, s, t in h3s]
want = [x for *_, secs in EXPECT for x in secs]
check(got == want, "节号与标题逐条匹配（1.1 → 4.4）")
if got != want:
    for g, w in zip(got, want):
        if g != w:
            print("       差异: 实际 %r / 期望 %r" % (g, w))

print("== 3. 插图与图注 ==")
caps = re.findall(r'<div class="fig-cap">图 (\d+)\u3000(.{0,28})', html)
nums = [int(n) for n, _ in caps]
check(nums == list(range(1, len(nums) + 1)), "图号连续递增：%s" % nums)
imgs = re.findall(r'<img src="(figs/[^"]+|demo_breakout\.gif)"', html)
check("figs/exp5_minatar.png" in imgs, "1.1 插入 figs/exp5_minatar.png")
check("figs/exp1_games.png" in imgs, "1.2 插入 figs/exp1_games.png")
check("figs/fig_video_contact.png" in imgs, "4.2 插入 figs/fig_video_contact.png")
check("figs/exp5_minatar.png" in html and 'max-width:760px' in html,
      "插图带 style=max-width（不撑满版面）")
n_pending = html.count('<div class="fig-block fig-pending">（图待补）</div>')
pending = [f for f in ("fig_gauss_boundary.png", "fig_mnist_pairs.png", "fig_video_repair.png")
           if not os.path.isfile(os.path.join(FIG_DIR, f))]
check(n_pending == len(pending),
      "待补图占位数 %d 与缺文件数 %d 一致" % (n_pending, len(pending)))
print("     图注清单：")
for n, head in caps:
    print("       图 %s　%s…" % (n, head))

print("== 4. 结构计数（不得减少）==")
n_slide_div = len(re.findall(r'<div class="slide"[ >]', html))
n_slide_all = html.count('class="slide"')
n_table = html.count("<table")
# 16 = 正文 15 张卡片 + 模板头部「按幕复制 <div class="slide">…</div>」那句用法说明里的 1 处字样
check(n_slide_div == 16, "div.slide 16 处（正文 15 张 + 模板注释 1 处），实际 %d" % n_slide_div)
check(n_slide_all == 16, "class=\"slide\" 字样 16 处（含模板注释），实际 %d" % n_slide_all)
check(n_table == 13, "table 13 个，实际 %d" % n_table)
check(html.count('<div class="act-header"') == 4, "act-header 4 个")

print("== 5. 硬约束：主题样式与校徽规则 ==")
check('html[data-theme="14"] .slide::before' in html, "校徽规则 html[data-theme=\"14\"] .slide::before 仍在")
check("ruc_beamer_templates/pic/中国人民大学-logo.svg" in html, "校徽 SVG 路径未变")
check('<style id="theme-css"></style>' in html or '<style id="theme-css">' in html,
      "模板主样式 <style id=\"theme-css\"> 保留")
# 正文不得残留双语节点；模板自带的 [data-en]{display:none} 选择器与 JS 注释里的字样是正常的
check('<span data-en' not in html, "正文无残留英文对照 <span data-en …>")
check('<!--FIG:' not in html and '<!--FIGS:' not in html, "插图标记全部替换完毕")

print("== 6. 导航自动带号的机制（模板 JS 读 innerHTML）==")
check("d.innerHTML = h2.innerHTML" in html, "导航章标题直接取 h2.innerHTML → 章号必然出现")
check("title = c.innerHTML.trim()" in html, "导航节标题直接取 h3.innerHTML → 节号必然出现")

print("== 7. 版面：限高 / 分行 / 折叠 / 加粗 ==")
check(re.search(r"max-height:\s*62vh", html) is not None, "统一限高 max-height: 62vh 在 local-override 里")
check(re.search(r"\.fig-block\.fig-tall img \{ max-height: 72vh; \}", html) is not None,
      "视频联络表单张放宽到 72vh（.fig-tall）")
# 4.2 拆过之后全篇不再有并排：容器样式与使用都应当消失
check(".fig-grid" not in html, "并排两列容器 .fig-grid 已彻底移除（样式与使用都没有）")
check(html.count('<div class="fig-lead">') == 2, "图 7 / 图 8 上方各一句引导语（共 2 处），实际 %d"
      % html.count('<div class="fig-lead">'))
check(re.search(r"\.fig-lead \{[^}]*text-align: center", html, re.S) is not None,
      "引导语 .fig-lead 为居中样式")
sec42 = html.split('<h3><b>4.2</b>')[1].split('<h3>')[0]
check(sec42.count('<img src="figs/') == 2, "4.2 两张配图（联络表 + 高斯球），实际 %d 张"
      % sec42.count('<img src="figs/'))
check("<table" in sec42 and "三行怎么读" in sec42 and "warn-box" in sec42,
      "4.2 仍保留表格、三条要点与「三行怎么读」警示框")
sec43 = html.split('<h3><b>4.3</b>')[1].split('<h3>')[0]
check(sec43.count('<img src="figs/') == 2, "4.3 只有图 7 图 8 两张配图，实际 %d 张"
      % sec43.count('<img src="figs/'))
check('figs/fig_mnist_pairs.png' in sec43 and 'figs/fig_video_repair.png' in sec43,
      "4.3 的两张图分别是 MNIST 与视频修复")
check(sec43.count('<div class="fig-cap">') == 2 and sec43.count('<div class="fig-lead">') == 2,
      "4.3 每张图：上方一句引导语 + 下方一条图注")
check(sec43.find('fig-lead') < sec43.find('fig_mnist_pairs'),
      "4.3 引导语在图之前（图注在图之后）")
check(sec43.count('<table') == 0 and sec43.count("key-box") == 0 and sec43.count("pts") == 0,
      "4.3 只放两张图（无表格、无要点）")
check('id="navToggle"' in html and "nav-collapsed" in html, "折叠按钮 #navToggle 与 .nav-collapsed 状态类在页内")
check("lecture-nav-collapsed" in html and "localStorage.setItem" in html,
      "折叠状态写入 localStorage 的 lecture-nav-collapsed")
check(re.search(r"h2 b, h3 b \{ font-weight: 800; \}", html) is not None, "章/节号 <b> 单独加粗到 800")
check(re.search(r"<h2><b>\d+</b> ", html) is not None and re.search(r"<h3><b>\d+\.\d+</b>\u3000", html) is not None,
      "<b> 只包数字、标题文字未被包进 <b>")
check("theme-pack.js" in html and '<style id="theme-css">' in html,
      "主题包与模板主样式都仍在（未动 theme-css）")

print()
if FAIL:
    print("结论：FAIL，共 %d 项不符" % len(FAIL))
    for m in FAIL:
        print("  - " + m)
    sys.exit(1)
n_ok = 0
print("结论：全部通过（4 章 / 15 节 / 8 张图 / %d 张待补占位）" % n_pending)
sys.exit(0)
