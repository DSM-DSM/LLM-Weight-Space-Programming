#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把演示页 SLIDES_weight_space_breakout.html 导出为 PDF（每一节一页，内容不被纸张切断）。

做法：Playwright 打开本地 HTML（宽 1600），隐藏侧边目录与主题切换按钮、关掉动画，
等 MathJax 排完版后，依次对封面 <header>、每个 .act-header（幕头）、每个 .slide（正文页）
做元素截图，再按各节自身的高宽比逐页写入 PDF。页数 = 1 + 幕头数 + 正文页数。

用法（在仓库任意位置运行，需要 pip 包 playwright、pymupdf，以及本机 Edge）：
    python breakout-minatar/slides/make_slides_pdf.py
输出：breakout-minatar/slides/SLIDES_weight_space_breakout.pdf
注意：这是“成品 HTML → PDF”的导出器，与已过时的生成器 code/build_slides.py 无关，不会改写 HTML。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pymupdf
from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
SRC = HERE / "SLIDES_weight_space_breakout.html"
OUT = HERE / "SLIDES_weight_space_breakout.pdf"
TMP = HERE / "_pdf_pages"
WIDTH = 1600          # 截图宽度（CSS 像素）；页高按各节自身高度
SCALE = 1.5           # 设备像素比：1.5 倍采样，PDF 里文字清晰且体积可控
PT_PER_PX = 72 / 96   # PDF 页面尺寸按 96 dpi 换算成磅

# 导出用样式：去掉只在网页上有意义的部件，关掉动画，保证截到的是终态
CSS = """
#navToggle, .side-nav, #themeSwitcher, #themeSwitcherPanel { display: none !important; }
*, *::before, *::after { animation: none !important; transition: none !important; scroll-behavior: auto !important; }
header, .act-header, .slide { break-inside: avoid; }
"""


def main() -> int:
    if not SRC.exists():
        print("找不到演示页：", SRC)
        return 1
    TMP.mkdir(exist_ok=True)
    shots: list[Path] = []
    with sync_playwright() as p:
        browser = None
        for channel in ("msedge", None):          # 优先用本机 Edge，没有就用 Playwright 自带的 Chromium
            try:
                browser = p.chromium.launch(channel=channel, headless=True) if channel else p.chromium.launch(headless=True)
                break
            except Exception as e:                # noqa: BLE001
                print("启动失败", channel, e)
        if browser is None:
            print("没有可用的浏览器")
            return 1
        ctx = browser.new_context(viewport={"width": WIDTH, "height": 900}, device_scale_factor=SCALE)
        pg = ctx.new_page()
        # 只等 DOM 就绪：页面引用了 CDN 上的 MathJax 与统计脚本，等完整 load 事件可能被外网拖到超时
        pg.goto(SRC.resolve().as_uri(), wait_until="domcontentloaded")
        pg.wait_for_timeout(2500)                 # 等字体与图片
        try:                                      # MathJax 从 CDN 加载，等它排完
            pg.wait_for_function("window.MathJax && MathJax.startup && MathJax.startup.document "
                                 "&& MathJax.startup.document.state() >= 10", timeout=20000)
        except Exception:                         # noqa: BLE001
            print("提示：MathJax 未就绪或页面无公式，继续导出")
        pg.add_style_tag(content=CSS)
        pg.evaluate("document.documentElement.classList.add('nav-collapsed')")   # 收起侧栏后正文占满宽度
        pg.wait_for_timeout(500)
        sections = pg.locator("header, .act-header, .slide")
        n = sections.count()
        print("节数", n)
        for i in range(n):
            el = sections.nth(i)
            el.scroll_into_view_if_needed()
            pg.wait_for_timeout(200)
            out = TMP / f"p{i + 1:02d}.png"
            el.screenshot(path=str(out))
            shots.append(out)
        ctx.close()
        browser.close()

    doc = pymupdf.open()
    for i, shot in enumerate(shots, 1):
        with Image.open(shot) as im:              # 用 with 关闭句柄，否则下面删不掉临时文件
            w_pt, h_pt = im.width / SCALE * PT_PER_PX, im.height / SCALE * PT_PER_PX
        page = doc.new_page(width=w_pt, height=h_pt)
        page.insert_image(page.rect, filename=str(shot))
    doc.set_metadata({"title": "基于LLM的小模型权重空间编程探索", "author": "俞锦越",
                      "subject": "数据科学中的计算机技能Ⅰ 期末展示", "creator": "make_slides_pdf.py"})
    doc.save(OUT, garbage=4, deflate=True)
    doc.close()
    try:
        for s in shots:
            s.unlink()
        TMP.rmdir()
    except OSError as e:                          # 清理失败不影响成品，只提示
        print("临时文件未清理干净：", e)
    print("写出", OUT, "页数", len(shots), "字节", OUT.stat().st_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
