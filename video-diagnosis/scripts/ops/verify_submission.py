"""提交前自检：交付件齐不齐、页数对不对、密钥有没有泄漏、仓库状态干不干净。

用法：
    python scripts/ops/verify_submission.py
退出码 0 表示全部通过；任何一项 ❌ 返回 1。

为什么要有这个脚本
------------------
期末提交只有一次机会，而"挂掉"的原因几乎都不是模型效果，而是交付形式：
PDF 超页数上限、把 checkpoints/*.pt 一起 commit 进去、报告里学号还是"待填"、
报告里的数字和自己汇总脚本对不上。这些坑**在截止前一分钟也能修**，但发现得
太晚就来不及。本脚本把散落的检查压成一条命令，把"评审会不会卡"变成可执行的判定：
它不是在证明项目好，而是在证明"不会被形式问题扣分"。

三种标记的语义（只由它们决定退出码）
-----------------------------------
- ✅ 通过；
- ❌ 硬失败：会影响评审（交付件缺失/页数越界、报告数字与汇总不一致、
  密钥或大文件入库、单元测试红）→ 返回 1；
- ⚠️ 提醒：不阻断提交，但应当当场处理（学号占位符、工作区有未提交改动）。
  ⚠️ 与 ❌ 的分界是"评审能不能看见、能不能验收"：例如"工作区脏"不影响评审
  读 PDF，只影响复现，所以给 ⚠️ 而不是 ❌。

检查分成 9 组：交付件（报告/slides）→ 数据与结果 → 短剧成片 → 测试 →
报告数字审计 → 密钥与体积 → 占位符与仓库状态 → **提交包解压可用** → **bundle 可克隆**。

最后一组是 2026-11-10 补的，起因是一次真实的漏检：仓库里 13 项全绿、冒烟也过，
但打包脚本按 `_` 前缀过滤时把 `__init__.py` 一起排掉了，解压后
`from neurosurg.ops import apply_prescription` 直接 ImportError。
教训是：**要验的是"最终这个包"，不是"这棵工作区"** —— 所以现在会把 zip 解压到
临时目录，在副本里跑导入、单元测试与冒烟；另外比对 zip 与最新提交的时间，
提醒"包落后于代码"。加 `--no-zip-run` 可跳过这一段（只想快速自检时用）。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 三个标记集中在这里定义：下面每一处都只引用 OK/BAD/WARN，不在字符串里手写符号，
# 这样"哪些算失败"只在最后一处 hard_fail 判断里被解释一次。
OK, BAD, WARN = "✅", "❌", "⚠️"


def check_pages(pdf: Path) -> int | None:
    """用 pypdf 读 PDF 页数；读不了返回 None（由调用方判为失败）。

    为什么用 pypdf 而不是 PyPDF2：后者已停止维护，对部分压缩流会直接抛错。
    为什么整段 try/except Exception：页数检查是"软"信息——PDF 可能正被阅读器
    占用，或刚被重新生成、还在写盘。拿不到页数时应当报告"缺失或无法解析"，
    而不是让整份自检脚本崩掉：崩掉会连后面的密钥/大文件检查都不跑，
    那才是最危险的漏检（形式问题里最致命的两项恰好在后面）。
    """
    try:
        import pypdf
        return len(pypdf.PdfReader(str(pdf)).pages)
    except Exception:
        return None


def check_zip_runnable() -> tuple[bool, bool, str, str]:
    """把提交包解压到临时目录，在**副本**里验证导入、单元测试与冒烟。

    Returns:
        (包是否存在, 副本是否可用, 说明, 附加提醒)

    为什么必须解压：打包动作（过滤规则、arcname 换算）是出错高发区，
    而这类错误在仓库里完全看不出来 —— 只有"解压后能不能 import/跑测试"才作数。
    """
    zips = sorted((ROOT / "dist").glob("Final-*.zip"), key=lambda q: q.stat().st_mtime)
    if not zips:
        return False, False, "dist/ 下没有 Final-*.zip", ""

    zip_path = zips[-1]
    tmp = Path(tempfile.mkdtemp(prefix="verify_zip_"))
    note = ""
    try:
        # Windows 自带 tar 能解 zip；用 shutil.unpack_archive 也行，但它对非 ASCII 名更挑剔
        shutil.unpack_archive(str(zip_path), str(tmp))
        checks: list[tuple[str, bool]] = []

        imp = subprocess.run(
            [sys.executable, "-c",
             "import sys; sys.path.insert(0, '.'); "
             "from neurosurg.ops import apply_prescription; "
             "from neurosurg.data import sprite_drama; print('ok')"],
            cwd=str(tmp), capture_output=True, text=True)
        checks.append(("导入", imp.returncode == 0))

        tst = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                             cwd=str(tmp), capture_output=True, text=True)
        checks.append(("测试", tst.returncode == 0))

        smk = subprocess.run([sys.executable, "scripts/smoke_e2e.py"],
                             cwd=str(tmp), capture_output=True, text=True)
        checks.append(("冒烟", smk.returncode == 0 and '"PASS"' in (smk.stdout or "")))

        bad = [name for name, ok in checks if not ok]
        detail = f"{zip_path.name}：" + ("副本内导入/测试/冒烟全过" if not bad
                                        else f"副本内失败项 {'/'.join(bad)}")

        # 包是否落后于最新提交：zip 比 HEAD 旧 ⇒ 里面是上一版代码
        try:
            ts = int(subprocess.run(["git", "log", "-1", "--format=%ct"], cwd=str(ROOT),
                                    capture_output=True, text=True).stdout.strip())
            if zip_path.stat().st_mtime < ts:
                note = "提交包早于最新提交，需重新打包"
        except (ValueError, subprocess.SubprocessError):
            pass

        return True, not bad, detail, note
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_bundle_clonable() -> tuple[bool, str]:
    """从 `dist/final-project.bundle` 克隆到临时目录，验证克隆副本能跑单元测试。

    Returns:
        (是否通过, 说明)

    为什么值得单独一项：bundle 承载"完整提交历史"，评审或老师若用它还原仓库，
    还原出来的必须是**可运行的仓库**。克隆一次 + 跑 54 个测试是最便宜的证明。
    """
    bundles = sorted((ROOT / "dist").glob("*.bundle"), key=lambda q: q.stat().st_mtime)
    if not bundles:
        return False, "dist/ 下没有 *.bundle"

    bundle = bundles[-1]
    tmp = Path(tempfile.mkdtemp(prefix="verify_bundle_")) / "clone"
    try:
        clone = subprocess.run(["git", "clone", "--quiet", str(bundle), str(tmp)],
                               capture_output=True, text=True)
        if clone.returncode != 0:
            return False, f"{bundle.name}：克隆失败（{clone.stderr.strip()[:80]}）"

        # 关键源文件必须在（数据生成器曾被 .gitignore 漏掉过，这里顺手钉住）
        need = ["neurosurg/ops/__init__.py", "neurosurg/data/sprite_drama.py", "tests/test_ops.py"]
        missing = [f for f in need if not (tmp / f).exists()]
        if missing:
            return False, f"克隆副本缺文件：{missing}"

        tst = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                             cwd=str(tmp), capture_output=True, text=True)
        if tst.returncode != 0:
            tail = (tst.stderr or tst.stdout or "").strip().splitlines()[-1:]
            return False, f"克隆副本测试失败：{tail}"
        return True, f"{bundle.name}：克隆成功、关键文件齐全、54 个测试通过"
    finally:
        shutil.rmtree(tmp.parent, ignore_errors=True)


def main() -> None:
    """跑完全部检查，打印 Markdown 表 + 一行 JSON 摘要，最后按有无 ❌ 决定退出码。

    输出成 Markdown 表格是刻意的：这份结果会被直接贴进 report.md 的"复现"一节，
    或截图进 slides，省得再手抄一遍。末尾那行 JSON（pass/warnings/failed）
    是给脚本用的：CI 或打包脚本可以直接读它，不必解析人类可读的表格。
    """
    # 所有检查项只往 rows 里追加、不各自 print：表格的列宽/顺序/对齐天然一致，
    # 也方便最后统一判断"有没有 ❌"。
    rows: list[tuple[str, str, str]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        """登记一项硬检查：ok 决定标记，detail 是给人看的说明。"""
        rows.append((name, OK if ok else BAD, detail))

    # 1) 报告与 slides
    rep = ROOT / "report" / "report.pdf"
    n = check_pages(rep) if rep.exists() else None
    # bool(n) 同时兜住 None（读不到）与 0（坏 PDF）：两种情况都该判失败。
    add("报告 PDF", bool(n) and n <= 8, f"{rep.name}，{n} 页（要求 ≤8）" if n else "缺失或无法解析")
    sld = ROOT / "slides" / "slides.pdf"
    ns = check_pages(sld) if sld.exists() else None
    # 页数给的是区间：下限防"只有封面"的空壳，上限防汇报超时/超篇幅。
    add("slides PDF", bool(ns) and 10 <= ns <= 30, f"{sld.name}，{ns} 页" if ns else "缺失或无法解析")

    # 2) 数据与结果
    # 用 rglob 而不是 glob：日志分散在 exp1/、small/、ablate_*.jsonl、regimes/ 等多处。
    # 门槛 40 定得比实际略低，是为了给"正在清空重跑"的情况留余地，同时又能挡住
    # "只交了几条手挑结果"的仓库（评审看的是逐轮原始记录，不是精选摘要）。
    res = list((ROOT / "results").rglob("*.jsonl"))
    add("实验原始记录", len(res) >= 40, f"{len(res)} 个 JSONL")
    # 这两份 summary 是报告数字的"出处"：audit_report_tables.py 就是拿它们与报告比对，
    # 所以它们的存在性本身是一项检查（缺了则报告里的数字无从追溯）。
    add("场景网格汇总", (ROOT / "results" / "regimes" / "summary.md").exists(), "results/regimes/summary.md")
    add("主实验汇总", (ROOT / "report" / "summary.md").exists(), "report/summary.md")
    # 只认 report/figs 下的 PNG：报告用 Markdown/PDF 直接嵌图，矢量源文件不算数。
    figs = list((ROOT / "report" / "figs").glob("*.png"))
    add("图表", len(figs) >= 4, f"{len(figs)} 张 PNG")

    # 3) 短剧
    # 只认 .mp4：缺 ffmpeg 时 build_drama 只会产出 GIF，这条会红——这是**有意为之**，
    # 交付要求是视频，GIF 是降级产物，应该在提交前发现"这台机器没装 ffmpeg"。
    # 检查交付目录 final/，不是渲染中间目录 out/：`out/` 只在开发机存在且未进包，
    # 2026-11-11 在解压副本里跑自检时因此误报"0 个 MP4"（开发目录残留掩盖了问题）。
    demo = sorted((ROOT / "demo" / "drama" / "final").glob("*.mp4"))
    names = {p.stem for p in demo}
    need = {"demo_best", "pre_surgery", "post_surgery"}
    add("短剧成片", need <= names, f"{len(demo)} 个 MP4（{'/' .join(sorted(names)) or '无'}）")

    # 4) 测试
    # -t . 让测试以仓库根为顶层包导入（tests/ 里有 __init__.py）；
    # 用 sys.executable 保证与当前环境一致（换裸 "python" 可能跑到别的解释器）。
    proc = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                          cwd=str(ROOT), capture_output=True, text=True)
    # 只取最后 3 行：unittest 的结论摘要在尾部，前面的逐条点名会把整张表淹没。
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
    ok_tests = proc.returncode == 0
    add("单元测试", ok_tests, " / ".join(tail) if tail else "无输出")

    # 4b) 报告表格数字与汇总脚本一致
    # 调**同一个脚本**（audit_report_tables.py）而不是在这里重写比对逻辑：
    # 报告数字的判定只能有一个事实来源，否则自检与审计会各自漂移，
    # 到时候"哪个才算数"会变成靠人记的事。
    aud = subprocess.run([sys.executable, "scripts/audit/audit_report_tables.py"],
                         cwd=str(ROOT), capture_output=True, text=True)
    aud_tail = (aud.stdout or "").strip().splitlines()
    # 只取第一行（"比对数值 N 个…"或"全部一致 ✅"）：细节在审计脚本自己的输出里，
    # 表格里放一行就够判断。
    aud_msg = aud_tail[0] if aud_tail else "无输出"
    add("报告数字可审计", aud.returncode == 0,
        aud_msg if aud.returncode == 0 else f"{aud_msg}；详见 audit_report_tables.py")

    # 4c) 讲稿数字可追溯：slides/notes 里的小数必须能在报告里找到
    # WHY 单独一项而不是并进上行：两者防的是不同的漂移 ——
    # 报告 vs 汇总脚本（数字算错），讲稿 vs 报告（讲的和写的不一致）。
    sld_aud = subprocess.run([sys.executable, "scripts/audit/audit_slides_numbers.py"],
                             cwd=str(ROOT), capture_output=True, text=True)
    sld_tail = (sld_aud.stdout or "").strip().splitlines()
    sld_msg = sld_tail[-1] if sld_tail else "无输出"
    add("讲稿数字可追溯", sld_aud.returncode == 0, sld_msg)

    # 5) 密钥与体积
    # 查的是**入库**而不是**存在**：data/、checkpoints/ 留在本地完全正确，
    # 进了 git 才是错误（会把仓库撑爆，也是最容易在评分表上被扣的一项）。
    tracked = subprocess.run(["git", "ls-files"], cwd=str(ROOT), capture_output=True, text=True).stdout
    # .env* 里通常是 API key（本项目有 DeepSeek key）；未入库的文件不会随提交泄漏，
    # 所以只看 git 索引就够了，不必扫磁盘。
    leaked = [ln for ln in tracked.splitlines() if ln.startswith(".env")]
    add("密钥未入库", not leaked, "未发现 .env*" if not leaked else f"发现 {leaked}")
    # 数据与权重按"目录名 / 后缀"双判：目录可能改名，后缀则跟着文件走，两条判据互补。
    heavy = [ln for ln in tracked.splitlines()
             if ln.startswith(("data/", "checkpoints/")) or ln.endswith((".pt", ".npz"))]
    add("大文件未入库", not heavy, "未发现 data/checkpoints" if not heavy else f"发现 {len(heavy)} 个")
    # 任何被跟踪的单文件超过 2 MB 都视为误入库（曾发生过归档目录连带检查点入库）
    # 这一段是"上面两条判据的兜底"：归档目录既不以 data/ 开头，也不一定带 .pt 后缀，
    # 只能靠体积发现。2 MB 这个阈值是"正常文本/图片不可能超过"的量级。
    big = []
    for ln in tracked.splitlines():
        p = ROOT / ln
        try:
            if p.is_file() and p.stat().st_size > 2 * 1024 * 1024:
                big.append((ln, round(p.stat().st_size / 2**20, 1)))
        except OSError:
            # 文件在 git 索引里但工作区被删（或权限异常）：跳过即可，
            # 真正的问题由后面"工作区"那项提醒。
            continue
    add("单文件 ≤2MB", not big, "全部达标" if not big else f"{big[:3]}")

    # 6) 占位符
    # 只查报告与 slides 两个"源文件"里的"待填"：模板占位符是最容易忘、也最容易
    # 在最后一分钟补上的一项。
    need = []
    for f in (ROOT / "report" / "report.md", ROOT / "slides" / "slides.md"):
        if f.exists() and "待填" in f.read_text(encoding="utf-8"):
            need.append(f.name)
    # 给 ⚠️ 而不是 ❌：内容已经完整、只差个人信息，评审仍可读；但它必须被看见，
    # 所以也不能并进 ✅。
    rows.append(("学号/姓名", WARN if need else OK,
                 f"仍是占位符：{need}" if need else "已填写"))

    # 7) git 状态
    # 干净与否只影响"别人能否复现到与你完全一致的代码"，不影响评审读 PDF，
    # 所以是 ⚠️ 而不是 ❌。
    st = subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT),
                        capture_output=True, text=True).stdout.strip()
    rows.append(("工作区", OK if not st else WARN, "干净" if not st else f"{len(st.splitlines())} 处未提交"))

    # 8) 提交包解压可用（默认执行；--no-zip-run 可跳过）
    # WHY 放在最后：这一项最慢（要解压 + 跑测试 + 冒烟），前面若已发现硬失败，
    # 人可以先看表再决定要不要等它跑完。
    if "--no-zip-run" in sys.argv:
        rows.append(("提交包可运行", WARN, "已按 --no-zip-run 跳过"))
    else:
        zip_exists, zip_ok, zip_detail, zip_note = check_zip_runnable()
        rows.append(("提交包可运行", OK if (zip_exists and zip_ok) else BAD,
                     zip_detail + (f"；{zip_note}" if zip_note else "")))

        # 9) git bundle 可克隆（与上面同一逻辑：验成品，不验工作区）
        bun_ok, bun_detail = check_bundle_clonable()
        rows.append(("bundle 可克隆", OK if bun_ok else BAD, bun_detail))

    print("| 检查项 | 结果 | 说明 |")
    print("|:---:|:---:|:---|")
    for name, mark, detail in rows:
        print(f"| {name} | {mark} | {detail} |")
    # 只有 ❌ 算失败；⚠️ 不计入——否则会逼着人把"工作区脏"也当阻断，
    # 结果干脆不去跑自检，反而漏掉真正致命的两项（密钥/大文件）。
    hard_fail = any(mark == BAD for _, mark, _ in rows)
    # 机器可读摘要：pass 与 warnings/failed 分开，便于流水线只对 ⚠️ 做提示。
    print(json.dumps({"pass": not hard_fail,
                      "warnings": [n for n, m, _ in rows if m == WARN],
                      "failed": [n for n, m, _ in rows if m == BAD]}, ensure_ascii=False))
    # 用 raise SystemExit(code) 显式收尾：成败只由退出码表达，调用方
    # （打包脚本 / CI / 人工 $LASTEXITCODE）只看 returncode。
    raise SystemExit(1 if hard_fail else 0)


if __name__ == "__main__":
    main()
