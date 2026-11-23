"""课堂彩排计时器：按 slides/notes.md 逐段提示，记录实际用时并与计划对比。

讲稿是"提示式"的（每段只有一句 cue，真正的话在讲的人嘴里），所以字数推不出时长，
只能实测。本脚本把 16 段逐条念出来，你按回车进下一段，最后给一张"计划 vs 实际"的对比表。

用法::

    python scripts/ops/rehearsal_timer.py            # 真实彩排（每段按回车）
    python scripts/ops/rehearsal_timer.py --demo     # 自检：不等待，生成一份样例记录
    python scripts/ops/rehearsal_timer.py --out results/rehearsal_run.json

记录写到 `results/rehearsal_run.json`（默认），包含每段计划秒数、实际秒数、偏差。
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTES = ROOT / "slides" / "notes.md"
DEFAULT_OUT = ROOT / "results" / "rehearsal_run.json"


def parse_notes(path: Path) -> list[dict]:
    """从 notes.md 的表格里抽出 (段号, PDF 页, 计划秒数, 提示语)。"""
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or set(line) <= set("|-: "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 4:
            continue
        m = re.fullmatch(r"(\d+):(\d{2})", cells[-2])
        if not m:
            continue
        rows.append({
            "seg": cells[0],
            "page": cells[1],
            "plan_s": int(m.group(1)) * 60 + int(m.group(2)),
            "cue": cells[-1],
        })
    return rows


def fmt(sec: float) -> str:
    """把秒数格式化成 `分:秒`，用于打印计划/实际/偏差。"""
    sec = int(round(sec))
    return f"{sec // 60}:{sec % 60:02d}"


def main() -> int:
    """解析参数、逐段提示并计时、打印对比表并落盘记录；返回进程退出码。"""
    ap = argparse.ArgumentParser(description="课堂彩排计时器")
    ap.add_argument("--demo", action="store_true", help="不等待输入，生成样例记录自检")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="记录文件路径")
    args = ap.parse_args()

    rows = parse_notes(NOTES)
    if not rows:
        print("没从 slides/notes.md 解析到计时表，检查表格格式")
        return 1

    planned = sum(r["plan_s"] for r in rows)
    print(f"共 {len(rows)} 段，计划合计 {fmt(planned)}")
    print("提示：念完本段再按回车；想中止就 Ctrl+C。\n")

    random.seed(0)
    for r in rows:
        print(f"--- 第 {r['seg']} 段 · PDF 第 {r['page']} 页 · 计划 {fmt(r['plan_s'])} ---")
        print(f"    {r['cue']}")
        t0 = time.perf_counter()
        if args.demo:
            time.sleep(0)                      # 自检模式不真的等
            r["actual_s"] = max(1.0, r["plan_s"] + random.randint(-8, 8))
        else:
            try:
                input("    [回车] 进入下一段 ")
            except EOFError:                   # 非交互环境：按计划值占位并说明
                print("    （非交互环境，按计划值占位）")
                r["actual_s"] = r["plan_s"]
                continue
            r["actual_s"] = time.perf_counter() - t0

    actual = sum(r["actual_s"] for r in rows)
    print("\n| 段 | PDF 页 | 计划 | 实际 | 偏差 |")
    print("|:---:|:---:|:---:|:---:|:---:|")
    for r in rows:
        d = r["actual_s"] - r["plan_s"]
        sign = "+" if d >= 0 else "-"
        print(f"| {r['seg']} | {r['page']} | {fmt(r['plan_s'])} | {fmt(r['actual_s'])} | {sign}{fmt(abs(d))} |")

    diff = actual - planned
    sign = "+" if diff >= 0 else "-"
    print(f"\n合计：计划 {fmt(planned)} → 实际 {fmt(actual)}（{sign}{fmt(abs(diff))}）")
    if diff > 30:
        print("结论：超时 >30 秒，按偏差最大的三段各砍一句话再排一次。")
    elif diff < -30:
        print("结论：偏快 >30 秒，说明某段讲得太赶，检查是否有段落没说透。")
    else:
        print("结论：与计划差在 ±30 秒内，可以上台。")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "segments": rows,
        "planned_s": planned,
        "actual_s": round(actual, 1),
        "diff_s": round(diff, 1),
        "demo": args.demo,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n记录已写入 {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
