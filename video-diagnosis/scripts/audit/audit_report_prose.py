"""审计**报告正文**（表格之外）里的小数是否可追溯到结果文件。

为什么单独做这件事：`audit_report_tables.py` 只审表格单元格，`audit_slides_numbers.py`
拿报告当参照——于是报告正文（摘要、§5 各段、§6 分析）里的数字**从来没被查过**。
2026-11-11 修 A3 时就发现正文和表格写法不一致，正是这个盲区。

口径：
1. 只取表格之外的正文（表格由另一个脚本负责），且跳过代码块；
2. 小数 ≥3 位（0.016967 / 0.7545）；
3. 必须能在结果来源里找到：`report/summary.md`、`results/regimes/summary.md`、
   `results/summary/forgetting.csv`、以及 `results/**/*.jsonl` 的 metrics；
4. 正文里"由两个数算出来"的中间值（如增益 0.007871）不会出现在结果里，
   这类必须显式登记在 DERIVED 表里并写清算式——登记本身也是一次复核。

用法::

    python scripts/audit/audit_report_prose.py
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "report" / "report.md"
DEC_RE = re.compile(r"(?<![\d.])(\d\.\d{3,})(?![\d])")

# 正文里由数据算出来的值：登记算式，便于日后复核（也避免把它们误判为"抄错"）
DERIVED: dict[str, str] = {
    "0.007871": "B1 增益 = 0.016967 − 0.009096",
    "0.004179": "B3 增益 = 0.016967 − 0.012788",
    "0.001708": "Ours 增益 = 0.016967 − 0.015259",
    "0.001929": "Ours − A5 = 0.015259 − 0.013330",
    "0.001882": "Ours − A2 = 0.015259 − 0.013377",
    "0.001456": "Ours − A4 = 0.015259 − 0.013803",
    "0.001219": "Ours − A1 = 0.015259 − 0.014040",
    "0.001711": "A3 − Ours = 0.016970 − 0.015259",
    "0.000557": "B0 − B2 = 0.016967 − 0.016410",
    "0.0041790": "同上（多写一位的等价形式）",
}


def strip_tables_and_code(text: str) -> str:
    """去掉表格行与围栏代码块，只留正文。"""
    out: list[str] = []
    in_code = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if s.startswith("|"):
            continue
        out.append(line)
    return "\n".join(out)


def known_values() -> set[str]:
    """从结果来源收集所有出现过的数值（统一成字符串，保留原精度）。"""
    vals: set[str] = set()

    def harvest(text: str) -> None:
        """把一段文本里的所有小数收进集合（保留原始精度）。"""
        for m in re.finditer(r"\d+\.\d+", text):
            vals.add(m.group(0))

    for rel in ("report/summary.md", "results/regimes/summary.md",
                "results/summary/forgetting.csv", "results/threshold/summary.md"):
        p = ROOT / rel
        if p.exists():
            harvest(p.read_text(encoding="utf-8"))

    for p in ROOT.rglob("results/**/*.jsonl"):
        try:
            harvest(p.read_text(encoding="utf-8"))
        except OSError:
            continue
    return vals


def traceable(d: str, known: set[str]) -> bool:
    """判断正文写的 d 是否是某个已知值的四舍五入/截断。

    不能用前缀匹配：0.069453 四舍五入成 0.0695 后末位已经变了（第 4→5 位），
    前缀比对会误判为"抄错"（2026-11-11 实测踩到）。所以按 d 的小数位数
    算半个 ulp，落在范围内就算可追溯。
    """
    target = float(d)
    nd = len(d.split(".")[1]) if "." in d else 0
    tol = 0.5 * 10 ** (-nd) + 1e-12
    for k in known:
        try:
            v = float(k)
        except ValueError:
            continue
        if abs(v - target) <= tol:
            return True
    return False


def main() -> int:
    """扫描正文小数并逐条判可追溯性；有不可追溯项返回 1。"""
    text = strip_tables_and_code(REPORT.read_text(encoding="utf-8"))
    decs = sorted(set(DEC_RE.findall(text)))
    known = known_values()

    bad = []
    for d in decs:
        if d in DERIVED:
            continue
        if not traceable(d, known):
            bad.append(d)

    print(f"正文小数 {len(decs)} 个；其中登记为算式派生 {sum(1 for d in decs if d in DERIVED)} 个；"
          f"不可追溯 {len(bad)} 个")
    if bad:
        print("\n| 数值 | 上下文 |")
        print("|:---:|:---|")
        for d in bad:
            for line in text.splitlines():
                if d in line:
                    print(f"| `{d}` | {line.strip()[:80]} |")
                    break
        return 1
    print("正文数字全部可追溯（或已登记算式）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
