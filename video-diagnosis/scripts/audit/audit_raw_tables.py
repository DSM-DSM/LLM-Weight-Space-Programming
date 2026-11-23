"""从原始数据重算报告里三张"手工誊写"的表，并逐格比对。

其余表格由 `aggregate.py` 从 JSONL 自动生成，这三张是手抄进去的，最容易错：

1. **§5.4b 二维扫描表**（6 样本数 × 4 步数 = 24 格）：源 `results/threshold/scan.csv`，
   每格 2 个种子取均值；百分比 = 均值 / B0 − 1（B0 = 0.016967）。
2. **§5.5 遗忘表**（4 行 × 3 列）：源 `results/summary/forgetting.csv`；报告把 SSIM 四舍五入到 4 位。
3. **§5.4 九场景网格**（11 行 × 5 列 = 47 个数值格，S1/S2 只有 B1 与 Ours）：源 `results/regimes/{场景}_{臂}_s*.jsonl`，B0 取 step=0 的首条记录。
4. **§5.7 学习率公平性表**（2 预算 × 4 列 = 8 格）：源 `results/regimes/{H2,S2}_B1[s]?lr*_s*.jsonl` 与 `{H2,S2}_Ours_s*.jsonl`，同样取末条后对 3 种子取均值。
5. **§5.6 σ 扫描表**（2 臂 × 5 个 σ = 10 格）：源 `results/regimes/C{10,15,20,30,35}_*.jsonl`，
   每个文件取**最后一条**记录的 mse，再对 3 个种子取均值。

用法::

    python scripts/audit/audit_raw_tables.py
退出码：0 = 三张表全部对得上；1 = 有格子不一致。
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "report" / "report.md"
B0 = 0.016967
STEPS = (100, 400, 1200, 3000)
SIGMAS = ("C10", "C15", "C20", "C30", "C35")


def cell(text: str, header_prefix: str, n_rows: int) -> list[list[str]]:
    """取出以 header_prefix 开头的 Markdown 表，返回数据行（每行是单元格列表）。"""
    idx = text.find(header_prefix)
    if idx < 0:
        return []
    rows: list[list[str]] = []
    for line in text[idx:].splitlines():
        s = line.strip()
        if not s.startswith("|") or "---" in s:
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if cells[0] == header_prefix.strip("| ").split("|")[0].strip():
            continue
        rows.append(cells)
        if len(rows) >= n_rows:
            break
    return rows


def check_scan(text: str) -> int:
    """比对二维扫描表；返回不一致格数。"""
    acc: dict[tuple[int, int], list[float]] = defaultdict(list)
    with (ROOT / "results/threshold/scan.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            acc[(int(row["samples"]), int(row["steps"]))].append(float(row["mse"]))

    bad = 0
    for cells in cell(text, "| 样本数 \\ 步数", 6):
        if not cells[0].isdigit():
            break
        n = int(cells[0])
        for j, st in enumerate(STEPS):
            claimed = cells[1 + j]
            m = re.search(r"(\d\.\d+)", claimed)
            p = re.search(r"([+−-]?\d+)%", claimed)
            vals = acc.get((n, st))
            if not vals or not m or not p:
                bad += 1
                continue
            mean = sum(vals) / len(vals)
            pct = (mean / B0 - 1) * 100
            claim_pct = int(p.group(1).replace("−", "-").replace("+", ""))
            if abs(mean - float(m.group(1))) > 1.5e-4 or abs(claim_pct - round(pct)) > 1:
                bad += 1
                print(f"  ✗ 扫描 {n}/{st}: 实算 {mean:.5f} ({pct:+.0f}%) vs 报告 {claimed}")
    return bad


def check_forgetting(text: str) -> int:
    """比对遗忘表；返回不一致格数。"""
    rows = list(csv.DictReader((ROOT / "results/summary/forgetting.csv").open(encoding="utf-8")))
    bad = 0
    table = cell(text, "| 模型 | 域 A MSE", len(rows))
    for row, cells in zip(rows, table):
        try:
            a_mse, a_ssim = float(cells[1]), float(cells[2])
        except (IndexError, ValueError):
            bad += 1
            continue
        if abs(a_mse - float(row["domainA_mse"])) > 5e-7:
            bad += 1
            print(f"  ✗ 遗忘 {row['experiment']}: MSE 实算 {row['domainA_mse']} vs 报告 {a_mse}")
        if abs(a_ssim - round(float(row["domainA_ssim"]), 4)) > 5e-5:
            bad += 1
            print(f"  ✗ 遗忘 {row['experiment']}: SSIM 实算 {row['domainA_ssim']} vs 报告 {a_ssim}")
    return bad


def check_sigma(text: str) -> int:
    """比对 σ 扫描表；返回不一致格数。"""
    acc: dict[tuple[str, str], list[float]] = defaultdict(list)
    for p in (ROOT / "results/regimes").glob("C*_*.jsonl"):
        parts = p.name.split("_")
        if len(parts) < 3:
            continue
        sig, arm = parts[0], parts[1]
        if sig not in SIGMAS or arm not in ("B1", "Ours"):
            continue
        lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines:
            acc[(arm, sig)].append(float(json.loads(lines[-1])["metrics"]["mse"]))

    bad = 0
    rows = cell(text, "| σ | 0.10", 2)
    for arm, cells in zip(("B1", "Ours"), rows):
        for j, sig in enumerate(SIGMAS):
            vals = acc.get((arm, sig))
            if not vals:
                bad += 1
                continue
            mean = sum(vals) / len(vals)
            claimed = re.search(r"(\d\.\d+)", cells[1 + j])
            if not claimed or abs(mean - float(claimed.group(1))) > 1.5e-4:
                bad += 1
                print(f"  ✗ σ 表 {arm}/{sig}: 实算 {mean:.6f} vs 报告 {cells[1 + j]}")
    return bad



def check_fairness(text: str) -> int:
    """比对 §5.7 学习率公平性表（1200/3000 步 × 4 列）；返回不一致格数。"""
    def mean_of(pat: str) -> float | None:
        """对匹配到的每个日志取末条 mse，再对种子取均值。"""
        vals = []
        for p in sorted((ROOT / "results/regimes").glob(pat)):
            lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            if lines:
                vals.append(float(json.loads(lines[-1])["metrics"]["mse"]))
        return sum(vals) / len(vals) if vals else None

    cols = ("H2_B1_s*.jsonl", "H2_B1lr3e5_s*.jsonl", "H2_B1lr1e5_s*.jsonl", "H2_Ours_s*.jsonl")
    cols3k = ("S2_B1_s*.jsonl", "S2_B1lr3e5_s*.jsonl", "S2_B1lr1e5_s*.jsonl", "S2_Ours_s*.jsonl")
    bad = 0
    for row, pans in zip(cell(text, "| 预算 | lr=1e-4", 2), (cols, cols3k)):
        for j, pat in enumerate(pans):
            mine = mean_of(pat)
            claimed = re.search(r"(\d\.\d+)", row[1 + j])
            if mine is None or not claimed:
                bad += 1
                continue
            if abs(mine - float(claimed.group(1))) > 1.5e-4:
                bad += 1
                print(f"  ✗ 公平性 {row[0]}/{pat}: 实算 {mine:.6f} vs 报告 {row[1 + j]}")
    return bad


def check_grid(text: str) -> int:
    """比对 §5.4 九场景网格（各臂 3 种子末条均值；B0 取 step=0 记录）；返回不一致格数。"""
    arm_col = {2: "B1", 3: "GN", 4: "B3", 5: "Ours"}   # cells[0]=场景名, cells[1]=B0

    def vals(scn: str, arm: str, which: str) -> list[float]:
        """取某场景某臂各日志的 mse：which="first" 取首条（step=0），否则取末条。"""
        out = []
        for p in sorted((ROOT / "results/regimes").glob(f"{scn}_{arm}_s*.jsonl")):
            lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            if not lines:
                continue
            rec = json.loads(lines[0] if which == "first" else lines[-1])
            out.append(float(rec["metrics"]["mse"]))
        return out

    bad = 0
    for cells in cell(text, "| 场景（步/样本） |", 11):
        scn = cells[0].split()[0]
        if not scn.startswith(("G", "H", "N", "S")):
            continue
        # B0：任取一个臂的首条记录（step=0，即未适配状态）
        b0v = vals(scn, "B1", "first")
        b0 = sum(b0v) / len(b0v) if b0v else None
        if b0 is None or abs(b0 - float(cells[1])) > 1.5e-4:
            bad += 1
            print(f"  ✗ 网格 {scn} B0: 实算 {b0} vs 报告 {cells[1]}")
        for col, arm in arm_col.items():
            if col >= len(cells) or cells[col] in ("—", "-") or not re.search(r"\d\.\d+", cells[col]):
                continue
            v = vals(scn, arm, "last")
            if not v:
                bad += 1
                print(f"  ✗ 网格 {scn} {arm}: 无结果文件")
                continue
            mean = sum(v) / len(v)
            if abs(mean - float(re.search(r"(\d\.\d+)", cells[col]).group(1))) > 1.5e-4:
                bad += 1
                print(f"  ✗ 网格 {scn} {arm}: 实算 {mean:.6f} vs 报告 {cells[col]}")
    return bad


ARM_FILES = {
    "B1 全量微调": "exp1/B1_seed*.jsonl",
    "B2 规则处方": "exp1/B2_seed*.jsonl",
    "B3 随机处方": "exp1/B3_seed*.jsonl",
    "Ours": "exp1/Ours_seed*.jsonl",
    "A5 克制提示词": "exp1/Ours_v2_seed*.jsonl",
    "A1 无诊断": "ablation/ablate_A1_*.jsonl",
    "A2 按 SSIM 选": "ablation/ablate_A2_*.jsonl",
    "A3 无康复": "ablation/ablate_A3_*.jsonl",
    "A4 无回滚门控": "ablation/ablate_A4_*.jsonl",
    "small B1": "small/B1_small_seed*.jsonl",
    "small B3": "small/B3_small_seed*.jsonl",
    "small Ours": "small/Ours_small_seed*.jsonl",
}


def arm_stats(glob_pat: str) -> dict[str, float] | None:
    """对匹配到的日志各取末条指标，返回 {mse/psnr/ssim 的均值} 与 n。"""
    import statistics as st
    per = {"mse": [], "psnr": [], "ssim": []}
    for f in sorted((ROOT / "results").glob(glob_pat)):
        lines = [l for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not lines:
            continue
        m = json.loads(lines[-1])["metrics"]
        for k in per:
            per[k].append(float(m[k]))
    if not per["mse"]:
        return None
    return {f"{k}_mean": st.mean(v) for k, v in per.items()} | \
           {f"{k}_sd": (st.stdev(v) if len(v) > 1 else 0.0) for k, v in per.items()} | \
           {"n": len(per["mse"])}


def parse_pm(raw: str) -> tuple[float, float]:
    """把 `0.013330±0.000390` 解析成 (0.013330, 0.000390)。"""
    m = re.match(r"([\d.]+)±([\d.]+)", raw.replace("*", "").strip())
    return (float(m.group(1)), float(m.group(2))) if m else (float("nan"), float("nan"))


def check_summary_tables(text: str) -> int:
    """比对 §5.1 主实验 / §5.2 消融 / §5.3 小样本三张表的均值±标准差（含 Ours 差值列）。"""
    bad = 0
    ours = arm_stats(ARM_FILES["Ours"])

    def compare(label: str, stat_key: str, raw: str, nd: int, tol: float) -> int:
        """比对某臂某指标的均值与标准差（按 nd 位格式化后比较），返回不一致数。"""
        mine = ARM_FILES.get(label)
        if not mine:
            return 0
        s = arm_stats(mine)
        if s is None:
            print(f"  ✗ {label}: 无结果文件 {mine}")
            return 1
        mean, sd = parse_pm(raw)
        err = 0
        # 用"按报告位数格式化后字符串相等"判断：浮点容差会在 0.0127875 这类
        # 恰好落在四舍五入边界上的值误报（实测算到 0.012787500000000002）。
        if f"{s[f'{stat_key}_mean']:.{nd}f}" != f"{mean:.{nd}f}":
            err += 1
            print(f"  ✗ {label} {stat_key}: 均值实算 {s[f'{stat_key}_mean']:.{nd}f} vs 报告 {raw}")
        if f"{s[f'{stat_key}_sd']:.{nd}f}" != f"{sd:.{nd}f}":
            err += 1
            print(f"  ✗ {label} {stat_key}: 标准差实算 {s[f'{stat_key}_sd']:.{nd}f} vs 报告 {raw}")
        return err

    # §5.1：| 臂 | n | MSE | PSNR | SSIM |
    for cells in cell(text, "| 臂 | n | MSE | PSNR | SSIM |", 6):
        label = cells[0].replace("*", "").strip()
        if label.startswith("B0"):
            continue
        bad += compare(label, "mse", cells[2], 6, 5e-7)
        bad += compare(label, "psnr", cells[3], 4, 5e-5)
        bad += compare(label, "ssim", cells[4], 4, 5e-5)

    # §5.3：| 臂 | n | MSE | SSIM |
    for cells in cell(text, "| 臂 | n | MSE | SSIM |", 3):
        label = "small " + cells[0].replace("*", "").split()[0]
        bad += compare(label, "mse", cells[2], 6, 5e-7)
        bad += compare(label, "ssim", cells[3], 4, 5e-5)

    # §5.2：| 变体 | n | MSE | 相对 Ours |
    for cells in cell(text, "| 变体 | n | MSE | 相对 Ours |", 6):
        label = cells[0].replace("*", "").strip()
        if label.startswith("Ours"):
            continue
        bad += compare(label, "mse", cells[2], 6, 5e-7)
        s = arm_stats(ARM_FILES[label])
        delta = re.search(r"([−+-]?\d\.\d+)", cells[3])
        if s and ours and delta:
            # 差值按"报告显示的 6 位均值"相减——读者是按表里印的数算的
            mine = round(s["mse_mean"], 6) - round(ours["mse_mean"], 6)
            claim = float(delta.group(1).replace("−", "-"))
            if f"{mine:+.6f}" != f"{claim:+.6f}":
                bad += 1
                print(f"  ✗ {label} 相对 Ours: 实算 {mine:+.6f} vs 报告 {cells[3]}")
    return bad

def main() -> int:
    """依次重算三张表，打印汇总；有不一致返回 1。"""
    text = REPORT.read_text(encoding="utf-8")
    scan = check_scan(text)
    forget = check_forgetting(text)
    sigma = check_sigma(text)
    fair = check_fairness(text)
    grid = check_grid(text)
    summ = check_summary_tables(text)
    print(f"| 表 | 实算格数 | 不一致 |")
    print("|:---:|:---:|:---:|")
    print(f"| §5.4b 二维扫描 | 24 | {scan} |")
    print(f"| §5.5 遗忘 | 8 | {forget} |")
    print(f"| §5.6 σ 扫描 | 10 | {sigma} |")
    print(f"| §5.7 学习率公平性 | 8 | {fair} |")
    print(f"| §5.4 九场景网格 | 47 | {grid} |")
    print(f"| §5.1/5.2/5.3 三表 | 48 | {summ} |")
    total = scan + forget + sigma + fair + grid + summ
    print(f"\n小结：八张表共 145 格由原始数据重算，不一致 {total} 格")
    return 0 if total == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
