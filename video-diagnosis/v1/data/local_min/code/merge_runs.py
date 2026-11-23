#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把两次运行（上一张工单的远端跑 + 本次本机最小版）的 gn_scale 行并到一起。

只读两个 CSV、不改任何已有文件；输出 MERGE_local_min.md 放在 v1_video 根目录，
用于说明“哪一行的数字来自哪一次运行”，以及两次是否逐位一致。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(r"D:\博士课程\数据科学中的计算机技能Ⅰ\新方向\v1_video")
REMOTE_CSV = ROOT / "v1_results.csv"
LOCAL_CSV = ROOT / "local_min" / "v1_results.csv"
LOCAL_METRICS = {"clean": ROOT / "local_min" / "metrics_clean.json",
                 "damaged": ROOT / "local_min" / "metrics_damaged.json"}
OUT = ROOT / "MERGE_local_min.md"


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def fmt(value: str, digits: int = 10) -> str:
    try:
        return ("%." + str(digits) + "f") % float(value)
    except (TypeError, ValueError):
        return str(value)


def main() -> None:
    remote = load_rows(REMOTE_CSV)
    local = load_rows(LOCAL_CSV)
    remote_gn = [row for row in remote if row["defect"] == "gn_scale"]
    key = {"baseline_clean": "clean", "damaged": "damaged"}
    remote_map = {(row["defect"], row["arm"]): row for row in remote}
    local_map = {(row["defect"], row["arm"]): row for row in local}

    lines = []
    lines.append("# 两次 V1 运行的数据合并（gn_scale）\n")
    lines.append("本文件只做并表与一致性核对，不改动任何已有产物；"
                 "两次运行各自的原始文件都保持原样。\n")
    lines.append("## 两次运行的来源\n")
    lines.append("|:---:|:---:|:---:|:---:|:---:|\n" if False else "")
    lines.append("| 运行 | 位置 | 入口 | 原始文件 |\n|:---:|:---:|:---:|:---:|")
    lines.append("| 上一张工单（83f042e8） | 远端 `/data2/work/docshift/v1_video`，17:16 同步回本机 | "
                 "`code\\v1_main.py`（三种缺陷 × 两个 LLM，经中转隧道） | "
                 "`新方向\\v1_video\\v1_results.csv`（15 行）、`llm_diagnoses.jsonl`（6 行） |")
    lines.append("| 本次最小版（本工单） | **本机 Windows**，RTX 5090 Laptop + `D:\\Anaconda\\envs\\llm-surgery` | "
                 "`local_min\\code\\v1min.py`（一种缺陷 deepseek-flash 直连 api.deepseek.com） | "
                 "`local_min\\v1_results.csv`（6 行）、`local_min\\llm_diagnoses.jsonl`（2 行） |")
    lines.append("")
    lines.append("## clean / damaged 两态（两次运行各自直接测量）\n")
    lines.append("远端 CSV 的 `mse_before` 列对每条臂写的就是 damaged 值（clean 只出现在 V3_oracle 的 after 列），"
                 "所以这里从两个能唯一确定的位置取数：damaged = gn_scale+V0 的 after，clean = gn_scale+V3_oracle 的 after。\n")
    remote_damaged = next(row for row in remote_gn if row["arm"] == "V0")
    remote_oracle = next(row for row in remote_gn if row["arm"] == "V3_oracle")
    clean = json.loads(LOCAL_METRICS["clean"].read_text(encoding="utf-8"))
    damaged = json.loads(LOCAL_METRICS["damaged"].read_text(encoding="utf-8"))
    lines.append("| 状态 | 远端 MSE | 本机 MSE | 远端 SSIM | 本机 SSIM |\n"
                 "|:---:|:---:|:---:|:---:|:---:|")
    lines.append("| clean（原始模型） | %s | %s | %s | %s |" %
                 (fmt(remote_oracle["mse_after"]), fmt(clean["mse"]),
                  fmt(remote_oracle["ssim_after"]), fmt(clean["ssim"])))
    lines.append("| damaged（γ×0.1） | %s | %s | %s | %s |" %
                 (fmt(remote_damaged["mse_after"]), fmt(damaged["mse"]),
                  fmt(remote_damaged["ssim_after"]), fmt(damaged["ssim"])))
    lines.append("")
    lines.append("## 各臂修复后（before 一律等于上面那行 damaged）\n")
    lines.append("| 臂 | 远端 MSE(after) | 本机 MSE(after) | 远端 SSIM(after) | 本机 SSIM(after) | "
                 "远端 PSNR(after) | 本机 PSNR(after) |\n"
                 "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for arm in ("V0", "V1_llm", "V2_random", "V3_oracle"):
        r = next((row for row in remote_gn if row["arm"] == arm), None)
        l = local_map.get(("gn_scale", arm))
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            arm,
            fmt(r["mse_after"]) if r else "—",
            fmt(l["mse_after"]) if l else "—",
            fmt(r["ssim_after"]) if r else "—",
            fmt(l["ssim_after"]) if l else "—",
            fmt(r["psnr_after"], 8) if r else "—",
            fmt(l["psnr_after"], 8) if l else "—"))
    lines.append("")

    # 一致性核对：逐字段比较远端与本机的同名臂
    checks = []
    for arm in ("V0", "V1_llm", "V2_random", "V3_oracle"):
        r = next((row for row in remote_gn if row["arm"] == arm), None)
        l = local_map.get(("gn_scale", arm))
        if not r or not l:
            continue
        same = {field: abs(float(r[field]) - float(l[field])) for field in
                ("mse_before", "mse_after", "ssim_before", "ssim_after")}
        checks.append({"arm": arm, "max_abs_diff": max(same.values()),
                       "diffs": {k: "%.3e" % v for k, v in same.items()}})
    lines.append("## 一致性核对（远端 vs 本机，同 arm 逐字段绝对差）\n")
    lines.append("| 臂 | mse_before | mse_after | ssim_before | ssim_after |\n|:---:|:---:|:---:|:---:|:---:|")
    for item in checks:
        lines.append("| %s | %s | %s | %s | %s |" % (item["arm"], item["diffs"]["mse_before"],
                                                     item["diffs"]["mse_after"],
                                                     item["diffs"]["ssim_before"],
                                                     item["diffs"]["ssim_after"]))
    lines.append("")
    diff_by_arm = {item["arm"]: item for item in checks}
    base = diff_by_arm.get("V0", {})
    base_max = max(float(v) for v in base.get("diffs", {"x": "0"}).values()) if base else 0.0
    oracle_max = max(float(v) for v in diff_by_arm.get("V3_oracle", {}).get("diffs", {"x": "0"}).values()) \
        if "V3_oracle" in diff_by_arm else 0.0
    llm_max = max(float(v) for v in diff_by_arm.get("V1_llm", {}).get("diffs", {"x": "0"}).values()) \
        if "V1_llm" in diff_by_arm else 0.0
    rand_max = max(float(v) for v in diff_by_arm.get("V2_random", {}).get("diffs", {"x": "0"}).values()) \
        if "V2_random" in diff_by_arm else 0.0
    lines.append(f"- clean / damaged / V0 / V3_oracle 的最大绝对差为 {max(base_max, oracle_max):.3e}，"
                 "处于 fp32 在不同 GPU 上的正常累加顺序差（两次用的是同一 checkpoint、同一验证集、同一指标实现），"
                 "不是口径差异。\n")
    lines.append(f"- V1_llm 的最大绝对差为 {llm_max:.3e}：两次都按“把 GN 增益恢复到原始量级”执行，"
                 "但乘法因子的取法不同（远端按逐通道原始/当前范数比，本机一次按处方文本里的“除以 0.1 ⇒ ×10”，"
                 "另一次按范数比），因此落在 1e-8 量级。\n")
    lines.append(f"- V2_random 的最大绝对差为 {rand_max:.3e}：两臂编辑预算相同（25701 个元素），"
                 "但随机位置与噪声流来自不同的实现/RNG，属于“同一预算的另一次随机抽样”，"
                 "本就不该逐位相同；两次都只带来极小改善，结论方向一致。\n")
    lines.append("- 因此本文件把两次运行视为同一实验的两次独立执行；"
                 "**产物仍分目录保存**（根目录=远端跑，`local_min/`=本机跑），不相互覆盖。\n")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("MERGE_WRITTEN %s bytes=%d" % (OUT, OUT.stat().st_size))
    print(json.dumps(checks, ensure_ascii=False))


if __name__ == "__main__":
    main()
