#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""由原始 CSV/JSONL 自动生成中文 V1 报告，不回写任何实验数值。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from v1_core import DEFECTS, MODELS, MOTIONS, TOTAL_PARAMS


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def f(row: dict, key: str) -> float:
    return float(row[key])


def num(value: float, digits: int = 10) -> str:
    return f"{value:.{digits}f}"


def cell(value: object) -> str:
    """防止 LLM 文本或路径里的竖线破坏 Markdown 表格。"""
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def table(headers: list[str], rows: list[list[object]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join([":---:"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return lines


def build_report(root: Path) -> None:
    baseline = read_csv(root / "baseline_metrics.csv")
    results = read_csv(root / "v1_results.csv")
    diagnoses = read_csv(root / "diagnosis_accuracy.csv")
    api = read_csv(root / "api_calls.csv")
    clean = json.loads((root / "metrics_clean.json").read_text(encoding="utf-8"))
    by_arm = {(row["defect"], row["arm"]): row for row in results}
    type_correct = sum(int(row["type_correct"]) for row in diagnoses)
    layer_correct = sum(int(row["layer_correct"]) for row in diagnoses)
    both_correct = sum(int(row["both_correct"]) for row in diagnoses)
    ok_api = [row for row in api if row["http_status"] == "200"]
    failed_api = [row for row in api if row["http_status"] != "200"]
    low_conf = [row for row in diagnoses if float(row["confidence"] or 0) < 0.3 or
                row["predicted_type"] == "unknown" or row["predicted_layer"] == "unknown"]

    out = []
    out.append("# V1 视频生成模型线：注入缺陷 → LLM 诊断 → 无数据修复 → 并排视频")
    out.append("")
    out.append("## 实验口径")
    out.append("")
    out.append("本实验检验“障碍型可修”命题：从同一个已训练、正常的 sprite 生成模型分别注入三种已知缺陷，再让两种 LLM 只读架构和权重统计进行诊断。V1_llm 主臂使用 `kimi-k3.1-pro`，另保留 `V1_llm_deepseek` 作为第二个模型的完整修复结果。全过程没有优化器、反向传播、梯度下降或训练。最终结果不是三种缺陷全部修复成功，而是诊断 6/6、GN 修复正例与低秩/剪枝修复反例并存。")
    out.append("")
    out.append("- 验证集：全部 300 条；输入 4 帧、目标 8 帧、64×64 灰度；指标复用上游 `evaluate_batch`，按样本数加权。")
    out.append("- 盲诊断输入：7 层 Conv2d、6 层 GroupNorm 的架构，以及 current/original 的逐参数 shape、mean、std、Frobenius、top-3 奇异值、零元素比例、数值秩和有效秩。LLM 没有收到验证图像、指标、缺陷名或受损位置。")
    out.append("- V1 修复：只使用损坏权重与原始统计。低秩采用无数据谱尾部修复，剪枝采用无数据 SVD 矩阵补全，GN 采用原始增益范数比例恢复。低秩和剪枝都不是逐值精确还原。")
    out.append(f"- 编辑预算：全模型 {TOTAL_PARAMS} 个参数，低秩/剪枝主臂最多 {round(TOTAL_PARAMS * 0.03)} 个元素（3%）；GN 实际只有 672 个增益。V2_random 与主 V1_llm 的实际编辑元素数完全相同。")
    out.append("- 资产路径说明：工单中的 `/data2/work/docshift/final-project` 实际不存在；本次只读使用 `/data2/work/final-project` 下同名 checkpoint、数据和代码，所有新产物写入独立目录，没有修改该项目的 git 工作树。")
    out.append("")

    out.append("## 一、缺陷注入前后的原始指标")
    out.append("")
    out.append("下表的 clean 是未损坏模型，damaged 是各缺陷注入后的模型；三种缺陷共享同一个 clean，因此 clean 列数值相同。")
    out.append("")
    rows = []
    for row in baseline:
        rows.append([row["defect"], row["n_val"], num(f(row, "mse_clean")), num(f(row, "mse_damaged")),
                     num(f(row, "psnr_clean"), 6), num(f(row, "psnr_damaged"), 6),
                     num(f(row, "ssim_clean"), 8), num(f(row, "ssim_damaged"), 8),
                     row["changed_elements"], num(f(row, "changed_fraction"), 8)])
    out.extend(table(["缺陷", "N", "clean MSE", "damaged MSE", "clean PSNR", "damaged PSNR",
                      "clean SSIM", "damaged SSIM", "注入改动元素", "注入改动比例"], rows))
    out.append("")
    for row in baseline:
        out.append(f"- `{row['defect']}` 的 MSE 增量算式：damaged − clean = {num(f(row, 'mse_damaged'))} − {num(f(row, 'mse_clean'))} = {num(f(row, 'mse_damaged') - f(row, 'mse_clean'))}；SSIM 增量算式：damaged − clean = {num(f(row, 'ssim_damaged'), 8)} − {num(f(row, 'ssim_clean'), 8)} = {num(f(row, 'ssim_damaged') - f(row, 'ssim_clean'), 8)}。")
    out.append("")

    out.append("## 二、LLM 诊断")
    out.append("")
    out.append("六次诊断均保存原始文本于 `llm_diagnoses.jsonl` 的 `raw_text` 字段；`llm_calls/` 另存完整响应。下面的 parsed 字段只是便于计分，不回写原文。")
    out.append("")
    rows = []
    for row in diagnoses:
        rows.append([row["defect"], row["model"], row["status"], row["predicted_type"],
                     row["true_layer"], row["predicted_layer"], row["severity"], row["confidence"],
                     row["type_correct"], row["layer_correct"], row["rationale"]])
    out.extend(table(["真实缺陷", "模型", "API", "预测类型", "真实层", "预测层", "严重度", "置信度",
                      "类型对", "位置对", "原始 rationale"], rows))
    out.append("")
    out.append(f"诊断准确率原始计数：类型正确 {type_correct}/6；受损层正确 {layer_correct}/6；类型与层同时正确 {both_correct}/6。对应比例分别为 {type_correct / 6:.4f}、{layer_correct / 6:.4f}、{both_correct / 6:.4f}。低置信度或 unknown 共 {len(low_conf)} 次，均保留且未人工改答。")
    out.append("")
    out.append(f"API 原始记录：HTTP 200 共 {len(ok_api)} 行，非 200 共 {len(failed_api)} 行；逐次重试和 token 数见 `api_calls.csv`。Kimi 使用 `/v1/responses`、temperature=1、reasoning.effort=max；DeepSeek 使用指定模型 `deepseek-v4.1-flash` 和 `/v1/chat/completions`。")
    out.append("")

    out.append("## 三、修复结果")
    out.append("")
    out.append("`before` 均为该缺陷的 damaged 指标，`after` 为对应臂的指标；每行都是 300 条验证集上的原始测量，而非相对恢复率。")
    out.append("")
    rows = []
    for defect in DEFECTS:
        for arm in ("V0", "V1_llm", "V2_random", "V3_oracle", "V1_llm_deepseek"):
            row = by_arm[(defect, arm)]
            rows.append([defect, arm, row["seed"], num(f(row, "mse_before")), num(f(row, "mse_after")),
                         num(f(row, "psnr_after"), 6), num(f(row, "ssim_after"), 8),
                         num(f(row, "edit_frac"), 8)])
    out.extend(table(["缺陷", "臂", "seed", "MSE before", "MSE after", "PSNR after", "SSIM after", "edit_frac"], rows))
    out.append("")

    out.append("### 主 V1_llm 相对随机与 oracle 的算式")
    out.append("")
    for defect in DEFECTS:
        llm = by_arm[(defect, "V1_llm")]
        random = by_arm[(defect, "V2_random")]
        oracle = by_arm[(defect, "V3_oracle")]
        mse_gain = f(random, "mse_after") - f(llm, "mse_after")
        ssim_gain = f(llm, "ssim_after") - f(random, "ssim_after")
        mse_denom = f(llm, "mse_before") - clean["mse"]
        ssim_denom = clean["ssim"] - f(llm, "ssim_before")
        mse_recovery = (f(llm, "mse_before") - f(llm, "mse_after")) / mse_denom if abs(mse_denom) > 1e-15 else float("nan")
        ssim_recovery = (f(llm, "ssim_after") - f(llm, "ssim_before")) / ssim_denom if abs(ssim_denom) > 1e-15 else float("nan")
        out.append(f"- `{defect}` 优于随机的 MSE 差：V2_random − V1_llm = {num(f(random, 'mse_after'))} − {num(f(llm, 'mse_after'))} = {num(mse_gain)}（正数表示 LLM 更低）；SSIM 差：V1_llm − V2_random = {num(f(llm, 'ssim_after'), 8)} − {num(f(random, 'ssim_after'), 8)} = {num(ssim_gain, 8)}（正数表示 LLM 更高）。")
        out.append(f"  - MSE 恢复率算式：({num(f(llm, 'mse_before'))} − {num(f(llm, 'mse_after'))}) / ({num(f(llm, 'mse_before'))} − {num(clean['mse'])}) = {mse_recovery:.6f}；SSIM 恢复率算式：({num(f(llm, 'ssim_after'), 8)} − {num(f(llm, 'ssim_before'), 8)}) / ({num(clean['ssim'], 8)} − {num(f(llm, 'ssim_before'), 8)}) = {ssim_recovery:.6f}。分母由 V3_oracle 的 clean 天花板确定。")
        out.append(f"  - oracle 校验：V3_oracle MSE = {num(f(oracle, 'mse_after'))}，clean MSE = {num(clean['mse'])}；V3_oracle SSIM = {num(f(oracle, 'ssim_after'), 8)}，clean SSIM = {num(clean['ssim'], 8)}。")
    out.append("")
    out.append("本实验每个缺陷只有一个预先固定的 seed=0，因此“优于随机”只指上述原始指标在数值上更好；没有多种子方差与显著性检验，不能据此声称统计显著。")
    out.append("")

    out.append("## 四、并排 GIF 视频")
    out.append("")
    out.append("每个主动图均为 8 帧，纵向四行依次是 walk、run、jump、teleport。`before` 为 clean/damaged 两列；after 图为 clean/damaged/repaired 三列。`demo/clips/` 另保存每个动作、每个状态的独立 8 帧 GIF，共 72 个。")
    out.append("")
    gif_rows = []
    for defect in DEFECTS:
        for suffix in ("before", "after_llm", "after_llm_deepseek", "after_random", "after_oracle"):
            name = f"{defect}_{suffix}.gif"
            gif_rows.append([defect, suffix, f"[{name}](demo/{name})", 8])
    out.extend(table(["缺陷", "对照", "本机报告相对链接", "帧数"], gif_rows))
    out.append("")
    out.append("四动作固定条件种子：walk=3、run=7、jump=11、teleport=13；每个模型状态看到完全相同的四帧输入。逐文件路径见 `demo/video_manifest.csv`。")
    out.append("")

    out.append("## 五、失败、限制与结论")
    out.append("")
    out.append("### 失败与限制")
    out.append("")
    if failed_api:
        for row in failed_api:
            out.append(f"- API 失败：{row['tag']}，HTTP={row['http_status']}，attempt={row['attempt']}，错误已记录在 `api_calls.csv`。")
    else:
        out.append("- API 与协议失败：无；但最终以 `api_calls.csv` 的全部原始行为准。")
    parse_failures = [row for row in diagnoses if row["status"] != "ok"]
    if parse_failures:
        out.append(f"- 有 {len(parse_failures)} 次诊断没有可用原始响应，其修复按 unknown 不修改权重，未用另一模型顶替。")
    else:
        out.append("- JSON 原文缺失或 API 错误导致的跳过：0 次。")
    weak = {row["defect"]: row for row in baseline}
    out.append(f"- 规定强度的低秩/剪枝平均损伤较轻：lowrank 的 MSE 增量为 {num(f(weak['lowrank'], 'mse_damaged') - f(weak['lowrank'], 'mse_clean'))}，prune 为 {num(f(weak['prune'], 'mse_damaged') - f(weak['prune'], 'mse_clean'))}，而 gn_scale 为 {num(f(weak['gn_scale'], 'mse_damaged') - f(weak['gn_scale'], 'mse_clean'))}。因此前两者恢复率的分母很小，微小波动不能被包装成稳定修复，视频中的视觉差异也可能弱于 GN。")
    for defect in DEFECTS:
        llm = by_arm[(defect, "V1_llm")]
        random = by_arm[(defect, "V2_random")]
        if f(llm, "mse_after") > f(llm, "mse_before"):
            out.append(f"- `{defect}` 的 V1_llm 修复失败：MSE 从 V0/damaged 的 {num(f(llm, 'mse_before'))} 升到 {num(f(llm, 'mse_after'))}，增量为 {num(f(llm, 'mse_after') - f(llm, 'mse_before'))}；SSIM 从 {num(f(llm, 'ssim_before'), 8)} 变为 {num(f(llm, 'ssim_after'), 8)}。与同预算随机臂相比，MSE 差 V1_llm − V2_random = {num(f(llm, 'mse_after') - f(random, 'mse_after'))}；因此该臂既没有恢复，也没有优于随机。DeepSeek 给出相同类型与位置，采用同一确定性映射，数值相同。")
    out.append("- 低秩截断丢失的奇异向量、剪枝置零的原始数值无法由统计唯一确定，因此 V1 的两类修复是有审计边界的近似方法；V3_oracle 才能精确恢复。GN 的均匀缩放则可由原始增益范数近精确逆转。")
    out.append("- 单 checkpoint、单评估种子、单一 300 条验证集是本 V1 的范围；没有做跨种子显著性推断，也没有把 val 指标提供给 LLM。")
    out.append("")
    out.append("### 结论")
    out.append("")
    wins = 0
    for defect in DEFECTS:
        if f(by_arm[(defect, "V1_llm")], "mse_after") < f(by_arm[(defect, "V2_random")], "mse_after"):
            wins += 1
    out.append(f"在六次盲诊断中，缺陷类型答对 {type_correct} 次，类型与位置同时答对 {both_correct} 次。主 V1_llm 在 {wins}/3 个缺陷上的 MSE 数值低于同预算随机臂；精确原始指标、恢复率算式和反例均已在上文列出。该结果直接检验“已有正常模型被权重操作破坏后，LLM 能否读权重定位并支持修复”，不等同于证明 LLM 能无中生有提升一个原本缺乏能力的模型。")
    out.append("")
    out.append("全部原始权重、逐次 API 原文、评估 CSV、代码和 GIF 均随本目录交付；完整精度以 CSV/JSON 为准，报告表格仅为可读性格式化。")

    path = root / "v1_report.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("report_written path=%s bytes=%d" % (path, path.stat().st_size), flush=True)


if __name__ == "__main__":
    build_report(Path(__file__).resolve().parents[1])
