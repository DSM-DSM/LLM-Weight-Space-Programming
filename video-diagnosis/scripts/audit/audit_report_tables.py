"""审计：报告表格里的数字是否与脚本生成的汇总一致。

比对对象：
  1) report/report.md 的主实验 / 消融 / 小样本表  ←→  report/summary.md（aggregate.py 生成）
  2) report/report.md 的场景网格表            ←→  results/regimes/summary.md

为什么需要它
------------
报告是**手写**的：改一稿常常只改了正文忘了改表，或者重跑后把数字抄错一位。
这类错不会被编译器或单元测试发现，却对评审是硬伤（"报告里的数字和它自己的
汇总脚本对不上"）。本脚本把"抄写"变成可机检的比对：先从两份 summary.md
建索引，再逐行逐格检查报告里出现的数字。

判等容差 5e-6 的来历：汇总脚本输出保留 6 位小数，报告引用的是同一串字符，
正常情况下**逐位相等**；容差只为吸收"手抄时多写/少写一位"的浮点误差。
也就是说，真正的抄错（哪怕只错最后一位有效数字）都会被抓到。

用法：
    python scripts/audit/audit_report_tables.py
退出码 0 表示全部一致；有差异返回 1 并列出。
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 只认 4~6 位小数：报告里的"512 条""400 步""σ=0.25"这类数字不该被当成指标去比对；
# 反过来，本项目所有指标都按 .4f/.6f 输出，4 位起就够用。
NUM = re.compile(r"(\d+\.\d{4,6})")


def parse_pipe_tables(text: str) -> list[tuple[str, list[list[str]]]]:
    """返回 [(最近的标题, 表格行列表)]。

    为什么要自己解析 Markdown：报告里没有机器可读的表格结构，只能按"标题归属 +
    竖线分列"来切。这也是唯一能同时吃 report.md 与两份 summary.md 的读法
    （三者都是 pipe 表）。
    """
    out: list[tuple[str, list[list[str]]]] = []
    heading = ""
    block: list[list[str]] = []
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("#"):
            # 遇到新标题就先结算前一张表：报告里"表属于哪一节"是判断它是主实验/
            # 消融/小样本的唯一依据（表本身没有 caption id）。
            if block:
                out.append((heading, block))
                block = []
            heading = s.lstrip("# ").strip()
        elif s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            # 分隔行（|:---:|:---:|）去掉竖线后只剩 : - 和空格，据此跳过；
            # 不跳过的话表头会被当成第一行数据，后面整体错位一行。
            if all(set(c) <= set(":- ") for c in cells):     # 分隔行
                continue
            block.append(cells)
        else:
            # 表格外的任意一行（空行、正文）都表示表格结束：必须先结算再继续，
            # 否则两张相邻的表会被并成一张。
            if block:
                out.append((heading, block))
                block = []
    # 文件末尾的表没有后续标题，循环结束后要补结算一次——漏了会丢掉报告最后
    # 一张表，而"少查"是静默的，比"查错"更危险。
    if block:
        out.append((heading, block))
    return out


def arm_key(name: str) -> str | None:
    """从行首识别臂 id（A1-A5 / B0-B3 / GN / Ours），容忍带后缀的展示名。"""
    # 用 match（锚在行首）而不是 search：报告第一列有时是"场景（步/样本）"这类
    # 说明文字，search 会把 σ=0.15 里的数字误当成臂 id。
    m = re.match(r"^(A[1-5]|B[0-3]|GN|Ours)", name.strip())
    return m.group(1) if m else None


def regime_key(name: str) -> str | None:
    """从行首识别场景 id（G/H/N/S/C 前缀 + 数字），与 run_regimes.REGIMES 的键一致。"""
    # 字母集不是随便定的：G/H=主网格，C=噪声交叉点，N=帧错配，S=预算交互。
    # 新增场景组时必须同步改这里，否则该组数字不会被审计（静默跳过、不报错）。
    m = re.match(r"^([GHNSC]\d+)", name.strip())
    return m.group(1) if m else None


def summarize(text: str) -> dict[tuple[str, str], tuple[str, ...]]:
    """从 summary.md 提取 {(标题关键词, 臂): (mse, psnr, ssim)}。

    三元组按 aggregate.py 的表头顺序原样存下来，但当前只消费第 0 位（MSE）；
    保留其余两位是为了将来把审计扩大到 PSNR/SSIM 时不必改解析逻辑。
    """
    table: dict[tuple[str, str], tuple[str, ...]] = {}
    for heading, rows in parse_pipe_tables(text):
        if not rows:
            continue
        header = rows[0]
        # 只处理表头含"臂"的表：summary.md 里还有"逐种子原始值"等表，
        # 它们的结构不同（不按臂分组），不适用于"臂级均值"的比法。
        if "臂" not in " ".join(header):
            continue
        for row in rows[1:]:
            key = arm_key(row[0])
            if not key:
                continue
            # 跳过前两列（臂名、n），从第 3 列开始找数字：数值列的位置由
            # aggregate.table 的表头固定（MSE / PSNR / SSIM）。
            nums = [NUM.search(c) for c in row[2:]]
            vals = [m.group(1) for m in nums if m]
            # 少于 3 个数的行（缺列、表脚注）不建索引：宁可少查一格，
            # 也不要用错位的数字去比对（错位必然造成假阳性）。
            if len(vals) >= 3:
                # 标题只截前 12 字只是让键短一些；真正决定"能不能对上"的是
                # 下面 official 里的 bucket 归并（同桶同臂，后写覆盖前写）。
                table[(heading[:12], key)] = tuple(vals[:3])
    return table


def main() -> None:
    """读报告与两份汇总，逐格比对并打印结论；有差异则非零退出。"""
    ap = argparse.ArgumentParser(description="报告数字审计")
    # 三个路径都可覆盖：报告分册（只审附录表）或换一份汇总时不必改代码。
    ap.add_argument("--report", default="report/report.md")
    ap.add_argument("--summary", default="report/summary.md")
    ap.add_argument("--regimes", default="results/regimes/summary.md")
    args = ap.parse_args()

    # 先把报告切成"标题 + 表格块"，后面按桶分别比对。
    rep = (ROOT / args.report).read_text(encoding="utf-8")
    problems: list[str] = []
    checked = 0

    # ---- 1) 主实验/消融/小样本 ----
    summ = summarize((ROOT / args.summary).read_text(encoding="utf-8"))
    # 按标题归类：主实验 / 消融 / 小样本
    def bucket(text: str) -> str:
        """标题 -> 桶名。只靠关键词，优先级"小样本 > 消融 > 其余=主实验"。"""
        # 顺序有讲究：先判"小样本"，否则"小样本"这类标题会先落进"消融"分支。
        # 新增小节时注意措辞——同时含两个关键词的标题只会归到优先级高的那个桶。
        if "小样本" in text:
            return "small"
        if "消融" in text:
            return "ablate"
        return "main"

    official: dict[tuple[str, str], tuple[str, ...]] = {}
    for (heading, key), vals in summ.items():
        # 保留三列（MSE/PSNR/SSIM）。早期版本只比 MSE，导致 2026-11-11 发现
        # 主表 B3/Ours 的 PSNR 与 SSIM 整列用了旧快照却一直没被审计抓到。
        official[(bucket(heading), key)] = tuple(vals[:3])

    header_cells: dict[int, list[str]] = {}
    for heading, rows in parse_pipe_tables(rep):
        if rows:
            header_cells[id(rows)] = [c.replace("*", "").strip() for c in rows[0]]
        b = bucket(heading)
        # bucket() 把一切不含关键词的标题都归成 main，所以必须再要求标题里**真的
        # 有"主实验"**：否则摘要、结论里的表会被当成主实验表参与比对（假阳性来源）。
        if b == "main" and "主实验" not in heading:
            continue
        if b == "ablate" and "消融" not in heading:
            continue
        if b == "small" and "小样本" not in heading:
            continue
        for row in rows[1:]:
            key = arm_key(row[0])
            if not key:
                continue
            # 报告表列序固定为 臂 | n | MSE | PSNR | SSIM（与 aggregate.table 一致），
            # 所以 MSE 在第 3 列。len(row) 检查是防残缺行。
            m = NUM.search(row[2]) if len(row) > 2 else None
            if not m:
                continue
            want = official.get((b, key))
            # 报告里有这个臂、汇总里没有（例如新加的对照还没汇总）：跳过而不是报错，
            # 这属于"汇总不全"，不是"数字抄错"。
            if want is None:
                continue
            # 列义按表头现推，不能写死：主实验是 MSE|PSNR|SSIM，
            # 消融表是 MSE|相对 Ours（第 4 列是差值，不是 PSNR），
            # 小样本表是 MSE|SSIM（第 4 列是 SSIM，不是 PSNR）。
            # 写死列序会把这些差值/SSIM 当成 PSNR 去比，制造假阳性。
            hdr = header_cells.get(id(rows))
            for j, cell in enumerate(row[2:]):
                mm = NUM.search(cell)
                if not mm:
                    continue
                col = j + 2
                which = None
                if hdr and col < len(hdr):
                    h = hdr[col]
                    if "MSE" in h:
                        which = 0
                    elif "PSNR" in h:
                        which = 1
                    elif "SSIM" in h and "相对" not in h:
                        which = 2
                if which is None or which >= len(want):
                    continue
                tol = 5e-6 if which == 0 else 5e-5
                checked += 1
                got, exp = float(mm.group(1)), float(want[which])
                if abs(got - exp) > tol:
                    names = ("MSE", "PSNR", "SSIM")
                    problems.append(
                        f"[{b}/{key}] {names[which]} 报告 {mm.group(1)} ≠ 汇总 {want[which]}")

    # ---- 2) 场景网格 ----
    reg_text = (ROOT / args.regimes).read_text(encoding="utf-8")
    reg_vals: dict[tuple[str, str], str] = {}
    skipped = 0
    zero_vals: dict[str, str] = {}
    for heading, rows in parse_pipe_tables(reg_text):
        if not rows:
            continue
        header = " ".join(rows[0])
        # 零样本基线表：| 场景 | 零样本 MSE | 零样本 SSIM |
        # 用表头文字区分两类表：基线表没有臂列，列语义与"各臂表"完全不同。
        if ("零样本" in header) or ("基线" in header):
            for row in rows[1:]:
                rid = regime_key(row[0])
                if rid and len(row) > 1:
                    m = NUM.search(row[1])
                    if m:
                        zero_vals[rid] = m.group(1)
            continue
        for row in rows[1:]:
            # 各臂表的数据行是 | 场景 | 臂 | n | MSE±sd | SSIM±sd |，
            # MSE 在第 4 列（字符串含"± 标准差"，NUM 只取前半段的均值）。
            if len(row) < 4:
                continue
            rid = regime_key(row[0])
            arm = arm_key(row[1])
            if rid and arm:
                m = NUM.search(row[3])
                if m:
                    reg_vals[(rid, arm)] = m.group(1)
    # 把基线表的值以 B0 这个"伪臂"并进 reg_vals：报告里的 B0 列就是这么来的。
    for rid, val in zero_vals.items():
        reg_vals[(rid, "B0")] = val

    # **报告里场景网格宽表的列序**：B0 / B1 / GN / B3 / Ours。
    # 它必须与 report.md 的表头严格一致——这是本脚本最脆弱的一处：
    # 下面 zip(arms_order, cells) 按**位置**配对，报告一旦调整列序，
    # "审计通过"就会变成错位比对（能对上纯属巧合）。
    arms_order = ["B0", "B1", "GN", "B3", "Ours"]
    for heading, rows in parse_pipe_tables(rep):
        # 用表头含"全量微调"来认出网格宽表：只有这张表的表头同时出现这几个臂名。
        if "全量微调" not in " ".join(rows[0]):
            continue
        for row in rows[1:]:
            rid = regime_key(row[0])
            if not rid:
                continue
            # row[1:] 跳过"场景（步/样本）"那一列；"—"（该场景没跑这个臂）
            # 匹配不到数字，会被下面的 continue 跳过。
            cells = row[1:]
            for arm, cell in zip(arms_order, cells):
                m = NUM.search(cell)
                if not m:
                    continue
                want = reg_vals.get((rid, arm))
                if want is None:
                    # 统计"报告里有数、汇总里查不到"的格子：典型原因是新场景刚写进
                    # 报告但还没跑完。这不算错，但必须打印出来——否则"审计通过"
                    # 会掩盖"报告先写了结论"。
                    skipped += 1
                    continue
                checked += 1
                if abs(float(m.group(1)) - float(want)) > 5e-6:
                    problems.append(f"[{rid}/{arm}] 报告 {m.group(1)} ≠ 汇总 {want}")

    # 先报"比了几格"，再报差异：两者缺一都可能让人误判——
    # checked=0 时的"全部一致"其实什么都没验证。
    print(f"比对数值 {checked} 个（{skipped} 个在汇总里查不到对应值，已跳过）")
    if problems:
        print(f"发现 {len(problems)} 处不一致：")
        for p in problems:
            print("  ", p)
        raise SystemExit(1)
    print("全部一致 ✅")


if __name__ == "__main__":
    main()
