# 终态快照归档（2026-11-11）

> 用途：把"当前这一版到底通过了什么"一次记清。12-15 提交当天只需照 `docs/submission_record.md`
> 的步骤重跑一遍，把结果与本页对照；本页的**数字**会随改动过期，**判据**不会。
> 附件 MD5 不写在这里（本文件在压缩包内，写 MD5 会自我指涉），一律以 `dist/MANIFEST.txt` 为准。

## 1. 十二道闸（`python scripts/audit/audit_all.py --quiet`）+ 交付自检

| 闸 | 命令 | 本版实测输出 |
|:---:|:---|:---|
| ① 报告表格三列 | `audit_report_tables.py` | 比对 73 个数值，`全部一致 ✅` |
| ② 报告正文小数 | `audit_report_prose.py` | 35 个小数全部可追溯（4 条登记为算式派生） |
| ③ 跨文档事实 | `audit_cross_documents.py` | 通过 17 条事实（含遗忘/网格） |
| ④ 讲稿小数 | `audit_slides_numbers.py` | 57 个小数 + 5 个百分比，不可追溯 0 |
| ⑤ 表格跨页 | `audit_table_pages.py` | 11 张表中跨页 0 张 |
| ⑥ 孤行寡行 | `audit_widows.py` | 孤行 0、寡行 0 |
| ⑦ 文档路径 | `audit_doc_links.py` | 16 个文档，失效引用 0 |
| ⑧ 文档参数 | `audit_doc_flags.py` | 100 个参数引用，失效 0 |
| ⑨ 章节引用 | `audit_cross_refs.py` | 悬空引用 0 |
| ⑩ 表格重算 | `audit_raw_tables.py` | 八张表 145 格由原始数据重算，不一致 0 |
| ⑪ 依赖清单 | `audit_requirements.py --strict` | 覆盖全部第三方 import |
| ⑫ PDF 元数据 | `build_pdfs.py --check` | 8/23/1 页，标题与作者齐全 |
| — 交付自检 | `verify_submission.py` | `{"pass": true, "warnings": [], "failed": []}` |

## 2. 交付物规模（本版）

| 项 | 值 |
|:---:|:---|
| 报告 / slides / 速查卡 | 8 页 / 23 页 / 1 页 |
| 单元测试 | 54 个，全过 |
| docstring 覆盖率 | 71/71 文件 = 100% |
| 提交包 | 条目数、大小、MD5 见 `dist/MANIFEST.txt`（打包后现算，勿手写） |
| 短剧成片 | 3 个 MP4（h264/yuv420p/256×284/96 帧/9.6 s） |

## 3. 与"提交当天"的关系

1. 重跑 `docs/submission_record.md` 第 1 节的五条命令；
2. 逐条对照本页第 1 节的输出——**只要都通过即可发送**；
3. 若某条输出与本页不同（例如格数从 73 变成 75），说明内容有增删，
   属于正常变化；**要看的是"是否通过"，不是"数字是否完全相同"**。

## 4. 本版已知的、不影响交付的事项

| 事项 | 说明 |
|:---:|:---|
| xelatex 提示 `Label(s) may have changed` | 单遍编译的常规提示；PDF 内无未解析引用（`??` 计数 0） |
| `exp1` 的 JSONL 只存 5 位小数 | 因此 B0 在 summary 里印 5 位、报告用 6 位全精度值；已在 `aggregate.py` 注明 |
| MIT 权重空间编程那篇没有 PDF | 详解页按博客 + 媒体报道写，页内标了出处，未伪造图表 |

## 5. 数据与模型事实（2026-11-11 复核，逐项对上实物）

| 断言（报告位置） | 实测来源 | 实测值 |
|:---|:---|:---|
| 域 A 规模 10000/500/500（§1.2） | `data/moving_proc/moving_{train,val,test}.npz` | 形状 (10000/500/500, 12, 64, 64) uint8 |
| 域 B 规模 2000/300/500（§1.2） | `data/sprite/sprite_{train,val,test}.npz` + `manifest.json` | 2000/300/500，12 帧，5 种动作、2 个角色 |
| base 48 约 86 万参数（§2.2） | `MiniSimVP(base=48)` + `count_params` | **856,712** |
| base 96 约 341 万参数（§5.4 表） | `MiniSimVP(base=96)` + `count_params` | **3,413,768** |
| 54 个测试（§3） | `python -m unittest discover` | `Ran 54 tests`，测试方法 54 个 |

> 说明：报告写"约 86 万/341 万"是四舍五入表述，精确值即上表；数据条数经 npz 形状直接读出，非取自 manifest 的声明值。

## 6. 本版实测（2026-11-11，第 60 轮收尾）

| 验证路径 | 结果 |
|:---|:---|
| 开发仓库：`audit_all.py --quiet` + `verify_submission.py` | 12/12 闸；`{"pass": true, "warnings": [], "failed": []}` |
| 解压提交包：同上（自检用 `--no-zip-run`） | 12/12 闸；54 测试 OK；冒烟 PASS；唯一警告是"跳过解压验证" |
| bundle 克隆：`audit_all.py --quiet` | 12/12 闸；克隆后工作区干净 |

> 附件 MD5/大小不写在本文件（本文件在包内，写了会自我指涉），见包外 `dist/MANIFEST.txt` 与 `dist/SNAPSHOT.txt`。
