# 提交当天操作记录（照做即可）

> 用途：2026-12-15 17:00 前发送邮件时，不必重新判断"该跑什么、什么算通过"。
> 每一步都给了**通过标准**，任何一步不达标就停下查，不要绕过。
> 这份文件本身不含会过期的数字（大小、MD5、条目数一律以 `dist/MANIFEST.txt` 为准）。

## 0. 前置条件

| 条件 | 检查 | 通过标准 |
|:---:|:---|:---|
| 工作区干净 | `git status --porcelain` | 输出为空 |
| 代码已提交 | `git rev-parse --short HEAD` | 与 `dist/MANIFEST.txt` 的 Git HEAD 前 7 位一致 |
| 报告与 slides 是最新构建 | `python -c "import pypdf;print(len(pypdf.PdfReader('report/report.pdf').pages))"` | 8 页；slides 23 页 |

## 1. 五条命令（约 2 分钟）

```powershell
# ① 代码与结果自检（54 个测试）
python -m unittest discover -s tests -t .

# ② 三道数字闸
python scripts/audit/audit_report_tables.py        # 报告三列 73 格
python scripts/audit/audit_cross_documents.py      # 跨文档 17 条事实
python scripts/audit/audit_slides_numbers.py       # 讲稿 57 个小数
python scripts/audit/audit_requirements.py --strict # 依赖清单是否覆盖全部 import
python scripts/audit/audit_report_prose.py         # 报告正文（表格外）33 个小数是否可追溯
python scripts/audit/audit_table_pages.py          # 报告 11 张表是否被分页切开
python scripts/audit/audit_widows.py               # 报告孤行/寡行（页首页底只剩一行）
python scripts/report/build_pdfs.py --check         # 三个 PDF 的页数与元数据（标题/作者非空）
python scripts/audit/audit_doc_links.py            # 文档里的路径引用是否失效
python scripts/audit/audit_doc_flags.py            # 文档里教的命令行参数是否真实存在

# 或者一条命令跑完上面全部：
python scripts/audit/audit_all.py --quiet          # 汇总表，12 道闸全过才算过

# ③ 打包（同时生成 bundle）
python scripts/ops/make_submission_zip.py --student-id 2026001411 --name 俞锦越 --bundle

# ④ 生成邮件文本（附件名/大小/MD5 现算）
python scripts/ops/email_draft.py --write

# ⑤ 交付自检（17 项，含"解压包跑测试"与"克隆 bundle 跑测试"）
python scripts/ops/verify_submission.py
```

## 2. 每条的通过标准

| 步 | 应为 |
|:---:|:---|
| ① | 末行 `OK` |
| ② | `全部一致 ✅` / `通过：17 条事实…` / `不可追溯 0 个` |
| ③ | 打印条目数与 bundle 大小，无报错 |
| ④ | 生成 `dist/EMAIL_DRAFT.txt`，第一个附件行含 `MD5=` |
| ⑤ | 末行 `{"pass": true, "warnings": [], "failed": []}` |

> ⑤ 里有两个警告不算失败但要看：`工作区`（有未提交改动）、`提交包落后于最新提交`。
> 前者说明 ③ 之后又改了文件，后者说明 ③ 早于最后一次提交——两种情况都重跑 ③ 与 ④。

## 3. 发送

1. 打开 `dist/EMAIL_DRAFT.txt`，复制标题与正文；
2. 附件 1：`dist/Final-2026001411-俞锦越.zip`；附件 2（可选）：`dist/final-project.bundle`；
3. 收件人 `2024001102@ruc.edu.cn`，主题 `Final-2026001411-俞锦越`；
4. **发送后回看"已发送"里的附件大小**，与 ④ 打印的一致才算发出去了（防邮箱截断）。

## 4. 出问题时的处置

| 现象 | 多半是 | 处置 |
|:---:|:---|:---|
| ⑤ 报 `提交包可运行` ❌ | 打包漏文件（历史踩坑：`__init__.py` 被过滤） | 看 ⑤ 的说明列，重回 ③；必要时 `--no-zip-run` 先定位 |
| ② 某条报数字不一致 | 改了 md 但没重跑 `aggregate.py` | 跑 `python scripts/eval/aggregate.py --root results --out report` 后重跑 ② |
| ③ 打印 `package_dirs_missing_init` 非空 | `.gitignore` 误伤 `neurosurg/data/*.py` 之类 | 检查 `.gitignore` 的例外规则，别用 `data/` 这种宽规则 |
| ④ 说缺少文件 | 还没打包 | 先跑 ③ |

## 5. 2026-11-11 全链路实测（参考基线）

这一天按上面步骤跑通，记录如下（数字会随后续改动变化，仅作"长什么样"的样例）：

```
git status --porcelain           → 0 行（干净）      HEAD b1ee814
unittest                          → OK（54 个）
audit_report_tables               → 比对 73 格，全部一致 ✅
audit_cross_documents             → 通过：17 条事实
audit_slides_numbers              → 57 小数 + 6 百分比，不可追溯 0
verify_submission                 → {"pass": true, "warnings": [], "failed": []}
```

## 6. 与其它文档的分工

| 文档 | 管什么 |
|:---:|:---|
| `docs/submission_record.md`（本文） | 提交当天**动作顺序**与通过标准 |
| `docs/submission_email.md` | 邮件正文与"发送前 60 秒检查" |
| `docs/final_state.md` | 这一版**交付物构成**与局限 |
| `docs/final_snapshot.md` | 六道闸与元数据的**本版实测输出**（提交当天对照用） |
| `docs/reproduce.md` | 别人拿到包后**怎么复现**（含第 0 节 1 分钟验收） |
| `slides/REHEARSAL.md` | 上课当天的**设备与彩排**清单 |
