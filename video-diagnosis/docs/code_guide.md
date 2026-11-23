# 代码导读（改代码前先读这一页）

> 这份文档回答三个问题：**先读哪个文件**、**每个文件干什么**、**注释与校验是怎么保证不改坏逻辑的**。
> 项目总体说明见根目录 `README.md`，实验与数字见 `report/report.pdf` 与 `../项目详解/`。

## 1. 五分钟路线（按依赖顺序）

| # | 文件 | 一句话职责 | 读的时候找什么 |
|:---:|:---|:---|:---|
| 1 | `neurosurg/models/minisimvp.py` | 病人：4 帧 → 8 帧的纯卷积 U-Net | 7 个块的名字（处方按名定位）、`count_params`、`from_state_dict` |
| 2 | `neurosurg/schema.py` | 处方的"合同"：字段、类型、范围 | `OP_SPECS` 表、`validate_prescription` 的错误列表 |
| 3 | `neurosurg/ops/registry.py` | 作用域计算：这次手术到底改了谁 | `names_touched_by_op` 与 `rehab_names_for_op`（防作弊核心） |
| 4 | `neurosurg/ops/*.py` | 6 个原语的数学操作 | 恒等参数下的性质、越界检查 |
| 5 | `neurosurg/ops/surgery.py` | 执行器：逐条执行 + 容错 | `touched` / `rehab` 如何写进报告 |
| 6 | `neurosurg/diagnostics.py` | 体检：7 类信号 | 死通道用"整批最大激活"、有效秩的算法 |
| 7 | `neurosurg/doctor/*.py` | 医生：LLM / 规则 / 随机 | 提示词怎么拼、Schema 如何进提示词 |
| 8 | `scripts/run_surgery_loop.py` | 闭环：体检→开方→执行→康复→回滚 | `budget_steps` 的账本、回滚门控 |
| 9 | `neurosurg/train.py` | 训练与评测的基础设施 | bf16、噪声注入、按样本加权评测 |
| 10 | `scripts/eval/aggregate.py` | 数字来源：JSONL → 表格 | 臂名解析、均值/标准差口径 |

## 2. 目录职责一览

| 目录 | 职责 | 不该出现在这里的东西 |
|:---|:---|:---|
| `neurosurg/models/` | 模型定义 | 训练逻辑、数据加载 |
| `neurosurg/ops/` | 手术原语 + 作用域 + 执行器 | 训练、评测、LLM 调用 |
| `neurosurg/doctor/` | 三种医生（LLM/规则/随机） | 参数修改（医生只能"说"，不能"做"） |
| `neurosurg/eval/` | 指标（MSE/PSNR/SSIM，LPIPS 可选） | 数据加载 |
| `neurosurg/data/` | 两个域的数据生成器 | 训练 |
| `scripts/` | 命令行入口（训练/闭环/扫参/出图/打包/自检） | 可复用的库代码（要放 `neurosurg/`） |
| `tests/` | 54 个单元测试 | 需要 GPU 的测试（保持秒级） |

## 3. 注释约定

| 约定 | 做法 | 为什么 |
|:---|:---|:---|
| 语言 | 全部中文 | 课程与读者都是中文 |
| 模块 docstring | 说明"定位、硬约定、踩过的坑" | 新人第一眼就知道这个文件的边界 |
| 函数 docstring | 参数 / 返回 / **为什么这样实现** | 只写"做什么"等于没写 |
| 行内注释 | 只写在非显然处（设备、精度、顺序、边界） | 避免 `i += 1  # i 加一` 这种噪声 |
| 出处标注 | 实验数字一律注明来自哪个脚本/文件 | 便于审计与答辩 |

### 3.1 改注释也必须自证不改逻辑

给已有代码补注释时，最大的风险是"顺手改坏"。本项目用**语法树等价**来兜底：

```powershell
cd final-project
# 校验默认核心清单
python scripts/audit/check_comment_only_change.py

# 校验你刚改的文件（对比 git HEAD，去掉 docstring 后 AST 必须完全一致）
python scripts/audit/check_comment_only_change.py scripts/eval/aggregate.py tests/test_ops.py
```

判定标准：`一致 ✅` = 一行可执行代码都没变（注释与 docstring 不进 AST）。
这条纪律不是形式主义——本项目真的踩过一次：一次"只加注释"把诊断报告里的
`dead_ratio_strict` / `dead_ratio_eps` 合并成了一个字段，AST 比对当场报不一致，
已还原并写进报告 §6.6 的第三个自纠里。

### 3.2 看注释覆盖了多少

```powershell
python scripts/report/report_doc_coverage.py            # Markdown 表格
python scripts/report/report_doc_coverage.py --json     # 机器可读
python scripts/report/report_doc_coverage.py --min-ratio 0.99   # 只列未全覆盖的文件
```

口径：docstring 覆盖率 = 带 docstring 的 def/class ÷ 全部 def/class；
注释行占比 = 纯注释行 ÷ 非空行。

## 4. 常见改代码的四个位置

| 你想… | 改这里 | 别忘同步 |
|:---|:---|:---|
| 换模型结构 | `neurosurg/models/minisimvp.py` | `neurosurg/ops/registry.py` 的块名假设、诊断的 ReLU 键名 |
| 加一个手术原语 | `schema.OP_SPECS` → `ops/<新>.py` → `surgery.py` 分派 → `registry.names_touched_by_op` | 单测 + `ops_summary_for_prompt`（提示词自动跟随） |
| 换医生/改提示词 | `neurosurg/doctor/*` | 提示词版本号（v1/v2）与报告里的消融名（A5） |
| 加一个实验臂 | `scripts/run_surgery_loop.py` 的 doctor 分支 + `run_all_arms.py` 的臂清单 | 预算口径、日志字段、`aggregate.py` 的臂名解析 |

## 5. 快速验证

```powershell
python -m unittest discover -s tests -t .   # 54 个测试，应全绿
python scripts/smoke_e2e.py                 # 端到端冒烟，输出 {"smoke": "PASS"}
python scripts/ops/verify_submission.py         # 提交前 17 项自检
```

三者都不需要 GPU 也能跑（会自动退到 CPU，速度慢一些）。

## 6. 交付期踩过的两个坑（都是"仓库正常、成品坏掉"）

**坑 1：`.gitignore` 的 `data/` 把 `neurosurg/data/` 也忽略了。**
那三个文件是**源代码**（数据生成器），不是数据。因为提交 zip 是从工作区打包的，
本地一切正常、验证脚本全绿，但仓库里其实没有 `sprite_drama.py` —— 别人克隆后
`gen_sprite_data.py` 直接 ImportError。修法是给 `.gitignore` 加例外：

```gitignore
data/
!neurosurg/data/
!neurosurg/data/*.py
```

**坑 2：打包脚本用 `_` 前缀排临时图，把 `__init__.py` 一起排掉了。**
`neurosurg/ops/__init__.py` 负责导出 `apply_prescription`，缺了它，解压后的提交包
`from neurosurg.ops import apply_prescription` 直接失败。这个洞躲过了所有自检，
因为**自检验的是仓库，不是成品包**。修法两条：

- 过滤条件改成"单下划线才排、双下划线保留"；
- 自检新增一项 `package_dirs_missing_init`：打开成品 zip，检查 `neurosurg/` 下
  每个包目录是否都有 `__init__.py`。

验收方式也改了：现在会把 zip 解压到临时目录，在**解压副本**里跑导入、54 个单测与冒烟。
只有这三样都过，才算"提交包可用"。
