# 提交邮件草稿（2026-12-15 17:00 前）

- 收件人：`2024001102@ruc.edu.cn`
- 主题：`Final-2026001411-俞锦越`
- 附件 1：`dist/Final-2026001411-俞锦越.zip`
- 附件 2（可选）：`dist/final-project.bundle`（含完整提交历史）
- 附件大小、条目数、MD5 一律由脚本现算：`python scripts/ops/email_draft.py`
  （重打包后手写的数字必然过期，所以文档里不写死）

> 数字口径：以下每个数都能在 `report/report.pdf` 里找到；`scripts/audit/audit_slides_numbers.py`
> 与 `scripts/ops/verify_submission.py` 会自动核对"讲稿/邮件里的数是否与报告一致"。

---

老师好，

附件是《数据科学中的计算机技能Ⅰ》期末大作业。学号 2026001411，姓名 俞锦越，独立完成（老师已在 11-10 允许一人一组）。

**题目**：LLM 神经外科手术——大模型驱动的受限参数编辑，何时胜过全量微调？

**一句话结论**：把模型编辑做成"体检 → 开方 → 校验 → 手术 → 康复 → 门控"的闭环后，
样本充足时全量微调始终最优（0.009096，零样本 0.016967）；
但当"微调样本极少且步数很多"时全量微调会崩——干净数据 n=16、1200 步时，
源域 SSIM 从 0.7545 掉到 0.0695（先验被覆盖），受限编辑仍保 0.7038。
噪声会让失败区变宽（σ=0.10 时全量微调已 0.021714，比零样本还差），但**噪声不是必要条件**；
大模型强噪声场景（H3：σ=0.40、base 96、64 样本、1200 步）里，
全量微调 0.032163、**随机处方（B3）0.015857**（低 50.7%；LLM 处方本身是 0.016190，并不比随机处方好——这与第四条结论一致）。

需要如实说明的一点：**LLM 本身没有带来优势**。主实验里 LLM 处方 0.015259 不如随机处方
0.012788；真正起作用的是"改动范围受限 + 康复范围投影"；回滚门控在本轮消融里反而略差（去掉它 0.013803 < 完整版 0.015259），说明其取优判据需改，我们只把它当安全网。
这条写进了报告的第四条结论，没有藏起来。

**包里有什么**：
- `report/report.pdf`：报告正文（8 页）
- `slides/slides.pdf`：课堂展示 slides（23 页）；`slides/notes.md` 为 15 分钟讲稿，
  `slides/REHEARSAL.md` 为彩排与设备检查清单
- `neurosurg/`、`scripts/`、`configs/`、`tests/`：全部自研代码，54 个单元测试；
  核心模块与脚本均有详细中文注释（docstring 覆盖率 100%，`docs/code_guide.md` 是代码导读）
- `results/`：主实验、5 组消融、预注册场景网格、二维阈值扫描的逐轮原始记录（JSONL/CSV）
- `demo/drama/final/`：短剧成片（参考版 / 术前 / 术后）
- `README.md`、`docs/reproduce.md`：一键复现说明（环境、命令、耗时、产物位置）

**复现**：`python -m unittest discover -s tests -t .`（54 个测试全绿）
→ `python scripts/smoke_e2e.py`（端到端冒烟，打印 `{"smoke": "PASS"}`）
→ `python scripts/train/reproduce.py --stage all --seeds 0 1 2`。
数据与权重未打包（体积与可复现性考虑），脚本可重新生成；DeepSeek API key 不入包，
缺 key 时对应实验臂自动跳过，其余臂照常运行。
交付前自检：`python scripts/ops/verify_submission.py`（17 项，含"解压提交包在副本里跑测试"）。

顺祝课程顺利，谢谢老师一学期的指导。

俞锦越
2026001411

---

## 发送前 60 秒检查（照做，别凭印象）

| 步 | 动作 | 通过标准 |
|:---:|:---|:---|
| 1 | `python scripts/ops/verify_submission.py` | 末行 `{"pass": true, "warnings": [], "failed": []}` |
| 2 | `python scripts/ops/make_submission_zip.py --student-id 2026001411 --name 俞锦越 --bundle` | 打印条目数与 bundle 大小 |
| 3 | `python scripts/ops/email_draft.py --write` | 生成 `dist/EMAIL_DRAFT.txt`，附件名/大小/MD5 与实际一致 |
| 3b | `python scripts/audit/audit_cross_documents.py` | 末行「通过：17 条事实（含遗忘/网格）…」 |
| 4 | 打开 `dist/Final-2026001411-俞锦越.zip`，确认解压后第一层是 `neurosurg/`、`report/`、`tests/` | 没有多套一层目录 |
| 5 | 检查邮件主题与收件人 | 主题 `Final-2026001411-俞锦越`；收件人 `2024001102@ruc.edu.cn` |
| 6 | 发送后回看"已发送"里的附件大小 | 与第 3 步打印的一致（防止附件被邮箱截断） |

> 若时间紧：第 1、3 步不可省（它们覆盖了"包能跑"与"附件信息真实"两件事）。
