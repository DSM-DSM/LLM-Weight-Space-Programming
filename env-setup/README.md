# env-setup — 三套可复现的运行环境（已脱敏）

**一句话问题**：`video-diagnosis`（原 final-project）这套代码在三台机器上到底怎么装起来的、版本矩阵与实测结论是什么，换一台机器能不能照单重放。

> 本目录是源目录 `环境配置\` 的**清洗后子集**：只收三份 `*pip-freeze.txt`、三份 `*环境说明.md`、`scripts\` 下四个 ps1 + 一个 py 工具。源目录里的 `logs\`（15 个日志）与 `_raw\`（26 个原始材料）按口径**整目录不入库**；源目录本身未改动。

## 目录

三份 freeze 与三份环境说明**按机器各成一个子目录**（`llm-surgery/`、`new5090/`、`ruc5090/`），
装环境用的脚本留在 `scripts/`——读的人先认机器、再认文件，不必在同一个平铺目录里按文件名前缀猜归属。

|:---|:---|
| 路径 | 内容 |
|:---|:---|
| `llm-surgery/llm-surgery-pip-freeze.txt` | Windows 本机 conda 环境 `llm-surgery` 的 pip freeze 全量 |
| `new5090/new5090-pip-freeze.txt` | new-5090 服务器同环境的 pip freeze |
| `ruc5090/ruc5090-pip-freeze.txt` | RUC 超算 `gpu-5090` 分区同环境的 pip freeze |
| `llm-surgery/llm-surgery-环境说明.md` | 本机（Windows + RTX 5090 Laptop，sm_120）建环境全过程与实测结论 |
| `new5090/new5090-环境说明.md` | new-5090（单卡 RTX 5090，32,607 MiB，驱动 580.82.09）实测事实 |
| `ruc5090/ruc5090-环境说明.md` | RUC `gpu-5090`（SLURM 22.05.8，登录节点无 GPU）实测事实 |
| `scripts/01-install.ps1` | 装环境（Windows 侧） |
| `scripts/01b-fix-pipcheck.ps1` | `pip check` 失败后的修复 |
| `scripts/02-verify.ps1` | 版本矩阵与 GPU 前反向自检 |
| `scripts/03-acceptance.ps1` | 验收（跑项目自带 54 个测试 + `pip check`） |
| `scripts/probe_env.py` | 探针：解释器 / torch / CUDA / GPU 名称与 capability |

## 三台机器的事实（`*环境说明.md` 原文）

|:---|:---:|:---:|:---:|:---:|
| 机器 | Python | torch / torchvision | GPU | 实测结论 |
|:---|:---:|:---:|:---:|:---|
| 本机 Windows | 3.13.18 | 2.14.1+cu130 / 0.29.1+cu130 | RTX 5090 Laptop，sm_120 | `torch.cuda.is_available()=True`，真前反向成功，`54 passed`，`pip check` 无冲突 |
| new-5090 | 见 `new5090-pip-freeze.txt` | 同上（cu130） | RTX 5090，32,607 MiB | 驱动 580.82.09，算力 (12,0) |
| RUC gpu-5090 | 见 `ruc5090-pip-freeze.txt` | 同上（cu130） | 登录节点无 GPU，须过 SLURM | SLURM 22.05.8，`--account` 与 `--comment` 缺一即报错 |

## 入口命令

```powershell
# Windows 本机（PowerShell 5.1 可用）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\01-install.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\02-verify.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\03-acceptance.ps1

# 探针
python scripts\probe_env.py

# 从 pip freeze 重建（等价于装环境后核对）
pip install -r llm-surgery/llm-surgery-pip-freeze.txt
```

## 脱敏说明（本目录是唯一被清洗的目录）

按迁移口径，本目录在**仓库副本**中把下列内容替换为占位符，源目录 `环境配置\` 未改动：

|:---|:---:|:---|
| 类别 | 命中 | 替换为 |
|:---|:---:|:---|
| 内网 IP（10.x / 192.168.x / 172.16–31.x） | 见 `_migration/sanitize_report.txt` | `<内网IP>` |
| 内网域名（堡垒机域名） | 0（子集内无） | `<内网域名>` |
| 用户名 / 学号（`<用户名>`、`<用户名>`、`<用户名>`） | 见报告 | `<用户名>` |
| SSH 非标准端口（`-p <端口>` 等） | 见报告 | `<端口>` |
| token / 密钥（`sk-*`、`hf_*`、`gh*_*`） | 0（子集内无） | `<TOKEN>` |

清洗后逐文件替换次数、残留扫描结果在 `_migration/sanitize_report.txt`，其中「残留扫描」必须为 0。

## 已知限制

- 子集外仍有两类文件保留在源目录：`logs\`（安装全过程日志，含主机名与账号痕迹）与 `_raw\`（远端 nohup 输出、ssh 脚本）。它们**不入库**；如果后续要公开日志，应另开一单做全量脱敏。
- `*pip-freeze.txt` 是**全量 freeze**，包含与本项目无关的包；按「原始全量」口径保留，未裁剪。
