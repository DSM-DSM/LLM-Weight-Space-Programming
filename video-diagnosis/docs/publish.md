# 发布到代码托管平台

课程要求"公开的 GitHub 仓库"。本机当前**无法直连 github.com**（HTTPS 返回 000，SSH 被 198.18.1.250 重置），
但 `gitee.com` 可达；`dist/final-project.bundle` 可以在任意能联网的机器上还原并推送。

> 当前分支名是 `my-homework`（不是 `main`）。下面的命令都用 `HEAD`，不管分支叫什么都不会推错；
> 若想统一成 `main`，先执行 `git branch -m main`。

## 方案 A：GitHub（在能访问 GitHub 的机器上执行）

```bash
# 1) 从 bundle 还原完整历史（含所有提交）
git clone final-project.bundle final-project && cd final-project

# 2) 在 GitHub 网页新建空仓库（不要初始化 README），然后
git remote set-url origin git@github.com:<你的用户名>/<仓库名>.git
git push -u origin HEAD
```

若走 HTTPS：`git remote set-url origin https://github.com/<用户名>/<仓库名>.git`，
再用 Personal Access Token 作为密码推送（token 权限勾 `repo`）。

## 方案 B：Gitee（本机可达）

```bash
cd final-project
git remote add gitee https://gitee.com/<你的用户名>/<仓库名>.git
git push -u gitee HEAD
```

Gitee 的"公开"仓库同样满足课程展示需求；如老师坚持 GitHub，再用方案 A 补推一份。

## 推送前的四条自检

1. `python scripts/ops/verify_submission.py` —— 应输出 `"pass": true`（17 项，含解压提交包验证）。
2. `git ls-files | findstr /i "env"` —— 不应出现 `.env.local`。
3. `git ls-files | findstr /i "\.pt$\|\.npz$"` —— 不应出现权重与数据。
4. `git ls-files neurosurg/data` —— **应当**出现三个 `.py`（数据生成器是源码；
   `.gitignore` 里 `data/` 规则的例外就是为它们加的，漏了会让别人克隆后 ImportError）。

## 仓库里应出现的文件

- 代码：`neurosurg/`（含 `data/` 三个生成器）、`scripts/`、`configs/`、`tests/`
- 材料：`report/report.pdf`、`slides/slides.pdf`、`slides/notes.md`、`slides/REHEARSAL.md`
- 记录：`results/**.jsonl`、`report/summary.md`、`results/regimes/summary.md`
- 演示：`demo/drama/final/*.mp4`、`demo/drama/final/*_sheet.png`
  （`demo/drama/out/` 是生成目录，已在 `.gitignore` 中，不入库）
- 文档：`README.md`、`docs/reproduce.md`、`docs/code_guide.md`、`docs/publish.md`

## 仓库体积预期

约 677 个跟踪文件。若某次不小心把 `checkpoints/` 或 `*.npz` 提交进去，仓库会瞬间涨到几百 MB
且**推不上去**——推送前跑一遍上面四条自检即可拦住。
