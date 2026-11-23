"""打包提交 zip：只收交付需要的文件，排除数据/权重/密钥/缓存，并对成品做一遍自检。

这个脚本干什么
--------------
按白名单目录收集文件 → 打成 `dist/Final-<学号>-<姓名>.zip` → 重新打开 zip 做三条自检：
条目路径不含反斜杠、不含 `.env*` 密钥、不含 `.pt`/`.npz` 权重与数据；
自检不过就以非零码退出。加 `--bundle` 时再额外产出一个 git bundle（含完整历史）。

收录口径（白名单，不是黑名单）
------------------------------
- 收：`neurosurg/`、`scripts/`、`configs/`、`tests/`、`docs/`、`report/`、`slides/`、
  `demo/`、`results/` 九个目录，加根目录的 `README.md`、`requirements.txt`、
  `.gitignore`、`LICENSE`；
- 排：后缀 `.pyc/.pt/.npz/.log/.err`；目录名 `__pycache__`/`.pytest_cache`/`out`
  （唯一例外：`demo/drama/out/` 里的短剧成片要收）；文件名以 `.env` 或 `_` 开头的。

输入
----
- `--student-id` / `--name`：只影响 zip 文件名（默认是"学号""姓名"两个占位符）；
- `--bundle`：额外生成 `dist/final-project.bundle`。

输出
----
- `dist/Final-<学号>-<姓名>.zip`（必要时 `dist/final-project.bundle`）；
- stdout 一份 JSON：`entries` / `size_mb` / `backslash_paths` / `secret_files` /
  `weight_files` / `top_level` /（bundle 时）`bundle`；
- 退出码：0 = 自检通过，1 = 检出反斜杠路径 / 密钥 / 权重。

什么时候用
----------
交付前打包（`fill_identity.py` 在重出 PDF 之后会自动调它）。
中途自测也可以跑（默认文件名带占位符，一眼能看出"还没填身份"）。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"

# 收录白名单（相对仓库根）
# WHY 用白名单而不是"排除 data/ 与 checkpoints/"的黑名单：仓库里新增目录是常态，
# 黑名单每次都靠人记得加一条，漏一次就是几百 MB 的 npz 进了提交包；
# 白名单的默认行为是"新目录不收"，代价只是新增交付内容时要显式加进来——这个方向上的错误是安全的。
INCLUDE_DIRS = ["neurosurg", "scripts", "configs", "tests", "docs", "report", "slides",
                "demo", "results"]
INCLUDE_FILES = ["README.md", "requirements.txt", ".gitignore", "LICENSE"]
# WHY 后缀用 set 且判 .lower()：Windows 上 `.PT` 与 `.pt` 是同一类文件，
# 不比小写就会漏判，权重直接混进包里（而且事后极难撤回）。
EXCLUDE_SUFFIX = {".pyc", ".pt", ".npz", ".log", ".err"}
EXCLUDE_DIR_NAMES = {"__pycache__", ".pytest_cache", "out"}
# demo 里的成片要收，放在 out/ 子目录，单独放行
# WHY 单独列出这个路径：它同时命中两条排除规则（目录名 out、位于 demo 下），
# 是整张过滤表里唯一的例外，单独写出来是为了让"为什么 demo 的产物能进包"有据可查。
# 注意：这份声明目前只起说明作用，真正放行的判断是下面 iter_files 里那行硬编码的
# "demo/drama/out" 前缀；改路径时两处必须一起改，否则会以为还收着成片、其实已经排掉了。
DEMO_ASSETS = ["demo/drama/out"]


def iter_files() -> list[Path]:
    """按白名单与排除规则收集要打进 zip 的文件。

    Returns:
        去重并排好序的绝对路径列表。
    """
    files: list[Path] = []
    for name in INCLUDE_FILES:
        p = ROOT / name
        # WHY 先判断存在再加：requirements.txt / LICENSE 这类文件在不同机器上未必都在，
        # 缺失时应该安静跳过，而不是让整个打包失败。
        if p.exists():
            files.append(p)
    for d in INCLUDE_DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT)
            # WHY 还留着 data/checkpoints 的判断（它们本来就不在白名单里）：
            # 这是防御性的第二道闸。哪天有人为了别的目的把 data 加进白名单，
            # 这里仍然能拦住几百 MB 的 npz 与权重。
            if rel.parts[0] == "data" or rel.parts[0] == "checkpoints":
                continue
            # WHY 用集合交集而不是只查父目录名：要连 `neurosurg/ops/__pycache__/x.pyc`
            # 这种嵌在深层的缓存目录一起排掉，只看第一层会漏。
            # WHY 例外只给 demo/drama/out：短剧成片是交付物，其余任何 out/ 都是中间产物。
            if set(rel.parts) & EXCLUDE_DIR_NAMES and not str(rel).startswith("demo/drama/out"):
                continue
            if p.suffix.lower() in EXCLUDE_SUFFIX:
                continue
            # WHY 按文件名前缀排：`.env*` 是密钥（一旦进包就等于泄露，无法撤回）；
            # `_` 开头的是绘图脚本的临时中间图（_xxx.png），只对作者有意义。
            #
            # 注意这里**必须是"单下划线"**：早期写成 `p.name.startswith("_")`，
            # 把 `__init__.py` 一起排掉了 —— 包目录的导出（如 neurosurg/ops/__init__.py
            # 里的 apply_prescription）随之丢失，解压后 import 直接失败。
            # 这个洞曾经躲过全部自检，因为自检解压的是仓库而不是提交包。
            if p.name.startswith(".env"):
                continue
            if p.name.startswith("_") and not p.name.startswith("__"):
                continue
            files.append(p)
    # WHY set 去重：同一个文件有可能同时从 INCLUDE_FILES 与某个白名单目录被收进来，
    # 重复条目会让 zip 里出现同名两份文件（解压时后者覆盖前者）。
    # WHY sorted：条目顺序稳定，两次打包可以逐条 diff，确认"只多了新图"。
    return sorted(set(files))


def main() -> None:
    """收集文件 → 写 zip → 重开自检 → （可选）git bundle → 打印 JSON 并按自检结果退出。"""
    ap = argparse.ArgumentParser(description="打包提交 zip")
    # WHY 默认值就是占位符"学号""姓名"：允许在没定稿时先打一个自测包，
    # 同时让文件名本身提醒"还没填身份"，比默认成空串安全。
    ap.add_argument("--student-id", default="学号")
    ap.add_argument("--name", default="姓名")
    ap.add_argument("--bundle", action="store_true", help="同时生成 git bundle")
    args = ap.parse_args()
    DIST.mkdir(exist_ok=True)

    files = iter_files()
    zip_path = DIST / f"Final-{args.student_id}-{args.name}.zip"
    # WHY ZIP_DEFLATED：包内主体是文本（md/py/json/csv），压缩率很高；
    # 体积大的权重与 npz 已经在过滤阶段被排掉，所以这里的压缩成本很低。
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            # WHY arcname 手动换成正斜杠：ZIP 规范要求用 `/` 作分隔符。
            # 直接把 Windows 的相对路径写进去，在 Linux/macOS 上解压会得到一批
            # 名叫 `a\b.cpp` 的平铺文件（目录结构没了）——提交包会在老师机器上解压，不能赌平台。
            zf.write(p, arcname=str(p.relative_to(ROOT)).replace("\\", "/"))

    # 自检：条目路径必须是正斜杠、不含密钥/权重
    # WHY 重新打开成品 zip 来检查，而不是检查上面的 files 列表：
    # 要验的是"最终这个包"里到底有什么。打包动作本身（arcname 换算、过滤条件）才是出错的地方，
    # 只验输入列表等于自己给自己作证。
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
    bad_slash = [n for n in names if "\\" in n]
    secrets = [n for n in names if Path(n).name.startswith(".env")]
    heavy = [n for n in names if n.endswith((".pt", ".npz"))]

    # WHY 新增"包完整性"自检：只验输入列表或仓库工作区是不够的，
    # 真正的交付物是这个 zip。历史 bug 就是"所有 __init__.py 被前缀规则排掉"，
    # 仓库里一切正常、解压后 import 全崩。这里直接检查成品包里的包目录。
    # 只对真正的包（neurosurg/ 及其子目录）要求 __init__.py：
    # scripts/ 是独立入口脚本目录，不需要也不应该有 __init__.py。
    pkg_dirs = set()
    for n in names:
        if n.endswith(".py") and n.startswith("neurosurg/"):
            parts = n.split("/")[:-1]
            if parts:
                pkg_dirs.add("/".join(parts))
    missing_init = sorted(d for d in pkg_dirs
                          if not any(n == f"{d}/__init__.py" for n in names))
    total_mb = round(zip_path.stat().st_size / 2**20, 2)

    out = {"zip": str(zip_path), "entries": len(names), "size_mb": total_mb,
           "backslash_paths": len(bad_slash), "secret_files": secrets,
           "weight_files": len(heavy), "package_dirs_missing_init": missing_init,
           # WHY 打印顶层目录：这是对"这份包里到底收了什么"最快的目视核对——
           # 一旦出现 data 或 checkpoints，说明白名单被改坏了。
           "top_level": sorted({n.split("/")[0] for n in names})}
    if args.bundle:
        # WHY 额外产 git bundle：zip 只是文件快照，没有历史。
        # bundle 是单文件 git 仓库，在任意机器的空仓库里 `git pull` 就能还原完整提交历史
        # （逐轮实验记录就是靠这个可追溯的）。
        bundle = DIST / "final-project.bundle"
        # WHY check=True：bundle 生成失败必须当场抛异常。静默继续会交付一个
        # "JSON 里没有 bundle 字段"的包，而人往往只看 zip 存的成没成。
        subprocess.run(["git", "bundle", "create", str(bundle), "--all"],
                       cwd=str(ROOT), check=True)
        out["bundle"] = str(bundle)
        out["bundle_mb"] = round(bundle.stat().st_size / 2**20, 2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    # WHY 用非零退出码表达"包不干净"：这个脚本几秒就能产出一个 zip，
    # "看起来成功"的代价太低；而密钥/权重一旦发出去收不回来。
    # 让机器去判定，调用方（fill_identity.py、CI）就能据此直接失败。
    raise SystemExit(1 if (bad_slash or secrets or heavy or missing_init) else 0)


if __name__ == "__main__":
    main()
