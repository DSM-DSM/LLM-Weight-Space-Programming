#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本机 V1 最小版产物的 MD5 清单与核验（仅用于传输/落盘完整性，不作质量判据）。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

SKIP = {"md5_manifest.csv", "md5_verification.json"}


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(root: Path) -> dict:
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.name in SKIP:
            continue
        if path.name == "run_v1.log":       # 日志随每次运行变化，不纳入清单
            continue
        rows.append({"path": path.relative_to(root).as_posix(),
                     "size": path.stat().st_size, "md5": md5(path)})
    out = root / "md5_manifest.csv"
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "size", "md5"])
        writer.writeheader()
        writer.writerows(rows)
    result = {"status": "manifest_written", "files": len(rows),
              "bytes": sum(int(row["size"]) for row in rows), "manifest": str(out)}
    (root / "md5_verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def verify(root: Path) -> dict:
    with (root / "md5_manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows, "空清单"
    for row in rows:
        path = root / row["path"]
        assert path.is_file(), row["path"]
        assert path.stat().st_size == int(row["size"]), row["path"]
        assert md5(path) == row["md5"], row["path"]
    result = {"status": "all_md5_matched", "files": len(rows),
              "bytes": sum(int(row["size"]) for row in rows)}
    (root / "md5_verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    result = verify(root) if args.verify else write_manifest(root)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
