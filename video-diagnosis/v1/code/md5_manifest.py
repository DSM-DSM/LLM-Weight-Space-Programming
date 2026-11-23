#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成或核验双端 MD5 清单；MD5 在此仅用于传输完整性校验。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    manifest = root / "md5_manifest.csv"
    if not args.verify:
        rows = []
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.name in ("md5_manifest.csv", "md5_verification.json"):
                continue
            rows.append({"path": path.relative_to(root).as_posix(), "size": path.stat().st_size,
                         "md5": md5(path)})
        with manifest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["path", "size", "md5"])
            writer.writeheader()
            writer.writerows(rows)
        print("MD5_MANIFEST_WRITTEN files=%d bytes=%d" %
              (len(rows), sum(int(row["size"]) for row in rows)), flush=True)
        return

    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows, "空 MD5 清单"
    checked = []
    for row in rows:
        path = root / row["path"]
        assert path.is_file(), row["path"]
        actual_size = path.stat().st_size
        actual_md5 = md5(path)
        assert actual_size == int(row["size"]), (row["path"], row["size"], actual_size)
        assert actual_md5 == row["md5"], (row["path"], row["md5"], actual_md5)
        checked.append(row["path"])
    result = {"status": "all_md5_matched", "files": len(checked),
              "bytes": sum(int(row["size"]) for row in rows), "manifest": str(manifest)}
    (root / "md5_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    print("MD5_VERIFY_OK " + json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
