#!/usr/bin/env python3
"""Safely delete only sync-rejected converted episode directories."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--sync-report", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="actually delete after validation; otherwise dry run")
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    report = json.loads(args.sync_report.read_text(encoding="utf-8"))
    entries = report.get("exclude_gt_threshold", [])
    targets: list[Path] = []
    for entry in entries:
        relative = Path(str(entry["episode"]))
        target = (root / relative).resolve()
        if target == root or root not in target.parents:
            raise RuntimeError(f"refusing path outside dataset root: {relative}")
        if not (target / "data.hdf5").is_file():
            raise FileNotFoundError(f"expected converted episode data.hdf5: {target}")
        targets.append(target)
    if len(targets) != len(set(targets)):
        raise RuntimeError("duplicate episode paths in sync report")
    print(json.dumps({"dataset_root": str(root), "targets": len(targets), "execute": args.execute}, indent=2))
    for target in targets:
        print(target)
    if not args.execute:
        return 0
    for target in targets:
        shutil.rmtree(target)
    print(f"deleted_episode_directories={len(targets)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
