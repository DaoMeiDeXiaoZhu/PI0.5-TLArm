#!/usr/bin/env python3
"""Normalize the scalar language_instruction field in converted UMI HDF5 files.

The tool deliberately changes only ``language_instruction``.  It does not
touch the raw source, joint labels, EEF labels, images, or the legacy
``instruction`` path field.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import h5py


def as_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "item"):
        return as_text(value.item())
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--target", default="Fold the shorts")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="apply changes; default is dry-run")
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if not args.target.strip():
        raise ValueError("target must not be empty")
    if args.report.exists():
        raise FileExistsError(f"refusing to overwrite report: {args.report}")

    files = sorted(root.rglob("data.hdf5"))
    changed: list[dict[str, str]] = []
    missing: list[str] = []
    values: Counter[str] = Counter()
    for path in files:
        relative = str(path.relative_to(root))
        with h5py.File(path, "r+" if args.execute else "r") as h5:
            if "language_instruction" not in h5:
                missing.append(relative)
                continue
            old = as_text(h5["language_instruction"][()])
            values[old] += 1
            if old == args.target:
                continue
            changed.append({"file": relative, "old": old})
            if args.execute:
                h5["language_instruction"][()] = args.target

    report = {
        "dataset_root": str(root),
        "target_language_instruction": args.target,
        "dry_run": not args.execute,
        "files_scanned": len(files),
        "already_correct": values[args.target],
        "changed_files": len(changed),
        "missing_language_instruction": missing,
        "incorrect_value_counts_before": dict(sorted((key, value) for key, value in values.items() if key != args.target)),
        "changed": changed,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("files_scanned", "already_correct", "changed_files", "missing_language_instruction", "dry_run")}, ensure_ascii=False))
    print(f"report={args.report}")


if __name__ == "__main__":
    main()
