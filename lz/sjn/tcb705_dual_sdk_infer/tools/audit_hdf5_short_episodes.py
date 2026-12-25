#!/usr/bin/env python3
"""List short UMI HDF5 episodes as candidates for early-return video review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--include-dir",
        type=Path,
        action="append",
        required=True,
        help="relative session directory below dataset-root; repeat for every included session",
    )
    parser.add_argument("--shorter-than-frames", type=int, default=800)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    if args.shorter_than_frames < 1:
        raise ValueError("shorter-than-frames must be positive")
    if args.report.exists():
        raise FileExistsError(f"refusing to overwrite report: {args.report}")

    files: list[Path] = []
    for relative_dir in args.include_dir:
        directory = root / relative_dir
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        files.extend(sorted(directory.glob("episode*/data.hdf5")))

    candidates: list[dict[str, object]] = []
    counts: list[int] = []
    for path in files:
        with h5py.File(path, "r") as h5:
            if "joint" not in h5:
                raise KeyError(f"missing joint trajectory: {path}")
            frames = int(h5["joint"].shape[0])
        counts.append(frames)
        if frames < args.shorter_than_frames:
            candidates.append({"file": str(path.relative_to(root)), "frames": frames})
    candidates.sort(key=lambda item: (int(item["frames"]), str(item["file"])))
    report = {
        "dataset_root": str(root),
        "included_session_dirs": [str(value) for value in args.include_dir],
        "episodes_scanned": len(files),
        "shorter_than_frames": args.shorter_than_frames,
        "candidate_count": len(candidates),
        "frame_count": {
            "min": min(counts) if counts else None,
            "max": max(counts) if counts else None,
            "total": sum(counts),
        },
        "candidates": candidates,
        "interpretation": "candidate only: short duration is not proof of an early reset; review only these videos before deletion",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("episodes_scanned", "shorter_than_frames", "candidate_count", "frame_count")}, ensure_ascii=False))
    print(f"report={args.report}")
    for item in candidates:
        print(f"{item['frames']:4d}  {item['file']}")


if __name__ == "__main__":
    main()
