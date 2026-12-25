#!/usr/bin/env python3
"""Build global-index ranges for source-episode opening loss emphasis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--opening-frames", type=int, default=120)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = args.dataset_root.expanduser().resolve()
    if args.opening_frames < 1:
        raise ValueError("--opening-frames must be positive")
    output = args.output or root / "meta/opening_phase_weight_ranges.json"
    output = output.expanduser().resolve()

    provenance = read_jsonl(root / "meta/conversion_provenance.jsonl")
    train_sources = set(json.loads((root / "meta/train_raw_episode_ids.json").read_text(encoding="utf-8")))
    val_outputs = set(json.loads((root / "meta/val_output_episode_ids.json").read_text(encoding="utf-8")))
    episode_files = sorted((root / "meta/episodes").rglob("*.parquet"))
    episode_rows = {
        int(row["episode_index"]): row
        for path in episode_files
        for row in pq.read_table(path, columns=["episode_index", "dataset_from_index", "dataset_to_index"]).to_pylist()
    }

    records_by_source: dict[str, list[dict]] = {}
    for record in provenance:
        records_by_source.setdefault(str(record["source_hdf5"]), []).append(record)

    ranges: list[list[int]] = []
    selected_outputs: list[int] = []
    missing_initial_segment: list[str] = []
    for source in sorted(train_sources):
        records = records_by_source[source]
        first_start = min(int(record["source_start_transition"]) for record in records)
        candidates = [
            record
            for record in records
            if int(record["source_start_transition"]) == first_start and record.get("saved") is True
        ]
        if len(candidates) != 1:
            missing_initial_segment.append(source)
            continue
        output_episode = int(candidates[0]["output_episode"])
        if output_episode in val_outputs:
            raise RuntimeError(f"validation episode leaked into opening ranges: {output_episode}")
        row = episode_rows[output_episode]
        start = int(row["dataset_from_index"])
        stop = min(start + args.opening_frames, int(row["dataset_to_index"]))
        ranges.append([start, stop])
        selected_outputs.append(output_episode)

    if not ranges:
        raise RuntimeError("no training opening ranges were selected")
    if any(ranges[index][0] < ranges[index - 1][1] for index in range(1, len(ranges))):
        raise RuntimeError("opening ranges overlap or are not globally ordered")

    payload = {
        "version": 1,
        "dataset_root": str(root),
        "selection": "first saved segment only for each training source",
        "opening_frames_per_source": args.opening_frames,
        "train_sources": len(train_sources),
        "selected_sources": len(ranges),
        "missing_initial_segment_sources": missing_initial_segment,
        "selected_output_episodes": selected_outputs,
        "boosted_frames": sum(stop - start for start, stop in ranges),
        "ranges": ranges,
    }
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key not in {"ranges", "selected_output_episodes"}}, indent=2))
    print(f"Report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
