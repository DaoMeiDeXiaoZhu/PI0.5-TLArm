#!/usr/bin/env python3
"""Create a deterministic source-grouped train/validation split for clean_v1."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_SEED = "tcb705-dual-fold-clean-v1-20260718"


def stable_key(seed: str, value: str) -> str:
    return hashlib.sha256(f"{seed}\0{value}".encode()).hexdigest()


def date_group(source: str) -> str:
    return Path(source).parent.parent.name


def apportioned_quotas(groups: dict[str, list[str]], total: int) -> dict[str, int]:
    count = sum(len(values) for values in groups.values())
    if total <= 0 or total >= count:
        raise ValueError(f"validation count must be in [1, {count - 1}], got {total}")
    exact = {key: total * len(values) / count for key, values in groups.items()}
    quotas = {key: int(value) for key, value in exact.items()}
    for key in sorted(groups, key=lambda item: (-(exact[item] - quotas[item]), item)):
        if sum(quotas.values()) == total:
            break
        quotas[key] += 1
    return quotas


def read_provenance(path: Path) -> list[dict[str, Any]]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--val-source-count", type=int, default=40)
    parser.add_argument("--min-limit-val-sources", type=int, default=8)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = args.dataset_root.expanduser().resolve()
    provenance_path = root / "meta/conversion_provenance.jsonl"
    limit_path = args.audit_dir.expanduser().resolve() / "joint_limit_runs.csv"
    if not provenance_path.is_file():
        raise FileNotFoundError(provenance_path)
    if not limit_path.is_file():
        raise FileNotFoundError(limit_path)

    records = read_provenance(provenance_path)
    outputs_by_source: dict[str, list[int]] = defaultdict(list)
    for record in records:
        if record.get("saved"):
            outputs_by_source[str(record["source_hdf5"])].append(int(record["output_episode"]))
    sources = sorted(outputs_by_source)
    groups: dict[str, list[str]] = defaultdict(list)
    for source in sources:
        groups[date_group(source)].append(source)
    quotas = apportioned_quotas(groups, args.val_source_count)

    with limit_path.open(newline="", encoding="utf-8") as handle:
        limit_sources = {
            str(Path(row["raw_hdf5"]).resolve())
            for row in csv.DictReader(handle)
            if str(Path(row["raw_hdf5"]).resolve()) in outputs_by_source
        }
    if len(limit_sources) < args.min_limit_val_sources:
        raise RuntimeError(
            f"only {len(limit_sources)} retained limit sources, need {args.min_limit_val_sources}"
        )

    selected: set[str] = set()
    limit_target = args.min_limit_val_sources
    # Reserve one limit-reaching source per date when available, then fill globally.
    for group in sorted(groups):
        candidates = sorted(
            (source for source in groups[group] if source in limit_sources),
            key=lambda source: stable_key(args.seed + ":limit", source),
        )
        if candidates and quotas[group] > 0 and len(selected) < limit_target:
            selected.add(candidates[0])
    for source in sorted(limit_sources, key=lambda item: stable_key(args.seed + ":limit", item)):
        group = date_group(source)
        selected_in_group = sum(date_group(item) == group for item in selected)
        if len(selected) >= limit_target:
            break
        if source not in selected and selected_in_group < quotas[group]:
            selected.add(source)
    if len(selected & limit_sources) < limit_target:
        raise RuntimeError("could not satisfy the limit-source validation quota")

    for group, group_sources in sorted(groups.items()):
        needed = quotas[group] - sum(date_group(item) == group for item in selected)
        candidates = sorted(
            (source for source in group_sources if source not in selected),
            key=lambda source: stable_key(args.seed + ":all", source),
        )
        selected.update(candidates[:needed])

    val_sources = sorted(selected)
    train_sources = sorted(set(sources) - selected)
    if len(val_sources) != args.val_source_count:
        raise RuntimeError(f"selected {len(val_sources)} validation sources, expected {args.val_source_count}")
    train_outputs = sorted(index for source in train_sources for index in outputs_by_source[source])
    val_outputs = sorted(index for source in val_sources for index in outputs_by_source[source])

    meta = root / "meta"
    artifacts = {
        "train_raw_episode_ids.json": train_sources,
        "val_raw_episode_ids.json": val_sources,
        "train_output_episode_ids.json": train_outputs,
        "val_output_episode_ids.json": val_outputs,
    }
    for filename, values in artifacts.items():
        (meta / filename).write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "seed": args.seed,
        "grouping_key": "source_hdf5",
        "total_raw_sources": len(sources),
        "train_raw_sources": len(train_sources),
        "val_raw_sources": len(val_sources),
        "train_output_episodes": len(train_outputs),
        "val_output_episodes": len(val_outputs),
        "limit_raw_sources_total": len(limit_sources),
        "limit_raw_sources_in_val": len(selected & limit_sources),
        "date_source_counts": {group: len(values) for group, values in sorted(groups.items())},
        "date_val_quotas": dict(sorted(quotas.items())),
        "date_val_actual": {
            group: sum(date_group(source) == group for source in val_sources) for group in sorted(groups)
        },
        "files": sorted(artifacts),
    }
    (meta / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
