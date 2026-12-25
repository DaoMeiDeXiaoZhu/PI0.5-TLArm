#!/usr/bin/env python
"""Set / change the outcome of recorded RL episodes (success | failure | timeout | unlabeled) - e.g. when the operator only knows afterwards.

    python tools/label_episode.py --outcome success ~/rl_record/episode_000012.npz [more files ...]
    python tools/label_episode.py --list ~/rl_record                      # table of all episodes and their labels

The file is rewritten atomically (temp file + rename), all arrays are kept bit-identical; only the `meta` entry changes. An episode that was
already uploaded (see .uploaded.json) must NOT be relabeled here (the learner has already trained on the old label): the tool refuses.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

OUTCOMES = ("success", "failure", "timeout", "unlabeled")


def list_dir(d: Path) -> None:
    up = json.loads((d / ".uploaded.json").read_text()) if (d / ".uploaded.json").exists() else {}
    print(f"{'file':<24}{'steps':>7}{'outcome':>11}{'interv.':>9}  uploaded")
    for p in sorted(d.glob("episode_*.npz")):
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"])); iv = int(z["is_intervention"].sum())
        print(f"{p.name:<24}{meta['steps']:>7}{meta['outcome']:>11}{iv:>9}  {'yes' if p.name in up else ''}")


def relabel(path: Path, outcome: str) -> None:
    up_file = path.parent / ".uploaded.json"
    if up_file.exists() and path.name in json.loads(up_file.read_text()):
        sys.exit(f"{path.name} was already uploaded; refusing to change its label")
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays["meta"]))
    old = meta.get("outcome")
    meta["outcome"] = outcome
    arrays["meta"] = np.asarray(json.dumps(meta))
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    print(f"{path.name}: {old} -> {outcome}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="episode .npz files (or, with --list, a directory)")
    ap.add_argument("--outcome", choices=OUTCOMES)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        list_dir(Path(args.files[0] if args.files else ".")); return 0
    if not args.outcome or not args.files:
        ap.error("give --outcome and at least one episode file (or use --list DIR)")
    for f in args.files:
        relabel(Path(f), args.outcome)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
