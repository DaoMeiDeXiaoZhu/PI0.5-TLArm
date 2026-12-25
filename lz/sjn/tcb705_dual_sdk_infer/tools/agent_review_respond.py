#!/usr/bin/env python3
"""Reviewer-side helper for the agent review layer (atomic decision writes).

  agent_review_respond.py latest                       # newest request id + path
  agent_review_respond.py show [--id N]                # compact summary of a request (gate mode)

Gate (pause-and-review) mode:
  agent_review_respond.py accept   --id N --steps 15 --reason "..."   # run first k steps of the reviewed proposal
  agent_review_respond.py correct  --id N --side left --xyz 0.01 0 0 [--gripper 0] [--duration 0.8]
  agent_review_respond.py resample --id N                              # ask pi0.5 for a new proposal
  agent_review_respond.py hold     --id N                              # keep holding (no-op)
  agent_review_respond.py stop     --id N                              # freeze for the rest of the run

`correct --mode delta` (default) is relative to meta.json `planned_eef` (= the hold pose in gate mode).
A second arm can be corrected in the same decision with --side2/--xyz2/--rotvec2/--gripper2.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _write(directory: Path, rid: int, payload: dict) -> Path:
    decisions = directory / "decisions"
    decisions.mkdir(parents=True, exist_ok=True)
    tmp = decisions / f".tmp_dec_{rid:06d}.json"
    final = decisions / f"dec_{rid:06d}.json"
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, final)  # the watcher only reads dec_*.json, never the temp name
    return final


def _spec(args: argparse.Namespace, suffix: str = "") -> dict:
    spec: dict = {"mode": args.mode, "duration_sec": args.duration}
    for key in ("xyz", "rotvec", "gripper"):
        value = getattr(args, key + suffix)
        if value is not None:
            spec[key] = value
    return spec


def _newest(root: Path) -> Path | None:
    reqs = sorted(p for p in (root / "requests").glob("req_*") if (p / "meta.json").exists())
    return reqs[-1] if reqs else None


def _show(root: Path, rid: int | None) -> int:
    path = root / "requests" / f"req_{rid:06d}" if rid is not None else _newest(root)
    if path is None or not (path / "meta.json").exists():
        print("no request", file=sys.stderr)
        return 1
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    hold = meta.get("hold_eef") or meta["planned_eef"]
    print(f"id={meta['id']} mode={meta.get('mode', 'async')} task={meta['task']!r} dir={path}")
    if "progress" in meta:
        print("progress:", meta["progress"])
    for side, base in (("left", 0), ("right", 8)):
        xyz = [round(v, 3) for v in hold[base : base + 3]]
        print(f"{side:5s} hold xyz={xyz} grip={hold[base + 7]:.2f}")
        summary = meta.get("proposal_summary", {}).get(side)
        if summary:
            print(f"      proposal disp@step {summary['displacement_m_at_step']}  path={summary['path_length_m']}m")
            print(f"      gripper plan {summary['gripper_plan']}")
    for item in meta.get("history", [])[-5:]:
        print("history:", item)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=os.path.expanduser("~/agent_review"))
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("latest")
    show = sub.add_parser("show")
    show.add_argument("--id", type=int)
    for name in ("accept", "hold", "correct", "resample", "stop"):
        s = sub.add_parser(name)
        s.add_argument("--id", type=int, required=True)
        s.add_argument("--reason", default="")
        if name == "accept":
            s.add_argument("--steps", type=int, help="gate mode: accepted prefix length")
        if name == "hold":
            s.add_argument("--duration", type=float, default=2.0, help="async mode only")
            s.add_argument("--sides", nargs="+", choices=("left", "right"), default=["left", "right"])
        if name == "correct":
            s.add_argument("--side", choices=("left", "right"), required=True)
            s.add_argument("--mode", choices=("delta", "absolute"), default="delta")
            s.add_argument("--xyz", type=float, nargs=3)
            s.add_argument("--rotvec", type=float, nargs=3)
            s.add_argument("--gripper", type=float)
            s.add_argument("--duration", type=float, default=1.0)
            s.add_argument("--side2", choices=("left", "right"))
            s.add_argument("--xyz2", type=float, nargs=3)
            s.add_argument("--rotvec2", type=float, nargs=3)
            s.add_argument("--gripper2", type=float)
    args = p.parse_args()
    root = Path(args.dir).expanduser()

    if args.cmd == "latest":
        newest = _newest(root)
        if newest is None:
            print("no requests", file=sys.stderr)
            return 1
        print(json.dumps({"id": int(newest.name.split("_")[1]), "path": str(newest)}))
        return 0
    if args.cmd == "show":
        return _show(root, args.id)

    payload: dict = {"id": args.id, "action": args.cmd, "reason": args.reason}
    if args.cmd == "accept" and args.steps is not None:
        payload["steps"] = args.steps
    elif args.cmd == "hold":
        payload.update(sides=args.sides, duration_sec=args.duration)
    elif args.cmd == "correct":
        payload["corrections"] = {args.side: _spec(args)}
        if args.side2:
            payload["corrections"][args.side2] = _spec(args, "2")
    print(_write(root, args.id, payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
