#!/usr/bin/env python
"""Robot-side uploader: rsync finished RL episodes (episode_*.npz + per-camera .mp4, written by
rl_transition_recorder.py) to the learner's inbox.

    python tools/upload_episodes.py --src ~/rl_record --dest user@training.example.org:recap_fork_rl/rl/inbox [--watch]

* Only complete episodes exist as `episode_*.npz` (the recorder writes a temp file and renames it), so nothing half-written is uploaded;
  rsync itself writes a hidden temp file on the receiver and renames when done, so the learner-side daemon never sees a partial file.
  The three (usually much bigger) `episode_NNNNNN.<camera>.mp4` videos are sent FIRST, the .npz LAST: its presence is what every
  downstream reader (ingest_episodes.py) treats as "episode complete", so it must never land before its videos have.
* Episodes whose outcome is `unlabeled` are NOT uploaded (their reward would be unknown) - label them first with tools/label_episode.py,
  or pass --include-unlabeled.
* State (what was uploaded, total size, sha256 of the .npz) lives in `<src>/.uploaded.json`, so restarts / reruns never re-send an episode.
* Network trouble is retried with back-off; the episode simply stays pending. Auth is whatever your ssh does (use a key: --rsh "ssh -i KEY").
Needs only Python 3 + numpy + rsync + ssh.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

CAMERAS = ("global", "left_wrist", "right_wrist")


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def read_meta(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:          # lazy: only the small `meta` entry is read
        return json.loads(str(z["meta"]))


def video_paths(npz_path: Path) -> list[Path]:
    """Mirrors tcb705_dual_sdk_infer.rl_transition_recorder.video_path."""
    return [npz_path.with_name(npz_path.stem + f".{cam}.mp4") for cam in CAMERAS]


def _rsync(paths: list[Path], dest: str, rsh: str | None, dry_run: bool) -> subprocess.CompletedProcess | None:
    cmd = ["rsync", "-a", "--partial", "--partial-dir=.rsync-partial", "--timeout=120"]
    if rsh:
        cmd += ["-e", rsh]
    cmd += [str(p) for p in paths] + [dest.rstrip("/") + "/"]
    if dry_run:
        print("[upload] DRY RUN:", " ".join(cmd)); return None
    return subprocess.run(cmd, capture_output=True, text=True)


def upload_pass(src: Path, dest: str, rsh: str | None, include_unlabeled: bool, state: dict, dry_run: bool,
                require_subtasks: bool = False) -> dict:
    stats = dict(uploaded=0, skipped_unlabeled=0, already=0, failed=0, waiting_subtasks=0)
    for path in sorted(src.glob("episode_*.npz")):
        if path.name.startswith(".") or path.name.endswith(".tmp.npz"):
            continue
        videos = video_paths(path)
        missing = [v for v in videos if not v.exists()]
        if missing:
            print(f"[upload] {path.name}: missing {', '.join(v.name for v in missing)}, skipping this pass", flush=True)
            stats["failed"] += 1; continue
        sidecar = path.with_name(path.stem + ".subtasks.json")      # tools/vlm_subtask_marker.py output
        if sidecar.exists():
            videos = videos + [sidecar]                              # travels with the videos, before the npz
        elif require_subtasks:
            stats["waiting_subtasks"] += 1
            print(f"[upload] {path.name}: waiting for {sidecar.name} (tools/vlm_subtask_marker.py --watch)", flush=True); continue
        total_size = path.stat().st_size + sum(v.stat().st_size for v in videos)
        known = state.get(path.name)
        if known and known.get("total_size") == total_size:
            stats["already"] += 1
            continue
        try:
            meta = read_meta(path)
        except Exception as exc:  # noqa: BLE001
            print(f"[upload] {path.name}: unreadable ({exc}), skipping", flush=True); stats["failed"] += 1; continue
        if meta.get("outcome") == "unlabeled" and not include_unlabeled:
            stats["skipped_unlabeled"] += 1
            print(f"[upload] {path.name}: unlabeled -> not uploaded (tools/label_episode.py)", flush=True); continue
        t0 = time.time()
        r = _rsync(videos, dest, rsh, dry_run)             # videos first - the npz landing is the "episode complete" signal downstream
        if dry_run:
            continue
        if r.returncode != 0:
            print(f"[upload] {path.name}: rsync (videos) failed ({r.returncode}): {r.stderr.strip()[:200]}", flush=True); stats["failed"] += 1; continue
        r = _rsync([path], dest, rsh, dry_run)
        if r.returncode != 0:
            print(f"[upload] {path.name}: rsync (npz) failed ({r.returncode}): {r.stderr.strip()[:200]}", flush=True); stats["failed"] += 1; continue
        state[path.name] = dict(total_size=total_size, sha256=sha256(path), outcome=meta.get("outcome"), steps=meta.get("steps"),
                                uploaded=time.strftime("%Y-%m-%d %H:%M:%S"))
        stats["uploaded"] += 1
        print(f"[upload] {path.name}: {total_size/1e6:.0f} MB (incl. videos), outcome={meta.get('outcome')}, {meta.get('steps')} steps, "
              f"{time.time()-t0:.1f}s", flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="recorder directory (--rl-record-dir of the bridge)")
    ap.add_argument("--dest", required=True, help="rsync destination, e.g. user@host:/path/inbox (a local path works too)")
    ap.add_argument("--rsh", default=None, help='remote shell for rsync, e.g. "ssh -i ~/.ssh/id_ed25519 -o BatchMode=yes"')
    ap.add_argument("--include-unlabeled", action="store_true")
    ap.add_argument("--watch", action="store_true", help="keep running and upload new episodes as they appear")
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--require-subtasks", action="store_true",
                    help="hold each episode back until its .subtasks.json sidecar exists (run tools/vlm_subtask_marker.py --watch)")
    args = ap.parse_args()
    src = Path(args.src).expanduser()
    if not src.is_dir():
        sys.exit(f"{src} is not a directory")
    state_file = src / ".uploaded.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    backoff = args.interval
    while True:
        stats = upload_pass(src, args.dest, args.rsh, args.include_unlabeled, state, args.dry_run, args.require_subtasks)
        state_file.write_text(json.dumps(state, indent=1))
        if stats["uploaded"] or stats["failed"]:
            print(f"[upload] pass: {stats}", flush=True)
        if not args.watch:
            return 1 if stats["failed"] else 0
        backoff = min(backoff * 2, 300.0) if stats["failed"] else args.interval      # back off while the network is down
        time.sleep(backoff)


if __name__ == "__main__":
    raise SystemExit(main())
