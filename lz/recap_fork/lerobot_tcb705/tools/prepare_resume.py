#!/usr/bin/env python
"""Prepare `tools/start_async_learner.sh resume`: continue the async learner from its latest checkpoint.

The fork's built-in resume only restores optimizer state and step counters (it rebuilds the model from
pi05_checkpoint + critic_pretrained_path, and PI05FullPolicy.from_pretrained would mis-prefix the critic keys).
Instead this:
  1. finds the newest checkpoint under outputs/async_*/checkpoints (or --checkpoint),
  2. extracts its critic tensors into <out>/resume_critic.safetensors,
  3. writes <out>/learner_resume_config.json = base config with policy.critic_pretrained_path -> that file,
  4. prints the checkpoint's actor_trainable.safetensors (the script exports it as LEARNER_INIT_ACTOR_TRAINABLE),
  5. optionally hard-links the most recent archived episodes (up to --replay-steps steps) into --replay-inbox, so a
     one-shot ingest can refill the online replay buffer that a restart leaves empty.
Prints shell `KEY=value` lines for the calling script.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file

CAMERAS = ("global", "left_wrist", "right_wrist")


def latest_checkpoint(outputs: Path) -> Path:
    cands = [p for p in outputs.glob("async_*/checkpoints/[0-9]*")
             if (p / "actor_trainable.safetensors").exists() and (p / "pretrained_model" / "model.safetensors").exists()]
    if not cands:
        raise SystemExit(f"no usable checkpoint under {outputs}/async_*/checkpoints")
    return max(cands, key=lambda p: (p / "actor_trainable.safetensors").stat().st_mtime)


def extract_critic(model_file: Path, dst: Path) -> int:
    with safe_open(str(model_file), "pt") as f:
        sd = {k[len("critic."):]: f.get_tensor(k) for k in f.keys() if k.startswith("critic.")}
    if not sd:
        raise SystemExit(f"{model_file} has no critic.* tensors")
    save_file({k: v.contiguous() for k, v in sd.items()}, str(dst))
    return len(sd)


def select_replay(archive: Path, max_steps: int) -> list[tuple[Path, int, str]]:
    """Newest archived episodes (npz + all camera videos present) whose total length fits in max_steps. Ordered by the
    npz mtime (recording time, kept by the archive move); only name collisions get a timestamp suffix in the archive."""
    eps = []
    for p in archive.glob("episode_*.npz"):
        if not all(p.with_name(p.stem + f".{c}.mp4").exists() for c in CAMERAS):
            continue
        meta = json.loads(str(np.load(p, allow_pickle=False)["meta"]))
        if meta.get("outcome") in ("success", "failure", "timeout"):
            eps.append((p.stat().st_mtime, p, int(meta["steps"]), meta["outcome"]))
    chosen, total = [], 0
    for _, p, n, outcome in sorted(eps, reverse=True):
        if total + n > max_steps:
            break
        chosen.append((p, n, outcome))
        total += n
    return chosen[::-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--checkpoint", help="checkpoint dir (default: newest under --outputs)")
    ap.add_argument("--base-config", default="configs/tcb705_learner_async.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--archive", help="ingest archive dir to replay episodes from")
    ap.add_argument("--replay-inbox", help="empty dir to hard-link the selected episodes into")
    ap.add_argument("--replay-steps", type=int, default=0, help="0 = use the config's online_buffer_capacity")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint).resolve() if args.checkpoint else latest_checkpoint(Path(args.outputs)).resolve()
    actor = ckpt / "actor_trainable.safetensors"
    if not actor.exists():
        raise SystemExit(f"{actor} missing")
    critic = out / "resume_critic.safetensors"
    n_critic = extract_critic(ckpt / "pretrained_model" / "model.safetensors", critic)

    cfg = json.loads(Path(args.base_config).read_text())
    cfg["policy"]["critic_pretrained_path"] = str(critic)
    cfg_path = out / "learner_resume_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2))

    n_replay, replay_steps = 0, 0
    if args.archive and args.replay_inbox:
        inbox = Path(args.replay_inbox)
        inbox.mkdir(parents=True, exist_ok=True)
        budget = args.replay_steps or int(cfg["policy"]["online_buffer_capacity"])
        for p, n, _ in select_replay(Path(args.archive), budget):
            for src in [p] + [p.with_name(p.stem + f".{c}.mp4") for c in CAMERAS]:
                os.link(src, inbox / src.name)
            n_replay += 1
            replay_steps += n

    print(f"RESUME_CHECKPOINT={ckpt}")
    print(f"RESUME_ACTOR={actor}")
    print(f"RESUME_CONFIG={cfg_path}")
    print(f"RESUME_CRITIC_TENSORS={n_critic}")
    print(f"REPLAY_EPISODES={n_replay}")
    print(f"REPLAY_STEPS={replay_steps}")


if __name__ == "__main__":
    main()
