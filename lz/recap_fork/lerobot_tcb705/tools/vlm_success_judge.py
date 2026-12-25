#!/usr/bin/env python
"""VLM-as-judge: ask Qwen3-VL whether a recorded RL episode ended with the shorts successfully folded, and
compare its verdict against the human label already in the episode (`meta.outcome`, from the `1`/`0`/`t`
keyboard labels in the bridge). This does NOT replace human labelling - it is only a way to measure how much
the two would agree, before anyone considers letting the VLM label live training data.

    # Run in the lerobot_pi05 env (has transformers>=5, no extra deps needed - PIL images, no qwen_vl_utils):
    python tools/vlm_success_judge.py --episodes-dir ~/rl_record --out judge_results.json
    python tools/vlm_success_judge.py --episode ~/rl_record/episode_000003.npz   # one file, verbose

What it looks at: the FIRST frame (episode start) and LAST frame (episode end) of the `global` camera, side by
side, plus a couple of frames spread across the episode for context. Zero-shot, no fine-tuning: this is a
prompted judgment, not a trained classifier - treat the agreement-rate number as the thing to look at, not the
individual verdicts, until that number has been checked over a real batch of episodes.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots"
DEFAULT_TASK = ("Grasp both sides of the shorts, lift and align the fabric, then use the right arm to pull "
                "one side slightly backward and fold the shorts in half.")

PROMPT = """You are a quality inspector for a robot manipulation task. Two robot arms attempt this task:

TASK: {task}

You are shown {n} frames from the global (overhead/front) camera, in chronological order from the start of \
the attempt to the end. The first frame is BEFORE the attempt (shorts unfolded, laid out). The last frame is \
AFTER the attempt (whatever the robot ended up with).

Judge the FINAL state only (the last frame), using the first frame as a reference for what "unfolded" looked \
like. Answer success only if the shorts ended up folded roughly in half, reasonably flat and aligned - not \
perfect, but clearly folded, not still spread open, not crumpled into a ball, not dropped off the workspace, \
not still being held mid-air in an ambiguous unfinished pose.

Respond with EXACTLY two lines, nothing else:
VERDICT: success | failure | uncertain
REASON: <one short sentence>"""


def _resolve_snapshot(path: str) -> str:
    """models--X--Y/snapshots has exactly one real revision dir (a hash symlink target); resolve it so
    from_pretrained gets a directory with config.json directly inside, not the snapshots/ container."""
    p = Path(path)
    if (p / "config.json").exists():
        return str(p)
    if p.name == "snapshots" and p.is_dir():
        revs = [d for d in p.iterdir() if d.is_dir()]
        if len(revs) == 1:
            return str(revs[0])
        raise FileNotFoundError(f"expected exactly one revision under {p}, found {[d.name for d in revs]}")
    raise FileNotFoundError(f"no config.json under {path}")


def load_model(model_path: str, device: str):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    resolved = _resolve_snapshot(model_path)
    print(f"[judge] loading {resolved} on {device} ...", file=sys.stderr, flush=True)
    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        resolved, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True, local_files_only=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(resolved, trust_remote_code=True, local_files_only=True)
    print(f"[judge] loaded in {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    return model, processor


def episode_frames(npz_path: Path, n_frames: int = 4, camera: str = "global") -> tuple[list, dict]:
    """Returns (list of PIL RGB images spread evenly start->end, meta dict). Images are stored as a
    per-camera video next to the .npz (episode_NNNNNN.<camera>.mp4, see rl_transition_recorder.video_path
    on the robot side); decode the handful of frames we actually want rather than the whole episode."""
    import av
    from PIL import Image

    with np.load(npz_path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
    t = int(meta["steps"])
    if t == 0:
        raise ValueError(f"{npz_path}: empty episode")
    idx = sorted(set(np.linspace(0, t - 1, num=min(n_frames, t), dtype=int).tolist()))
    video_path = npz_path.with_name(npz_path.stem + f".{camera}.mp4")
    container = av.open(str(video_path))
    frames = []
    try:
        wanted = set(idx)
        for i, frame in enumerate(container.decode(video=0)):
            if i in wanted:
                frames.append(Image.fromarray(frame.to_ndarray(format="rgb24")))
                if len(frames) == len(idx):
                    break
    finally:
        container.close()
    if len(frames) != len(idx):
        raise ValueError(f"{video_path}: only decoded {len(frames)}/{len(idx)} wanted frames (video shorter than meta['steps']?)")
    return frames, meta


def judge(model, processor, frames: list, task: str, device: str) -> dict:
    import torch

    content = [{"type": "image", "image": f} for f in frames]
    content.append({"type": "text", "text": PROMPT.format(task=task, n=len(frames))})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=frames, padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        out_ids = model.generate(**inputs, max_new_tokens=80, do_sample=False)
    response = processor.batch_decode(
        [o[len(i):] for i, o in zip(inputs.input_ids, out_ids)], skip_special_tokens=True,
    )[0].strip()
    m = re.search(r"VERDICT:\s*(success|failure|uncertain)", response, re.IGNORECASE)
    verdict = m.group(1).lower() if m else "unparsed"
    r = re.search(r"REASON:\s*(.+)", response, re.IGNORECASE)
    reason = r.group(1).strip() if r else response.replace("\n", " ")
    return dict(verdict=verdict, reason=reason, raw=response)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--episodes-dir", help="judge every episode_*.npz in this directory")
    src.add_argument("--episode", help="judge a single .npz file")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--task", default=DEFAULT_TASK)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--camera", default="global", choices=("global", "left_wrist", "right_wrist"))
    ap.add_argument("--out", help="write full per-episode results as JSON here")
    ap.add_argument("--skip-unlabeled", action="store_true", help="skip episodes with no human label (nothing to compare against)")
    args = ap.parse_args()

    files = [Path(args.episode)] if args.episode else sorted(Path(args.episodes_dir).glob("episode_*.npz"))
    if not files:
        print("no episode_*.npz files found", file=sys.stderr); return 1

    model, processor = load_model(args.model, args.device)

    results = []
    agree = compared = 0
    for p in files:
        try:
            frames, meta = episode_frames(p, args.frames, args.camera)
        except Exception as exc:  # noqa: BLE001
            print(f"[judge] {p.name}: SKIPPED ({exc})", file=sys.stderr); continue
        human = meta.get("outcome", "unlabeled")
        if args.skip_unlabeled and human == "unlabeled":
            continue
        t0 = time.time()
        verdict = judge(model, processor, frames, args.task, args.device)
        elapsed = time.time() - t0
        human_binary = "success" if human == "success" else ("failure" if human in ("failure", "timeout") else None)
        match = None
        if human_binary is not None and verdict["verdict"] in ("success", "failure"):
            match = human_binary == verdict["verdict"]
            compared += 1
            agree += int(match)
        row = dict(file=p.name, human=human, vlm=verdict["verdict"], match=match, reason=verdict["reason"],
                   elapsed_sec=round(elapsed, 1))
        results.append(row)
        print(f"{p.name}: human={human:9s} vlm={verdict['verdict']:9s} "
              f"{'OK' if match else ('DISAGREE' if match is False else '-')}  ({verdict['reason']})", flush=True)

    if compared:
        rate = agree / compared
        print(f"\nagreement: {agree}/{compared} = {rate:.1%} (episodes with a clear human success/failure label "
              f"and a parsed success/failure verdict)", flush=True)
    else:
        print("\nno comparable episodes (need human success/failure labels to compute agreement)", flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(dict(results=results, agree=agree, compared=compared), indent=1))
        print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
