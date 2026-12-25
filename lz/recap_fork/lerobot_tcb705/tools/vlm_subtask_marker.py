#!/usr/bin/env python
"""VLM subtask marker: find when each subtask of a recorded fold-shorts episode was completed, and write it to a
sidecar `episode_NNNNNN.subtasks.json` next to the .npz (the npz itself is never modified).

Subtasks (2):  1 = shorts grasped by both arms, lifted and aligned      2 = shorts folded in half
The learner (tcb705_episodes.episode_to_transitions -> reward_shaping.dense_shaping) turns each mark into a one-off
bonus reward at that step. Idempotent: episodes that already have a sidecar are skipped.

    python tools/vlm_subtask_marker.py --episodes-dir ~/rl_record_stageC            # every episode without a sidecar
    python tools/vlm_subtask_marker.py --episode ep.npz --verbose                   # one file, print per-frame stages
    python tools/vlm_subtask_marker.py --legacy-npz --episodes-dir <old-format dir>  # pre-video npz with img_global

Method: every `--stride` steps ask Qwen3-VL which STAGE the global-camera frame shows (0 flat / 1 grasped+aligned /
2 folded), given the episode's first frame as reference. A subtask counts as completed at the first sample where the
stage reaches its level and stays there for `--confirm` consecutive samples (rejects single-frame VLM glitches).
Zero-shot prompted judgment, not a trained classifier: check the sidecars against a few videos before trusting them.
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

PROMPT = """You are watching a robot fold a pair of shorts with two arms, from an overhead camera. The FIRST image is \
the start of the attempt (shorts laid out flat and unfolded). The SECOND image is the current moment.

Which stage is the CURRENT image in?
STAGE 0: shorts still lying flat/unfolded on the table (arms may be approaching, or just touching them).
STAGE 1: both arms are holding the shorts (two sides grasped), lifting / straightening / aligning the fabric; not \
folded yet.
STAGE 2: the shorts are folded roughly in half (a smaller, folded shape), whether or not the arms are still \
touching it.

Respond with EXACTLY one line, nothing else:
STAGE: 0 | 1 | 2"""

SIDECAR_SUFFIX = ".subtasks.json"


def sidecar_path(npz: Path) -> Path:
    return npz.with_name(npz.stem + SIDECAR_SUFFIX)


def _resolve_snapshot(path: str) -> str:
    p = Path(path)
    if (p / "config.json").exists():
        return str(p)
    if p.name == "snapshots" and p.is_dir():
        revs = [d for d in p.iterdir() if d.is_dir()]
        if len(revs) == 1:
            return str(revs[0])
    raise FileNotFoundError(f"no unique model revision under {path}")


def load_model(model_path: str, device: str):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    resolved = _resolve_snapshot(model_path)
    print(f"[marker] loading {resolved} on {device} ...", file=sys.stderr, flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        resolved, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True, local_files_only=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(resolved, trust_remote_code=True, local_files_only=True)
    return model, processor


def sample_frames(npz: Path, stride: int, legacy: bool, camera: str = "global") -> tuple[list[int], list, int]:
    """(sample step indices, PIL frames at those steps, total steps)."""
    from PIL import Image

    with np.load(npz, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        n = int(meta["steps"])
        idx = sorted(set(list(range(0, n, stride)) + [n - 1]))
        if legacy:
            arr = z[f"img_{camera}"]
            return idx, [Image.fromarray(arr[i]) for i in idx], n
    import av

    container = av.open(str(npz.with_name(npz.stem + f".{camera}.mp4")))
    wanted, frames = set(idx), []
    try:
        for i, fr in enumerate(container.decode(video=0)):
            if i in wanted:
                frames.append(Image.fromarray(fr.to_ndarray(format="rgb24")))
                if len(frames) == len(idx):
                    break
    finally:
        container.close()
    if len(frames) != len(idx):
        raise ValueError(f"{npz.name}: decoded {len(frames)}/{len(idx)} frames")
    return idx, frames, n


def prep(img, scale: int = 3):
    """Drop the black letterbox bars (the 224x224 global frame only has ~120 rows of picture) and upscale, so the
    VLM sees the cloth and grippers at a usable size."""
    a = np.asarray(img)
    rows = np.where(a.max(axis=(1, 2)) > 6)[0]
    if len(rows):
        a = a[rows[0]: rows[-1] + 1]
    from PIL import Image
    im = Image.fromarray(a)
    return im.resize((im.width * scale, im.height * scale), Image.BICUBIC)


def classify(model, processor, ref, frame, device: str) -> tuple[int, list[float]]:
    """Score STAGE 0/1/2 by the model's next-token probabilities after 'STAGE: ' (no free-text generation)."""
    import torch

    ref, frame = prep(ref), prep(frame)
    content = [{"type": "image", "image": ref}, {"type": "image", "image": frame},
               {"type": "text", "text": PROMPT}]
    text = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True) + "STAGE: "
    inputs = processor(text=[text], images=[ref, frame], padding=True, return_tensors="pt").to(device)
    ids = [processor.tokenizer.encode(c, add_special_tokens=False)[0] for c in "012"]
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1, ids].float()
    probs = torch.softmax(logits, dim=-1).tolist()
    return int(np.argmax(probs)), probs


def marks_from_stages(steps: list[int], stages: list[int], confirm: int) -> list[list[int]]:
    """Subtask k (1,2) is done at the first sample where stage>=k holds for `confirm` consecutive valid samples.
    Unparsed samples (-1) break a run. Marks are made monotone (subtask 2 never before subtask 1)."""
    marks, last_step = [], -1
    for k in (1, 2):
        run = 0
        for i, s in enumerate(stages):
            run = run + 1 if s >= k else 0
            if run >= confirm:
                step = max(steps[i - confirm + 1], last_step)
                marks.append([int(step), k])
                last_step = step
                break
    return marks


def mark_episode(model, processor, npz: Path, args) -> dict:
    steps, frames, n = sample_frames(npz, args.stride, args.legacy_npz)
    ref = frames[0]
    scored = [classify(model, processor, ref, f, args.device) for f in frames]
    stages = [s for s, _ in scored]
    marks = marks_from_stages(steps, stages, args.confirm)
    if args.verbose:
        print("  stages:", "".join(map(str, stages)), file=sys.stderr)
        print("  p(stage2):", " ".join(f"{p[2]:.1f}" for _, p in scored[::4]), file=sys.stderr)
    return dict(subtask_marks=marks, stride=args.stride, confirm=args.confirm, n_steps=n, steps=steps, stages=stages,
                probs=[[round(x, 3) for x in p] for _, p in scored],
                model=Path(args.model).parts[-3] if "snapshots" in args.model else args.model)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--episodes-dir")
    src.add_argument("--episode")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stride", type=int, default=30, help="steps between VLM queries (30 = 1 s at 30 Hz)")
    ap.add_argument("--confirm", type=int, default=2, help="consecutive samples a stage must hold to count")
    ap.add_argument("--legacy-npz", action="store_true", help="read img_global from the npz (pre-video format)")
    ap.add_argument("--force", action="store_true", help="redo episodes that already have a sidecar")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    files = [Path(args.episode)] if args.episode else sorted(Path(args.episodes_dir).glob("episode_*.npz"))
    todo = [p for p in files if args.force or not sidecar_path(p).exists()]
    if not todo:
        print("nothing to do", file=sys.stderr); return 0
    model, processor = load_model(args.model, args.device)
    for p in todo:
        t0 = time.time()
        try:
            res = mark_episode(model, processor, p, args)
        except Exception as exc:  # noqa: BLE001
            print(f"{p.name}: SKIPPED ({exc})", file=sys.stderr); continue
        sidecar_path(p).write_text(json.dumps(res))
        print(f"{p.name}: marks={res['subtask_marks']} ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
