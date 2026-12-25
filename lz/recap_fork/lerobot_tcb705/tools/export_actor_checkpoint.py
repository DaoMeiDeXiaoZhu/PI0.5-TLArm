#!/usr/bin/env python
"""Export a DEPLOYABLE pi0.5 checkpoint = production checkpoint + the actor tensors trained by the RL learner.

The learner (and offline_learner_pi05.py) writes `actor_trainable.safetensors` next to every checkpoint: only the parameters with
requires_grad (action expert + language layers >= N, ~1.09 B params, ~2.2 GB), named like `policy.actor.named_parameters()`, i.e. WITHOUT the
`model.` prefix that the production checkpoint uses. This tool overlays them on the production checkpoint and writes a complete
checkpoint directory (config, pre/post-processors, train_config copied unchanged) that `rtc_policy_server --checkpoint <dir>` loads.

    python tools/export_actor_checkpoint.py --base <production pretrained_model dir> \
        --trainable <.../checkpoints/000300/actor_trainable.safetensors> --out <new dir> [--verify]

Safety checks (the export refuses on any of them): every delta key must exist in the base checkpoint with the same shape; no NaN/Inf;
nothing outside the expected trainable scope (action expert / language layers / action+time projections) unless --allow-any; at least
one tensor must actually differ from the base; embedding/lm_head (tied weights) must not be touched. `--verify` re-reads the output and
proves every tensor is bit-identical to either the base or the delta. Needs only torch + safetensors (no lerobot).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

TOOL_VERSION = "1.0"
SCOPE = re.compile(
    r"^model\.(paligemma_with_expert\.gemma_expert\.|paligemma_with_expert\.paligemma\.model\.language_model\.layers\.\d+\.|"
    r"paligemma_with_expert\.paligemma\.model\.language_model\.norm\.|action_in_proj|action_out_proj|time_mlp_in|time_mlp_out)"
)
FORBIDDEN = ("embed_tokens", "lm_head")


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def to_base_key(name: str) -> str | None:
    """delta key -> production checkpoint key. `actor.X` / `X` -> `model.X`; critic tensors are ignored."""
    if name.startswith("critic"):
        return None
    if name.startswith("actor."):
        return "model." + name[len("actor."):]
    if name.startswith("model."):
        return name
    return "model." + name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="production pretrained_model directory (config.json, model.safetensors, processors)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--trainable", help="actor_trainable.safetensors written by the learner")
    src.add_argument("--learner-checkpoint", help="full RL checkpoint model.safetensors; only tensors that differ from the base are taken")
    ap.add_argument("--out", required=True, help="output directory (must not exist unless --overwrite)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verify", action="store_true", help="re-read the output and prove base/delta bit-exactness of every tensor")
    ap.add_argument("--allow-any", action="store_true", help="do not restrict the delta to the expected trainable scope")
    ap.add_argument("--no-hash", action="store_true", help="skip sha256 of base/delta in the manifest (faster)")
    ap.add_argument("--note", default="", help="free text stored in export_manifest.json (e.g. round number, learner step)")
    args = ap.parse_args()

    base_dir, out_dir = Path(args.base), Path(args.out)
    base_file = base_dir / "model.safetensors"
    delta_file = Path(args.trainable or args.learner_checkpoint)
    for f in (base_file, delta_file, base_dir / "config.json"):
        if not f.exists():
            sys.exit(f"missing file: {f}")
    if out_dir.exists() and not args.overwrite:
        sys.exit(f"{out_dir} exists (use --overwrite)")
    t0 = time.time()

    print(f"[1/5] loading base {base_file} ({base_file.stat().st_size/1e9:.2f} GB)", flush=True)
    with safe_open(str(base_file), "pt") as f:
        base_meta = f.metadata()
    base = load_file(str(base_file))
    print(f"[2/5] loading delta {delta_file} ({delta_file.stat().st_size/1e9:.2f} GB)", flush=True)
    raw = load_file(str(delta_file))

    delta: dict[str, torch.Tensor] = {}
    skipped, unknown = [], []            # skipped = critic tensors (deliberately ignored); unknown = keys the base checkpoint does not have
    for name, t in raw.items():
        key = to_base_key(name)
        if key is None:
            skipped.append(name)
        elif key not in base:
            unknown.append(name)
        else:
            delta[key] = t
    problems = []
    if args.trainable and unknown:
        problems.append(f"{len(unknown)} delta keys are not in the production checkpoint, e.g. {unknown[:3]}")
    skipped += unknown if not args.trainable else []
    for key, t in delta.items():
        b = base[key]
        if tuple(t.shape) != tuple(b.shape):
            problems.append(f"shape mismatch {key}: delta {tuple(t.shape)} vs base {tuple(b.shape)}")
        if any(x in key for x in FORBIDDEN):
            problems.append(f"delta touches tied/embedding weight {key} (unsupported: lm_head/embed_tokens are tied)")
        if not args.allow_any and not SCOPE.match(key):
            problems.append(f"{key} is outside the expected trainable scope (use --allow-any to override)")
        if not torch.isfinite(t.float()).all():
            problems.append(f"non-finite values in {key}")
    if problems:
        print("EXPORT REFUSED:")
        for p in problems[:15]:
            print("  -", p)
        return 2

    print("[3/5] merging", flush=True)
    changed, unchanged, n_params, cast = [], [], 0, 0
    merged = dict(base)
    for key, t in delta.items():
        b = base[key]
        if t.dtype != b.dtype:
            t = t.to(b.dtype); cast += 1
        if torch.equal(t, b):
            unchanged.append(key); continue
        merged[key] = t.contiguous(); delta[key] = merged[key]
        changed.append(key); n_params += t.numel()
    if not changed:
        print("EXPORT REFUSED: the delta is bit-identical to the base checkpoint (nothing was trained / wrong file?)")
        return 3
    rel = sorted(((float((merged[k].float() - base[k].float()).norm() / (base[k].float().norm() + 1e-12)), k) for k in changed), reverse=True)
    print(f"      changed {len(changed)} tensors ({n_params/1e9:.3f} B params), identical-to-base {len(unchanged)}, dtype casts {cast}, "
          f"ignored (critic etc.) {len(skipped)}")
    print(f"      relative change ||new-base||/||base||: max {rel[0][0]:.4f} ({rel[0][1].split('.', 3)[-1][:60]}), median {rel[len(rel)//2][0]:.4f}, min {rel[-1][0]:.4f}")

    print(f"[4/5] writing {out_dir}", flush=True)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    for f in base_dir.iterdir():
        if f.is_file() and f.name != "model.safetensors":
            shutil.copy2(f, out_dir / f.name)
    save_file(merged, str(out_dir / "model.safetensors"), metadata=base_meta or {"format": "pt"})
    manifest = dict(
        tool="export_actor_checkpoint.py", tool_version=TOOL_VERSION, created=time.strftime("%Y-%m-%d %H:%M:%S"), note=args.note,
        base=str(base_dir.resolve()), delta=str(delta_file.resolve()), changed_tensors=len(changed), changed_params=n_params,
        identical_tensors=len(unchanged), max_rel_change=rel[0][0], median_rel_change=rel[len(rel) // 2][0],
        base_sha256=None if args.no_hash else sha256(base_file), delta_sha256=None if args.no_hash else sha256(delta_file),
        output_sha256=None if args.no_hash else sha256(out_dir / "model.safetensors"),
    )
    (out_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2))

    if args.verify:
        print("[5/5] verifying (bit-exact against base/delta) ...", flush=True)
        out = load_file(str(out_dir / "model.safetensors"))
        assert set(out) == set(base), "key set differs from the base checkpoint"
        bad = 0
        for k, t in out.items():
            ref = delta[k] if k in delta and k in changed else base[k]
            if t.dtype != ref.dtype or t.shape != ref.shape or not torch.equal(t, ref):
                bad += 1; print("  MISMATCH", k)
        if bad:
            print(f"VERIFY FAILED: {bad} tensors")
            return 4
        print(f"VERIFY OK: {len(out)} tensors, {len(changed)} from the delta, {len(out) - len(changed)} identical to the base")
    print(f"done in {time.time() - t0:.0f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
