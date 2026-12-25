#!/usr/bin/env python
"""Offline non-inferiority gate: candidate vs. champion on HELD-OUT demonstration frames, evaluated with the PRODUCTION inference stack
(the code that will actually run on the robot), paired (same frame, same noise) so that small differences are detectable.

    # run in the production env (conda env lerobot_pi05), CPU is fine (~2 s per frame and model):
    python tools/offline_gate.py --champion <ckpt dir> --candidate <ckpt dir> --dataset <lerobot dataset root> \
        --episodes 100,105,110,115,120,125,130,135 --frames-per-episode 12 --out gate.json [--registry R --version v001]

What it measures per frame (candidate and champion sample one action chunk each, same noise):
  * l1_real       mean |predicted - ground-truth action| in real units (the primary accuracy metric)
  * mse_norm      the same in QUANTILES-normalised space
  * jerk          mean |second difference| along the 50-step chunk (smoothness: a policy that becomes jittery is dangerous even if it is "accurate")
  * max_step      largest single-step jump inside the chunk (a spike the low-level controller would have to absorb)
Verdict (defaults are deliberately conservative; every threshold is a flag): FAIL when the upper end of the 95 % bootstrap interval of the
RELATIVE change of l1_real exceeds --tol-l1 (+5 %), or mean jerk grows by more than --tol-jerk (+25 %), or max_step grows by more than --tol-step (+25 %).
This is a SAFETY gate (non-inferiority), not proof of improvement: RL improves the policy's own behaviour, which is not what demo L1 measures.
The held-out episodes must never be used for training (learner demos = dataset episodes 0..39; the default held-out set is 100..135).
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

K = 50


def bootstrap_ci(x: np.ndarray, n: int = 5000, seed: int = 0, stat=np.mean) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    v = stat(x[idx], axis=1)
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def load_policy(ckpt: str, tokenizer: str, device: str):
    sys.path.insert(0, "/home/ubuntu/lz/sjn/tcb705_dual_sdk_infer/src")
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from tcb705_dual_sdk_infer.common import load_checkpoint_config_compat          # the tolerant loader the production server uses

    cfg = load_checkpoint_config_compat(PreTrainedConfig, Path(ckpt)); cfg.device = device
    policy = PI05Policy.from_pretrained(ckpt, config=cfg).to(device).eval(); policy.config.num_inference_steps = 10
    pre, post = make_pre_post_processors(policy.config, pretrained_path=ckpt,
                                         preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": tokenizer}, "device_processor": {"device": device}},
                                         postprocessor_overrides={"device_processor": {"device": "cpu"}})
    return policy, pre, post


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--champion", required=True); ap.add_argument("--candidate", required=True)
    ap.add_argument("--dataset", required=True, help="LeRobot dataset root (224x224 pi05_pad version)")
    ap.add_argument("--tokenizer", default="/home/ubuntu/lz/tcb_pi05_pipeline/cache/huggingface/paligemma-3b-pt-224")
    ap.add_argument("--episodes", default="100,105,110,115,120,125,130,135")
    ap.add_argument("--frames-per-episode", type=int, default=12)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tol-l1", type=float, default=0.05, help="max tolerated upper 95%% bound of the relative L1 increase")
    ap.add_argument("--tol-jerk", type=float, default=0.25); ap.add_argument("--tol-step", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--registry"); ap.add_argument("--version", help="record the verdict as gate `offline` of this version in the registry")
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/gate", root=args.dataset)
    rng = random.Random(args.seed); frames = []
    for e in [int(x) for x in args.episodes.split(",")]:
        r = ds.meta.episodes[e]; lo, hi = int(r["dataset_from_index"]), int(r["dataset_to_index"])
        frames += [(e, lo, t) for t in sorted(rng.sample(range(0, hi - lo - K), args.frames_per_episode))]
    print(f"{len(frames)} held-out frames from episodes {args.episodes}", flush=True)
    stats = None
    from safetensors.torch import load_file
    st = load_file(f"{args.champion}/policy_preprocessor_step_3_normalizer_processor.safetensors"); a01, a99 = st["action.q01"], st["action.q99"]

    data = []
    for e, lo, t in frames:
        o = ds[lo + t]
        gt = torch.stack([torch.as_tensor(x) for x in ds.hf_dataset[lo + t: lo + t + K]["action"]]).float()
        data.append((o, gt))

    results = {}
    for name, ck in (("champion", args.champion), ("candidate", args.candidate)):
        t0 = time.time(); policy, pre, post = load_policy(ck, args.tokenizer, args.device); rows = []
        for i, (o, gt) in enumerate(data):
            batch = {"observation.state": o["observation.state"][None].float(), "task": ["Fold the shorts"],
                     **{f"observation.images.{k}": o[f"observation.images.{k}"][None].float() for k in ("global", "left_wrist", "right_wrist")}}
            noise = torch.randn(1, K, 32, generator=torch.Generator().manual_seed(1000 * args.seed + i)).to(args.device)     # identical for both models
            with torch.no_grad():
                pred = post(policy.predict_action_chunk(pre(batch), noise=noise))[0].float()[:K, :16]
            d = pred[1:] - pred[:-1]; dd = d[1:] - d[:-1]
            pn, gn = 2 * (pred - a01) / (a99 - a01) - 1, 2 * (gt - a01) / (a99 - a01) - 1
            rows.append(dict(l1_real=float((pred - gt).abs().mean()), mse_norm=float(((pn - gn) ** 2).mean()),
                             jerk=float(dd.abs().mean()), max_step=float(d.abs().max())))
        results[name] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        del policy; print(f"  {name}: mean l1_real={results[name]['l1_real'].mean():.5f}  ({time.time()-t0:.0f}s)", flush=True)

    verdict = {}
    for metric, tol in (("l1_real", args.tol_l1), ("jerk", args.tol_jerk), ("max_step", args.tol_step)):
        c, b = results["candidate"][metric], results["champion"][metric]
        rel = float(c.mean() / b.mean() - 1)
        # bootstrap over frames of the RATIO of means (paired resampling)
        rng_ = np.random.default_rng(args.seed); idx = rng_.integers(0, len(c), size=(5000, len(c)))
        ratios = c[idx].mean(1) / b[idx].mean(1) - 1; lo, hi = float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975))
        verdict[metric] = dict(champion=float(b.mean()), candidate=float(c.mean()), rel_change=rel, ci95=[lo, hi], tolerance=tol, ok=bool(hi <= tol),
                               frames_better=float((c < b).mean()))
        print(f"  {metric:9s} champion {b.mean():.5f} -> candidate {c.mean():.5f}  rel {100*rel:+.1f} %  95% CI [{100*lo:+.1f}, {100*hi:+.1f}] %  "
              f"(tolerance upper +{100*tol:.0f} %)  {'ok' if hi <= tol else 'FAIL'}", flush=True)
    passed = all(v["ok"] for v in verdict.values())
    out = dict(passed=passed, champion=args.champion, candidate=args.candidate, frames=len(data), episodes=args.episodes, metrics=verdict,
               created=time.strftime("%Y-%m-%d %H:%M:%S"))
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("OFFLINE GATE:", "PASS" if passed else "FAIL", "->", args.out, flush=True)
    if args.registry and args.version:
        subprocess.run([sys.executable, str(Path(__file__).with_name("model_registry.py")), "--root", args.registry, "gate", args.version,
                        "--name", "offline", "--passed", "true" if passed else "false",
                        "--details", json.dumps({k: dict(rel_change=round(v["rel_change"], 4), ci95=[round(x, 4) for x in v["ci95"]], ok=v["ok"]) for k, v in verdict.items()})], check=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
