#!/usr/bin/env python
"""Offline per-frame advantage labels for recorded TCB705 episodes, using the learner's critic.

Same definitions as the online learner (buffer.ReplayBuffer._mc_targets + pi05_train_utils._compute_advantage_with_interventions
+ Pi05FullPrepareStateTokenizerProcessorStep):
  mc_return[t]  chunk-level Monte-Carlo return from frame t (step reward -1/norm per 50-step chunk, terminal 0 on success,
                terminal_failure_reward/norm on failure)
  value[t]      critic V(s_t)
  advantage[t]  mc_return - value, forced to 1.0 on human-intervention frames
  positive[t]   tanh(advantage / advantage_scaling) >= 0.35
Writes <out>/<episode stem>.labels.npz per episode and <out>/summary.json.

  python tools/label_episodes_with_critic.py --config <learner config json with critic_pretrained_path> \
      --archive ~/recap_fork_rl/rl/archive --out ~/recap_fork_rl/offline_exp/labels
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

CAMERAS = ("global", "left_wrist", "right_wrist")
K = 50


def mc_returns(n: int, outcome: str, g: float, norm: float, fail_reward: float) -> tuple[np.ndarray, bool]:
    rem = np.arange(n - 1, -1, -1)
    m = (rem // K).astype(np.float64)
    term = fail_reward / norm if outcome == "failure" else 0.0
    ret = (-1.0 / norm) * (1 - g ** m) / (1 - g) + (g ** m) * term
    return ret, outcome in ("success", "failure")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="only the N newest episodes (0 = all)")
    args = ap.parse_args()

    from lerobot.policies.factory import make_policy
    from lerobot.rl.pi05_train_utils import make_pi05_full_processors_with_upgrade
    from lerobot.rl.tcb705_episodes import _decode_video, _video_path
    from lerobot.rl.utils import preprocess_batch_for_pi05
    from lerobot.configs.train import TrainRLServerPipelineConfig
    import lerobot.rl.rl_pi05  # noqa: F401  (registers the 'pi05_rl' policy type)

    cfg = TrainRLServerPipelineConfig.from_pretrained(args.config)
    cfg.output_dir = Path(f"/tmp/label_cfg_{os.getpid()}")   # validate() refuses an existing training output dir; nothing is written
    if hasattr(cfg, "validate"):
        cfg.validate()
    pc = cfg.policy
    g, norm, fail_r, scale = pc.discount, pc.reward_normalization_constant, pc.terminal_failure_reward, pc.advantage_scaling
    device = "cuda"
    pc.device = device
    policy = make_policy(cfg=pc, env_cfg=cfg.env)
    policy.eval()
    pre, _ = make_pi05_full_processors_with_upgrade(cfg, dataset=None, is_main_process=True)
    policy.preprocessor = pre
    print(f"critic from {pc.critic_pretrained_path}; discount={g} norm={norm} fail={fail_r} scaling={scale}", flush=True)

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    eps = [p for p in sorted(glob.glob(os.path.join(os.path.expanduser(args.archive), "episode_*.npz")), key=os.path.getmtime)
           if all(os.path.exists(p[:-4] + f".{c}.mp4") for c in CAMERAS)]
    if args.limit:
        eps = eps[-args.limit:]
    summary = []
    for p in eps:
        t0 = time.time()
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if meta["outcome"] not in ("success", "failure"):
            continue
        n = int(meta["steps"])
        state = torch.from_numpy(z["state"].astype(np.float32))
        interv = z["is_intervention"].astype(bool)
        vids = {c: _decode_video(_video_path(Path(p), c)) for c in CAMERAS}
        ret, ok = mc_returns(n, meta["outcome"], g, norm, fail_r)
        values = np.zeros(n, dtype=np.float64)
        for s in range(0, n, args.batch):
            e = min(n, s + args.batch)
            b = e - s
            obs = {f"observation.images.{c}": torch.from_numpy(vids[c][s:e]).permute(0, 3, 1, 2).float().div_(255.0).to(device)
                   for c in CAMERAS}
            obs["observation.state"] = state[s:e].to(device)
            actions = torch.zeros(b, K, 16, device=device)
            zeros = torch.zeros(b, device=device)
            with torch.no_grad():
                fb = preprocess_batch_for_pi05(policy=policy, observations=obs, next_observations=obs, actions=actions,
                                               rewards=zeros, done=zeros, task=pc.task)
                fb["mc_return"] = torch.from_numpy(ret[s:e]).float().to(device)   # MC branch: returns V(s) only
                fb["mc_mask"] = torch.ones(b, device=device)
                v = policy.forward(fb, model="critic")["critic_values"]
            values[s:e] = v.float().view(-1).cpu().numpy()
        adv = ret - values
        adv[interv] = 1.0
        squashed = np.tanh(adv / scale)
        positive = squashed >= 0.35
        np.savez(out / (Path(p).stem + ".labels.npz"), mc_return=ret, value=values, advantage=adv, squashed=squashed,
                 positive=positive, intervention=interv, outcome=meta["outcome"])
        free = ~interv
        rec = dict(episode=Path(p).name, outcome=meta["outcome"], steps=n, intervention_frac=float(interv.mean()),
                   positive_frac_all=float(positive.mean()),
                   positive_frac_policy=float(positive[free].mean()) if free.any() else None,
                   value_mean=float(values.mean()), mc_mean=float(ret.mean()), seconds=round(time.time() - t0, 1))
        summary.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"done: {len(summary)} episodes -> {out}", flush=True)


if __name__ == "__main__":
    main()
