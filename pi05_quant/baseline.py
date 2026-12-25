"""Step 1: BF16 baseline. Saves reference action chunks (fixed noise) + latency + memory."""
import argparse, json, time, numpy as np, torch
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--out", default="out/bf16")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

cfg, ds, policy, pre, post = load_policy()
torch.cuda.synchronize()
mem_load = torch.cuda.memory_allocated() / 2**30
idx = pick_frames(ds, a.n)
json.dump(idx, open(f"{a.out}/frames.json", "w"))
timer = StageTimer(policy.model)

chunks, e2e = [], []
with torch.inference_mode():
    for i, di in enumerate(idx):
        item = ds[di]
        obs = pre(make_obs(item))
        g = torch.Generator(device="cuda").manual_seed(1000 + di)
        noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=g, device="cuda")
        if i == a.warmup:  # drop warmup timings
            for v in timer.t.values(): v.clear()
            e2e.clear(); torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        ch = post(policy.predict_action_chunk(obs, noise=noise))
        torch.cuda.synchronize(); e2e.append((time.perf_counter() - t0) * 1e3)
        chunks.append(ch[0].float().cpu().numpy())
n = len(idx) - a.warmup
res = {"weights_gib": mem_load, "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
       "e2e_ms_mean": float(np.mean(e2e)), "e2e_ms_p95": float(np.percentile(e2e, 95)),
       "stages_ms": timer.summary(n), "n_frames": len(idx)}
np.save(f"{a.out}/chunks.npy", np.stack(chunks))
json.dump(res, open(f"{a.out}/latency.json", "w"), indent=2)
print(json.dumps(res, indent=2))
