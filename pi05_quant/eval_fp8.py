"""3b: real FP8 model. Latency (eager) + accuracy vs BF16 reference."""
import argparse, json, time, numpy as np, torch
from common import *; from fp8linear import convert; from metrics import metrics
ap = argparse.ArgumentParser(); ap.add_argument("--parts", default="vision,gemma,expert"); ap.add_argument("--out", default="out/fp8_eager")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
cfg, ds, policy, pre, post = load_policy()
pe = policy.model.paligemma_with_expert
roots = {"vision": pe.paligemma.model.vision_tower, "gemma": pe.paligemma.model.language_model, "expert": pe.gemma_expert.model}
for p in a.parts.split(","):
    print(p, "converted/skipped:", convert(roots[p]))
torch.cuda.empty_cache(); torch.cuda.synchronize()
mem = torch.cuda.memory_allocated() / 2**30
idx = json.load(open("out/bf16/frames.json")); ref = np.load("out/bf16/chunks.npy")
timer = StageTimer(policy.model); outs, e2e = [], []
with torch.inference_mode():
    for i, di in enumerate(idx):
        obs = pre(make_obs(ds[di]))
        g = torch.Generator(device="cuda").manual_seed(1000 + di)
        noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=g, device="cuda")
        if i == 5:
            for v in timer.t.values(): v.clear()
            e2e.clear(); torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        ch = post(policy.predict_action_chunk(obs, noise=noise))
        torch.cuda.synchronize(); e2e.append((time.perf_counter() - t0) * 1e3)
        outs.append(ch[0].float().cpu().numpy())
res = {"weights_gib": mem, "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "e2e_ms_mean": float(np.mean(e2e)),
       "stages_ms": timer.summary(len(idx) - 5), "accuracy_vs_bf16": metrics(np.stack(outs), ref)}
json.dump(res, open(f"{a.out}/result.json", "w"), indent=2); print(json.dumps(res, indent=2))
