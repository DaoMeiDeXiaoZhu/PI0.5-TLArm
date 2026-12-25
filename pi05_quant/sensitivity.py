"""Step 2: per-module sensitivity. Fake-quant weights, compare action chunks to the BF16 reference."""
import json, numpy as np, torch
from common import *; from fakequant import *

cfg, ds, policy, pre, post = load_policy()
idx = json.load(open("out/bf16/frames.json")); ref = np.load("out/bf16/chunks.npy")
Q = Quantizer(policy.model)

# pre-process once (identical inputs / noise across configs)
inputs = []
for di in idx:
    g = torch.Generator(device="cuda").manual_seed(1000 + di)
    inputs.append((pre(make_obs(ds[di])), torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=g, device="cuda")))

def run():
    out = []
    with torch.inference_mode():
        for obs, noise in inputs:
            out.append(post(policy.predict_action_chunk(obs, noise=noise))[0].float().cpu().numpy())
    return np.stack(out)

def metrics(p):
    d = p - ref
    pos = np.concatenate([d[..., 0:3], d[..., 8:11]], -1)
    pos_mm = np.linalg.norm(np.stack([d[..., 0:3], d[..., 8:11]], -2), axis=-1) * 1000  # per arm, mm
    ang = []
    for s in (slice(3, 7), slice(11, 15)):
        a, b = p[..., s], ref[..., s]
        a = a.astype(np.float64); b = b.astype(np.float64); a = a / np.linalg.norm(a, axis=-1, keepdims=True); b = b / np.linalg.norm(b, axis=-1, keepdims=True)
        ang.append(np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1))))
    grip = np.abs(d[..., [7, 15]])
    gbin = ((p[..., [7, 15]] > 0.5) != (ref[..., [7, 15]] > 0.5)).mean()
    return {"pos_mm_mean": float(pos_mm.mean()), "pos_mm_p95": float(np.percentile(pos_mm, 95)),
            "rot_deg_mean": float(np.mean(ang)), "rot_deg_p95": float(np.percentile(ang, 95)),
            "grip_mae": float(grip.mean()), "grip_flip_rate": float(gbin)}

configs = {"bf16(check)": {}}
for g in ("vision", "gemma", "expert"):
    for k in ("fp8", "int8", "w4"):
        configs[f"{g}:{k}"] = {g: k}
configs["all:fp8"] = {"vision": "fp8", "gemma": "fp8", "expert": "fp8", "proj": "fp8"}
configs["all:fp8+act"] = {"vision": "fp8a", "gemma": "fp8a", "expert": "fp8a", "proj": "fp8a"}
configs["mixed:v-fp8,g-w4,e-bf16"] = {"vision": "fp8", "gemma": "w4"}
configs["mixed:v-fp8,g-w4,e-fp8"] = {"vision": "fp8", "gemma": "w4", "expert": "fp8"}

res = {}
for name, spec in configs.items():
    Q.apply(spec); r = metrics(run()); res[name] = r
    print(f"{name:28s} pos {r['pos_mm_mean']:6.2f}mm (p95 {r['pos_mm_p95']:6.2f})  rot {r['rot_deg_mean']:5.2f}deg  "
          f"grip_mae {r['grip_mae']:.4f} flip {r['grip_flip_rate']*100:.1f}%", flush=True)
Q.restore()
json.dump(res, open("out/sensitivity.json", "w"), indent=2)
