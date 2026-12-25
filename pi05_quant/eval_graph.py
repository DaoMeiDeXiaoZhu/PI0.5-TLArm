"""3c-1: CUDA-graphed denoise. --fp8 toggles FP8 Linear. Same harness for BF16 / FP8."""
import argparse, json, time, numpy as np, torch
from common import *; from fp8linear import convert; from metrics import metrics; import graphed
ap = argparse.ArgumentParser(); ap.add_argument("--fp8", action="store_true"); ap.add_argument("--full", action="store_true"); ap.add_argument("--compile-vision", action="store_true"); ap.add_argument("--compile", default=""); ap.add_argument("--vision-bf16", action="store_true"); ap.add_argument("--parts", default="vision,gemma,expert"); ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
cfg, ds, policy, pre, post = load_policy()
pe = policy.model.paligemma_with_expert
if a.vision_bf16:
    pe.paligemma.model.vision_tower.to(torch.bfloat16); pe.paligemma.model.multi_modal_projector.to(torch.bfloat16)
    def embed_image(image, _pe=pe):
        f = _pe.paligemma.model.get_image_features(image.to(torch.bfloat16)).pooler_output
        return f.to(image.dtype)
    pe.embed_image = embed_image
if a.fp8:
    roots = {"vision": pe.paligemma.model.vision_tower, "gemma": pe.paligemma.model.language_model, "expert": pe.gemma_expert.model}
    for p_ in a.parts.split(","): convert(roots[p_])
torch.cuda.empty_cache(); torch.cuda.synchronize(); mem = torch.cuda.memory_allocated() / 2**30
if a.compile_vision: pe.paligemma.model.vision_tower.compile()
if a.full:
    import graphed_full; gd = graphed_full.install(policy, a.compile or None); gd.denoise_ms = gd.ms
else:
    gd = graphed.install(policy, a.compile or None)
idx = json.load(open("out/bf16/frames.json")); ref = np.load("out/bf16/chunks.npy")
timer = StageTimer(policy.model, wrap_denoise=False) if not a.full else StageTimer.__new__(StageTimer)
if a.full: timer.t = {}; outs, e2e = [], []
with torch.inference_mode():
    for i, di in enumerate(idx):
        obs = pre(make_obs(ds[di]))
        g = torch.Generator(device="cuda").manual_seed(1000 + di)
        noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=g, device="cuda")
        if i == 5:
            for v in timer.t.values(): v.clear()
            e2e.clear(); gd.denoise_ms.clear(); torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        ch = post(policy.predict_action_chunk(obs, noise=noise))
        torch.cuda.synchronize(); e2e.append((time.perf_counter() - t0) * 1e3)
        outs.append(ch[0].float().cpu().numpy())
n = len(idx) - 5; st = {"model_graph_replay": float(np.mean(gd.denoise_ms))} if a.full else (lambda d: (d.update(denoise=float(np.mean(gd.denoise_ms))), d.pop("total_model"), d)[2])(timer.summary(n))
res = {"full": a.full, "compile_vision": a.compile_vision, "compile": a.compile, "fp8": a.fp8, "vision_bf16": a.vision_bf16, "parts": a.parts if a.fp8 else "", "weights_gib": mem, "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
       "e2e_ms_mean": float(np.mean(e2e)), "stages_ms": st, "accuracy_vs_bf16": metrics(np.stack(outs), ref)}
json.dump(res, open(f"{a.out}/result.json", "w"), indent=2); print(json.dumps(res, indent=2))
