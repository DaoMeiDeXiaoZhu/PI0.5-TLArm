"""RTC-on: eager BF16 reference (as deployed) vs FP8-Gemma + bf16 vision + whole-pipeline graph."""
import argparse, json, time, numpy as np, torch
from common import *; from fp8linear import convert; from metrics import metrics
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.configs import RTCAttentionSchedule
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=40); ap.add_argument("--delay", type=int, default=2)
ap.add_argument("--no-fp8", action="store_true"); ap.add_argument("--vision-fp32", action="store_true"); ap.add_argument("--compile", default="default"); ap.add_argument("--out", default="out/rtc_graph")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
cfg = load_cfg(); cfg.pretrained_path = str(CKPT)
cfg.rtc_config = RTCConfig(enabled=True, execution_horizon=16, max_guidance_weight=10.0, prefix_attention_schedule=RTCAttentionSchedule.EXP)
ds = LeRobotDataset(REPO, root=DATA); policy = make_policy(cfg, ds_meta=ds.meta); policy.init_rtc_processor()
policy.model.gradient_checkpointing_disable(); policy = policy.to("cuda").eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=str(CKPT), dataset_stats=ds.meta.stats,
    preprocessor_overrides={"device_processor": {"device": "cuda"}, "tokenizer_processor": {"tokenizer_name": str(TOK)}})
idx = json.load(open("out/bf16/frames.json"))[:a.n]
data = []
def kw(raw): return dict(inference_delay=a.delay, prev_chunk_left_over=raw[0, a.delay:].clone(), execution_horizon=16)
# ---- reference: eager BF16 exactly as deployed
ref_g, ref_p, ref_t, ins = [], [], [], []
for di in idx:
    obs = pre(make_obs(ds[di])); g = torch.Generator(device="cuda").manual_seed(1000 + di)
    noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=g, device="cuda"); ins.append((obs, noise))
    with torch.inference_mode(): raw = policy.predict_action_chunk(obs, noise=noise)
    k = kw(raw); torch.cuda.synchronize(); t0 = time.perf_counter()
    out = policy.predict_action_chunk(obs, noise=noise, **k)
    torch.cuda.synchronize(); ref_t.append((time.perf_counter() - t0) * 1e3)
    ref_g.append(post(out)[0].float().cpu().numpy()); ref_p.append(post(raw)[0].float().cpu().numpy()); data.append(k)
ref_g, ref_p = np.stack(ref_g), np.stack(ref_p)
# ---- optimized
pe = policy.model.paligemma_with_expert
if not a.vision_fp32:
    pe.paligemma.model.vision_tower.to(torch.bfloat16); pe.paligemma.model.multi_modal_projector.to(torch.bfloat16)
    pe.embed_image = lambda image: pe.paligemma.model.get_image_features(image.to(torch.bfloat16)).pooler_output.to(image.dtype)
if not a.no_fp8: convert(pe.paligemma.model.language_model)
if os.environ.get('PI05_MERGE_EXPERT','0')=='1':
    import merge_expert; print('merged expert layers:', merge_expert.install(pe.gemma_expert.model))
if os.environ.get('PI05_W8_EXPERT','0')=='1':
    import w8a16; print('w8a16 expert linears:', w8a16.convert(pe.gemma_expert.model, cfg.chunk_size, name_filter=lambda n: not n.endswith('dense')))
if os.environ.get('PI05_FP8_EXPERT','0')=='1': print('fp8 expert:', convert(pe.gemma_expert.model))
if os.environ.get('PI05_FP8_VISION','0')=='1': print('fp8 vision:', convert(pe.paligemma.model.vision_tower), convert(pe.paligemma.model.multi_modal_projector))
if not a.no_fp8 and os.environ.get('PI05_FUSED_NORM','0')=='1':
    import triton_norm; print('fused norms:', triton_norm.install(pe.paligemma.model.language_model))
policy.requires_grad_(False); torch.cuda.empty_cache(); torch.cuda.synchronize()
mem = torch.cuda.memory_allocated() / 2**30; torch.cuda.reset_peak_memory_stats()
import graphed_rtc; fg = graphed_rtc.install(policy, a.compile or None)
og, op, tg, tp = [], [], [], []
for i, (obs, noise) in enumerate(ins):
    for kind in ("plain", "guided"):
        kk = {} if kind == "plain" else data[i]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.inference_mode(): out = policy.predict_action_chunk(obs, noise=noise, **kk)
        torch.cuda.synchronize(); dt = (time.perf_counter() - t0) * 1e3
        (og if kind == "guided" else op).append(post(out)[0].float().cpu().numpy()); (tg if kind == "guided" else tp).append(dt)
res = {"fp8_gemma": not a.no_fp8, "weights_gib": mem, "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
       "ref_eager_bf16_rtc_ms": float(np.mean(ref_t[3:])), "graph_rtc_ms": float(np.mean(tg[3:])), "graph_plain_ms": float(np.mean(tp[3:])),
       "guided_vs_ref_guided": metrics(np.stack(og), ref_g), "plain_vs_ref_plain": metrics(np.stack(op), ref_p)}
bench = {}
for nm in ("plain", "guided"):
    g = fg.graphs[nm][0]; ts = []
    t_end = time.time() + 3
    while time.time() < t_end: g.replay()      # spin clocks up before timing
    for _ in range(300):
        torch.cuda.synchronize(); t0 = time.perf_counter(); g.replay(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
    bench[nm] = {'median': float(np.median(ts)), 'min': float(np.min(ts)), 'p10': float(np.percentile(ts, 10))}
res["bench_median_ms"] = bench; print("BENCH median ms (300 replays):", bench)
np.save(f"{a.out}/guided.npy", np.stack(og)); np.save(f"{a.out}/plain.npy", np.stack(op))
json.dump(res, open(f"{a.out}/result.json", "w"), indent=2); print(json.dumps(res, indent=2))
