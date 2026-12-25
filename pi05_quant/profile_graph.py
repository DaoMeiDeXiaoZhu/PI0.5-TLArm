"""Read-only kernel profile of the deployed pipeline (FP8 Gemma + bf16 vision + compile + whole graph, plain pass)."""
import json, re, collections, torch
from common import *; from fp8linear import convert
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.configs import RTCAttentionSchedule
cfg = load_cfg(); cfg.pretrained_path = str(CKPT)
cfg.rtc_config = RTCConfig(enabled=True, execution_horizon=16, max_guidance_weight=10.0, prefix_attention_schedule=RTCAttentionSchedule.EXP)
ds = LeRobotDataset(REPO, root=DATA); policy = make_policy(cfg, ds_meta=ds.meta); policy.init_rtc_processor()
policy.model.gradient_checkpointing_disable(); policy = policy.to("cuda").eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=str(CKPT), dataset_stats=ds.meta.stats,
    preprocessor_overrides={"device_processor": {"device": "cuda"}, "tokenizer_processor": {"tokenizer_name": str(TOK)}})
di = json.load(open("out/bf16/frames.json"))[0]
obs = pre(make_obs(ds[di])); noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), device="cuda")
pe = policy.model.paligemma_with_expert
pe.paligemma.model.vision_tower.to(torch.bfloat16); pe.paligemma.model.multi_modal_projector.to(torch.bfloat16)
pe.embed_image = lambda image: pe.paligemma.model.get_image_features(image.to(torch.bfloat16)).pooler_output.to(image.dtype)
convert(pe.paligemma.model.language_model); policy.requires_grad_(False)
import os
if os.environ.get('PI05_FUSED_NORM','0')=='1':
    import triton_norm; triton_norm.install(pe.paligemma.model.language_model)
if os.environ.get('PI05_MERGE_EXPERT','0')=='1':
    import merge_expert; merge_expert.install(pe.gemma_expert.model)
if os.environ.get('PI05_W8_EXPERT','0')=='1':
    import w8a16; w8a16.convert(pe.gemma_expert.model, cfg.chunk_size, name_filter=lambda n: not n.endswith('dense'))
import graphed_rtc; fg = graphed_rtc.install(policy, "default")
with torch.inference_mode():
    for _ in range(3): policy.predict_action_chunk(obs, noise=noise)
    g, _ = fg.graphs["plain"]
    from torch.profiler import profile, ProfilerActivity
    N = 20
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(N): g.replay()
        torch.cuda.synchronize()
ev = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
tot = sum(e.device_time for e in ev) / N / 1e3
print(f"kernels/replay {len(ev)/N:.0f}  sum kernel time/replay {tot:.2f} ms")
def cat(n):
    l = n.lower()
    if "scaled_mm" in l or "cutlass" in l and "fp8" in l or "e4m3" in l: return "fp8_gemm"
    if "_partial_amax" in l or "_quant" in l: return "fp8_act_quant(triton)"
    if "triton" in l:
        for k in ("rms", "norm", "rope", "gelu", "mul", "add", "silu", "softmax", "cat"):
            if k in l: return f"triton_fused:{k}"
        return "triton_fused:other"
    if any(k in l for k in ("gemm", "cublas", "sm80_", "sm90_", "sm120", "xmma", "cutlass", "nvjet")): return "gemm(bf16/fp32)"
    if any(k in l for k in ("flash", "sdpa", "attention", "fmha", "efficient")): return "attention"
    if "copy" in l or "memcpy" in l or "cat" in l: return "copy/cat"
    return "other_elementwise/reduce"
by = collections.defaultdict(lambda: [0.0, 0]); byname = collections.defaultdict(lambda: [0.0, 0])
for e in ev:
    c = cat(e.name); by[c][0] += e.device_time; by[c][1] += 1
    byname[e.name][0] += e.device_time; byname[e.name][1] += 1
print("\n== by category (ms/replay, count/replay) ==")
for c, (t, n) in sorted(by.items(), key=lambda x: -x[1][0]): print(f"{t/N/1e3:7.2f} ms  {100*t/N/1e3/tot:5.1f}%  {n/N:7.0f}  {c}")
print("\n== top 25 kernels ==")
for k, (t, n) in sorted(byname.items(), key=lambda x: -x[1][0])[:25]: print(f"{t/N/1e3:7.3f} ms  {n/N:6.0f}x  {k[:110]}")

# ---- stage attribution: replay order is vision -> prefill -> 10x denoise; take last replay's kernels in time order
last = sorted(ev, key=lambda e: e.time_range.start)[-int(len(ev)/N):]
import pickle
rows = [(e.name, e.device_time, e.time_range.start) for e in last]
pickle.dump(rows, open("out/prof_rows.pkl", "wb"))
print("\n== ordered timeline: segments of 100 kernels (ms, dominant kernels) ==")
for s in range(0, len(rows), 150):
    seg = rows[s:s+150]; c = collections.Counter()
    for n, t, _ in seg: c[cat(n)] += t
    top = ", ".join(f"{k.split(':')[-1][:14]}={v/1e3:.2f}" for k, v in c.most_common(3))
    fl = sum(1 for n, _, _ in seg if "flash" in n or "softmax" in n)
    print(f"[{s:4d}-{s+len(seg):4d}] {sum(t for _,t,_ in seg)/1e3:6.2f} ms  attn_like={fl:3d}  {top}")
