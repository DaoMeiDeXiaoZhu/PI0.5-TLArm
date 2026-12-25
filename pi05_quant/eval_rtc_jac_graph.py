"""Full-Jacobian RTC: eager (patched lerobot) vs CUDA graph (forward+backward recorded). Unquantized bf16 model, deployment RTC params."""
import argparse, json, time, numpy as np, torch
from common import *; from metrics import metrics; import rtc_full_jacobian as RF
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.configs import RTCAttentionSchedule
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=30); ap.add_argument("--delay", type=int, default=5)
ap.add_argument("--compile", default=""); ap.add_argument("--compile-prefill", action="store_true"); ap.add_argument("--vision-bf16", action="store_true"); ap.add_argument("--out", default="out/rtc_jac_graph")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
cfg = load_cfg(); cfg.pretrained_path = str(CKPT)
cfg.rtc_config = RTCConfig(enabled=True, execution_horizon=30, max_guidance_weight=10.0, prefix_attention_schedule=RTCAttentionSchedule.ONES)
ds = LeRobotDataset(REPO, root=DATA); policy = make_policy(cfg, ds_meta=ds.meta); policy.init_rtc_processor()
policy.model.gradient_checkpointing_disable(); policy = policy.to("cuda").eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=str(CKPT), dataset_stats=ds.meta.stats,
    preprocessor_overrides={"device_processor": {"device": "cuda"}, "tokenizer_processor": {"tokenizer_name": str(TOK)}})
idx = json.load(open("out/bf16/frames.json"))[:a.n]; D = a.delay
ins, ks, ref, ref_t = [], [], [], []
RF.apply()                                                   # eager FULL-Jacobian reference
for di in idx:
    obs = pre(make_obs(ds[di])); g = torch.Generator(device="cuda").manual_seed(1000 + di)
    noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=g, device="cuda"); ins.append((obs, noise))
    with torch.no_grad(): raw = policy.predict_action_chunk(obs, noise=noise)
    k = dict(inference_delay=D, prev_chunk_left_over=raw[0, D:].clone(), execution_horizon=30); ks.append(k)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad(): out = policy.predict_action_chunk(obs, noise=noise, **k)
    torch.cuda.synchronize(); ref_t.append((time.perf_counter() - t0) * 1e3); ref.append(post(out)[0].float().cpu().numpy())
ref = np.stack(ref)
RF.revert()                                                  # graph path implements the math itself
pe = policy.model.paligemma_with_expert
if a.vision_bf16:
    pe.paligemma.model.vision_tower.to(torch.bfloat16); pe.paligemma.model.multi_modal_projector.to(torch.bfloat16)
    pe.embed_image = lambda image: pe.paligemma.model.get_image_features(image.to(torch.bfloat16)).pooler_output.to(image.dtype)
policy.requires_grad_(False); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
import graphed_rtc; fg = graphed_rtc.install(policy, a.compile or None, jacobian=True, compile_prefill=a.compile_prefill)
outs, ts = [], []
for (obs, noise), k in zip(ins, ks):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad(): out = policy.predict_action_chunk(obs, noise=noise, **k)
    torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3); outs.append(post(out)[0].float().cpu().numpy())
res = {"compile_prefill": a.compile_prefill, "compile": a.compile, "vision_bf16": a.vision_bf16, "batched_vision": os.environ.get("PI05_BATCHED_VISION", "1"),
       "eager_full_ms": float(np.mean(ref_t[3:])), "graph_full_ms": float(np.mean(ts[3:])), "graph_full_p95_ms": float(np.percentile(ts[3:], 95)),
       "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "graph_vs_eager_full": metrics(np.stack(outs), ref)}
json.dump(res, open(f"{a.out}/result.json", "w"), indent=2); print(json.dumps(res, indent=2))
