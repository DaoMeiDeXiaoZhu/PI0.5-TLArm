"""Latency with RTC guidance ON (as deployed in junnan/policy_server.py). BF16 vs FP8-Gemma(+bf16 vision)."""
import argparse, json, time, numpy as np, torch
from common import *; from fp8linear import convert
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.configs import RTCAttentionSchedule
ap = argparse.ArgumentParser(); ap.add_argument("--fp8", action="store_true"); ap.add_argument("--vision-bf16", action="store_true")
ap.add_argument("--delay", type=int, default=2); ap.add_argument("--n", type=int, default=40)
a = ap.parse_args()
cfg = load_cfg(); cfg.pretrained_path = str(CKPT)
cfg.rtc_config = RTCConfig(enabled=True, execution_horizon=16, max_guidance_weight=10.0,
                           prefix_attention_schedule=RTCAttentionSchedule.EXP)
ds = LeRobotDataset(REPO, root=DATA)
policy = make_policy(cfg, ds_meta=ds.meta); policy.init_rtc_processor()
policy.model.gradient_checkpointing_disable(); policy = policy.to("cuda").eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=str(CKPT), dataset_stats=ds.meta.stats,
    preprocessor_overrides={"device_processor": {"device": "cuda"}, "tokenizer_processor": {"tokenizer_name": str(TOK)}})
pe = policy.model.paligemma_with_expert
if a.vision_bf16:
    pe.paligemma.model.vision_tower.to(torch.bfloat16); pe.paligemma.model.multi_modal_projector.to(torch.bfloat16)
    pe.embed_image = lambda image: pe.paligemma.model.get_image_features(image.to(torch.bfloat16)).pooler_output.to(image.dtype)
if a.fp8: convert(pe.paligemma.model.language_model)
idx = json.load(open("out/bf16/frames.json"))[:a.n]; ref = np.load("out/bf16/chunks.npy")
# RTC kwargs: leftover = previous chunk's unexecuted tail (here: reference chunk shifted by `delay`), normalized space
ts = []; devs = []
for i, di in enumerate(idx):
    obs = pre(make_obs(ds[di]))
    g = torch.Generator(device="cuda").manual_seed(1000 + di)
    noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=g, device="cuda")
    with torch.inference_mode():  # unguided chunk in normalized space to build a realistic leftover
        raw = policy.predict_action_chunk(obs, noise=noise)
    left = raw[0, a.delay:].clone()
    pad = torch.zeros(cfg.chunk_size, raw.shape[-1], device="cuda"); pad[: left.shape[0]] = left
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out = policy.predict_action_chunk(obs, noise=noise, inference_delay=a.delay, prev_chunk_left_over=pad, execution_horizon=16)
    torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
    devs.append(float((out - raw).abs().mean()))
ts = ts[3:]
print(json.dumps({"fp8_gemma": a.fp8, "vision_bf16": a.vision_bf16, "rtc_e2e_ms_mean": float(np.mean(ts)), "p95": float(np.percentile(ts, 95)),
                  "peak_gib": torch.cuda.max_memory_allocated() / 2**30}, indent=1))
