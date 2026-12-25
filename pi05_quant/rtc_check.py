"""Check whether RTC 'correction' equals err (i.e. autograd never differentiates through the model)."""
import json, numpy as np, torch
from common import *
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.configs import RTCAttentionSchedule
cfg = load_cfg(); cfg.pretrained_path = str(CKPT)
cfg.rtc_config = RTCConfig(enabled=True, execution_horizon=16, max_guidance_weight=10.0, prefix_attention_schedule=RTCAttentionSchedule.EXP)
ds = LeRobotDataset(REPO, root=DATA); policy = make_policy(cfg, ds_meta=ds.meta); policy.init_rtc_processor()
policy.model.gradient_checkpointing_disable(); policy = policy.to("cuda").eval()
print("params requiring grad:", sum(p.requires_grad for p in policy.parameters()), "/", sum(1 for _ in policy.parameters()))
pre, post = make_pre_post_processors(cfg, pretrained_path=str(CKPT), dataset_stats=ds.meta.stats,
    preprocessor_overrides={"device_processor": {"device": "cuda"}, "tokenizer_processor": {"tokenizer_name": str(TOK)}})
di = json.load(open("out/bf16/frames.json"))[0]; obs = pre(make_obs(ds[di]))
g = torch.Generator(device="cuda").manual_seed(1); noise = torch.randn((1, 50, 32), generator=g, device="cuda")
with torch.inference_mode(): raw = policy.predict_action_chunk(obs, noise=noise)
pad = torch.zeros(50, 16, device="cuda"); pad[:48] = raw[0, 2:]
orig = torch.autograd.grad; rows = []
def spy(outs, ins, go, **kw):
    r = orig(outs, ins, go, **kw); rows.append(((r[0] - go).abs().max().item(), go.abs().max().item())); return r
torch.autograd.grad = spy
policy.predict_action_chunk(obs, noise=noise, inference_delay=2, prev_chunk_left_over=pad, execution_horizon=16)
torch.autograd.grad = orig
for i, (d, m) in enumerate(rows): print(f"step {i}: max|correction - err| = {d:.3e}   (max|err| = {m:.3e})")
