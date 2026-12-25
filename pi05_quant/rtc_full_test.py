"""Validate full-Jacobian RTC on the real round2 model with the deployment's RTC params (fps30, horizon30, ONES, w=10)."""
import json, time, numpy as np, torch
from common import *; import rtc_full_jacobian as RF
from metrics import metrics
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.configs import RTCAttentionSchedule
import lerobot.policies.rtc.modeling_rtc as M
print("RTC impl:", M.__file__)
cfg = load_cfg(); cfg.pretrained_path = str(CKPT)
cfg.rtc_config = RTCConfig(enabled=True, execution_horizon=30, max_guidance_weight=10.0, prefix_attention_schedule=RTCAttentionSchedule.ONES)
ds = LeRobotDataset(REPO, root=DATA); policy = make_policy(cfg, ds_meta=ds.meta); policy.init_rtc_processor()
policy.model.gradient_checkpointing_disable(); policy = policy.to("cuda").eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=str(CKPT), dataset_stats=ds.meta.stats,
    preprocessor_overrides={"device_processor": {"device": "cuda"}, "tokenizer_processor": {"tokenizer_name": str(TOK)}})
idx = json.load(open("out/bf16/frames.json"))[:20]; DELAY = 5
ins = []
for di in idx:
    obs = pre(make_obs(ds[di])); g = torch.Generator(device="cuda").manual_seed(1000 + di)
    ins.append((obs, torch.randn((1, 50, 32), generator=g, device="cuda")))
CORR = []
def run(patched, check=False):
    (RF.apply if patched else RF.revert)(); outs, ts, chk = [], [], []
    for obs, noise in ins:
        with torch.no_grad(): raw = policy.predict_action_chunk(obs, noise=noise)
        kw = dict(inference_delay=DELAY, prev_chunk_left_over=raw[0, DELAY:].clone(), execution_horizon=30)
        if check and not chk:   # independent verification on the first frame, step by step
            proc = policy.model.rtc_processor; real = proc.denoise_step; log = []
            def spy(*a, **k):
                out = real(*a, **k); log.append((k["x_t"].detach().clone(), k["time"], k["original_denoise_step_partial"], k["prev_chunk_left_over"], k["inference_delay"], k["execution_horizon"])); return out
            proc.denoise_step = spy
            _og = torch.autograd.grad; corr_log = []
            def gspy(o, i, go, **k):
                r = _og(o, i, go, **k); corr_log.append(r[0].detach().clone()); return r
            torch.autograd.grad = gspy
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad(): out = policy.predict_action_chunk(obs, noise=noise, **kw)
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
        if check and not chk:
            proc.denoise_step = real; torch.autograd.grad = _og; chk.append(log); CORR.extend(corr_log)
        outs.append(post(out)[0].float().cpu().numpy())
    return np.stack(outs), float(np.mean(ts[2:])), chk
simp, t_s, _ = run(False)
full, t_f, chk = run(True, check=True)
print(f"latency  simplified: {t_s:.1f} ms | full Jacobian: {t_f:.1f} ms (delay@30Hz: {int(np.ceil(t_s/33.3))} -> {int(np.ceil(t_f/33.3))} steps)")
print("chunk difference full vs simplified:", {k: round(v, 3) for k, v in metrics(full, simp).items()})
# ---- independent check of the correction at denoise step 0 and 5 (functional.vjp through the real model)
print("\nindependent vjp check (torch.autograd.functional.vjp vs patched correction):")
proc = policy.model.rtc_processor
for si in (0, 5):
    x, t, partial, left, delay, eh = chk[0][si]
    L = left.unsqueeze(0) if left.dim() == 2 else left
    if L.shape[1] < x.shape[1] or L.shape[2] < x.shape[2]:
        pad = torch.zeros_like(x); pad[:, :L.shape[1], :L.shape[2]] = L; L = pad
    w = proc.get_prefix_weights(delay, min(eh, left.shape[0]), x.shape[1]).to(x.device)[None, :, None]
    f = lambda z: z - t * partial(z)
    with torch.enable_grad():
        x1 = f(x); err = ((L - x1) * w).detach()
        _, vjp = torch.autograd.functional.vjp(f, x.clone(), err)
    print(f"  step {si}: |patched correction - vjp| max = {(CORR[si] - vjp).abs().max().item():.2e}  |  |vjp - err| max = {(vjp - err).abs().max().item():.4f}   (|err| max = {err.abs().max().item():.4f}) -> Jacobian term is {'ACTIVE' if (vjp-err).abs().max()>1e-4 else 'zero'}")
