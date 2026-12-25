import sys, torch, torch.nn as nn
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.configs import RTCAttentionSchedule
import lerobot.policies.rtc.modeling_rtc as M
print("RTC impl:", M.__file__)
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(16, 64), nn.Tanh(), nn.Linear(64, 16))   # velocity field with strong x-dependence
for p in net.parameters(): p.requires_grad_(True)                      # same as the real policy (813/813 params require grad)
cfg = RTCConfig(enabled=True, execution_horizon=16, max_guidance_weight=10.0, prefix_attention_schedule=RTCAttentionSchedule.EXP)
proc = RTCProcessor(cfg)
x = torch.randn(1, 50, 16); left = torch.randn(1, 50, 16); t = 0.6
seen = {}
orig = torch.autograd.grad
def spy(o, i, go, **k):
    r = orig(o, i, go, **k); seen["corr"], seen["err"] = r[0].detach(), go.detach(); return r
torch.autograd.grad = spy
out = proc.denoise_step(x_t=x, prev_chunk_left_over=left, inference_delay=2, time=t,
                        original_denoise_step_partial=lambda z: net(z), execution_horizon=16)
torch.autograd.grad = orig
# ground truth: vjp THROUGH the network of x1 = x - t*v(x)
xx = x.clone().requires_grad_(True); x1 = xx - t * net(xx)
true = orig(x1, xx, seen["err"])[0]
print("max|correction - err|       :", (seen["corr"] - seen["err"]).abs().max().item(), "  <- 0 means NO Jacobian")
print("max|correction - true vjp|  :", (seen["corr"] - true).abs().max().item(), "  <- paper-style guidance")
print("max|err|                    :", seen["err"].abs().max().item())
