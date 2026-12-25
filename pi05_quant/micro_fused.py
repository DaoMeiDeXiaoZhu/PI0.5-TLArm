import torch, time
from fp8linear import *
def bench(f, n=200):
    for _ in range(20): f()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e6
shapes = [("gemma mlp gate prefill", 1000, 2048, 16384), ("gemma mlp down prefill", 1000, 16384, 2048),
          ("gemma q_proj   prefill", 1000, 2048, 2048), ("expert mlp gate denoise", 50, 1024, 4096),
          ("expert mlp down denoise", 50, 4096, 1024), ("siglip fc1", 256, 1152, 4304), ("siglip fc2", 256, 4304, 1152)]
for name, M, K, N in shapes:
    lin = torch.nn.Linear(K, N, bias=False).cuda().bfloat16()
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    f8 = FP8Linear(lin)
    ref = lin(x).float(); y = f8(x).float()
    rel = ((y - ref).norm() / ref.norm()).item()
    print(f"{name}: bf16 {bench(lambda: lin(x)):6.1f}us | fused fp8 {bench(lambda: f8(x)):6.1f}us | relerr {rel:.4f}")
