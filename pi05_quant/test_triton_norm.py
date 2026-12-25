import torch, time
from triton_norm import rmsnorm_quant
from fp8linear import quant_act
torch.manual_seed(0); dev = "cuda"
def ref_norm(x, w, eps):   # == PiGemmaRMSNorm.forward (non-adaptive)
    var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
    n = x * torch.rsqrt(var + eps)
    return (n * (1.0 + w.float())).type_as(x)
def bench(f, n=200):
    for _ in range(10): f()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e6
for R, D in [(968, 2048), (1, 2048), (256, 2048)]:
    for scale_x in (1.0, 30.0):
        x = (torch.randn(R, D, device=dev) * scale_x).bfloat16(); w = (torch.randn(D, device=dev) * 0.3).bfloat16()
        y0 = ref_norm(x, w, 1e-6); q0, s0 = quant_act(y0)
        y1, q1, s1 = rmsnorm_quant(x, w, 1e-6)
        ne = (y0 != y1).sum().item(); qe = (q0.view(torch.uint8) != q1.view(torch.uint8)).sum().item()
        print(f"R={R:4d} xscale={scale_x:4.0f}: y mismatches {ne}/{y0.numel()}  max|dy|={(y0.float()-y1.float()).abs().max():.3g}  scale {s0.item():.6g} vs {s1.item():.6g}  q mismatches {qe}")
x = torch.randn(968, 2048, device=dev).bfloat16(); w = torch.randn(2048, device=dev).bfloat16()
ref = lambda: (lambda y: [quant_act(y) for _ in range(3)])(ref_norm(x, w, 1e-6))   # norm + 3 consumers' quant (q,k,v)
fus = lambda: rmsnorm_quant(x, w, 1e-6)
print(f"reference norm+3xquant: {bench(ref):.1f} us   fused: {bench(fus):.1f} us")
