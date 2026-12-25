import torch, time, triton
import torch.nn as nn, torch.nn.functional as F
from w8a16 import W8A16Linear
torch.manual_seed(0); dev = "cuda"
shapes = {"q 1024->2048": (1024, 2048), "k/v 1024->256": (1024, 256), "o 2048->1024": (2048, 1024),
          "gate/up 1024->4096": (1024, 4096), "down 4096->1024": (4096, 1024)}
def graph_time(f, reps=20, iters=50):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): f()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps): f()
    for _ in range(3): g.replay()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(iters): g.replay()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / iters / reps * 1e6
tot_b = tot_w = 0
for name, (K, N) in shapes.items():
    lin = nn.Linear(K, N).to(dev).bfloat16(); x = torch.randn(1, 50, K, device=dev).bfloat16()
    m8 = W8A16Linear(lin).to(dev); m8.prepare(50)
    with torch.no_grad():
        ref = lin(x); y = m8(x)
        deq = F.linear(x, (m8.wq.float() * m8.ws).bfloat16(), lin.bias)       # same quantized weights, bf16 matmul
        e_q = (y.float() - ref.float()).abs().mean().item() / ref.float().abs().mean().item()
        e_k = (y.float() - deq.float()).abs().max().item()
        nc = max(2, int(256e6 // (lin.weight.numel() * 2)) + 1)
        lins = [lin] + [nn.Linear(K, N).to(dev).bfloat16() for _ in range(nc - 1)]
        m8s = []
        for l in lins:
            q = W8A16Linear(l).to(dev); q.cfg = m8.cfg; m8s.append(q)
        def run_b():
            for l in lins: l(x)
        def run_w():
            for q in m8s: q(x)
        tb = graph_time(run_b, reps=2) / nc; tw = graph_time(run_w, reps=2) / nc
    cfg = dict(zip(('BN','BK','SPLIT','st'), m8.cfg))
    print(f"{name:20s} bf16 {tb:6.1f} us  W8A16 {tw:6.1f} us  ({tb/tw:4.2f}x)  cfg BN{cfg['BN']} BK{cfg['BK']} S{cfg['SPLIT']} st{cfg['st']} | rel.err vs bf16 {e_q:.2e}  max|y - dequant-ref| {e_k:.3g}")
    mult = {"q 1024->2048": 1, "k/v 1024->256": 2, "o 2048->1024": 1, "gate/up 1024->4096": 2, "down 4096->1024": 1}[name]
    tot_b += tb * mult; tot_w += tw * mult
print(f"per layer (7 linears): bf16 {tot_b:.1f} us  W8A16 {tot_w:.1f} us -> x18 layers x10 steps: {tot_b*180/1e3:.2f} ms vs {tot_w*180/1e3:.2f} ms")
