"""3a: BF16 vs FP8 (torch._scaled_mm) for representative pi0.5 Linear shapes on RTX 5090."""
import torch, time
dev = "cuda"
print(torch.__version__, torch.cuda.get_device_capability())

def bench(f, n=200):
    for _ in range(20): f()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e6  # us

# (name, M tokens, in, out)
shapes = [("gemma mlp gate  prefill", 1000, 2048, 16384), ("gemma mlp down  prefill", 1000, 16384, 2048),
          ("gemma q_proj    prefill", 1000, 2048, 2048),
          ("expert mlp gate denoise", 50, 1024, 4096), ("expert mlp down denoise", 50, 4096, 1024),
          ("siglip mlp fc1  vision", 256, 1152, 4304), ("siglip mlp fc2  vision", 256, 4304, 1152)]
for mode in ("tensorwise", "rowwise"):
    print(f"\n== scale mode: {mode}")
    for name, M, K, N in shapes:
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
        t_bf = bench(lambda: torch.nn.functional.linear(x, w))
        wq_s = w.float().abs().amax() / 448 if mode == "tensorwise" else w.float().abs().amax(1, keepdim=True) / 448
        wq = (w.float() / wq_s).to(torch.float8_e4m3fn)
        def fp8():
            xs = x.float().abs().amax() / 448 if mode == "tensorwise" else x.float().abs().amax(1, keepdim=True) / 448
            xq = (x.float() / xs).to(torch.float8_e4m3fn)
            sa = xs.reshape(1, 1) if mode == "tensorwise" else xs
            sb = wq_s.reshape(1, 1) if mode == "tensorwise" else wq_s.reshape(1, N)
            return torch._scaled_mm(xq, wq.t(), scale_a=sa.float(), scale_b=sb.float(), out_dtype=torch.bfloat16)
        try:
            y = fp8(); t_f8 = bench(fp8)
            # matmul only (pre-quantized input) to isolate kernel speed
            xs0 = x.float().abs().amax() / 448 if mode == "tensorwise" else x.float().abs().amax(1, keepdim=True) / 448
            xq0 = (x.float() / xs0).to(torch.float8_e4m3fn)
            sa0 = xs0.reshape(1, 1).float() if mode == "tensorwise" else xs0.float()
            sb0 = (wq_s.reshape(1, 1) if mode == "tensorwise" else wq_s.reshape(1, N)).float()
            t_mm = bench(lambda: torch._scaled_mm(xq0, wq.t(), scale_a=sa0, scale_b=sb0, out_dtype=torch.bfloat16))
            ref = torch.nn.functional.linear(x, w).float()
            rel = ((y.float() - ref).norm() / ref.norm()).item()
            print(f"{name}: bf16 {t_bf:7.1f}us | fp8 incl. act-quant {t_f8:7.1f}us | fp8 kernel only {t_mm:7.1f}us | relerr {rel:.4f}")
        except Exception as e:
            print(f"{name}: FAILED {type(e).__name__}: {str(e)[:120]}")
