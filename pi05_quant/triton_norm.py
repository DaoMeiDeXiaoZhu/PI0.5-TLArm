"""Fused Gemma RMSNorm + dynamic per-tensor FP8 quantization (2 Triton kernels replace ~6 norm kernels + 2 quant kernels per consumer).
Semantics = PiGemmaRMSNorm (non-adaptive): y = bf16( x_f32 * rsqrt(mean(x_f32^2)+eps) * (1+w_f32) ); q = fp8(y/scale), scale = max|y| / 448."""
import torch, triton, triton.language as tl


@triton.jit
def _rms_rowmax(x_ptr, w_ptr, y_ptr, rmax_ptr, D, eps, BLOCK_D: tl.constexpr):
    r = tl.program_id(0)
    o = tl.arange(0, BLOCK_D); m = o < D
    x = tl.load(x_ptr + r * D + o, mask=m, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / D
    rs = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + o, mask=m, other=0.0).to(tl.float32)
    y = ((x * rs) * (1.0 + w)).to(tl.bfloat16)
    tl.store(y_ptr + r * D + o, y, mask=m)
    tl.store(rmax_ptr + r, tl.max(tl.abs(y.to(tl.float32)), axis=0))


@triton.jit
def _quant_rows(y_ptr, q_ptr, rmax_ptr, scale_ptr, D, R, BLOCK_D: tl.constexpr, PB: tl.constexpr):
    r = tl.program_id(0)
    p = tl.arange(0, PB)
    amax = tl.max(tl.load(rmax_ptr + p, mask=p < R, other=0.0), axis=0)
    scale = tl.maximum(amax, 1e-8) / 448.0
    if r == 0:
        tl.store(scale_ptr, scale)
    o = tl.arange(0, BLOCK_D); m = o < D
    y = tl.load(y_ptr + r * D + o, mask=m, other=0.0).to(tl.float32)
    tl.store(q_ptr + r * D + o, (y / scale).to(tl.float8e4nv), mask=m)


_rmax = {}


def rmsnorm_quant(x2d, weight, eps):
    """x2d: [R, D] bf16 contiguous. Returns (y_bf16, q_fp8, scale[1,1])."""
    R, D = x2d.shape; dev = x2d.device
    if dev not in _rmax or _rmax[dev].numel() < R: _rmax[dev] = torch.empty(max(R, 4096), device=dev, dtype=torch.float32)
    rmax = _rmax[dev]
    y = torch.empty_like(x2d); q = torch.empty(R, D, device=dev, dtype=torch.float8_e4m3fn)
    scale = torch.empty((1, 1), device=dev, dtype=torch.float32)
    BD = triton.next_power_of_2(D)
    _rms_rowmax[(R,)](x2d, weight, y, rmax, D, eps, BLOCK_D=BD)
    _quant_rows[(R,)](y, q, rmax, scale, D, R, BLOCK_D=BD, PB=triton.next_power_of_2(R))
    return y, q, scale


def install(language_model):
    """Patch the (non-adaptive) Gemma norms of the VLM so each emits y plus its FP8 quantization once; the following
    FP8Linear layers (q/k/v, gate/up) reuse it instead of re-quantizing the same tensor."""
    import types, fp8linear
    n = 0
    for layer in language_model.layers:
        for norm in (layer.input_layernorm, layer.post_attention_layernorm):
            if getattr(norm, "dense", None) is not None: continue
            orig = norm.forward
            def fwd(self, x, cond=None, _orig=orig):
                if cond is not None or x.dtype != torch.bfloat16 or not x.is_cuda: return _orig(x, cond)
                D = x.shape[-1]
                y, q, s = rmsnorm_quant(x.reshape(-1, D).contiguous(), self.weight, self.eps)
                y = y.reshape(x.shape); fp8linear._PRE[0], fp8linear._PRE[1], fp8linear._PRE[2] = y, q, s
                return y, None
            norm.forward = types.MethodType(fwd, norm); n += 1
    return n
