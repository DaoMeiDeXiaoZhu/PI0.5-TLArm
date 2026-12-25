"""FP8 Linear with fused (Triton) dynamic per-tensor activation quantization + torch._scaled_mm."""
import torch, torch.nn as nn, triton, triton.language as tl

FP8_MAX = 448.0
BLOCK = 4096


@triton.jit
def _partial_amax(x_ptr, part_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0).to(tl.float32)
    tl.store(part_ptr + pid, tl.max(tl.abs(x), axis=0))


@triton.jit
def _quant(x_ptr, q_ptr, part_ptr, scale_ptr, n, nparts, BLOCK: tl.constexpr, PBLOCK: tl.constexpr):
    pid = tl.program_id(0)
    po = tl.arange(0, PBLOCK)
    amax = tl.max(tl.load(part_ptr + po, mask=po < nparts, other=0.0), axis=0)
    scale = tl.maximum(amax, 1e-8) / 448.0
    if pid == 0:
        tl.store(scale_ptr, scale)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0).to(tl.float32)
    tl.store(q_ptr + offs, (x / scale).to(tl.float8e4nv), mask=offs < n)


_part = {}


def quant_act(x2d):
    n = x2d.numel(); nparts = triton.cdiv(n, BLOCK)
    dev = x2d.device
    key = dev
    if key not in _part or _part[key].numel() < nparts:
        _part[key] = torch.empty(max(nparts, 8192), device=dev, dtype=torch.float32)
    part = _part[key]
    q = torch.empty_like(x2d, dtype=torch.float8_e4m3fn)
    scale = torch.empty((1, 1), device=dev, dtype=torch.float32)
    x2d = x2d.contiguous()
    _partial_amax[(nparts,)](x2d, part, n, BLOCK=BLOCK)
    _quant[(nparts,)](x2d, q, part, scale, n, nparts, BLOCK=BLOCK, PBLOCK=triton.next_power_of_2(nparts))
    return q, scale


_PRE = [None, None, None]   # (activation object, fp8 q, scale) pre-quantized by a fused producer (triton_norm)


class FP8Linear(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        w = lin.weight.data
        s = w.float().abs().amax().clamp_min(1e-8) / FP8_MAX
        self.register_buffer("wq", (w.float() / s).to(torch.float8_e4m3fn))      # [out,in]
        self.register_buffer("ws", s.reshape(1, 1).float())
        self.register_buffer('bias', None if lin.bias is None else lin.bias.data.to(torch.bfloat16).clone())
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.register_buffer('_dtype_tag', torch.empty(0, dtype=lin.weight.dtype), persistent=False)

    @property
    def weight(self):  # model code only inspects .weight.dtype; expose the original dtype, no data
        return self._dtype_tag

    def forward(self, x):
        shp = x.shape; x2 = x.reshape(-1, shp[-1])
        if _PRE[0] is x: q, sa = _PRE[1], _PRE[2]      # shared quantization (q/k/v and gate/up read the same tensor)
        else: q, sa = quant_act(x2)
        y = torch._scaled_mm(q, self.wq.t(), scale_a=sa, scale_b=self.ws, bias=self.bias, out_dtype=torch.bfloat16).to(x.dtype)
        return y.reshape(*shp[:-1], self.out_features)


def convert(model_root, name_filter=lambda n: True):
    """Replace nn.Linear (dims %16==0) under model_root by FP8Linear. Returns (#converted, #skipped)."""
    done = skip = 0
    for pname, parent in list(model_root.named_modules()):
        for cname, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and name_filter(f"{pname}.{cname}"):
                if child.in_features % 16 or child.out_features % 16:
                    skip += 1; continue
                setattr(parent, cname, FP8Linear(child)); done += 1
    return done, skip
