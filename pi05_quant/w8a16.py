"""Weight-only FP8 (W8A16) skinny-M linear in Triton: Y = X[M,K](bf16) @ (Wq[N,K](fp8e4m3) * ws)^T + b.
fp8->bf16 dequant is exact, fp32 accumulation, per-tensor weight scale applied to the accumulator.
Split-K (grid axis 1) writes fp32 partials, a tiny second kernel reduces + scale + bias + cast.
No activation-quant kernels. Exposed as a torch custom op (opaque to torch.compile / CUDA-graph safe)."""
import itertools, torch, torch.nn as nn, triton, triton.language as tl

FP8_MAX = 448.0


@triton.jit
def _gemm(x_ptr, w_ptr, p_ptr, b_ptr, ws_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr, HAS_B: tl.constexpr):
    pn = tl.program_id(0); ps = tl.program_id(1)
    rm = tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    kper = tl.cdiv(K, SPLIT); k0 = ps * kper
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(k0, tl.minimum(k0 + kper, K), BK):
        kk = k + rk
        x = tl.load(x_ptr + rm[:, None] * K + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
        w = tl.load(w_ptr + rn[None, :] * K + kk[:, None], mask=(rn[None, :] < N) & (kk[:, None] < K), other=0.0)
        acc = tl.dot(x, w.to(tl.bfloat16), acc)
    msk = (rm[:, None] < M) & (rn[None, :] < N)
    if SPLIT == 1:      # fused epilogue: weight scale + bias + bf16 cast, no second kernel
        acc = acc * tl.load(ws_ptr)
        if HAS_B: acc += tl.load(b_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
        tl.store(p_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=msk)
    else:
        tl.store(p_ptr + ps * M * N + rm[:, None] * N + rn[None, :], acc, mask=msk)


@triton.jit
def _reduce(p_ptr, b_ptr, ws_ptr, y_ptr, MN, N, SPLIT: tl.constexpr, HAS_B: tl.constexpr, BLOCK: tl.constexpr):
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK); m = o < MN
    s = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(SPLIT): s += tl.load(p_ptr + i * MN + o, mask=m, other=0.0)
    s = s * tl.load(ws_ptr)
    if HAS_B: s += tl.load(b_ptr + (o % N), mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + o, s.to(tl.bfloat16), mask=m)


def _launch(x2, wq, ws, bias, BN, BK, SPLIT, stages):
    M, K = x2.shape; N = wq.shape[0]; BM = max(16, triton.next_power_of_2(M)); dev = x2.device
    b = bias if bias is not None else ws
    if SPLIT == 1:
        y = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        _gemm[(triton.cdiv(N, BN), 1)](x2, wq, y, b, ws, M, N, K, BM=BM, BN=BN, BK=BK, SPLIT=1, HAS_B=bias is not None, num_warps=4, num_stages=stages)
        return y
    p = torch.empty(SPLIT, M, N, device=dev, dtype=torch.float32)
    _gemm[(triton.cdiv(N, BN), SPLIT)](x2, wq, p, b, ws, M, N, K, BM=BM, BN=BN, BK=BK, SPLIT=SPLIT, HAS_B=False, num_warps=4, num_stages=stages)
    y = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
    _reduce[(triton.cdiv(M * N, 1024),)](p, b, ws, y, M * N, N, SPLIT=SPLIT, HAS_B=bias is not None, BLOCK=1024)
    return y


@torch.library.custom_op("pi05::w8a16", mutates_args=())
def w8a16_op(x2: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, bias: torch.Tensor | None, BN: int, BK: int, SPLIT: int, stages: int) -> torch.Tensor:
    return _launch(x2, wq, ws, bias, BN, BK, SPLIT, stages)


@w8a16_op.register_fake
def _(x2, wq, ws, bias, BN, BK, SPLIT, stages):
    return x2.new_empty(x2.shape[0], wq.shape[0], dtype=torch.bfloat16)


_flush = {}
def tune(x2, wq, ws, bias):
    """Pick (BN,BK,SPLIT,stages) with a COLD L2 (flush 256MB before every timed call) -- the real model streams ~215MB of weights per step."""
    dev = x2.device
    if dev not in _flush: _flush[dev] = torch.empty(256 * 2**20, dtype=torch.uint8, device=dev)
    best = None
    for BN, BK, SP, st in itertools.product((16, 32, 64), (128, 256), (1, 2, 4, 8), (3, 4)):
        try:
            for _ in range(2): _launch(x2, wq, ws, bias, BN, BK, SP, st)
            ts = []
            for _ in range(8):
                _flush[dev].zero_(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                a.record(); _launch(x2, wq, ws, bias, BN, BK, SP, st); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
            t = sorted(ts)[len(ts) // 2]
            if best is None or t < best[0]: best = (t, (BN, BK, SP, st))
        except Exception:
            continue
    return best[1], best[0]


_cfg = {}


class W8A16Linear(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        w = lin.weight.data; s = w.float().abs().amax().clamp_min(1e-8) / FP8_MAX
        self.register_buffer("wq", (w.float() / s).to(torch.float8_e4m3fn).contiguous())
        self.register_buffer("ws", s.reshape(1).float())
        self.register_buffer("bias", None if lin.bias is None else lin.bias.data.to(torch.bfloat16).clone())
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.register_buffer("_dtype_tag", torch.empty(0, dtype=lin.weight.dtype), persistent=False)
        self.cfg = None

    @property
    def weight(self): return self._dtype_tag

    def prepare(self, M):
        key = (M, self.out_features, self.in_features)
        if key not in _cfg:
            x = torch.randn(M, self.in_features, device=self.wq.device, dtype=torch.bfloat16)
            _cfg[key] = tune(x, self.wq, self.ws, self.bias)[0]
        self.cfg = _cfg[key]

    def forward(self, x):
        shp = x.shape; x2 = x.reshape(-1, shp[-1]).to(torch.bfloat16).contiguous()
        assert self.cfg is not None, "call prepare(M) first"
        y = w8a16_op(x2, self.wq, self.ws, self.bias, *self.cfg)
        return y.to(x.dtype).reshape(*shp[:-1], self.out_features)


def convert(model_root, M, name_filter=lambda n: True):
    done = 0
    for pname, parent in list(model_root.named_modules()):
        for cname, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and name_filter(f"{pname}.{cname}") and child.in_features % 16 == 0 and child.out_features % 16 == 0:
                m = W8A16Linear(child); setattr(parent, cname, m); m.prepare(M); done += 1
    return done
