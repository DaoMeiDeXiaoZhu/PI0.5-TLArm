"""Precompute the timestep-only AdaRMS conditioning of the action expert.
cond_i = silu(time_mlp_out(silu(time_mlp_in(sinusoid(t_i))))) and every expert norm's modulation = norm.dense(cond_i)
depend ONLY on the (fixed) denoise timestep t_i, never on x_t, so they are constants per step. We compute them once
(with the exact original code path), keep a [n_steps, B, total] table, and per step do ONE D2D copy into a static buffer
that all 37 expert norms read as views. Removes 2 time-MLP gemv + 37 dense gemv per step (+ sinusoid) from every denoise step.
Works for the Jacobian path too (modulation is independent of x_t, so no gradient is lost)."""
import types, torch
import torch.nn.functional as F
from lerobot.policies.pi05.modeling_pi05 import create_sinusoidal_pos_embedding


def _expert_norms(m):
    e = m.paligemma_with_expert.gemma_expert.model
    out = []
    for l in e.layers: out += [l.input_layernorm, l.post_attention_layernorm]
    return out + [e.norm]


@torch.no_grad()
def install(m, times, dtype):
    norms = _expert_norms(m); b = times[0].shape[0]
    rows = []
    for t in times:                                   # identical op sequence to embed_suffix / PiGemmaRMSNorm.forward
        te = create_sinusoidal_pos_embedding(t, m.action_in_proj.out_features, min_period=m.config.min_period,
                                             max_period=m.config.max_period, device=t.device).type(dtype=t.dtype)
        cond = F.silu(m.time_mlp_out(F.silu(m.time_mlp_in(te))))
        rows.append(torch.cat([n.dense(cond) for n in norms], dim=-1))
    table = torch.stack(rows)                         # [n, B, total]
    cur = table[0].clone(); off = 0
    for n in norms:
        w = 3 * n.dim
        n._mod = cur[:, off:off + w]; off += w
        def fwd(self, x, cond=None):
            dtype = x.dtype; normed = self._norm(x)
            scale, shift, gate = self._mod.unsqueeze(1).chunk(3, dim=-1)
            return (normed * (1 + scale.float()) + shift.float()).to(dtype), gate.to(dtype)
        n.forward = types.MethodType(fwd, n)
    emb = m.embed_suffix                              # (already patched by GraphedDenoise) -> drop the time MLP, keep action_in_proj
    dummy_cond = torch.zeros(b, m.action_in_proj.out_features, dtype=dtype, device=table.device)
    def embed_suffix(noisy_actions, timestep):
        e, pad, att, _ = emb(noisy_actions, timestep)  # NOTE: replaced below to skip sinusoid/MLP
        return e, pad, att, dummy_cond
    # rebuild cheaply without the unused time embedding
    chunk = m.config.chunk_size; dev = table.device
    att = torch.tensor([1] + [0] * (chunk - 1), dtype=dtype, device=dev)
    def embed_suffix(noisy_actions, timestep):
        a = m.action_in_proj(noisy_actions); bb, l = a.shape[:2]
        return a, torch.ones(bb, l, dtype=torch.bool, device=dev), att.to(a.dtype)[None, :].expand(bb, chunk), dummy_cond
    m.embed_suffix = embed_suffix
    idx = {id(t): i for i, t in enumerate(times)}
    def wrap(step):
        def stepped(*a, timestep=None, **k):
            cur.copy_(table[idx[id(timestep)]])
            return step(*a, timestep=timestep, **k)
        return stepped
    return wrap, table
