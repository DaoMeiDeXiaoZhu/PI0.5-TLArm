"""Merge the action expert's q/k/v projections into ONE GEMM and gate/up into ONE GEMM (bf16, same math, fewer launches).
Per layer 7 linears -> 4. Only for the plain/Jacobian-free path semantics: autograd still works (plain F.linear)."""
import types, torch, torch.nn as nn, torch.nn.functional as F
from transformers.models.gemma import modeling_gemma as G
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def _attn_forward(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
    input_shape = hidden_states.shape[:-1]; hidden_shape = (*input_shape, -1, self.head_dim)
    q, k, v = F.linear(hidden_states, self._wqkv).split(self._split, dim=-1)
    q = q.view(hidden_shape).transpose(1, 2); k = k.view(hidden_shape).transpose(1, 2); v = v.view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = G.apply_rotary_pos_emb(q, k, cos, sin)
    if past_key_values is not None:
        k, v = past_key_values.update(k, v, self.layer_idx)
    attn = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, G.eager_attention_forward)
    out, w = attn(self, q, k, v, attention_mask, dropout=0.0 if not self.training else self.attention_dropout, scaling=self.scaling, **kwargs)
    return self.o_proj(out.reshape(*input_shape, -1).contiguous()), w


def _mlp_forward(self, x):
    g, u = F.linear(x, self._wgu).chunk(2, dim=-1)
    return self.down_proj(self.act_fn(g) * u)


def _drop(lin):  # free the original weight, keep dtype introspection (.weight.dtype) working
    lin.weight = nn.Parameter(torch.empty(0, dtype=lin.weight.dtype, device=lin.weight.device), requires_grad=False)


@torch.no_grad()
def install(expert_model):
    n = 0
    for layer in expert_model.layers:
        a, m = layer.self_attn, layer.mlp
        assert a.q_proj.bias is None and m.gate_proj.bias is None
        a._wqkv = torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight], 0).contiguous()
        a._split = [a.q_proj.out_features, a.k_proj.out_features, a.v_proj.out_features]
        m._wgu = torch.cat([m.gate_proj.weight, m.up_proj.weight], 0).contiguous()
        for l in (a.q_proj, a.k_proj, a.v_proj, m.gate_proj, m.up_proj): _drop(l)
        a.forward = types.MethodType(_attn_forward, a); m.forward = types.MethodType(_mlp_forward, m); n += 1
    return n
