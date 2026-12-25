"""Fake-quant (quantize->dequantize) utilities for per-module sensitivity study."""
import torch, torch.nn as nn

FP8_MAX = 448.0  # e4m3fn


def q_fp8_perchannel(w):  # w: [out,in]
    s = w.float().abs().amax(1, keepdim=True).clamp_min(1e-8) / FP8_MAX
    return ((w.float() / s).to(torch.float8_e4m3fn).float() * s).to(w.dtype)


def q_int_group(w, bits=4, group=128):
    o, i = w.shape
    pad = (-i) % group
    wf = torch.nn.functional.pad(w.float(), (0, pad)).reshape(o, (i + pad) // group, group)
    qmax = 2 ** (bits - 1) - 1
    s = wf.abs().amax(-1, keepdim=True).clamp_min(1e-8) / qmax
    return ((wf / s).round().clamp(-qmax - 1, qmax) * s).reshape(o, i + pad)[:, :i].to(w.dtype)


def q_int8_perchannel(w):
    s = w.float().abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
    return ((w.float() / s).round().clamp(-128, 127) * s).to(w.dtype)


WQ = {"fp8": q_fp8_perchannel, "int8": q_int8_perchannel,
      "w4": lambda w: q_int_group(w, 4, 128), "w6": lambda w: q_int_group(w, 6, 128)}


def act_fp8(x):  # dynamic per-tensor FP8 fake quant
    s = x.float().abs().amax().clamp_min(1e-8) / FP8_MAX
    return ((x.float() / s).to(torch.float8_e4m3fn).float() * s).to(x.dtype)


def groups(model):
    """model = policy.model. Returns {group: [(name, Linear)]}."""
    pe = model.paligemma_with_expert
    roots = {"vision": pe.paligemma.model.vision_tower,
             "proj": pe.paligemma.model.multi_modal_projector,
             "gemma": pe.paligemma.model.language_model,
             "expert": pe.gemma_expert.model}
    return {g: [(f"{g}.{n}", m) for n, m in r.named_modules() if isinstance(m, nn.Linear)]
            for g, r in roots.items()}


class Quantizer:
    def __init__(self, model):
        self.g = groups(model)
        self.orig = {n: m.weight.data.cpu().clone() for ls in self.g.values() for n, m in ls}
        self.hooks = []

    def restore(self):
        for h in self.hooks: h.remove()
        self.hooks = []
        for ls in self.g.values():
            for n, m in ls: m.weight.data.copy_(self.orig[n].to(m.weight.device))

    def apply(self, spec):
        """spec: {group: 'fp8'|'int8'|'w4'|'w6'|'fp8a'} ('fp8a' = FP8 weight + dynamic FP8 activation)."""
        self.restore()
        for grp, kind in spec.items():
            for n, m in self.g[grp]:
                m.weight.data.copy_(WQ[kind.rstrip("a") if kind != "fp8a" else "fp8"](m.weight.data))
                if kind == "fp8a":
                    self.hooks.append(m.register_forward_pre_hook(lambda mod, a: (act_fp8(a[0]),)))
        return {g: len(self.g[g]) for g in spec}
