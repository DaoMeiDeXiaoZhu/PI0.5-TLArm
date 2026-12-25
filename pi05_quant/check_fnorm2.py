"""Yardstick: how much does the ORIGINAL FP8 path's prefix KV move under a ~1-ulp perturbation of the embeddings?"""
import json, torch
exec(open("check_fnorm.py").read().split("with torch.inference_mode():\n    A = prefill()")[0])
orig_embed = m.embed_prefix
def run(eps):
    m.embed_prefix = (lambda *a, **k: (lambda r: (r[0] * (1 + eps), r[1], r[2]))(orig_embed(*a, **k)))
    out = prefill(); m.embed_prefix = orig_embed; return out
with torch.inference_mode():
    A = prefill()
    for eps in (2**-9, 2**-7):
        B = run(eps)
        for i in (1, 5, 11, 17):
            dk = (A[i][0].float() - B[i][0].float()).abs()
            print(f"perturb {eps:.4g} layer {i:2d}: K mean diff {dk.mean():.3g}  (|K| {A[i][0].float().abs().mean():.3g})")
