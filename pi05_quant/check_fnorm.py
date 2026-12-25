"""Layer-wise check of fused norm+quant vs original on real prefix activations (eager, FP8 Gemma)."""
import json, torch
from common import *; from fp8linear import convert
import fp8linear, triton_norm
cfg = load_cfg(); cfg.pretrained_path = str(CKPT)
ds = LeRobotDataset(REPO, root=DATA); policy = make_policy(cfg, ds_meta=ds.meta)
policy.model.gradient_checkpointing_disable(); policy = policy.to("cuda").eval()
pre, post = make_pre_post_processors(cfg, pretrained_path=str(CKPT), dataset_stats=ds.meta.stats,
    preprocessor_overrides={"device_processor": {"device": "cuda"}, "tokenizer_processor": {"tokenizer_name": str(TOK)}})
obs = pre(make_obs(ds[json.load(open("out/bf16/frames.json"))[0]]))
m = policy.model; pe = m.paligemma_with_expert
pe.paligemma.model.vision_tower.to(torch.bfloat16); pe.paligemma.model.multi_modal_projector.to(torch.bfloat16)
pe.embed_image = lambda image: pe.paligemma.model.get_image_features(image.to(torch.bfloat16)).pooler_output.to(image.dtype)
lm = pe.paligemma.model.language_model; convert(lm); policy.requires_grad_(False)
print("norm weight dtype:", lm.layers[0].input_layernorm.weight.dtype, "eps", lm.layers[0].input_layernorm.eps, "hidden dtype check below")
from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
def prefill():
    images, img_masks = policy._preprocess_images(obs); tokens, masks = obs["observation.language.tokens"], obs["observation.language.attention_mask"]
    e, pm, am = m.embed_prefix(images, img_masks, tokens, masks)
    a4 = m._prepare_attention_masks_4d(make_att_2d_masks(pm, am)); lm.config._attn_implementation = "eager"
    _, kv = pe.forward(attention_mask=a4, position_ids=torch.cumsum(pm, 1) - 1, past_key_values=None, inputs_embeds=[e, None], use_cache=True)
    return [(k.clone(), v.clone()) for k, v, _ in kv]
with torch.inference_mode():
    A = prefill(); A2 = prefill(); print("run-to-run (unpatched) layer17 K max", (A[17][0].float()-A2[17][0].float()).abs().max().item(), "V max", (A[17][1].float()-A2[17][1].float()).abs().max().item()); print("patched", triton_norm.install(lm)); B = prefill()
    for i in (0, 1, 5, 11, 17):
        dk = (A[i][0].float() - B[i][0].float()).abs(); dv = (A[i][1].float() - B[i][1].float()).abs()
        print(f"layer {i:2d}: K max {dk.max():.4g} mean {dk.mean():.3g} (|K| mean {A[i][0].float().abs().mean():.3g}) | V max {dv.max():.4g} mean {dv.mean():.3g}")

# ---- layer-0 norm-by-norm comparison on real activations
import types
lm.layers[0].post_attention_layernorm.forward  # patched now; build original via class method
cap = {}
def grab(name, norm):
    f = norm.forward
    def g(x, cond=None):
        out = f(x, cond); cap[name] = (x.clone(), out[0].clone(), [t.clone() if t is not None else None for t in fp8linear._PRE[1:]]); return out
    norm.forward = g
for nm in ("input_layernorm", "post_attention_layernorm"): grab(nm, getattr(lm.layers[0], nm))
with torch.inference_mode(): prefill()
for nm, (x, y, (q, s)) in cap.items():
    norm = getattr(lm.layers[0], nm)
    var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True); yr = ((x * torch.rsqrt(var + norm.eps)) * (1.0 + norm.weight.float())).type_as(x)
    qr, sr = fp8linear.quant_act(yr.reshape(-1, yr.shape[-1]))
    print(nm, "x absmax", x.float().abs().max().item(), "| y mismatches", (yr != y).sum().item(), "/", y.numel(), "max|dy|", (yr.float()-y.float()).abs().max().item(),
          "| scale", sr.item(), s.item(), "| q mismatches", (qr.view(torch.uint8) != q.view(torch.uint8)).sum().item())

print("---- all layers, kernel vs reference on identical input")
cap.clear()
for i in range(1, 18):
    for nm in ("input_layernorm", "post_attention_layernorm"):
        norm = getattr(lm.layers[i], nm); f = norm.forward
        def g(x, cond=None, f=f, key=f"{i}.{nm}"):
            out = f(x, cond); cap[key] = (x.clone(), out[0].clone(), fp8linear._PRE[1].clone(), fp8linear._PRE[2].clone()); return out
        norm.forward = g
with torch.inference_mode(): prefill()
for key, (x, y, q, s) in [(k, v) for k, v in cap.items() if "." in k]:
    i, nm = key.split("."); norm = getattr(lm.layers[int(i)], nm)
    var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True); yr = ((x * torch.rsqrt(var + norm.eps)) * (1.0 + norm.weight.float())).type_as(x)
    qr, sr = fp8linear.quant_act(yr.reshape(-1, yr.shape[-1]))
    print(f"{key:32s} |x|max {x.float().abs().max().item():8.0f}  y mism {(yr != y).sum().item():5d}  scale {sr.item():.5g}/{s.item():.5g}  q mism {(qr.view(torch.uint8) != q.view(torch.uint8)).sum().item()}")
