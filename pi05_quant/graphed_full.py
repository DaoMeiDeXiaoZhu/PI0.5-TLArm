"""Whole-pipeline CUDA graph: batched SigLIP (3 views) -> Gemma prefill -> 10-step denoise."""
import types, time, torch
from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
from graphed import GraphedDenoise


class FullGraph:
    def __init__(self, model, compile_mode=None):
        self.m = model; self.gd = GraphedDenoise(model, model.config.num_inference_steps, compile_mode)
        self.graph = None; self.ms = []

    def _forward(self):
        m, pe = self.m, self.m.paligemma_with_expert
        n_img, _, c, h, w = self.s_imgs.shape                       # [n_img, 1, 3, H, W]
        emb = pe.embed_image(self.s_imgs.reshape(n_img, c, h, w))   # batched: [n_img, T, D]
        emb = emb.reshape(1, -1, emb.shape[-1])
        lang = pe.embed_language_tokens(self.s_tokens)
        embs = torch.cat([emb, lang], dim=1)
        T = emb.shape[1] // n_img
        img_pad = self.s_imask.reshape(n_img, 1).expand(n_img, T).reshape(1, -1)
        pm = torch.cat([img_pad, self.s_lmask], dim=1)
        am = self.att_prefix[None, :].expand(1, self.att_prefix.shape[0])
        a2d = make_att_2d_masks(pm, am); pos = torch.cumsum(pm, dim=1) - 1
        a4d = m._prepare_attention_masks_4d(a2d)
        pe.paligemma.model.language_model.config._attn_implementation = "eager"
        _, pkv = pe.forward(attention_mask=a4d, position_ids=pos, past_key_values=None,
                            inputs_embeds=[embs, None], use_cache=True)
        pe.gemma_expert.model.config._attn_implementation = "eager"
        self.gd.s_mask = pm; self.gd.s_kv = pkv; self.gd.s_noise = self.s_noise
        return self.gd._loop()

    def build(self, images, img_masks, tokens, masks, noise):
        dev = noise.device; gd = self.gd
        self.s_imgs = torch.stack([i.clone() for i in images]); self.s_imask = torch.cat([k.clone() for k in img_masks])
        self.s_tokens, self.s_lmask, self.s_noise = tokens.clone(), masks.clone(), noise.clone()
        T = 256; n_tok = len(images) * T + tokens.shape[1]
        self.att_prefix = torch.zeros(n_tok, dtype=torch.bool, device=dev)
        b = noise.shape[0]
        gd.times = [torch.full((b,), 1.0 - i / gd.n, dtype=torch.float32, device=dev) for i in range(gd.n)]
        gd._patch_embed_suffix(dev, noise.dtype)
        mm = gd.m; gd.step = mm.denoise_step
        if gd.compile_mode:
            gd.step = torch.compile(mm.denoise_step, dynamic=False, mode=None if gd.compile_mode == "default" else gd.compile_mode)
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3): self._forward()
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self.graph):
            self.s_out = self._forward()

    def run(self, images, img_masks, tokens, masks, noise):
        if self.graph is None: self.build(images, img_masks, tokens, masks, noise)
        for d, s in zip(self.s_imgs, images): d.copy_(s)
        self.s_imask.copy_(torch.cat(img_masks)); self.s_tokens.copy_(tokens); self.s_lmask.copy_(masks); self.s_noise.copy_(noise)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        self.graph.replay()
        torch.cuda.synchronize(); self.ms.append((time.perf_counter() - t0) * 1e3)
        return self.s_out.clone()


def install(policy, compile_mode=None):
    m = policy.model; fg = FullGraph(m, compile_mode)
    def sample_actions(self, images, img_masks, tokens, masks, noise=None, num_steps=None, **kw):
        if noise is None:
            noise = self.sample_noise((tokens.shape[0], self.config.chunk_size, self.config.max_action_dim), tokens.device)
        return fg.run(images, img_masks, tokens, masks, noise)
    m.sample_actions = types.MethodType(sample_actions, m)
    return fg
