"""CUDA-graph the 10-step denoising loop of pi0.5 (LeRobot PyTorch impl)."""
import types, time, torch
from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks, clone_past_key_values


class GraphedDenoise:
    def __init__(self, model, num_steps, compile_mode=None):
        self.m, self.n = model, num_steps
        self.compile_mode = compile_mode; self.step = None
        self.graph = None; self.denoise_ms = []

    def _patch_embed_suffix(self, device, dtype):
        m = self.m; chunk = m.config.chunk_size
        att = torch.tensor([1] + [0] * (chunk - 1), dtype=dtype, device=device)  # prebuilt: no H2D during capture
        orig = m.embed_suffix
        import torch.nn.functional as F
        from lerobot.policies.pi05.modeling_pi05 import create_sinusoidal_pos_embedding
        def embed_suffix(noisy_actions, timestep):
            time_emb = create_sinusoidal_pos_embedding(timestep, m.action_in_proj.out_features,
                        min_period=m.config.min_period, max_period=m.config.max_period, device=timestep.device)
            time_emb = time_emb.type(dtype=timestep.dtype)
            action_emb = m.action_in_proj(noisy_actions)
            x = F.silu(m.time_mlp_in(time_emb)); cond = F.silu(m.time_mlp_out(x))
            b, l = action_emb.shape[:2]
            pad = torch.ones(b, l, dtype=torch.bool, device=timestep.device)
            return action_emb, pad, att.to(action_emb.dtype)[None, :].expand(b, chunk), cond
        m.embed_suffix = embed_suffix

    def _loop(self):
        m = self.m; x = self.s_noise.clone()
        dt = -1.0 / self.n
        for i in range(self.n):
            v = self.step(prefix_pad_masks=self.s_mask, past_key_values=self.s_kv, x_t=x, timestep=self.times[i])
            x = x + dt * v
        return x

    def build(self, mask, pkv, noise):
        dev = noise.device
        self.s_mask = mask.clone(); self.s_kv = clone_past_key_values(pkv); self.s_noise = noise.clone()
        b = noise.shape[0]
        self.times = [torch.full((b,), 1.0 + i * (-1.0 / self.n), dtype=torch.float32, device=dev) for i in range(self.n)]
        self._patch_embed_suffix(dev, noise.dtype)
        m = self.m; self.step = m.denoise_step
        if self.compile_mode:
            self.step = torch.compile(m.denoise_step, dynamic=False, mode=None if self.compile_mode == "default" else self.compile_mode)
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3): self._loop()     # warmup (triton autotune/compile, allocator)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self.graph):
            self.s_out = self._loop()

    def run(self, mask, pkv, noise):
        if self.graph is None:
            self.build(mask, pkv, noise)
        assert mask.shape == self.s_mask.shape, f"prefix length changed {mask.shape} vs {self.s_mask.shape}"
        self.s_mask.copy_(mask); self.s_noise.copy_(noise)
        for (k, v, _), (nk, nv, _) in zip(self.s_kv, pkv):
            k.copy_(nk); v.copy_(nv)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        self.graph.replay()
        torch.cuda.synchronize(); self.denoise_ms.append((time.perf_counter() - t0) * 1e3)
        return self.s_out.clone()


def install(policy, compile_mode=None):
    m = policy.model; gd = GraphedDenoise(m, m.config.num_inference_steps, compile_mode)

    def sample_actions(self, images, img_masks, tokens, masks, noise=None, num_steps=None, **kw):
        if noise is None:
            noise = self.sample_noise((tokens.shape[0], self.config.chunk_size, self.config.max_action_dim), tokens.device)
        pe, pm, pa = self.embed_prefix(images, img_masks, tokens, masks)
        a2d = make_att_2d_masks(pm, pa); pos = torch.cumsum(pm, dim=1) - 1
        a4d = self._prepare_attention_masks_4d(a2d)
        self.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        _, pkv = self.paligemma_with_expert.forward(attention_mask=a4d, position_ids=pos, past_key_values=None,
                                                     inputs_embeds=[pe, None], use_cache=True)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"
        return gd.run(pm, pkv, noise)
    m.sample_actions = types.MethodType(sample_actions, m)
    return gd
