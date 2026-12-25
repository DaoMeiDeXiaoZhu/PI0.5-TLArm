"""Whole-pipeline CUDA graphs with RTC guidance. Reproduces lerobot's guidance exactly:
   v' = v - gw_i * (left - (x - t_i*v)) * w      (autograd.grad(x1,x,err) == err in this lerobot version)."""
import os, types, time, torch
from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
from graphed_full import FullGraph


class RTCGraph(FullGraph):
    jacobian = False
    compile_prefill = False
    _prefill_c = None

    def _mode(self):
        return torch.no_grad() if self.jacobian else torch.inference_mode()

    def _prefix(self):
        m, pe = self.m, self.m.paligemma_with_expert
        n_img, _, c, h, w = self.s_imgs.shape
        if os.environ.get("PI05_BATCHED_VISION", "1") == "1":
            emb = pe.embed_image(self.s_imgs.reshape(n_img, c, h, w)).reshape(1, -1, 2048)
        else:
            emb = torch.cat([pe.embed_image(self.s_imgs[i]) for i in range(n_img)], dim=1)
        lang = pe.embed_language_tokens(self.s_tokens)
        embs = torch.cat([emb, lang], dim=1)
        T = emb.shape[1] // n_img
        pm = torch.cat([self.s_imask.reshape(n_img, 1).expand(n_img, T).reshape(1, -1), self.s_lmask], dim=1)
        a2d = make_att_2d_masks(pm, self.att_prefix[None, :]); pos = torch.cumsum(pm, dim=1) - 1
        pe.paligemma.model.language_model.config._attn_implementation = "eager"
        a4d = m._prepare_attention_masks_4d(a2d)
        if self.compile_prefill:
            if self._prefill_c is None:
                lm = pe.paligemma.model.language_model
                def prefill(e, mask, p):          # pure-tensor function: returns per-layer (K, V); cache object is rebuilt outside
                    out = lm.forward(inputs_embeds=e, attention_mask=mask, position_ids=p, past_key_values=None,
                                     use_cache=True, adarms_cond=None)
                    return tuple((k, v) for k, v, _ in out.past_key_values)
                self._prefill_c = torch.compile(prefill, dynamic=False)
            from transformers import DynamicCache
            pkv = DynamicCache(tuple((k, v, None) for k, v in self._prefill_c(embs, a4d, pos)))
        else:
            _, pkv = pe.forward(attention_mask=a4d, position_ids=pos, past_key_values=None,
                                inputs_embeds=[embs, None], use_cache=True)
        pe.gemma_expert.model.config._attn_implementation = "eager"
        self.gd.s_mask, self.gd.s_kv, self.gd.s_noise = pm, pkv, self.s_noise
        return pm, pkv

    def _forward_guided(self):
        gd = self.gd; self._prefix()
        x = self.s_noise.clone(); dt = -1.0 / gd.n
        for i in range(gd.n):
            if self.jacobian:   # full RTC: correction = (I - t*dv/dx)^T err via autograd, recorded inside the graph
                with torch.enable_grad():
                    xt = x.detach().requires_grad_(True)
                    v = gd.step(prefix_pad_masks=gd.s_mask, past_key_values=gd.s_kv, x_t=xt, timestep=gd.times[i])
                    x1 = xt - self.t_py[i] * v
                    err = ((self.s_left - x1) * self.s_w).detach()
                    corr = torch.autograd.grad(x1, xt, err, retain_graph=False)[0]
                v = (v - self.gw[i] * corr).detach()
            else:               # stock lerobot behaviour (correction == err)
                v = gd.step(prefix_pad_masks=gd.s_mask, past_key_values=gd.s_kv, x_t=x, timestep=gd.times[i])
                x1 = x - self.t_py[i] * v
                err = (self.s_left - x1) * self.s_w
                v = v - self.gw[i] * err
            x = x + dt * v
        return x

    def _forward_plain(self):
        self._prefix(); return self.gd._loop()

    def build(self, images, img_masks, tokens, masks, noise):
        dev = noise.device; gd = self.gd; n = gd.n
        self.s_imgs = torch.stack([i.clone() for i in images]); self.s_imask = torch.cat([k.clone() for k in img_masks])
        self.s_tokens, self.s_lmask, self.s_noise = tokens.clone(), masks.clone(), noise.clone()
        self.att_prefix = torch.zeros(len(images) * 256 + tokens.shape[1], dtype=torch.bool, device=dev)
        b, L, D = noise.shape
        self.t_py = [1.0 + i * (-1.0 / n) for i in range(n)]
        gd.times = [torch.full((b,), t, dtype=torch.float32, device=dev) for t in self.t_py]
        mgw = torch.as_tensor(self.mgw)
        self.gw = []
        for t in self.t_py:                      # identical formula to RTCProcessor.denoise_step
            tau = torch.as_tensor(1 - t); sq = (1 - tau) ** 2
            inv_r2 = (sq + tau ** 2) / sq
            c = torch.nan_to_num((1 - tau) / tau, posinf=self.mgw)
            g = torch.minimum(torch.nan_to_num(c * inv_r2, posinf=self.mgw), mgw)
            self.gw.append(g.to(dev))
        self.s_left = torch.zeros(b, L, D, device=dev); self.s_w = torch.zeros(1, L, 1, device=dev)
        gd._patch_embed_suffix(dev, noise.dtype)
        mm = gd.m; gd.step = mm.denoise_step
        if gd.compile_mode:
            gd.step = torch.compile(mm.denoise_step, dynamic=False, mode=None if gd.compile_mode == "default" else gd.compile_mode)
        if os.environ.get("PI05_ADARMS_CACHE", "0") == "1":
            import adarms_cache
            wrap, self.adarms_table = adarms_cache.install(mm, gd.times, noise.dtype); gd.step = wrap(gd.step)
        self.graphs = {}
        for name, fn in (("plain", self._forward_plain), ("guided", self._forward_guided)):
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), self._mode():
                for _ in range(3): fn()
            torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with self._mode(), torch.cuda.graph(g): out = fn()
            self.graphs[name] = (g, out)
        self.graph = True

    def run(self, images, img_masks, tokens, masks, noise, left=None, delay=0, horizon=None):
        if self.graph is None: self.build(images, img_masks, tokens, masks, noise)
        for d, s in zip(self.s_imgs, images): d.copy_(s)
        self.s_imask.copy_(torch.cat(img_masks)); self.s_tokens.copy_(tokens); self.s_lmask.copy_(masks); self.s_noise.copy_(noise)
        name = "plain"
        if left is not None:
            name = "guided"
            L = self.s_left.shape[1]; eh = horizon if horizon is not None else self.rtc_cfg.execution_horizon
            if left.dim() == 2: left = left.unsqueeze(0)
            eh = min(eh, left.shape[1])
            pad = torch.zeros_like(self.s_left); pad[:, : left.shape[1], : left.shape[2]] = left
            self.s_left.copy_(pad)
            w = self.rtc.get_prefix_weights(delay, eh, L).to(self.s_w.device)
            self.s_w.copy_(w.reshape(1, L, 1))
        torch.cuda.synchronize(); t0 = time.perf_counter()
        g, out = self.graphs[name]; g.replay()
        torch.cuda.synchronize(); self.ms.append((time.perf_counter() - t0) * 1e3)
        return out.clone()


def install(policy, compile_mode=None, jacobian=False, compile_prefill=False):
    m = policy.model; fg = RTCGraph(m, compile_mode); fg.jacobian = jacobian; fg.compile_prefill = compile_prefill
    fg.rtc = m.rtc_processor; fg.rtc_cfg = m.rtc_processor.rtc_config; fg.mgw = fg.rtc_cfg.max_guidance_weight
    def sample_actions(self, images, img_masks, tokens, masks, noise=None, num_steps=None, **kw):
        if noise is None:
            noise = self.sample_noise((tokens.shape[0], self.config.chunk_size, self.config.max_action_dim), tokens.device)
        return fg.run(images, img_masks, tokens, masks, noise, left=kw.get("prev_chunk_left_over"),
                      delay=kw.get("inference_delay", 0), horizon=kw.get("execution_horizon"))
    m.sample_actions = types.MethodType(sample_actions, m)
    return fg
