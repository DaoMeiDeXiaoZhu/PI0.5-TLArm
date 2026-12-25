"""Opt-in CUDA-graph acceleration for RtcPolicyServer (works for stock and full-Jacobian RTC).
RTC_GRAPH=exact : graph only (no compile, per-image fp32 vision)  -> bit-identical to eager
RTC_GRAPH=fast  : graph + torch.compile + batched views + bf16 SigLIP  (~0.3 mm extra deviation vs eager)
RTC_FP8=gemma   : additionally quantize the Gemma backbone Linear layers to FP8 (per-tensor weight scale, fused dynamic activation
                  quant + torch._scaled_mm). SigLIP and the action expert stay as they are. Needs RTC_GRAPH (small-M FP8 is slow in eager).
The graph is built in serve() BEFORE the ready-file is written; on any runtime error it falls back to eager and says so."""
import os, sys, types, time, torch

def _log(msg): print(f"[rtc_graph] {msg}", file=sys.stderr, flush=True)


def warm(server, mode):
    import graphed_rtc
    policy, dev = server.policy, server.device
    m, cfg = policy.model, policy.config
    if getattr(server.args, "weights_dir", None):
        _log("weights hot-reload is enabled -> CUDA graph DISABLED (would freeze stale weights)"); return None
    fast = (mode == "fast")
    os.environ["PI05_BATCHED_VISION"] = "1" if fast else "0"
    pe = m.paligemma_with_expert
    if fast:
        pe.paligemma.model.vision_tower.to(torch.bfloat16); pe.paligemma.model.multi_modal_projector.to(torch.bfloat16)
        pe.embed_image = lambda image: pe.paligemma.model.get_image_features(image.to(torch.bfloat16)).pooler_output.to(image.dtype)
    fp8 = os.environ.get("RTC_FP8", "")
    if fp8:
        if fp8 != "gemma": raise SystemExit(f"RTC_FP8 must be 'gemma' (or unset), got {fp8!r}")
        from fp8linear import convert
        mem0 = torch.cuda.memory_allocated() / 2**30
        done, skipped = convert(pe.paligemma.model.language_model)
        torch.cuda.empty_cache()
        _log(f"FP8 Gemma: converted {done} Linear layers (skipped {skipped}); GPU weights {mem0:.2f} -> {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
        if os.environ.get("PI05_FUSED_NORM", "0") == "1":      # fused RMSNorm+FP8 quant (RESULTS.md Step 2); needs the FP8 Linear layers above
            import triton_norm
            _log(f"fused RMSNorm+FP8-quant Triton kernels installed on {triton_norm.install(pe.paligemma.model.language_model)} norms")
    elif os.environ.get("PI05_FUSED_NORM", "0") == "1":
        raise SystemExit("PI05_FUSED_NORM=1 requires RTC_FP8=gemma")
    _log(f"flags: adarms_cache={os.environ.get('PI05_ADARMS_CACHE', '0')} fused_norm={os.environ.get('PI05_FUSED_NORM', '0')}")
    policy.requires_grad_(False)
    jac = os.environ.get("RTC_FULL_JACOBIAN") == "1"
    orig_sample = types.MethodType(type(m).sample_actions, m)          # eager fallback (class method, before instance patch)
    fg = graphed_rtc.install(policy, "default" if fast else None, jacobian=jac)
    graph_sample = m.sample_actions
    keys = sorted(k for k in cfg.input_features if k.startswith("observation.images."))
    H, W = cfg.image_resolution
    images = [torch.zeros(1, 3, H, W, dtype=torch.float32, device=dev) for _ in keys]
    img_masks = [torch.ones(1, dtype=torch.bool, device=dev) for _ in keys]
    tokens = torch.zeros(1, cfg.tokenizer_max_length, dtype=torch.long, device=dev)
    masks = torch.ones(1, cfg.tokenizer_max_length, dtype=torch.bool, device=dev)
    noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, device=dev)
    t0 = time.time(); _log(f"building graphs (mode={mode}, jacobian={jac}, views={len(keys)}, tokens={cfg.tokenizer_max_length}) ...")
    fg.build(images, img_masks, tokens, masks, noise)
    _log(f"graphs ready in {time.time() - t0:.0f}s")
    state = {"failed": False}
    def safe_sample(self, images, img_masks, tokens, masks, noise=None, num_steps=None, **kw):
        if not state["failed"]:
            try:
                return graph_sample(images, img_masks, tokens, masks, noise=noise, num_steps=num_steps, **kw)
            except Exception as e:
                state["failed"] = True
                _log(f"!!! graph path failed ({type(e).__name__}: {e}); FALLING BACK TO EAGER for the rest of this run")
        return orig_sample(images, img_masks, tokens, masks, noise=noise, num_steps=num_steps, **kw)
    m.sample_actions = types.MethodType(safe_sample, m)
    return fg


def enable(server_cls, mode):
    orig_serve = server_cls.serve
    def serve(self):
        warm(self, mode)
        return orig_serve(self)
    server_cls.serve = serve
