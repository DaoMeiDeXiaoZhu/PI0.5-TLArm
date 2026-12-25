"""Full-Jacobian RTC for LeRobot's RTCProcessor.denoise_step (minimal source-level patch).

Original (Jacobian-free in practice):            Patched:
    v_t = partial(x_t)                               x_t.requires_grad_(True)
    x_t.requires_grad_(True)                         v_t = partial(x_t)
    x1_t = x_t - time * v_t                          x1_t = x_t - time * v_t
    correction = grad(x1_t, x_t, err)  # == err     correction = grad(x1_t, x_t, err)  # (I - time*dv/dx)^T err
Everything else is untouched. Fails loudly if the library source differs from what we expect.
"""
import inspect, textwrap
import lerobot.policies.rtc.modeling_rtc as _m

_ORIG = _m.RTCProcessor.denoise_step
_PATCHED = False


def apply():
    global _PATCHED
    if _PATCHED: return
    src = textwrap.dedent(inspect.getsource(_ORIG))
    old1 = ("v_t = original_denoise_step_partial(x_t)\n"
            "        x_t.requires_grad_(True)\n")
    new1 = ("x_t.requires_grad_(True)\n"
            "        v_t = original_denoise_step_partial(x_t)\n")
    old2 = "result = v_t - guidance_weight * correction"
    new2 = "result = (v_t - guidance_weight * correction).detach()"
    # tolerate indentation differences inside the `with` block
    import re
    pat = re.compile(r"(?P<i>[ ]+)v_t = original_denoise_step_partial\(x_t\)\n(?P=i)x_t\.requires_grad_\(True\)\n")
    assert len(pat.findall(src)) == 1 and src.count(old2) == 1, "unexpected RTCProcessor.denoise_step source; refusing to patch"
    src = pat.sub(lambda m: f"{m['i']}x_t.requires_grad_(True)\n{m['i']}v_t = original_denoise_step_partial(x_t)\n", src)
    src = src.replace(old2, new2)
    ns = dict(vars(_m)); exec(compile(src, "<rtc_full_jacobian>", "exec"), ns)
    _m.RTCProcessor.denoise_step = ns["denoise_step"]
    _PATCHED = True


def revert():
    global _PATCHED
    _m.RTCProcessor.denoise_step = _ORIG; _PATCHED = False
