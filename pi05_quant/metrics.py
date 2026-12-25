import numpy as np
def metrics(p, ref):
    d = p - ref
    pos_mm = np.linalg.norm(np.stack([d[..., 0:3], d[..., 8:11]], -2), axis=-1) * 1000
    ang = []
    for s in (slice(3, 7), slice(11, 15)):
        a, b = p[..., s].astype(np.float64), ref[..., s].astype(np.float64)
        a /= np.linalg.norm(a, axis=-1, keepdims=True); b /= np.linalg.norm(b, axis=-1, keepdims=True)
        ang.append(np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1))))
    flip = ((p[..., [7, 15]] > 0.5) != (ref[..., [7, 15]] > 0.5)).mean()
    return {"pos_mm_mean": float(pos_mm.mean()), "pos_mm_p95": float(np.percentile(pos_mm, 95)),
            "rot_deg_mean": float(np.mean(ang)), "grip_flip_rate": float(flip)}
