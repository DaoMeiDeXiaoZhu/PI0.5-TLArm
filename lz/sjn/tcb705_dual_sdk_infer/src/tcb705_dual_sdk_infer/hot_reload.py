"""Apply trained actor tensors to a RUNNING pi0.5 policy in place (the "original" fully asynchronous RL mode).

The RL learner pushes `actor_trainable.safetensors` (only the parameters with requires_grad, named like `policy.actor.named_parameters()`, i.e.
relative to `policy.model`) every ~120 s. `weight_receiver.py` stores the newest push atomically in a directory:

    <weights_dir>/CURRENT.json                 {"version": 17, "file": "v000017/actor_trainable.safetensors", "sha256": "...", "time": ...}
    <weights_dir>/v000017/actor_trainable.safetensors

`WeightWatcher.maybe_reload(model)` is called by the inference thread BETWEEN two inferences (so no inference ever sees half-updated weights) and
only after an episode boundary was signalled (`mark_episode_boundary()`, the bridge's `_rtc_control: reset`), like the original actor which applied
new weights at episode reset. Every reload is validated first; a bad file is refused and the running weights stay untouched.

`baseline` = the production checkpoint's own tensors for the SAME keys, captured on first use: `reset_to_baseline()` puts them back (the emergency
stop button: `touch <weights_dir>/RESET_TO_BASELINE`, or `weight_receiver`-side `--pause`). Needs only torch + safetensors.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

FORBIDDEN = ("embed_tokens", "lm_head")


def _sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


@torch.no_grad()
def apply_trainable(model: torch.nn.Module, tensors: dict[str, torch.Tensor], max_rel_change: float = 0.10,
                    baseline: dict[str, torch.Tensor] | None = None) -> dict:
    """Copy `tensors` (keys relative to `model`, e.g. `paligemma_with_expert.gemma_expert.model.layers.0...`) into the model's parameters IN PLACE.
    Validates everything BEFORE touching a single parameter (all-or-nothing): unknown key, shape mismatch, NaN/Inf, tied embedding/lm_head, and a
    per-tensor relative change against the baseline (or the current value) above `max_rel_change` (a sane RL update moves a tensor by ~1 %)."""
    params = dict(model.named_parameters())
    problems, prepared = [], {}
    for k, t in tensors.items():
        key = k[len("model."):] if k.startswith("model.") and k not in params else k
        if key.startswith("actor."):
            key = key[len("actor."):]
        if key not in params:
            problems.append(f"unknown parameter {k}")
            continue
        p = params[key]
        if any(x in key for x in FORBIDDEN):
            problems.append(f"refusing tied/embedding weight {key}")
        elif tuple(t.shape) != tuple(p.shape):
            problems.append(f"shape mismatch {key}: {tuple(t.shape)} vs {tuple(p.shape)}")
        elif not torch.isfinite(t.float()).all():
            problems.append(f"non-finite values in {key}")
        else:
            ref = (baseline[key] if baseline is not None and key in baseline else p.detach()).float().to(t.device)
            rel = float((t.float() - ref).norm() / (ref.norm() + 1e-12))
            if rel > max_rel_change:
                problems.append(f"{key}: relative change {rel:.3f} > {max_rel_change} (refusing a jump this large)")
            prepared[key] = (t, rel)
    if problems:
        raise ValueError("hot reload refused (running weights untouched): " + "; ".join(problems[:6]))
    if not prepared:
        raise ValueError("hot reload refused: no tensors")
    rels = []
    for key, (t, rel) in prepared.items():
        params[key].copy_(t.to(device=params[key].device, dtype=params[key].dtype))
        rels.append(rel)
    return dict(tensors=len(prepared), params=sum(t.numel() for t, _ in prepared.values()), max_rel_change=max(rels), median_rel_change=sorted(rels)[len(rels) // 2])


class WeightWatcher:
    def __init__(self, weights_dir: str | Path, max_rel_change: float = 0.10, require_boundary: bool = True, log=print):
        self.dir = Path(weights_dir)
        self.max_rel_change = max_rel_change
        self.require_boundary = require_boundary
        self.log = log
        self.applied_version = 0
        self.baseline: dict[str, torch.Tensor] | None = None      # CPU copy of the production tensors for every key ever updated
        self._boundary = threading.Event()
        self._reset_requested_at = 0.0
        self.history: list[dict] = []

    def mark_episode_boundary(self) -> None:
        self._boundary.set()

    def _read_pointer(self) -> dict | None:
        p = self.dir / "CURRENT.json"
        try:
            return json.loads(p.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def _capture_baseline(self, model: torch.nn.Module, keys) -> None:
        params = dict(model.named_parameters())
        if self.baseline is None:
            self.baseline = {}
        for k in keys:
            kk = k[len("model."):] if k.startswith("model.") and k not in params else k
            if kk in params and kk not in self.baseline:
                self.baseline[kk] = params[kk].detach().to("cpu", copy=True)

    @torch.no_grad()
    def reset_to_baseline(self, model: torch.nn.Module, reason: str) -> dict | None:
        if not self.baseline:
            self.log("[hot-reload] reset requested but nothing was ever updated: already at the baseline")
            return None
        params = dict(model.named_parameters())
        for k, t in self.baseline.items():
            params[k].copy_(t.to(device=params[k].device, dtype=params[k].dtype))
        self.applied_version = 0
        rec = dict(time=time.strftime("%H:%M:%S"), event="reset_to_baseline", reason=reason, tensors=len(self.baseline))
        self.history.append(rec); self.log(f"[hot-reload] RESET TO BASELINE ({reason}): {len(self.baseline)} tensors restored")
        return rec

    def maybe_reload(self, model: torch.nn.Module) -> dict | None:
        """Call from the inference thread between inferences. Returns a record when something changed, else None. Never raises."""
        try:
            flag = self.dir / "RESET_TO_BASELINE"
            if flag.exists():                                         # emergency stop: applies immediately, boundary not required
                flag.unlink()
                return self.reset_to_baseline(model, "operator flag RESET_TO_BASELINE")
            if self.require_boundary and not self._boundary.is_set():
                return None
            ptr = self._read_pointer()
            if not ptr or int(ptr["version"]) <= self.applied_version or (self.dir / "PAUSED").exists():
                return None
            f = self.dir / ptr["file"]
            if _sha256(f) != ptr["sha256"]:
                self.log(f"[hot-reload] version {ptr['version']}: sha256 mismatch, skipped")
                return None
            t0 = time.time()
            tensors = load_file(str(f))
            self._capture_baseline(model, tensors.keys())
            stats = apply_trainable(model, tensors, self.max_rel_change, self.baseline)
            self.applied_version = int(ptr["version"]); self._boundary.clear()
            rec = dict(time=time.strftime("%H:%M:%S"), event="reloaded", version=self.applied_version, seconds=round(time.time() - t0, 2), **stats)
            self.history.append(rec)
            self.log(f"[hot-reload] applied version {self.applied_version}: {stats['tensors']} tensors, max rel.change {stats['max_rel_change']:.4f}, {rec['seconds']}s")
            return rec
        except Exception as exc:  # noqa: BLE001  (a bad update must never take the inference loop down)
            self.log(f"[hot-reload] REFUSED / failed, running weights unchanged: {exc}")
            self._boundary.clear()
            return None
