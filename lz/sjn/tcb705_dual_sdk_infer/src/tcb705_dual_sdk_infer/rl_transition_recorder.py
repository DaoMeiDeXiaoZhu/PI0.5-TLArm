"""Per-step transition recorder for online RL (RECAP-style) on the TCB705 dual-arm rig.

Robot-side, numpy + cv2 only (no torch). Stores, for every executed control step:
  * the three camera images, letterboxed to `image_size` (same rule as the pi0.5 training preprocessing:
    scale to fit, pad with black), streamed straight to a per-camera H.264/mp4v video (not held in RAM for
    the whole episode - real episodes run into the thousands of steps),
  * the policy-visible 16-D EEF state at observation time,
  * the 16-D EEF action that was ACTUALLY executed (safety-limited, and already merged with the human command
    while a DAgger takeover is active), and
  * `is_intervention` (a human owned at least one arm at that step).
An episode is closed with an outcome ("success" | "failure" | "timeout" | "unlabeled") and written as one small
.npz (state/action/is_intervention/t/meta only) plus three companion `episode_NNNNNN.<camera>.mp4` files; the
learner-side converter (`lerobot.rl.tcb705_episodes`) decodes those with PyAV.
Uncompressed per-step image storage made a single long real episode 0.5-1.3 GB; video encoding cuts that by
roughly one to two orders of magnitude (real camera footage compresses far better than the raw pixel count
alone suggests, since consecutive frames of a slow manipulation task are mostly redundant).
Nothing here talks to hardware; every hook in the bridge is opt-in (`--rl-record-dir`).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

IMAGE_KEYS = ("global", "left_wrist", "right_wrist")
OUTCOMES = ("success", "failure", "timeout", "unlabeled")
VIDEO_FOURCC = "mp4v"  # this rig's OpenCV/FFMPEG build has no usable software H.264 encoder (see CHANGES doc)
VIDEO_FPS = 30.0       # cosmetic only (per-step wall-clock time is in `t`); matches the RTC model rate


def letterbox(image: np.ndarray, size: int = 224) -> np.ndarray:
    """uint8 HxWx3 (RGB) -> size x size x3, aspect preserved, black padding.
    Mirrors lerobot pi05_full `resize_with_pad_torch` on uint8 (bilinear, centred padding)."""
    h, w = image.shape[:2]
    ratio = max(w / size, h / size)
    rh, rw = int(h / ratio), int(w / ratio)
    resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((size, size, 3), dtype=np.uint8)
    top, left = (size - rh) // 2, (size - rw) // 2          # reference pads symmetrically, remainder goes bottom/right
    out[top:top + rh, left:left + rw] = resized
    return out


def video_path(npz_path: str | Path, camera: str, tmp: bool = False) -> Path:
    """Shared naming convention: episode_000000.npz -> episode_000000.<camera>.mp4 (or .tmp.mp4 while writing).
    Every reader (learner-side tcb705_episodes.py, tools/upload_episodes.py, tools/vlm_success_judge.py,
    tools/ingest_episodes.py) derives the video paths from the npz path this same way - keep them in sync."""
    p = Path(npz_path)
    suffix = f".{camera}.tmp.mp4" if tmp else f".{camera}.mp4"
    return p.with_name(p.stem + suffix) if p.suffix == ".npz" else p.with_suffix(suffix)


class RLTransitionRecorder:
    def __init__(self, out_dir: str | Path, image_size: int = 224, image_keys=IMAGE_KEYS, task: str = "Fold the shorts",
                 extra_meta: dict | None = None):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.image_size = int(image_size)
        self.image_keys = tuple(image_keys)
        self.task = task
        self.extra_meta = dict(extra_meta or {})     # e.g. {"policy_version": "v003"}: which model produced these episodes
        self._reset()
        self.episode_index = len(list(self.out_dir.glob("episode_*.npz")))

    def _reset(self) -> None:
        self._writers: dict[str, cv2.VideoWriter] = {}
        self._tmp_video_paths: dict[str, Path] = {}
        self._n = 0
        self._state: list[np.ndarray] = []
        self._action: list[np.ndarray] = []
        self._intervention: list[bool] = []
        self._t: list[float] = []

    def __len__(self) -> int:
        return self._n

    def _open_writers(self) -> None:
        final_path = self.out_dir / f"episode_{self.episode_index:06d}.npz"
        fourcc = cv2.VideoWriter_fourcc(*VIDEO_FOURCC)
        for k in self.image_keys:
            tmp = video_path(final_path, k, tmp=True)
            vw = cv2.VideoWriter(str(tmp), fourcc, VIDEO_FPS, (self.image_size, self.image_size))
            if not vw.isOpened():
                raise RuntimeError(f"could not open video writer for camera {k!r} at {tmp}")
            self._writers[k] = vw
            self._tmp_video_paths[k] = tmp

    def _close_writers(self) -> None:
        for vw in self._writers.values():
            vw.release()
        self._writers = {}

    def add(self, images: dict[str, np.ndarray], state: np.ndarray, action: np.ndarray, is_intervention: bool) -> None:
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if state.shape != (16,) or action.shape != (16,):
            raise ValueError(f"expected 16-D state/action, got {state.shape} / {action.shape}")
        if not self._writers:
            self._open_writers()
        for k in self.image_keys:
            frame_rgb = letterbox(np.asarray(images[k]), self.image_size)
            self._writers[k].write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))  # cv2's video codecs expect BGR
        self._state.append(state)
        self._action.append(action)
        self._intervention.append(bool(is_intervention))
        self._t.append(time.time())
        self._n += 1

    def end_episode(self, outcome: str = "unlabeled", min_steps: int = 2) -> Path | None:
        """Write the buffered episode. Episodes shorter than `min_steps` are dropped (returns None)."""
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}, got {outcome!r}")
        n = len(self)
        self._close_writers()
        if n < min_steps:
            for tmp in self._tmp_video_paths.values():
                tmp.unlink(missing_ok=True)
            self._reset()
            return None
        path = self.out_dir / f"episode_{self.episode_index:06d}.npz"
        tmp_npz = path.with_suffix(".tmp.npz")
        np.savez(
            tmp_npz,
            state=np.stack(self._state),
            action=np.stack(self._action),
            is_intervention=np.asarray(self._intervention, dtype=bool),
            t=np.asarray(self._t, dtype=np.float64),
            meta=np.asarray(json.dumps({**self.extra_meta, "outcome": outcome, "task": self.task, "steps": n,
                                        "image_size": self.image_size, "image_keys": list(self.image_keys),
                                        "video_fourcc": VIDEO_FOURCC, "video_fps": VIDEO_FPS})),
        )
        # Rename the videos first, the npz last: the npz's existence is what every reader treats as "episode
        # complete" (tools/upload_episodes.py globs episode_*.npz), so it must not appear before its videos do.
        final_videos = {k: video_path(path, k) for k in self.image_keys}
        for k in self.image_keys:
            self._tmp_video_paths[k].replace(final_videos[k])
        tmp_npz.replace(path)      # atomic: the uploader never sees half-written files
        self.episode_index += 1
        self._reset()
        return path
