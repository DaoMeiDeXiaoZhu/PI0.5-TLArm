"""Learner/actor-side converter: TCB705 recorder episodes (.npz + per-camera .mp4, see rl_transition_recorder.py
on the robot side) -> fork RL Transitions.

Produces exactly what `actor_pi05_async_utils.env_interaction_worker_actor` puts on the wire: one transition per
control step with state/next_state dicts (images float32 [1,3,H,W] in [0,1], state [1,16]), the executed action,
env reward (1.0 on the final step of a SUCCESSFUL episode, else 0), done/truncated flags and complementary_info
(is_intervention, discrete_penalty, subtask placeholders). Reward shaping (-1 per chunk, terminal handling,
normalisation) is applied later by `ReplayBuffer.sample()`, as in the original fork.
Episodes with outcome "unlabeled" are skipped by default (no reliable success signal -> no reward).

Images used to be stored uncompressed inside the .npz itself (one real episode: 0.5-1.3 GB). They are now
per-camera H.264/mp4v video files next to the .npz (episode_NNNNNN.<camera>.mp4, see rl_transition_recorder.
video_path for the exact naming rule every reader shares), decoded here with PyAV.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import av
import numpy as np
import torch

from lerobot.rl.action_dim import ACTION_DIM
from lerobot.rl.reward_shaping import dense_shaping

IMG_PREFIX = "observation.images."


def _video_path(npz_path: Path, camera: str) -> Path:
    """Mirrors tcb705_dual_sdk_infer.rl_transition_recorder.video_path (a separate repo/env - kept in sync by
    convention, not by import): episode_000000.npz -> episode_000000.<camera>.mp4."""
    return npz_path.with_name(npz_path.stem + f".{camera}.mp4")


def _decode_video(path: Path) -> np.ndarray:
    """Full sequential decode (not random-access seeking - we always want every frame in order) -> uint8 [T,H,W,3] RGB."""
    container = av.open(str(path))
    try:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    finally:
        container.close()
    if not frames:
        raise ValueError(f"{path}: video decoded to 0 frames")
    return np.stack(frames)


def _obs(images: dict[str, np.ndarray], state_row: np.ndarray, i: int) -> dict[str, torch.Tensor]:
    obs = {}
    for k, arr in images.items():
        img = torch.from_numpy(arr[i]).permute(2, 0, 1).float().div_(255.0)   # [3,H,W] in [0,1]
        obs[IMG_PREFIX + k] = img.unsqueeze(0)
    obs["observation.state"] = torch.from_numpy(state_row).float().unsqueeze(0)
    return obs


_ARMS = ((0, 3), (8, 11))   # (xyz start, quaternion start) of each arm in the 16-D state/action layout


def measured_next_pose_actions(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Action labels with the demonstrations' meaning: the MEASURED pose at the next step.

    The recorder stores the pre-smoothing command the bridge sent, which is ~3x rougher (mean |2nd diff|) than the
    demos, whose action[t] is the measured state[t+1] (convert_to_lerobot_v3_eef_quaternion_2.py). Training on the
    commands made the policy output visibly shakier. The recorded state only refreshes at the bridge's state-feedback
    rate (10 Hz) and holds between refreshes, so the measured trajectory is rebuilt through the refresh points with a
    shape-preserving cubic (PCHIP; passes exactly through each sample, no overshoot), quaternions sign-aligned and
    renormalised. Gripper dims keep the recorded command (as in the demos, where they are the gripper target)."""
    from scipy.interpolate import PchipInterpolator

    s = np.asarray(state, dtype=np.float64)
    out = np.asarray(action, dtype=np.float64).copy()
    n = len(s)
    pose_cols = [c for x, q in _ARMS for c in (*range(x, x + 3), *range(q, q + 4))]
    changed = np.any(np.abs(np.diff(s[:, pose_cols], axis=0)) > 1e-9, axis=1)
    knots = np.concatenate([[0], np.nonzero(changed)[0] + 1])
    if len(knots) < 4:          # (almost) no motion measured: nothing to rebuild
        return np.asarray(action, dtype=np.float32)
    t = np.arange(n)
    smooth = s.copy()
    for x, q in _ARMS:
        smooth[:, x:x + 3] = PchipInterpolator(knots, s[knots, x:x + 3], extrapolate=False)(t)
        kq = s[knots, q:q + 4].copy()
        for i in range(1, len(kq)):
            if np.dot(kq[i], kq[i - 1]) < 0:
                kq[i] = -kq[i]
        qq = PchipInterpolator(knots, kq, extrapolate=False)(t)
        smooth[:, q:q + 4] = qq / np.linalg.norm(qq, axis=1, keepdims=True)
    smooth[knots[-1] + 1:] = smooth[knots[-1]]
    nxt = np.concatenate([smooth[1:], smooth[-1:]], axis=0)
    out[:, pose_cols] = nxt[:, pose_cols]
    return out.astype(np.float32)


def episode_to_transitions(path: str | Path, tokenizer_max_length: int = 200,
                           skip_unlabeled: bool = True) -> Iterator[dict]:
    path = Path(path)
    npz = np.load(path, allow_pickle=False)
    z = {k: npz[k] for k in npz.files}        # NpzFile re-reads a whole array on every access: load each array ONCE
    meta = json.loads(str(z["meta"]))
    outcome = meta["outcome"]
    if skip_unlabeled and outcome == "unlabeled":
        return
    keys = meta["image_keys"]
    n = int(meta["steps"])
    action, interv, state = z["action"], z["is_intervention"], z["state"]
    if action.shape[-1] != ACTION_DIM:
        raise ValueError(f"episode action dim {action.shape[-1]} != ACTION_DIM {ACTION_DIM}")
    action = measured_next_pose_actions(state, action)

    images = {k: _decode_video(_video_path(path, k)) for k in keys}
    for k, arr in images.items():
        if arr.shape[0] != n:
            raise ValueError(f"{path}: {k} video has {arr.shape[0]} frames, meta says {n} steps")

    marks = meta.get("subtask_marks")
    sidecar = path.with_name(path.stem + ".subtasks.json")          # tools/vlm_subtask_marker.py
    if sidecar.exists():
        marks = json.loads(sidecar.read_text()).get("subtask_marks", marks)
    global_key = next((k for k in images if "global" in k), None)
    shaping = dense_shaping(images.get(global_key) if global_key else None, n, marks)

    for i in range(n):
        last = i == n - 1
        j = min(i + 1, n - 1)                          # next observation; at the end next == current (as the fork's offline path)
        success = last and outcome == "success"
        yield dict(
            state=_obs(images, state[i], i),
            action=torch.from_numpy(action[i]).float(),
            reward=1.0 if success else 0.0,
            next_state=_obs(images, state[j], j),
            done=bool(last and outcome in ("success", "failure")),   # operator-declared failure = terminal failure (penalised)
            truncated=bool(last and outcome == "timeout"),            # timeout: cut off, no failure penalty (fork semantics)
            complementary_info={
                "discrete_penalty": torch.tensor([0.0]),
                "shaping_reward": torch.tensor([float(shaping[i])]),
                "is_intervention": torch.tensor([float(interv[i])], dtype=torch.float32),
                "subtask_index": torch.tensor([-1], dtype=torch.long),
                "subtask_tokens": torch.zeros(tokenizer_max_length, dtype=torch.long),
                "subtask_masks": torch.zeros(tokenizer_max_length, dtype=torch.bool),
            },
        )
