from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        return json.load(handle)


def encode_array(value: np.ndarray) -> dict[str, Any]:
    value = np.ascontiguousarray(value)
    return {"bytes": value.tobytes(), "dtype": str(value.dtype), "shape": list(value.shape)}


def decode_array(payload: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(payload["bytes"], dtype=np.dtype(payload["dtype"])).reshape(payload["shape"]).copy()


def truthy(value: str | bool) -> bool:
    return value if isinstance(value, bool) else value.strip().lower() in {"1", "true", "yes", "on"}


def reconstruct_relative_eef_action(
    action_chunk: np.ndarray,
    state: np.ndarray,
    gripper_indices: tuple[int, int] = (7, 15),
) -> np.ndarray:
    """Reconstruct absolute 16-D EEF actions from a chunk of frame-to-frame SE(3) deltas.

    This checkpoint's action[i] is a per-step delta between CONSECUTIVE frames --
    ``action[i] = inv(T(state_i)) @ T(state_{i+1})`` for each arm, exactly the main
    pika/umi project's ``get_action_8d`` convention (mirrored on this project's own
    conversion side by ``convert_to_lerobot_v3_eef_quaternion_2.py``'s
    ``get_delta_action_16d``). ``state_i`` here is the ACTUAL pose at step i, not a
    single chunk-start reference shared by every step. An earlier version of this
    function assumed the latter (added the same starting ``state`` back into every
    step with a plain component-wise vector add) and was measured against real
    training data to be wrong: reconstructing that way gives up to ~29cm position
    error, versus ~1e-11m for the sequential composition below. Component-wise
    vector addition is also wrong for step 0 alone whenever the current orientation
    isn't near-identity, since ``T_delta``'s translation is expressed in T_curr's
    own (rotated) frame, not world frame.

    Correct reconstruction composes the chunk in order, one 4x4 transform at a time:
        T_0 = T(state)                       # the pose measured/fed in for this chunk
        T_{i+1} = T_i @ T_delta(action[i])   # i = 0 .. T-1, each step built on the last
    Gripper stays absolute (already the target frame's own opening, not part of the
    SE(3) composition) -- unchanged from before, just clipped to [0, 1].

    Args:
        action_chunk: [T, 16] or [16] relative action(s) from the model, already
            unnormalized to physical units.
        state: [16] observation.state (physical units) that was fed to the policy
            for this chunk -- the seed for step 0 only; later steps chain off the
            previous step's own reconstructed pose, not this state directly.
        gripper_indices: dims that stay absolute (not part of the SE(3) composition).

    Returns:
        Absolute-EEF action(s), same shape as ``action_chunk``.
    """
    chunk = np.asarray(action_chunk, dtype=np.float64)
    ref_state = np.asarray(state, dtype=np.float64)
    single = chunk.ndim == 1
    if single:
        chunk = chunk[None, :]
    if chunk.shape[-1] != 16 or ref_state.shape != (16,):
        raise ValueError(
            f"expected 16-D EEF state/action, got action={chunk.shape}, state={ref_state.shape}"
        )

    num_steps = chunk.shape[0]
    absolute = np.empty_like(chunk)

    # layout: 0:3 left xyz, 3:7 left quat wxyz, 7 left gripper,
    #         8:11 right xyz, 11:15 right quat wxyz, 15 right gripper.
    arm_slices = ((slice(0, 3), slice(3, 7)), (slice(8, 11), slice(11, 15)))

    for xyz_slice, quat_slice in arm_slices:
        run_xyz = ref_state[xyz_slice].copy()
        run_quat_wxyz = ref_state[quat_slice].copy()
        run_quat_wxyz = run_quat_wxyz / max(float(np.linalg.norm(run_quat_wxyz)), 1e-8)
        run_rot = Rotation.from_quat(run_quat_wxyz[[1, 2, 3, 0]])  # wxyz -> xyzw
        for i in range(num_steps):
            delta_xyz = chunk[i, xyz_slice]
            delta_quat_wxyz = chunk[i, quat_slice]
            delta_quat_wxyz = delta_quat_wxyz / max(float(np.linalg.norm(delta_quat_wxyz)), 1e-8)
            delta_rot = Rotation.from_quat(delta_quat_wxyz[[1, 2, 3, 0]])
            # T_next = T_curr @ T_delta: rotate the (T_curr-local) translation into
            # world frame before adding, and compose rotations in the same order.
            run_xyz = run_xyz + run_rot.apply(delta_xyz)
            run_rot = run_rot * delta_rot
            absolute[i, xyz_slice] = run_xyz
            quat_xyzw = run_rot.as_quat()
            quat_wxyz = quat_xyzw[[3, 0, 1, 2]]
            if quat_wxyz[0] < 0.0:
                quat_wxyz = -quat_wxyz
            absolute[i, quat_slice] = quat_wxyz

    for index in gripper_indices:
        absolute[:, index] = np.clip(chunk[:, index], 0.0, 1.0)

    absolute = absolute.astype(np.float32)
    return absolute[0] if single else absolute


# Config fields a newer LeRobot training fork may export on PI05Config that
# have no effect on inference (predict_action_chunk or normalization) --
# they only shape the training loss. Value is the set of values considered
# safe to drop, or None if any value is inert at inference time. A field not
# listed here always re-raises: silently dropping an unrecognized field
# could hide a real architecture/version mismatch instead of a benign one.
_INERT_TRAINING_ONLY_CONFIG_FIELDS: dict[str, set | None] = {
    "pre_chunked_action": {False},
    "rot_loss_weight": None,
    "gripper_loss_weight": None,
    # Selects which action dim gets gripper_loss_weight; training loss only.
    "gripper_action_index": {-1},
}


def load_checkpoint_config_compat(pretrained_config_cls, checkpoint: Path):
    """Load a checkpoint's PreTrainedConfig, tolerating known inert extra fields.

    Some checkpoints are exported by a newer LeRobot fork whose PI05Config has
    extra fields (e.g. per-term loss weights) this inference environment's
    PreTrainedConfig does not define. draccus rejects unknown fields outright
    and reports every offending field name in one DecodingError, so on failure
    this parses that list, drops only the fields in
    _INERT_TRAINING_ONLY_CONFIG_FIELDS (and only when their value is on the
    allowed list, if any), and retries once. Any other unknown field, or an
    error that isn't this kind of decoding failure, re-raises unchanged.
    """
    try:
        return pretrained_config_cls.from_pretrained(checkpoint)
    except Exception as exc:
        match = re.search(r"fields?\s+(`[^`]+`(?:,\s*`[^`]+`)*)\s+(?:is|are)\s+not valid", str(exc))
        if match is None:
            raise
        unknown_fields = re.findall(r"`([^`]+)`", match.group(1))
        payload = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        for name in unknown_fields:
            if name not in _INERT_TRAINING_ONLY_CONFIG_FIELDS or name not in payload:
                raise
            allowed_values = _INERT_TRAINING_ONLY_CONFIG_FIELDS[name]
            if allowed_values is not None and payload[name] not in allowed_values:
                raise
            payload.pop(name)
        with tempfile.TemporaryDirectory(prefix="pi05_config_compat_") as temp_dir:
            (Path(temp_dir) / "config.json").write_text(json.dumps(payload), encoding="utf-8")
            return pretrained_config_cls.from_pretrained(temp_dir)
