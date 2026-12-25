#!/usr/bin/env python3
"""One-pass UMI HDF5 -> final Pi0.5-ready EEF LeRobot v3 dataset.

This keeps the proven EEF quaternion/contact-aware gripper conversion, but
replaces its image resize boundary with the exact Pi0.5 geometry:

* global RGB: crop ``0,140,640,340`` first;
* wrist RGB: keep the full ``640x480`` frame;
* all RGB: aspect-preserving bilinear resize with ``align_corners=False``;
* center-pad with black pixels to ``224x224``.

No intermediate LeRobot root is created.  Source HDF5 files are read-only.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
LOCAL_LEROBOT_SRC = Path("/data2/umi/src")
BASE_CONVERTER = Path("/data2/lz_tools/convert_to_lerobot_v3_eef_quaternion_2.py")
if not LOCAL_LEROBOT_SRC.is_dir():
    raise FileNotFoundError(LOCAL_LEROBOT_SRC)
if not BASE_CONVERTER.is_file():
    raise FileNotFoundError(BASE_CONVERTER)
sys.path.insert(0, str(LOCAL_LEROBOT_SRC))

# The preserved v2 converter names the older encoder class.  The local
# LeRobot checkout renamed it without changing the fields we use.
from lerobot.configs import video as lerobot_video  # noqa: E402

if not hasattr(lerobot_video, "RGBEncoderConfig"):
    lerobot_video.RGBEncoderConfig = lerobot_video.VideoEncoderConfig

SPEC = importlib.util.spec_from_file_location("tcb705_eef_contact_v2", BASE_CONVERTER)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"failed to load base converter: {BASE_CONVERTER}")
v2 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = v2
SPEC.loader.exec_module(v2)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


IMAGE_SIZE = 224
GLOBAL_CROP = (0, 140, 640, 340)
IMAGE_SHAPE_TEXT = "224,224,3"
GLOBAL_CROP_TEXT = "0,140,640,340"
FULL_TASK = (
    "Grasp both sides of the shorts, lift and align the fabric, "
    "then pull one side slightly backward and fold the shorts in half."
)


def pi05_resize_with_pad_uint8(
    frame_rgb: np.ndarray,
    crop: tuple[int, int, int, int] | None,
    image_shape: tuple[int, int, int],
) -> np.ndarray:
    """Exact per-frame geometry used by Pi0.5 resize_with_pad_torch."""
    frame = np.asarray(frame_rgb)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected RGB [H,W,3], got {frame.shape}")
    if crop is not None:
        x, y, width, height = crop
        if x < 0 or y < 0 or x + width > frame.shape[1] or y + height > frame.shape[0]:
            raise ValueError(f"crop {crop} exceeds RGB frame {frame.shape}")
        frame = frame[y : y + height, x : x + width]
    output_height, output_width, channels = image_shape
    if (output_height, output_width, channels) != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"Pi0.5 output must be 224x224x3, got {image_shape}")
    current_height, current_width = frame.shape[:2]
    ratio = max(current_width / output_width, current_height / output_height)
    resized_height = int(current_height / ratio)
    resized_width = int(current_width / ratio)
    tensor = (
        torch.from_numpy(np.ascontiguousarray(frame))
        .to(dtype=torch.float32)
        .div_(255.0)
        .permute(2, 0, 1)
        .unsqueeze(0)
    )
    resized = F.interpolate(
        tensor,
        size=(resized_height, resized_width),
        mode="bilinear",
        align_corners=False,
    ).clamp_(0.0, 1.0)
    pad_h0, remainder_h = divmod(output_height - resized_height, 2)
    pad_h1 = pad_h0 + remainder_h
    pad_w0, remainder_w = divmod(output_width - resized_width, 2)
    pad_w1 = pad_w0 + remainder_w
    padded = F.pad(resized, (pad_w0, pad_w1, pad_h0, pad_h1), value=0.0)
    return (
        torch.round(padded.mul_(255.0))
        .to(torch.uint8)
        .squeeze(0)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )


class EpisodeWriterCompat:
    """Use the current LeRobot ``camera_encoder`` API with the v2 contract."""

    def __init__(
        self,
        root: Path,
        repo_id: str,
        image_shapes: dict[str, tuple[int, int, int]],
        image_writer_processes: int,
        image_writer_threads: int,
        camera_encoder: Any,
    ) -> None:
        info_path = root / "meta/info.json"
        if not root.exists() or not info_path.exists():
            if root.exists() and any(root.iterdir()):
                raise RuntimeError(
                    f"existing output is not a valid LeRobot root: {root}; use a new path"
                )
            if root.exists():
                shutil.rmtree(root)
            self.dataset = v2.LeRobotDataset.create(
                repo_id=repo_id,
                fps=v2.FPS,
                root=root,
                robot_type=v2.ROBOT_TYPE,
                features=v2.features(image_shapes),
                use_videos=True,
                image_writer_processes=image_writer_processes,
                image_writer_threads=image_writer_threads,
                camera_encoder=camera_encoder,
            )
        else:
            self.dataset = v2.LeRobotDataset.resume(
                repo_id=repo_id,
                root=root,
                image_writer_processes=image_writer_processes,
                image_writer_threads=image_writer_threads,
                camera_encoder=camera_encoder,
            )
            if int(self.dataset.meta.fps) != v2.FPS:
                raise RuntimeError(f"existing dataset fps is not {v2.FPS}: {root}")
        self.count = 0

    @property
    def total_episodes(self) -> int:
        return int(self.dataset.meta.total_episodes)

    def add_frame(self, frame: dict[str, Any]) -> None:
        self.dataset.add_frame(frame)
        self.count += 1

    def save_episode(self) -> None:
        if self.count:
            self.dataset.save_episode()
        self.count = 0

    def discard_episode(self) -> None:
        if self.count:
            self.dataset.clear_episode_buffer(delete_images=True)
        self.count = 0

    def close(self) -> None:
        if self.count:
            self.discard_episode()
        self.dataset.finalize()


def option_value(arguments: list[str], name: str) -> str | None:
    for index, argument in enumerate(arguments):
        if argument == name and index + 1 < len(arguments):
            return arguments[index + 1]
        if argument.startswith(name + "="):
            return argument.split("=", 1)[1]
    return None


def add_default(arguments: list[str], name: str, value: str) -> None:
    if option_value(arguments, name) is None:
        arguments.extend((name, value))


def validate_cli(arguments: list[str]) -> tuple[Path, str]:
    for required in ("--hdf5-path", "--dataset-root", "--repo-id"):
        if option_value(arguments, required) is None:
            raise ValueError(f"{required} is required for the one-pass converter")
    add_default(arguments, "--image-shape", IMAGE_SHAPE_TEXT)
    add_default(arguments, "--global-crop", GLOBAL_CROP_TEXT)
    add_default(arguments, "--task-override", FULL_TASK)
    if option_value(arguments, "--image-shape") != IMAGE_SHAPE_TEXT:
        raise ValueError("one-pass Pi0.5 converter requires --image-shape 224,224,3")
    if option_value(arguments, "--global-crop") != GLOBAL_CROP_TEXT:
        raise ValueError("one-pass Pi0.5 converter requires --global-crop 0,140,640,340")
    for flag in ("--global-image-shape", "--left-wrist-image-shape", "--right-wrist-image-shape"):
        value = option_value(arguments, flag)
        if value is not None and value != IMAGE_SHAPE_TEXT:
            raise ValueError(f"{flag} must be {IMAGE_SHAPE_TEXT}")
    return Path(option_value(arguments, "--dataset-root")).expanduser().resolve(), str(
        option_value(arguments, "--repo-id")
    )


def write_manifest(output_root: Path, repo_id: str, action_mode: str) -> None:
    info_path = output_root / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    for key in v2.OUTPUT_IMAGE_KEYS.values():
        if info["features"][key]["shape"] != [224, 224, 3]:
            raise RuntimeError(f"wrong final image shape for {key}: {info['features'][key]['shape']}")
    eef_desc = (
        "state=absolute xyz + quaternion wxyz; "
        "action=t->t+1 RELATIVE xyz + quaternion wxyz (SE(3) composition, not naive quat subtraction), "
        "gripper stays absolute"
        if action_mode == "delta"
        else "state=absolute xyz + quaternion wxyz; action=next-frame absolute xyz + quaternion wxyz"
    )
    manifest = {
        "pipeline": "one-pass-hdf5-eef-contact-gripper-pi05-224-v1",
        "repo_id": repo_id,
        "source": "UMI HDF5; no intermediate LeRobot dataset",
        "global_crop": {"x": 0, "y": 140, "width": 640, "height": 340},
        "global_geometry": "640x340 -> 224x119 -> centered black pad 224x224",
        "wrist_geometry": "640x480 -> 224x168 -> centered black pad 224x224",
        "resize": "Pi0.5 resize_with_pad_torch geometry; bilinear align_corners=False",
        "eef": eef_desc,
        "action_mode": action_mode,
        "gripper": "contact-aware continuous target opening",
        "total_episodes": int(info["total_episodes"]),
        "total_frames": int(info["total_frames"]),
    }
    (output_root / "pi05_224_preprocess_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    arguments = list(sys.argv[1:])
    output_root, repo_id = validate_cli(arguments)
    torch.set_num_threads(max(1, int(option_value(arguments, "--decode-workers") or 3)))
    v2.crop_and_resize_frame = pi05_resize_with_pad_uint8
    v2.EpisodeWriter = EpisodeWriterCompat
    sys.argv = [sys.argv[0], *arguments]
    result = int(v2.main())
    if result == 0 and "--dry-run" not in arguments:
        write_manifest(output_root, repo_id, option_value(arguments, "--action-mode") or "absolute")
        print(f"one-pass Pi0.5 224 manifest: {output_root / 'pi05_224_preprocess_manifest.json'}")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
