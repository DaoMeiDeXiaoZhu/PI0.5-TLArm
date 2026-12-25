#!/usr/bin/env python3
"""Run the unmodified v2 EEF converter against this checkout's LeRobot API.

This launcher deliberately does not replace any v2 trajectory, quaternion, or
gripper-processing function.  It only aliases the renamed video encoder class
and adapts LeRobotDataset's ``rgb_encoder`` keyword to ``camera_encoder``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
_V2_REL = Path("src/tcb_pi05/double_pipeline/umi/convert/convert_to_lerobot_v3_eef_quaternion_2.py")


def _find_pipeline() -> Path:
    env = os.environ.get("TCB_PI05_PIPELINE")
    candidates = [Path(env)] if env else []
    candidates += [
        Path("~/lz/tcb_pi05_pipeline"),
        HERE.parents[2] / "tcb_pi05_pipeline",   # sibling of the 训练脚本整理 folder, e.g. ~/vla/tcb_pi05_pipeline
        Path("~/vla/tcb_pi05_pipeline"),
    ]
    for c in candidates:
        c = c.expanduser().resolve()
        if (c / "code" / "lerobot" / "src").is_dir():
            return c
    raise RuntimeError(
        "Cannot locate the tcb_pi05_pipeline checkout (tried "
        + ", ".join(str(c) for c in candidates)
        + "). Set TCB_PI05_PIPELINE to its absolute path."
    )


PIPELINE = _find_pipeline()
LEROBOT_SRC = PIPELINE / "code" / "lerobot" / "src"
# Prefer the pipeline's own copy (unchanged behaviour); the identical copy next to this launcher is the fallback.
V2_PATH = PIPELINE / _V2_REL if (PIPELINE / _V2_REL).is_file() else HERE / _V2_REL.name
if not V2_PATH.is_file():
    raise RuntimeError(f"cannot find the v2 converter: {V2_PATH}")

if str(LEROBOT_SRC) not in sys.path:
    sys.path.insert(0, str(LEROBOT_SRC))

from lerobot.configs import video as lerobot_video  # noqa: E402

if not hasattr(lerobot_video, "RGBEncoderConfig"):
    lerobot_video.RGBEncoderConfig = lerobot_video.VideoEncoderConfig

spec = importlib.util.spec_from_file_location("tcb705_eef_converter_v2", V2_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot load v2 converter: {V2_PATH}")
v2 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = v2
spec.loader.exec_module(v2)


class EpisodeWriterV2ApiCompat:
    """Exact v2 writer lifecycle with only the LeRobot encoder kwarg renamed."""

    def __init__(
        self,
        root: Path,
        repo_id: str,
        image_shapes,
        image_writer_processes: int,
        image_writer_threads: int,
        rgb_encoder,
    ):
        info_path = root / "meta" / "info.json"
        if not root.exists() or not info_path.exists():
            if root.exists():
                if any(root.iterdir()):
                    raise RuntimeError(
                        f"Existing dataset root is not a valid LeRobot dataset: {root}; "
                        f"missing {info_path}. Use a new --dataset-root."
                    )
                v2.shutil.rmtree(root)
            self.dataset = v2.LeRobotDataset.create(
                repo_id=repo_id,
                fps=v2.FPS,
                root=root,
                robot_type=v2.ROBOT_TYPE,
                features=v2.features(image_shapes),
                use_videos=True,
                image_writer_processes=image_writer_processes,
                image_writer_threads=image_writer_threads,
                camera_encoder=rgb_encoder,
            )
        else:
            self.dataset = v2.LeRobotDataset.resume(
                repo_id=repo_id,
                root=root,
                image_writer_processes=image_writer_processes,
                image_writer_threads=image_writer_threads,
                camera_encoder=rgb_encoder,
            )
            if int(self.dataset.meta.fps) != v2.FPS:
                raise RuntimeError(f"Existing dataset fps={self.dataset.meta.fps}, expected {v2.FPS}")
            existing = self.dataset.meta.features
            for key in (v2.OBS_STATE, v2.ACTION):
                expected = v2.STATE_NAMES if key == v2.OBS_STATE else v2.ACTION_NAMES
                if tuple(existing[key]["shape"]) != (16,) or list(existing[key]["names"]) != expected:
                    raise RuntimeError(f"Existing dataset is not the v2 EEF quaternion state16 contract: {root}")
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


v2.EpisodeWriter = EpisodeWriterV2ApiCompat
raise SystemExit(v2.main())
