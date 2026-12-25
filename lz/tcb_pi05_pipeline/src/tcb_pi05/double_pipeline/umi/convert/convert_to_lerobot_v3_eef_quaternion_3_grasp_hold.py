#!/usr/bin/env python3
"""Convert UMI HDF5 to LeRobot EEF data with contact-aware grasp holds.

This is a non-destructive v3 wrapper around
``convert_to_lerobot_v3_eef_quaternion_2.py``.  It keeps v2's contact-aware
continuous gripper action, and optionally inserts duplicate observation/action
frames when a just-closed gripper would otherwise immediately lift cloth.

The source HDF5, v2 script, and pre-existing LeRobot roots are never changed.
Use a new ``--dataset-root`` for every test conversion.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent
V2_PATH = HERE / "convert_to_lerobot_v3_eef_quaternion_2.py"
# v2's historical relative lookup resolves to ``.../src/code/lerobot`` in
# this checkout.  The actual local LeRobot source is one level higher.
LOCAL_LEROBOT_SRC = HERE.parents[4] / "code" / "lerobot" / "src"
if LOCAL_LEROBOT_SRC.is_dir() and str(LOCAL_LEROBOT_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_LEROBOT_SRC))
# The historical v2 script used the pre-2026 RGBEncoderConfig spelling.  The
# installed local LeRobot checkout renamed it to VideoEncoderConfig while
# retaining the same constructor fields used here.
from lerobot.configs import video as lerobot_video  # noqa: E402

if not hasattr(lerobot_video, "RGBEncoderConfig"):
    lerobot_video.RGBEncoderConfig = lerobot_video.VideoEncoderConfig
SPEC = importlib.util.spec_from_file_location("tcb705_eef_converter_v2", V2_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load v2 converter: {V2_PATH}")
v2 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = v2
SPEC.loader.exec_module(v2)


PIPELINE_VERSION = "tcb705-umi-dual-hdf5-eef-quaternion-wxyz-state16-contact-gripper-v3-grasp-hold"
HOLD_PARAMS: dict[str, float | int] = {}


class EpisodeWriterCompat:
    """v2 metadata/feature contract with the current LeRobot encoder API."""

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
            if root.exists() and any(root.iterdir()):
                raise RuntimeError(
                    f"Existing dataset root is not a valid LeRobot dataset: {root}; "
                    f"missing {info_path}. Use a new --dataset-root."
                )
            if root.exists():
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
                    raise RuntimeError(f"Existing dataset {key} is not the EEF quaternion state16 contract: {root}")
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


def find_grasp_hold_events(
    state_series,
    gripper_action,
    *,
    hold_close_threshold: float,
    pre_contact_stable_frames: int,
    pre_contact_max_travel_m: float,
    lift_window_frames: int,
    min_lift_m: float,
) -> dict[int, tuple[bool, bool]]:
    """Find source-frame anchors that need a whole-robot grasp hold.

    An anchor is the first low-opening contact target in a close cycle.  It is retained
    only when that arm's recorded target Z rises by ``min_lift_m`` within the
    following ``lift_window_frames``.  The returned booleans identify which
    gripper(s) must be forced to the fully-closed action during the hold.
    """
    if hold_close_threshold < 0.0 or hold_close_threshold > 1.0:
        raise ValueError("--grasp-hold-contact-threshold must be in [0, 1]")
    if lift_window_frames <= 0:
        raise ValueError("--grasp-hold-lift-window-frames must be positive")
    if pre_contact_stable_frames <= 0:
        raise ValueError("--grasp-hold-pre-contact-stable-frames must be positive")
    if pre_contact_max_travel_m < 0.0:
        raise ValueError("--grasp-hold-pre-contact-max-travel-m must be non-negative")
    if min_lift_m < 0.0:
        raise ValueError("--grasp-hold-min-lift-m must be non-negative")

    events: dict[int, list[bool]] = {}
    # state/action layouts are left pose 0:7 + gripper7, right pose 8:15 + gripper15.
    for arm, (gripper_index, position_offset, z_index) in enumerate(((0, 0, 2), (1, 8, 10))):
        closed_latched = False
        for anchor in range(1, len(gripper_action) - 1):
            opening = float(gripper_action[anchor, arm])
            if opening > hold_close_threshold:
                closed_latched = False
                continue
            if closed_latched:
                continue
            stable_start = max(0, anchor - pre_contact_stable_frames + 1)
            stable_positions = state_series[stable_start : anchor + 1, position_offset : position_offset + 3]
            stable_travel = float(v2.np.max(v2.np.linalg.norm(stable_positions - stable_positions[-1], axis=1)))
            # A low opening during an approach is intentional continuous
            # motion.  Keep it unchanged and keep looking for the later
            # stationary contact point in the same close cycle.
            if stable_travel > pre_contact_max_travel_m:
                continue
            stop = min(len(state_series), anchor + lift_window_frames + 1)
            lift_m = float(np.max(state_series[anchor:stop, z_index]) - state_series[anchor, z_index])
            if lift_m >= min_lift_m:
                flags = events.setdefault(anchor, [False, False])
                flags[gripper_index] = True
                closed_latched = True
    return {anchor: (flags[0], flags[1]) for anchor, flags in events.items()}


def find_partial_open_regrasp_events(
    state_series,
    detection_opening,
    first_events: dict[int, tuple[bool, bool]],
    *,
    contact_threshold: float,
    full_release_threshold: float,
    reopen_rise: float,
    reclose_drop: float,
    min_reposition_m: float,
    max_delay_frames: int,
    pre_contact_stable_frames: int,
    pre_contact_max_travel_m: float,
    lift_window_frames: int,
    min_lift_m: float,
) -> dict[int, tuple[bool, bool]]:
    """Detect a retry that partly opens, repositions, then closes again.

    Full reopen/reclose cycles are already covered by ``find_grasp_hold_events``.
    This handles the difficult case where feedback never rises above the normal
    release threshold, so the first close cycle would otherwise stay latched.
    """
    if max_delay_frames <= 0:
        raise ValueError("--grasp-hold-retry-max-delay-frames must be positive")
    if min(reopen_rise, reclose_drop, min_reposition_m) < 0.0:
        raise ValueError("grasp-hold retry thresholds must be non-negative")

    retries: dict[int, list[bool]] = {}
    for arm, (position_offset, z_index) in enumerate(((0, 2), (8, 10))):
        anchors = sorted(anchor for anchor, flags in first_events.items() if flags[arm])
        previous_anchor = -1
        for initial_anchor in anchors:
            # Do not rediscover a retry inside a later independent full-open
            # close cycle.  Search only the interval after this anchor and
            # before the next ordinary event.
            if initial_anchor <= previous_anchor:
                continue
            stop = min(len(detection_opening) - 1, initial_anchor + max_delay_frames)
            next_ordinary = next((value for value in anchors if value > initial_anchor), None)
            if next_ordinary is not None:
                stop = min(stop, next_ordinary - 1)
            peak_index = None
            for index in range(initial_anchor + 1, stop + 1):
                # A full opening belongs to the ordinary re-open/re-close path.
                if float(detection_opening[index, arm]) >= full_release_threshold:
                    break
                if float(detection_opening[index, arm] - detection_opening[initial_anchor, arm]) >= reopen_rise:
                    peak_index = index
                    break
            if peak_index is None:
                previous_anchor = initial_anchor
                continue
            retry_anchor = None
            for index in range(peak_index + 1, stop + 1):
                if float(detection_opening[peak_index, arm] - detection_opening[index, arm]) < reclose_drop:
                    continue
                if float(detection_opening[index, arm]) > contact_threshold:
                    continue
                stable_start = max(0, index - pre_contact_stable_frames + 1)
                stable_positions = state_series[stable_start : index + 1, position_offset : position_offset + 3]
                stable_travel = float(v2.np.max(v2.np.linalg.norm(stable_positions - stable_positions[-1], axis=1)))
                if stable_travel > pre_contact_max_travel_m:
                    continue
                displacement = float(
                    v2.np.linalg.norm(
                        state_series[index, position_offset : position_offset + 3]
                        - state_series[initial_anchor, position_offset : position_offset + 3]
                    )
                )
                lift_stop = min(len(state_series), index + lift_window_frames + 1)
                lift_m = float(v2.np.max(state_series[index:lift_stop, z_index]) - state_series[index, z_index])
                if displacement >= min_reposition_m and lift_m >= min_lift_m:
                    retry_anchor = index
                    break
            if retry_anchor is not None:
                flags = retries.setdefault(retry_anchor, [False, False])
                flags[arm] = True
            previous_anchor = initial_anchor
    return {anchor: (flags[0], flags[1]) for anchor, flags in retries.items()}


def _frame(
    current_frames: dict[str, Any],
    state,
    action,
    source_joints,
    next_joints,
    rpy,
    next_rpy,
    quat,
    next_quat,
    raw_gripper,
    next_raw_gripper,
    smooth_gripper,
    next_smooth_gripper,
    gripper_target,
    source_index: int,
    next_source_index: int,
    task: str,
) -> dict[str, Any]:
    return {
        v2.OBS_STATE: state,
        v2.ACTION: action,
        v2.OUTPUT_IMAGE_KEYS["global"]: current_frames["global"],
        v2.OUTPUT_IMAGE_KEYS["left_wrist"]: current_frames["left_wrist"],
        v2.OUTPUT_IMAGE_KEYS["right_wrist"]: current_frames["right_wrist"],
        "debug.joints_rad": source_joints,
        "debug.next_joints_rad": next_joints,
        "debug.eef_pose_rpy": rpy,
        "debug.next_eef_pose_rpy": next_rpy,
        "debug.eef_quat_wxyz": quat,
        "debug.next_eef_quat_wxyz": next_quat,
        "debug.gripper_raw": raw_gripper,
        "debug.next_gripper_raw": next_raw_gripper,
        "debug.gripper_smooth_raw": smooth_gripper,
        "debug.next_gripper_smooth_raw": next_smooth_gripper,
        "debug.gripper_action_target": gripper_target,
        "debug.timing": v2.np.asarray(
            [1000.0 / v2.FPS, float(source_index), float(next_source_index)], dtype=v2.np.float32
        ),
        "task": task,
    }


def convert_hdf5_episode_with_grasp_hold(
    writer,
    hdf5_path: Path,
    allow_missing_images: bool,
    left_closed: float,
    left_open: float,
    right_closed: float,
    right_open: float,
    median_window: int,
    max_step_raw: float,
    lowpass_alpha: float,
    contact_gripper_params: dict[str, float],
    task_fallback: str,
    task_override: str | None,
    image_shapes,
    crops,
    decode_workers: int,
    dry_run: bool,
) -> dict[str, int]:
    """v2 conversion plus optional duplicated hold frames at grasp anchors."""
    with v2.h5py.File(hdf5_path, "r") as h5:
        if v2.JOINT_KEY not in h5 or v2.EEF_KEY not in h5:
            raise RuntimeError(f"{hdf5_path}: required HDF5 datasets are 'joint' and 'eef_pose'")
        joint_data = v2.np.asarray(h5[v2.JOINT_KEY][:], dtype=v2.np.float32)
        eef_data = v2.np.asarray(h5[v2.EEF_KEY][:], dtype=v2.np.float32)
        if joint_data.ndim != 2 or joint_data.shape[1] < 16:
            raise RuntimeError(f"{hdf5_path}: expected joint shape [N, >=16], got {joint_data.shape}")
        if eef_data.ndim != 2 or eef_data.shape[1] < 14:
            raise RuntimeError(f"{hdf5_path}: expected eef_pose shape [N, >=14], got {eef_data.shape}")
        video_reader = v2.HDF5VideoReader(
            h5, allow_missing_images, min(len(joint_data), len(eef_data)), image_shapes, crops
        )
        task = v2.read_task(h5, task_fallback, task_override)

    frame_count = min(len(joint_data), len(eef_data), video_reader.frame_count)
    if frame_count < 2:
        raise RuntimeError(f"{hdf5_path}: need at least 2 aligned frames, got {frame_count}")

    raw_gripper = v2.np.stack([joint_data[:frame_count, 7], joint_data[:frame_count, 15]], axis=1).astype(v2.np.float32)
    smooth_gripper = v2.np.stack(
        [
            v2.smooth_gripper_raw(raw_gripper[:, 0], median_window, max_step_raw, lowpass_alpha),
            v2.smooth_gripper_raw(raw_gripper[:, 1], median_window, max_step_raw, lowpass_alpha),
        ],
        axis=1,
    )
    state_opening = v2.np.stack(
        [
            v2.normalize_gripper_opening(raw_gripper[:, 0], left_closed, left_open),
            v2.normalize_gripper_opening(raw_gripper[:, 1], right_closed, right_open),
        ],
        axis=1,
    )
    detection_opening = v2.np.stack(
        [
            v2.normalize_gripper_opening(smooth_gripper[:, 0], left_closed, left_open),
            v2.normalize_gripper_opening(smooth_gripper[:, 1], right_closed, right_open),
        ],
        axis=1,
    )
    gripper_action = v2.np.stack(
        [
            v2.build_contact_aware_gripper_action(state_opening[:, 0], detection_opening=detection_opening[:, 0], **contact_gripper_params),
            v2.build_contact_aware_gripper_action(state_opening[:, 1], detection_opening=detection_opening[:, 1], **contact_gripper_params),
        ],
        axis=1,
    ).astype(v2.np.float32)
    state_series, rpy_series, quat_series = v2.make_eef_series(eef_data[:frame_count], state_opening)
    source_joints = v2.np.concatenate([joint_data[:frame_count, 0:7], joint_data[:frame_count, 8:15]], axis=1).astype(v2.np.float32)

    hold_frames = int(HOLD_PARAMS["frames"])
    events = (
        find_grasp_hold_events(
            state_series,
            gripper_action,
            hold_close_threshold=float(HOLD_PARAMS["contact_threshold"]),
            pre_contact_stable_frames=int(HOLD_PARAMS["pre_contact_stable_frames"]),
            pre_contact_max_travel_m=float(HOLD_PARAMS["pre_contact_max_travel_m"]),
            lift_window_frames=int(HOLD_PARAMS["lift_window_frames"]),
            min_lift_m=float(HOLD_PARAMS["min_lift_m"]),
        )
        if hold_frames > 0
        else {}
    )
    retry_events = (
        find_partial_open_regrasp_events(
            state_series,
            detection_opening,
            events,
            contact_threshold=float(HOLD_PARAMS["contact_threshold"]),
            full_release_threshold=float(HOLD_PARAMS["release_threshold"]),
            reopen_rise=float(HOLD_PARAMS["retry_reopen_rise"]),
            reclose_drop=float(HOLD_PARAMS["retry_reclose_drop"]),
            min_reposition_m=float(HOLD_PARAMS["retry_min_reposition_m"]),
            max_delay_frames=int(HOLD_PARAMS["retry_max_delay_frames"]),
            pre_contact_stable_frames=int(HOLD_PARAMS["pre_contact_stable_frames"]),
            pre_contact_max_travel_m=float(HOLD_PARAMS["pre_contact_max_travel_m"]),
            lift_window_frames=int(HOLD_PARAMS["lift_window_frames"]),
            min_lift_m=float(HOLD_PARAMS["min_lift_m"]),
        )
        if hold_frames > 0
        else {}
    )
    if retry_events:
        merged = {anchor: [flags[0], flags[1]] for anchor, flags in events.items()}
        for anchor, flags in retry_events.items():
            existing = merged.setdefault(anchor, [False, False])
            existing[0] = existing[0] or flags[0]
            existing[1] = existing[1] or flags[1]
        events = {anchor: (flags[0], flags[1]) for anchor, flags in merged.items()}
    # Once a contact event is accepted, action must remain fully closed until
    # the original target clearly starts opening again.  Without this latch the
    # old v2 12-frame tail can partially reopen the gripper immediately after
    # the inserted pause.
    target_gripper = gripper_action.copy()
    forced_close = v2.np.zeros_like(target_gripper, dtype=bool)
    release_threshold = float(HOLD_PARAMS["release_threshold"])
    if not 0.0 <= release_threshold <= 1.0:
        raise ValueError("--grasp-hold-release-threshold must be in [0, 1]")
    for anchor, trigger_arms in events.items():
        for arm, active in enumerate(trigger_arms):
            if not active:
                continue
            release = frame_count
            for candidate in range(anchor + 1, frame_count):
                if float(gripper_action[candidate, arm]) >= release_threshold:
                    release = candidate
                    break
            forced_close[anchor:release, arm] = True
    target_gripper[forced_close] = 0.0

    if events:
        anchors = ", ".join(
            f"{anchor}:{'L' if flags[0] else ''}{'R' if flags[1] else ''}"
            for anchor, flags in sorted(events.items())
        )
        print(
            f"{hdf5_path}: grasp_hold_events={len(events)} retry_events={len(retry_events)} "
            f"hold_frames_each={hold_frames} anchors={anchors}"
        )
    else:
        print(f"{hdf5_path}: grasp_hold_events=0")
    written = invalid = inserted_hold_frames = 0
    try:
        for index in range(frame_count - 1):
            current_frames = video_reader.read()
            event = events.get(index)
            if event is not None:
                # The closing target has already brought the robot to this source
                # pose.  Hold both arms there, but force only trigger arm(s) to 0.
                hold_target = target_gripper[index].copy()
                hold_action = state_series[index].copy()
                if event[0]:
                    hold_target[0] = 0.0
                if event[1]:
                    hold_target[1] = 0.0
                # The model and replay consume ACTION, not the debug target.
                # Carry both arms' latched targets into the self-pose hold so a
                # previously grasped partner arm is never partially reopened.
                hold_action[7] = hold_target[0]
                hold_action[15] = hold_target[1]
                for _ in range(hold_frames):
                    frame = _frame(
                        current_frames, state_series[index], hold_action,
                        source_joints[index], source_joints[index],
                        rpy_series[index], rpy_series[index], quat_series[index], quat_series[index],
                        raw_gripper[index], raw_gripper[index], smooth_gripper[index], smooth_gripper[index],
                        hold_target, index, index, task,
                    )
                    if not v2.np.isfinite(frame[v2.OBS_STATE]).all() or not v2.np.isfinite(frame[v2.ACTION]).all():
                        invalid += 1
                        continue
                    if not dry_run:
                        if writer is None:
                            raise RuntimeError("writer is required when dry_run is false")
                        writer.add_frame(frame)
                    written += 1
                    inserted_hold_frames += 1

            action = state_series[index + 1].copy()
            action[7] = target_gripper[index + 1, 0]
            action[15] = target_gripper[index + 1, 1]
            frame = _frame(
                current_frames, state_series[index], action,
                source_joints[index], source_joints[index + 1],
                rpy_series[index], rpy_series[index + 1], quat_series[index], quat_series[index + 1],
                raw_gripper[index], raw_gripper[index + 1], smooth_gripper[index], smooth_gripper[index + 1],
                target_gripper[index + 1], index, index + 1, task,
            )
            if not v2.np.isfinite(frame[v2.OBS_STATE]).all() or not v2.np.isfinite(frame[v2.ACTION]).all():
                invalid += 1
                continue
            if not dry_run:
                if writer is None:
                    raise RuntimeError("writer is required when dry_run is false")
                writer.add_frame(frame)
            written += 1
    finally:
        video_reader.close()

    if not dry_run:
        if writer is None:
            raise RuntimeError("writer is required when dry_run is false")
        if written:
            writer.save_episode()
        else:
            writer.discard_episode()
    return {
        "written": written,
        "invalid": invalid,
        "source_frames": frame_count,
        "grasp_hold_events": len(events),
        "inserted_hold_frames": inserted_hold_frames,
    }


def build_parser():
    parser = v2.build_parser()
    parser.description = __doc__
    parser.add_argument(
        "--grasp-hold-frames", type=int, default=30,
        help="duplicate whole-robot hold frames per immediate-lift grasp; 30 equals 1.0 s at 30 Hz; 0 disables",
    )
    parser.add_argument(
        "--grasp-hold-contact-threshold", type=float, default=0.10,
        help="first low-opening target treated as cloth contact; it is immediately forced to 0",
    )
    parser.add_argument("--grasp-hold-lift-window-frames", type=int, default=30)
    parser.add_argument("--grasp-hold-min-lift-m", type=float, default=0.010)
    parser.add_argument(
        "--grasp-hold-pre-contact-stable-frames", type=int, default=6,
        help="require this many trailing source frames to be spatially stable before forcing a grasp hold",
    )
    parser.add_argument(
        "--grasp-hold-pre-contact-max-travel-m", type=float, default=0.005,
        help="maximum XYZ travel across the pre-contact stable window; moving closes are preserved",
    )
    parser.add_argument(
        "--grasp-hold-release-threshold", type=float, default=0.15,
        help="resume original continuous command only after this opening is reached during release",
    )
    parser.add_argument(
        "--grasp-hold-retry-reopen-rise", type=float, default=0.03,
        help="minimum low-range feedback rise that begins a partial-open retry candidate",
    )
    parser.add_argument(
        "--grasp-hold-retry-reclose-drop", type=float, default=0.03,
        help="minimum feedback drop after the partial reopen that confirms a re-grasp",
    )
    parser.add_argument(
        "--grasp-hold-retry-min-reposition-m", type=float, default=0.015,
        help="minimum same-arm XYZ adjustment between first grasp and retry",
    )
    parser.add_argument(
        "--grasp-hold-retry-max-delay-frames", type=int, default=90,
        help="look for the low-opening retry for at most this many frames after the first grasp",
    )
    return parser


def main() -> int:
    parser = build_parser()
    original_build_parser = v2.build_parser
    original_converter = v2.convert_hdf5_episode
    original_writer = v2.EpisodeWriter
    original_version = v2.PIPELINE_VERSION
    try:
        args, unknown = parser.parse_known_args()
        if unknown:
            parser.error(f"unrecognized arguments: {' '.join(unknown)}")
        if args.grasp_hold_frames < 0:
            parser.error("--grasp-hold-frames must be non-negative")
        HOLD_PARAMS.update(
            frames=int(args.grasp_hold_frames),
            contact_threshold=float(args.grasp_hold_contact_threshold),
            lift_window_frames=int(args.grasp_hold_lift_window_frames),
            min_lift_m=float(args.grasp_hold_min_lift_m),
            pre_contact_stable_frames=int(args.grasp_hold_pre_contact_stable_frames),
            pre_contact_max_travel_m=float(args.grasp_hold_pre_contact_max_travel_m),
            release_threshold=float(args.grasp_hold_release_threshold),
            retry_reopen_rise=float(args.grasp_hold_retry_reopen_rise),
            retry_reclose_drop=float(args.grasp_hold_retry_reclose_drop),
            retry_min_reposition_m=float(args.grasp_hold_retry_min_reposition_m),
            retry_max_delay_frames=int(args.grasp_hold_retry_max_delay_frames),
        )
        v2.PIPELINE_VERSION = PIPELINE_VERSION
        v2.build_parser = lambda: parser
        v2.convert_hdf5_episode = convert_hdf5_episode_with_grasp_hold
        v2.EpisodeWriter = EpisodeWriterCompat
        result = v2.main()
        dataset_root = Path(args.dataset_root).expanduser().resolve()
        contract_path = dataset_root / "meta" / "eef_quaternion_contract.json"
        if result == 0 and not args.dry_run and contract_path.is_file():
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
            contract["pipeline_version"] = PIPELINE_VERSION
            contract["grasp_hold_semantics"] = {
                "whole_robot_pose_hold": True,
                "hold_frames": int(args.grasp_hold_frames),
                "hold_duration_seconds": float(args.grasp_hold_frames) / float(v2.FPS),
                "contact_threshold": float(args.grasp_hold_contact_threshold),
                "lift_window_frames": int(args.grasp_hold_lift_window_frames),
                "min_lift_m": float(args.grasp_hold_min_lift_m),
                "pre_contact_stable_frames": int(args.grasp_hold_pre_contact_stable_frames),
                "pre_contact_max_travel_m": float(args.grasp_hold_pre_contact_max_travel_m),
                "release_threshold": float(args.grasp_hold_release_threshold),
                "trigger": "first low-opening target with a stable pre-contact EEF window, followed by same-arm positive-Z lift inside the lift window",
                "gripper_latch": "trigger arm action is forced to 0 through the contact-to-release interval",
                "partial_open_regrasp": {
                    "enabled": True,
                    "reopen_rise": float(args.grasp_hold_retry_reopen_rise),
                    "reclose_drop": float(args.grasp_hold_retry_reclose_drop),
                    "min_reposition_m": float(args.grasp_hold_retry_min_reposition_m),
                    "max_delay_frames": int(args.grasp_hold_retry_max_delay_frames),
                },
                "images": "the source image at the grasp anchor is duplicated for each inserted hold frame",
            }
            contract_path.write_text(json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return result
    finally:
        v2.build_parser = original_build_parser
        v2.convert_hdf5_episode = original_converter
        v2.EpisodeWriter = original_writer
        v2.PIPELINE_VERSION = original_version


if __name__ == "__main__":
    raise SystemExit(main())
