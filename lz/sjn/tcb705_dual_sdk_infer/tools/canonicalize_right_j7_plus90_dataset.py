#!/usr/bin/env python3
"""Build a separate, right-J7 +90 degree canonical LeRobot EEF dataset.

The source dataset contains two physically equivalent camera rigs:

* right wrist camera mounted on the robot's right, with right J7 near +90 deg;
* right wrist camera mounted on the robot's left, with right J7 near -90 deg.

The second rig used the opposite wrist-roll angle to produce the same RGB
view.  This tool preserves every source video byte and makes the robot labels
consistent with the first rig: for every -90 degree episode it adds pi to
right J7 and recomputes the right TCP xyz/quaternion/RPY from the same TCB705
URDF used by the teleoperation stack.  It never mutates the source root.

The default also removes the independently audited episodes that do not start
from the shared home pose.  Pass --keep-start-anomalies only when deliberately
training a variable-start policy.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation


DEFAULT_SOURCE = Path(
    "/home/ubuntu/lz/tcb_pi05_pipeline/730/merged_lerobot_1334_global_crop_0_140_640_340"
)
DEFAULT_OUTPUT = DEFAULT_SOURCE.with_name(DEFAULT_SOURCE.name + "_rightj7p90_homeclean")
DEFAULT_URDF = Path("/home/ubuntu/lz/spacemouse_ros2/tl_robot_description/urdf/dual_tcb705.urdf")
DEFAULT_REPO_ID = "local/tcb705_dual_eef_fold_shorts_1334_global_crop_rightj7p90_homeclean"

# These 41 episodes were measured to begin more than 20 mm from the common
# right-arm home pose.  They are unrelated to the camera/J7 convention and
# would reintroduce a second initial condition into a fixed-home policy.
HOME_START_ANOMALIES = frozenset(
    {
        144, 248, 254, 257, 261, 287, 291, 298, 299, 302, 322, 587, 589,
        590, 592, 593, 626, 627, 630, 633, 634, 810, 915, 932, 955, 958,
        959, 960, 964, 967, 968, 1127, 1249, 1254, 1260, 1264, 1268, 1287,
        1291, 1294, 1301,
    }
)
QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--keep-start-anomalies", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="validate geometry and report changes without writing")
    parser.add_argument("--fk-samples-per-mode", type=int, default=128)
    parser.add_argument("--fk-max-position-mm", type=float, default=2.0)
    parser.add_argument("--fk-max-rotation-deg", type=float, default=2.0)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_robot_kinematics(urdf: Path):
    module_path = Path("/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/tl_kinematics/tl_kinematics.py")
    if not module_path.is_file():
        raise FileNotFoundError(module_path)
    spec = importlib.util.spec_from_file_location("tcb705_dataset_fk", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RobotKinematics(str(urdf), "right_tl_robot_link0", "right_tl_robot_link_end")


def wxyz_from_transform(transform: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(transform[:3, :3]).as_quat()
    return np.asarray([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float32)


def fk_right(robot: Any, joints_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right TCP xyz, RPY(xyz), quaternion(wxyz) for N x 7 joints."""
    joints_rad = np.asarray(joints_rad, dtype=np.float64)
    if joints_rad.ndim != 2 or joints_rad.shape[1] != 7:
        raise ValueError(f"expected right joints [N,7], got {joints_rad.shape}")
    xyz = np.empty((len(joints_rad), 3), dtype=np.float32)
    rpy = np.empty((len(joints_rad), 3), dtype=np.float32)
    quat = np.empty((len(joints_rad), 4), dtype=np.float32)
    for index, joint in enumerate(joints_rad):
        transform = robot.fkine(joint, unit="radians")
        xyz[index] = transform[:3, 3]
        rotation = Rotation.from_matrix(transform[:3, :3])
        rpy[index] = rotation.as_euler("xyz")
        quat[index] = wxyz_from_transform(transform)
    # q and -q denote the same orientation.  Keep serialization continuous
    # within each source episode, just as the original converter did.
    for index in range(1, len(quat)):
        if float(np.dot(quat[index - 1], quat[index])) < 0.0:
            quat[index] *= -1.0
    return xyz, rpy, quat


def right_mode(j7_rad: float) -> str:
    degree = math.degrees(float(j7_rad))
    if 45.0 <= degree <= 135.0:
        return "plus90"
    if -135.0 <= degree <= -45.0:
        return "minus90"
    return "other"


def source_data_paths(root: Path) -> list[Path]:
    result = sorted((root / "data").rglob("*.parquet"))
    if not result:
        raise FileNotFoundError(f"no data parquet under {root}")
    return result


def load_episodes(root: Path) -> pd.DataFrame:
    paths = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no episode metadata under {root}")
    episodes = pd.concat([pq.read_table(path).to_pandas() for path in paths], ignore_index=True)
    episodes = episodes.sort_values("episode_index").reset_index(drop=True)
    ids = episodes["episode_index"].astype(int).tolist()
    if ids != list(range(len(ids))):
        raise RuntimeError("source episode indices are not contiguous")
    return episodes


def collect_modes(root: Path) -> dict[int, str]:
    modes: dict[int, str] = {}
    for path in source_data_paths(root):
        table = pq.read_table(path, columns=["episode_index", "frame_index", "debug.joints_rad"])
        frame = table.to_pandas().sort_values(["episode_index", "frame_index"])
        first = frame.groupby("episode_index", sort=False).first()
        for episode_id, row in first.iterrows():
            joints = np.asarray(row["debug.joints_rad"], dtype=np.float64)
            if joints.shape != (14,):
                raise RuntimeError(f"episode {episode_id}: debug.joints_rad has shape {joints.shape}, expected 14")
            modes[int(episode_id)] = right_mode(joints[13])
    return modes


def fk_gate(
    root: Path,
    modes: dict[int, str],
    robot: Any,
    samples_per_mode: int,
    max_position_mm: float,
    max_rotation_deg: float,
) -> dict[str, Any]:
    """Verify recorded EEF labels are in this URDF's coordinate system."""
    selected: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"plus90": [], "minus90": []}
    for path in source_data_paths(root):
        table = pq.read_table(path, columns=["episode_index", "debug.joints_rad", "observation.state"])
        for episode_id, joints, state in zip(
            table["episode_index"].to_pylist(), table["debug.joints_rad"].to_pylist(), table["observation.state"].to_pylist(), strict=True
        ):
            mode = modes[int(episode_id)]
            if mode in selected and len(selected[mode]) < samples_per_mode:
                selected[mode].append((np.asarray(joints, dtype=np.float64), np.asarray(state, dtype=np.float64)))
        if all(len(values) >= samples_per_mode for values in selected.values()):
            break
    report: dict[str, Any] = {}
    for mode, rows in selected.items():
        if not rows:
            raise RuntimeError(f"no {mode} rows found for FK gate")
        joint_array = np.stack([row[0][7:14] for row in rows])
        source_state = np.stack([row[1][8:15] for row in rows])
        xyz, _rpy, quat = fk_right(robot, joint_array)
        position_mm = np.linalg.norm(xyz.astype(np.float64) - source_state[:, :3], axis=1) * 1000.0
        dot = np.abs(np.sum(quat.astype(np.float64) * source_state[:, 3:7], axis=1))
        rotation_deg = np.degrees(2.0 * np.arccos(np.clip(dot, -1.0, 1.0)))
        report[mode] = {
            "rows": len(rows),
            "position_mm_max": float(position_mm.max()),
            "position_mm_p95": float(np.quantile(position_mm, 0.95)),
            "rotation_deg_max": float(rotation_deg.max()),
            "rotation_deg_p95": float(np.quantile(rotation_deg, 0.95)),
        }
        if position_mm.max() > max_position_mm or rotation_deg.max() > max_rotation_deg:
            raise RuntimeError(
                f"FK gate failed for {mode}: max {position_mm.max():.3f} mm / {rotation_deg.max():.3f} deg, "
                f"limits {max_position_mm:.3f} mm / {max_rotation_deg:.3f} deg"
            )
    return report


def numeric_stats(values: np.ndarray) -> dict[str, list[float] | list[int]]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": np.min(values, axis=0).tolist(),
        "max": np.max(values, axis=0).tolist(),
        "mean": np.mean(values, axis=0).tolist(),
        "std": np.std(values, axis=0).tolist(),
        "count": [len(values)],
        **{name: np.quantile(values, q, axis=0).tolist() for name, q in QUANTILES.items()},
    }


def rewrite_minus90_rows(frame: pd.DataFrame, robot: Any) -> pd.DataFrame:
    """Apply the canonical right J7 convention to one complete episode."""
    rewritten = frame.copy()
    current = np.asarray(rewritten["debug.joints_rad"].tolist(), dtype=np.float64)
    nxt = np.asarray(rewritten["debug.next_joints_rad"].tolist(), dtype=np.float64)
    if current.ndim != 2 or current.shape[1] != 14 or nxt.shape != current.shape:
        raise RuntimeError("debug joint arrays must be [N,14]")
    current[:, 13] += math.pi
    nxt[:, 13] += math.pi
    xyz, rpy, quat = fk_right(robot, current[:, 7:14])
    next_xyz, next_rpy, next_quat = fk_right(robot, nxt[:, 7:14])

    state = np.asarray(rewritten["observation.state"].tolist(), dtype=np.float32)
    action = np.asarray(rewritten["action"].tolist(), dtype=np.float32)
    state[:, 8:11], state[:, 11:15] = xyz, quat
    action[:, 8:11], action[:, 11:15] = next_xyz, next_quat

    eef_rpy = np.asarray(rewritten["debug.eef_pose_rpy"].tolist(), dtype=np.float32)
    next_eef_rpy = np.asarray(rewritten["debug.next_eef_pose_rpy"].tolist(), dtype=np.float32)
    eef_quat = np.asarray(rewritten["debug.eef_quat_wxyz"].tolist(), dtype=np.float32)
    next_eef_quat = np.asarray(rewritten["debug.next_eef_quat_wxyz"].tolist(), dtype=np.float32)
    eef_rpy[:, 6:9], eef_rpy[:, 9:12] = xyz, rpy
    next_eef_rpy[:, 6:9], next_eef_rpy[:, 9:12] = next_xyz, next_rpy
    eef_quat[:, 4:8], next_eef_quat[:, 4:8] = quat, next_quat

    rewritten["debug.joints_rad"] = current.astype(np.float32).tolist()
    rewritten["debug.next_joints_rad"] = nxt.astype(np.float32).tolist()
    rewritten["observation.state"] = state.tolist()
    rewritten["action"] = action.tolist()
    rewritten["debug.eef_pose_rpy"] = eef_rpy.tolist()
    rewritten["debug.next_eef_pose_rpy"] = next_eef_rpy.tolist()
    rewritten["debug.eef_quat_wxyz"] = eef_quat.tolist()
    rewritten["debug.next_eef_quat_wxyz"] = next_eef_quat.tolist()
    return rewritten


def update_episode_stats(episodes: pd.DataFrame, episode_data: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Keep per-episode state/action/debug statistics truthful after relabeling."""
    updated = episodes.copy()
    fields = (
        "observation.state", "action", "debug.joints_rad", "debug.next_joints_rad",
        "debug.eef_pose_rpy", "debug.next_eef_pose_rpy", "debug.eef_quat_wxyz", "debug.next_eef_quat_wxyz",
    )
    for row_index, original_id in enumerate(updated["source_episode_index"].astype(int)):
        data = episode_data[original_id]
        for field in fields:
            stats = numeric_stats(np.asarray(data[field].tolist(), dtype=np.float64))
            for name, value in stats.items():
                column = f"stats/{field}/{name}"
                if column in updated:
                    updated.at[row_index, column] = value
    return updated


def copy_static_metadata(source: Path, staging: Path) -> None:
    (staging / "meta").mkdir(parents=True, exist_ok=True)
    for path in (source / "meta").iterdir():
        if path.name in {"episodes", "info.json", "stats.json"}:
            continue
        if path.is_file():
            shutil.copy2(path, staging / "meta" / path.name)
    shutil.copy2(source / "meta" / "tasks.parquet", staging / "meta" / "tasks.parquet")


def link_videos(source: Path, staging: Path) -> int:
    count = 0
    for video in sorted((source / "videos").rglob("*.mp4")):
        target = staging / "videos" / video.relative_to(source / "videos")
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(video, target)
        count += 1
    return count


def write_dataset(
    source: Path,
    staging: Path,
    episodes: pd.DataFrame,
    modes: dict[int, str],
    keep_ids: set[int],
    robot: Any,
    repo_id: str,
) -> dict[str, Any]:
    copy_static_metadata(source, staging)
    episode_map = {original: new for new, original in enumerate(sorted(keep_ids))}
    global_index = 0
    transformed_frames = 0
    output_episode_data: dict[int, pd.DataFrame] = {}

    for input_path in source_data_paths(source):
        table = pq.read_table(input_path)
        source_frame = table.to_pandas()
        chunks: list[pd.DataFrame] = []
        for original_id, episode_frame in source_frame.groupby("episode_index", sort=True):
            original_id = int(original_id)
            if original_id not in keep_ids:
                continue
            episode_frame = episode_frame.sort_values("frame_index").reset_index(drop=True)
            if episode_frame["frame_index"].tolist() != list(range(len(episode_frame))):
                raise RuntimeError(f"episode {original_id}: non-contiguous frame_index")
            if modes[original_id] == "minus90":
                episode_frame = rewrite_minus90_rows(episode_frame, robot)
                transformed_frames += len(episode_frame)
            elif modes[original_id] != "plus90":
                raise RuntimeError(f"episode {original_id}: unsupported right-J7 mode {modes[original_id]}")
            output_episode_data[original_id] = episode_frame
            episode_frame = episode_frame.copy()
            episode_frame["episode_index"] = episode_map[original_id]
            episode_frame["index"] = np.arange(global_index, global_index + len(episode_frame), dtype=np.int64)
            global_index += len(episode_frame)
            chunks.append(episode_frame)
        if not chunks:
            continue
        output = pd.concat(chunks, ignore_index=True)
        target = staging / "data" / input_path.relative_to(source / "data")
        target.parent.mkdir(parents=True, exist_ok=True)
        output_table = pa.Table.from_pandas(output, schema=table.schema, preserve_index=False)
        pq.write_table(output_table, target, compression="zstd")

    retained = episodes[episodes["episode_index"].astype(int).isin(keep_ids)].copy()
    retained = retained.sort_values("episode_index").reset_index(drop=True)
    retained["source_episode_index"] = retained["episode_index"].astype(np.int64)
    retained["episode_index"] = np.arange(len(retained), dtype=np.int64)
    retained["dataset_from_index"] = np.cumsum([0, *retained["length"].astype(int).tolist()[:-1]], dtype=np.int64)
    retained["dataset_to_index"] = retained["dataset_from_index"].astype(np.int64) + retained["length"].astype(np.int64)
    retained = update_episode_stats(retained, output_episode_data)
    retained = retained.drop(columns=["source_episode_index"])
    episode_target = staging / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    episode_target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(retained, preserve_index=False), episode_target, compression="zstd")

    info = json.loads((source / "meta" / "info.json").read_text(encoding="utf-8"))
    info.update(
        {
            "repo_id": repo_id,
            "total_episodes": len(retained),
            "total_frames": int(global_index),
            "splits": {"train": f"0:{len(retained)}"},
        }
    )
    (staging / "meta" / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(source / "meta" / "stats.json", staging / "meta" / "stats.json")
    videos = link_videos(source, staging)
    return {
        "retained_episodes": len(retained),
        "retained_frames": int(global_index),
        "transformed_minus90_frames": transformed_frames,
        "video_hardlinks": videos,
    }


def recompute_global_stats(staging: Path) -> None:
    """Recompute every numeric global statistic exactly over the derived rows."""
    tool = Path("/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/recompute_global_numeric_stats.py")
    if not tool.is_file():
        raise FileNotFoundError(tool)
    result = os.spawnv(os.P_WAIT, sys.executable, [sys.executable, str(tool), "--dataset-root", str(staging), "--write"])
    if result != 0:
        raise RuntimeError(f"global numeric-stat recomputation failed with exit status {result}")


def validate_output(staging: Path, expected_episodes: int, expected_frames: int, repo_id: str) -> dict[str, Any]:
    info = json.loads((staging / "meta" / "info.json").read_text(encoding="utf-8"))
    if info["repo_id"] != repo_id or int(info["total_episodes"]) != expected_episodes or int(info["total_frames"]) != expected_frames:
        raise RuntimeError("output info.json totals/repo_id are inconsistent")
    episodes = pq.read_table(staging / "meta" / "episodes" / "chunk-000" / "file-000.parquet").to_pandas()
    if episodes["episode_index"].astype(int).tolist() != list(range(expected_episodes)):
        raise RuntimeError("output episode indices are not contiguous")
    data = pd.concat([pq.read_table(path).to_pandas() for path in sorted((staging / "data").rglob("*.parquet"))], ignore_index=True)
    data = data.sort_values("index").reset_index(drop=True)
    if len(data) != expected_frames or data["index"].astype(int).tolist() != list(range(expected_frames)):
        raise RuntimeError("output frame indices are not contiguous")
    lengths = data.groupby("episode_index").size().sort_index().astype(int).tolist()
    if lengths != episodes["length"].astype(int).tolist():
        raise RuntimeError("output episode lengths do not match data")
    if not data.groupby("episode_index")["frame_index"].apply(lambda values: values.astype(int).tolist() == list(range(len(values)))).all():
        raise RuntimeError("output frame_index is not contiguous within an episode")
    if not all(path.stat().st_nlink >= 2 for path in (staging / "videos").rglob("*.mp4")):
        raise RuntimeError("one or more videos are not hard linked to the source")
    return {"episodes": expected_episodes, "frames": expected_frames, "videos": len(list((staging / "videos").rglob("*.mp4")))}


def main() -> int:
    args = parse_args()
    source = args.source_root.expanduser().resolve()
    output = args.output_root.expanduser().resolve()
    staging = output.with_name(output.name + ".partial")
    if not (source / "meta" / "info.json").is_file() or not args.urdf.is_file():
        raise FileNotFoundError("source LeRobot metadata or TCB705 URDF is missing")
    if args.fk_samples_per_mode <= 0:
        raise ValueError("--fk-samples-per-mode must be positive")
    if not args.dry_run and (output.exists() or staging.exists()):
        raise FileExistsError(f"refusing to overwrite existing output/staging: {output}")

    episodes = load_episodes(source)
    modes = collect_modes(source)
    if set(modes) != set(episodes["episode_index"].astype(int)):
        raise RuntimeError("some episode metadata rows have no data rows")
    mode_counts = {mode: sum(value == mode for value in modes.values()) for mode in sorted(set(modes.values()))}
    if mode_counts.get("other", 0):
        raise RuntimeError(f"found non +/-90 right-J7 episodes: {mode_counts['other']}")
    robot = load_robot_kinematics(args.urdf.expanduser().resolve())
    gate = fk_gate(source, modes, robot, args.fk_samples_per_mode, args.fk_max_position_mm, args.fk_max_rotation_deg)
    excluded = set() if args.keep_start_anomalies else set(HOME_START_ANOMALIES)
    keep_ids = set(modes) - excluded
    report: dict[str, Any] = {
        "created_at": datetime.now().astimezone().isoformat(),
        "source_root": str(source),
        "source_info_sha256": sha256(source / "meta" / "info.json"),
        "target_right_j7_degrees": 90.0,
        "camera_video_transform": "none; source MP4 files are hard-linked byte-for-byte",
        "mode_counts_before_filter": mode_counts,
        "excluded_start_anomaly_episode_ids": sorted(excluded),
        "fk_gate": gate,
        "dry_run": bool(args.dry_run),
    }
    if args.dry_run:
        print(json.dumps({**report, "retained_episodes": len(keep_ids)}, indent=2))
        return 0

    try:
        write_report = write_dataset(source, staging, episodes, modes, keep_ids, robot, args.repo_id)
        recompute_global_stats(staging)
        validation = validate_output(staging, write_report["retained_episodes"], write_report["retained_frames"], args.repo_id)
        report.update(write_report)
        report["validation"] = validation
        (staging / "canonicalization_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.rename(staging, output)
    except Exception:
        print(f"conversion stopped; source untouched, inspect staging if present: {staging}", file=sys.stderr)
        raise
    print(json.dumps({"output_root": str(output), **report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
