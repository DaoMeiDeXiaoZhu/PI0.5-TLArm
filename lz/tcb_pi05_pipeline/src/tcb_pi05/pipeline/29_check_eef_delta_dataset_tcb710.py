#!/usr/bin/env python3
"""Quality gate for the 30 Hz TCB710 EEF-delta LeRobot dataset."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from typing import Any

COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python"


def ensure_runtime() -> None:
    if os.path.realpath(sys.executable) == os.path.realpath(COMBINED_PYTHON):
        return
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    os.execvpe(COMBINED_PYTHON, [COMBINED_PYTHON, *sys.argv], env)


ensure_runtime()

import numpy as np
import pyarrow.dataset as pads
from scipy.spatial.transform import Rotation

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from tcb710_eef_pipeline_common import (  # noqa: E402
    ACTION_NAMES,
    DATASET_REPO_ID,
    DATASET_ROOT,
    FPS,
    JOINT_NAMES,
    STATE_NAMES,
    eef_delta_from_poses,
    rotation6d_to_rotation,
)


def list_column_to_numpy(column: Any) -> np.ndarray:
    return np.asarray(column.to_pylist(), dtype=np.float64)


def distribution(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": np.mean(values, axis=0).tolist(),
        "std": np.std(values, axis=0).tolist(),
        "p95_abs": np.percentile(np.abs(values), 95, axis=0).tolist(),
        "p99_abs": np.percentile(np.abs(values), 99, axis=0).tolist(),
        "max_abs": np.max(np.abs(values), axis=0).tolist(),
    }


def state_pose7(state: np.ndarray) -> np.ndarray:
    rotation = rotation6d_to_rotation(state[4:10])
    qx, qy, qz, qw = rotation.as_quat()
    return np.asarray([*state[1:4], qw, qx, qy, qz], dtype=np.float64)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=str(DATASET_ROOT))
    parser.add_argument("--repo-id", default=DATASET_REPO_ID)
    parser.add_argument("--output", default="")
    parser.add_argument("--strict", action="store_true", help="Return nonzero if a quality gate fails")
    parser.add_argument("--max-start-joint-deviation-deg", type=float, default=1.0)
    parser.add_argument("--max-start-tcp-deviation-mm", type=float, default=10.0)
    parser.add_argument("--min-start-gripper-opening", type=float, default=0.95)
    parser.add_argument("--max-ik-joint-delta-p95-deg", type=float, default=1.6)
    args = parser.parse_args()

    root = Path(args.dataset_root).expanduser().resolve()
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Dataset metadata not found: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    parquet_files = sorted((root / "data").rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {root / 'data'}")
    data = pads.dataset([str(path) for path in parquet_files], format="parquet")
    schema_names = set(data.schema.names)
    required = {
        "observation.state",
        "action",
        "debug.joints_deg",
        "episode_index",
        "frame_index",
    }
    missing = sorted(required - schema_names)
    if missing:
        raise RuntimeError(f"Missing required parquet columns: {missing}")
    optional = [
        name
        for name in ("debug.timing", "debug.joint_delta_from_ik", "debug.ik_status")
        if name in schema_names
    ]
    table = data.to_table(columns=[*sorted(required), *optional])
    states = list_column_to_numpy(table["observation.state"])
    actions = list_column_to_numpy(table["action"])
    joints = list_column_to_numpy(table["debug.joints_deg"])
    episodes = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
    frames = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)

    gates: list[dict[str, Any]] = []

    def gate(name: str, passed: bool, detail: str) -> None:
        gates.append({"name": name, "passed": bool(passed), "detail": detail})

    gate("fps_is_30", int(info.get("fps", -1)) == FPS, f"fps={info.get('fps')}")

    video_length_mismatches: list[dict[str, Any]] = []
    episode_meta_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if episode_meta_files:
        episode_meta = pads.dataset(
            [str(path) for path in episode_meta_files], format="parquet"
        )
        video_prefixes = sorted(
            name.removesuffix("/from_timestamp")
            for name in episode_meta.schema.names
            if name.startswith("videos/") and name.endswith("/from_timestamp")
        )
        video_columns = ["episode_index", "length"]
        for prefix in video_prefixes:
            video_columns.extend([f"{prefix}/from_timestamp", f"{prefix}/to_timestamp"])
        episode_rows = episode_meta.to_table(columns=video_columns).to_pylist()
        for row in episode_rows:
            for prefix in video_prefixes:
                from_timestamp = float(row[f"{prefix}/from_timestamp"])
                to_timestamp = float(row[f"{prefix}/to_timestamp"])
                indexed_frames = int(round((to_timestamp - from_timestamp) * FPS))
                if indexed_frames != int(row["length"]):
                    video_length_mismatches.append(
                        {
                            "episode_index": int(row["episode_index"]),
                            "camera": prefix.removeprefix("videos/"),
                            "data_frames": int(row["length"]),
                            "video_index_frames": indexed_frames,
                        }
                    )
        gate(
            "video_episode_length_alignment",
            not video_length_mismatches,
            f"mismatches={video_length_mismatches}",
        )
    gate(
        "state_contract",
        states.ndim == 2 and states.shape[1] == len(STATE_NAMES),
        f"shape={states.shape}, expected second dim={len(STATE_NAMES)}",
    )
    gate(
        "action_contract",
        actions.ndim == 2 and actions.shape[1] == len(ACTION_NAMES),
        f"shape={actions.shape}, expected second dim={len(ACTION_NAMES)}",
    )
    gate(
        "debug_joint_contract",
        joints.ndim == 2 and joints.shape[1] == len(JOINT_NAMES),
        f"shape={joints.shape}, expected second dim={len(JOINT_NAMES)}",
    )
    gate("finite_state", bool(np.isfinite(states).all()), "all state values must be finite")
    gate("finite_action", bool(np.isfinite(actions).all()), "all action values must be finite")
    gate("finite_debug_joints", bool(np.isfinite(joints).all()), "all debug joints must be finite")
    if (
        states.shape[1] != len(STATE_NAMES)
        or actions.shape[1] != len(ACTION_NAMES)
        or joints.shape[1] != len(JOINT_NAMES)
    ):
        report = {
            "dataset_root": str(root),
            "repo_id": args.repo_id,
            "loaded_frames": int(len(actions)),
            "gates": gates,
        }
    else:
        action_stats = distribution(actions[:, :6])
        gripper = actions[:, 6]
        gate(
            "gripper_binary",
            bool(np.all(np.isclose(gripper, 0.0) | np.isclose(gripper, 1.0))),
            f"unique={np.unique(gripper).tolist()}",
        )
        pos_component_p95 = float(np.max(np.percentile(np.abs(actions[:, :3]), 95, axis=0)))
        rot_norm = np.linalg.norm(actions[:, 3:6], axis=1)
        rot_p95 = float(np.percentile(rot_norm, 95))
        gate("translation_p95", pos_component_p95 <= 5.0, f"max component p95={pos_component_p95:.3f}mm")
        gate("rotation_p95", rot_p95 <= 0.05, f"rotvec norm p95={rot_p95:.5f}rad")

        alignment_position_errors: list[float] = []
        alignment_rotation_errors: list[float] = []
        for index in range(len(states) - 1):
            if episodes[index + 1] != episodes[index] or frames[index + 1] != frames[index] + 1:
                continue
            expected = eef_delta_from_poses(
                state_pose7(states[index]), state_pose7(states[index + 1]), actions[index, 6]
            )
            alignment_position_errors.append(float(np.linalg.norm(actions[index, :3] - expected[:3])))
            alignment_rotation_errors.append(float(np.linalg.norm(actions[index, 3:6] - expected[3:6])))
        pos_align_p95 = float(np.percentile(alignment_position_errors, 95)) if alignment_position_errors else float("inf")
        rot_align_p95 = float(np.percentile(alignment_rotation_errors, 95)) if alignment_rotation_errors else float("inf")
        gate("position_alignment", pos_align_p95 <= 0.5, f"p95={pos_align_p95:.4f}mm")
        gate("rotation_alignment", rot_align_p95 <= 0.01, f"p95={rot_align_p95:.6f}rad")

        lengths = {
            str(int(episode)): int(np.sum(episodes == episode)) for episode in np.unique(episodes)
        }
        unique_episodes = np.unique(episodes)
        start_rows = []
        invalid_start_frames = []
        for episode in unique_episodes:
            indices = np.flatnonzero(episodes == episode)
            first_index = indices[int(np.argmin(frames[indices]))]
            if int(frames[first_index]) != 0:
                invalid_start_frames.append(int(episode))
            start_rows.append(first_index)
        start_states = states[np.asarray(start_rows, dtype=np.int64)]
        start_joints = joints[np.asarray(start_rows, dtype=np.int64)]
        start_joint_reference = np.median(start_joints, axis=0)
        start_tcp_reference = np.median(start_states[:, 1:4], axis=0)
        start_joint_deviation = np.max(
            np.abs(start_joints - start_joint_reference), axis=1
        )
        start_tcp_deviation_mm = np.linalg.norm(
            start_states[:, 1:4] - start_tcp_reference, axis=1
        ) * 1000.0
        start_gripper = start_states[:, 0]
        bad_start_joint = [
            int(episode)
            for episode, deviation in zip(unique_episodes, start_joint_deviation, strict=True)
            if deviation > args.max_start_joint_deviation_deg
        ]
        bad_start_tcp = [
            int(episode)
            for episode, deviation in zip(unique_episodes, start_tcp_deviation_mm, strict=True)
            if deviation > args.max_start_tcp_deviation_mm
        ]
        bad_start_gripper = [
            int(episode)
            for episode, opening in zip(unique_episodes, start_gripper, strict=True)
            if opening < args.min_start_gripper_opening
        ]
        gate(
            "episode_start_frame",
            not invalid_start_frames,
            f"episodes not starting at frame 0={invalid_start_frames}",
        )
        gate(
            "start_joint_consistency",
            not bad_start_joint,
            (
                f"limit={args.max_start_joint_deviation_deg:.3f}deg; "
                f"outlier episodes={bad_start_joint}"
            ),
        )
        gate(
            "start_tcp_consistency",
            not bad_start_tcp,
            (
                f"limit={args.max_start_tcp_deviation_mm:.3f}mm; "
                f"outlier episodes={bad_start_tcp}"
            ),
        )
        gate(
            "start_gripper_open",
            not bad_start_gripper,
            (
                f"minimum={args.min_start_gripper_opening:.3f}; "
                f"outlier episodes={bad_start_gripper}"
            ),
        )
        switches = {}
        for episode in np.unique(episodes):
            episode_gripper = gripper[episodes == episode]
            switches[str(int(episode))] = int(np.sum(episode_gripper[1:] != episode_gripper[:-1]))

        timing_report = None
        if "debug.timing" in schema_names:
            timing = list_column_to_numpy(table["debug.timing"])
            timing_report = distribution(timing[:, :5])
            interval_p95 = float(np.percentile(timing[:, 0], 95))
            source_age_p95 = float(np.percentile(np.maximum(timing[:, 1], timing[:, 2]), 95))
            gate("sample_interval", 25.0 <= interval_p95 <= 50.0, f"interval p95={interval_p95:.3f}ms")
            gate("source_freshness", source_age_p95 <= 30.0, f"state/pose max-age p95={source_age_p95:.3f}ms")

        joint_delta_report = None
        if "debug.joint_delta_from_ik" in schema_names:
            joint_delta = list_column_to_numpy(table["debug.joint_delta_from_ik"])
            finite_rows = np.isfinite(joint_delta).all(axis=1)
            if finite_rows.any():
                joint_delta_report = distribution(joint_delta[finite_rows])
                p95 = np.percentile(np.abs(joint_delta[finite_rows]), 95, axis=0)
                gate(
                    "ik_joint_delta",
                    bool(np.max(p95) <= args.max_ik_joint_delta_p95_deg),
                    (
                        f"limit={args.max_ik_joint_delta_p95_deg:.3f}deg; "
                        f"per-joint p95={p95.round(4).tolist()}deg"
                    ),
                )
            else:
                gate("ik_joint_delta", False, "no finite IK target debug rows")

        ik_status_report = None
        if "debug.ik_status" in schema_names:
            ik_status = list_column_to_numpy(table["debug.ik_status"])
            raw_total = int(np.sum(ik_status[:, 0]))
            target_total = int(np.sum(ik_status[:, 1]))
            ik_status_report = {
                "raw_delta_messages": raw_total,
                "joint_target_messages": target_total,
                "target_to_raw_ratio": target_total / raw_total if raw_total else None,
            }
            gate(
                "ik_target_coverage",
                raw_total > 0 and target_total / raw_total >= 0.90,
                f"targets/raw={target_total}/{raw_total}",
            )

        report = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "dataset_root": str(root),
            "repo_id": args.repo_id,
            "metadata": {
                "fps": info.get("fps"),
                "total_episodes": info.get("total_episodes"),
                "total_frames": info.get("total_frames"),
            },
            "video_episode_length_mismatches": video_length_mismatches,
            "loaded_frames": int(len(actions)),
            "action_names": ACTION_NAMES,
            "action_distribution": action_stats,
            "rotation_norm_p95_rad": rot_p95,
            "gripper_closed_fraction": float(np.mean(gripper < 0.5)),
            "episode_lengths": lengths,
            "start_consistency": {
                "joint_reference_deg": start_joint_reference.tolist(),
                "tcp_reference_m": start_tcp_reference.tolist(),
                "thresholds": {
                    "max_joint_deviation_deg": args.max_start_joint_deviation_deg,
                    "max_tcp_deviation_mm": args.max_start_tcp_deviation_mm,
                    "min_gripper_opening": args.min_start_gripper_opening,
                },
                "per_episode": {
                    str(int(episode)): {
                        "max_joint_deviation_deg": float(joint_deviation),
                        "tcp_deviation_mm": float(tcp_deviation),
                        "gripper_opening": float(opening),
                    }
                    for episode, joint_deviation, tcp_deviation, opening in zip(
                        unique_episodes,
                        start_joint_deviation,
                        start_tcp_deviation_mm,
                        start_gripper,
                        strict=True,
                    )
                },
            },
            "gripper_switches": switches,
            "alignment": {
                "pairs": len(alignment_position_errors),
                "position_error_p95_mm": pos_align_p95,
                "rotation_error_p95_rad": rot_align_p95,
            },
            "timing": timing_report,
            "ik_joint_delta": joint_delta_report,
            "ik_status": ik_status_report,
            "gates": gates,
        }

    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else root / "meta" / "eef_delta_quality_report.json"
    )
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    failed = [item for item in gates if not item["passed"]]
    print(f"Dataset: {root}")
    print(f"Frames: {report.get('loaded_frames', 0)}")
    for item in gates:
        print(f"[{'PASS' if item['passed'] else 'FAIL'}] {item['name']}: {item['detail']}")
    print(f"Report: {output}")
    return 2 if args.strict and failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
