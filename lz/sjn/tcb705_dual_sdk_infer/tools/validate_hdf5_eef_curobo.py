#!/usr/bin/env python3
"""Read-only HDF5 EEF contract check through the production CuRobo worker."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.spatial.transform import Rotation


class Worker:
    def __init__(self, command: list[str], environment: dict[str, str]) -> None:
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=environment,
        )
        self.request_id = 0

    def call(self, command: str, **payload: Any) -> dict[str, Any]:
        assert self.process.stdin is not None and self.process.stdout is not None
        self.request_id += 1
        self.process.stdin.write(
            json.dumps({"id": self.request_id, "command": command, **payload}) + "\n"
        )
        self.process.stdin.flush()
        response = json.loads(self.process.stdout.readline())
        if response.get("id") != self.request_id or not response.get("ok"):
            raise RuntimeError(response.get("error", response))
        return dict(response["result"])

    def close(self) -> None:
        try:
            self.call("shutdown")
        except Exception:
            pass
        self.process.terminate()
        self.process.wait(timeout=5.0)


def eef_rpy14_to_quaternion16(row: np.ndarray) -> list[float]:
    result: list[float] = []
    for start in (0, 7):
        q_xyzw = Rotation.from_euler("xyz", row[start + 3 : start + 6]).as_quat()
        result.extend(row[start : start + 3].astype(float).tolist())
        result.extend(q_xyzw[[3, 0, 1, 2]].astype(float).tolist())
        result.append(float(np.clip(row[start + 6], 0.0, 1.0)))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument(
        "--sequential-seed",
        action="store_true",
        help="seed each IK from the preceding solved frame instead of recorded joints",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "config/default.json",
    )
    parser.add_argument(
        "--curobo-python",
        default="/home/ubuntu/miniconda3/envs/curobo_vr/bin/python",
    )
    args = parser.parse_args()
    if args.samples < 1:
        raise ValueError("--samples must be positive")
    hdf5_path = args.hdf5.expanduser().resolve()
    with h5py.File(hdf5_path, "r") as h5:
        eef = np.asarray(h5["eef_pose"][:], dtype=np.float64)
        joint = np.asarray(h5["joint"][:], dtype=np.float64)
    if eef.ndim != 2 or eef.shape[1] != 14 or joint.shape != (len(eef), 16):
        raise ValueError(f"bad HDF5 shapes: eef_pose={eef.shape}, joint={joint.shape}")
    if not np.isfinite(eef).all() or not np.isfinite(joint).all():
        raise ValueError("HDF5 EEF/joint data contains NaN or inf")

    root = Path(__file__).resolve().parents[1]
    with args.config.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(Path(config["curobo"]["root"]).resolve()), str(root / "src")]
    )
    worker = Worker(
        [
            str(Path(args.curobo_python).resolve()),
            "-u",
            str(root / "src/tcb705_dual_sdk_infer/curobo_collision_worker.py"),
            "--config",
            str(args.config.resolve()),
        ],
        environment,
    )
    indices = np.unique(
        np.linspace(0, len(eef) - 1, min(args.samples, len(eef)), dtype=np.int64)
    )
    reports: list[dict[str, Any]] = []
    solved_joint_steps_deg: list[float] = []
    sequential_seed = joint[int(indices[0])].copy()
    try:
        gate = worker.call("init")
        for index in indices:
            action = eef_rpy14_to_quaternion16(eef[index])
            seed = sequential_seed if args.sequential_seed else joint[index]
            solution = worker.call(
                "solve_eef",
                left_joints_rad=seed[:7].astype(float).tolist(),
                right_joints_rad=seed[8:15].astype(float).tolist(),
                action=action,
            )
            reports.append({"frame": int(index), **solution})
            if not solution.get("allowed", False):
                raise RuntimeError(f"CuRobo blocked sampled frame {index}: {solution}")
            exact = worker.call(
                "check",
                left_joints_rad=solution["joint_action"][:7],
                right_joints_rad=solution["joint_action"][8:15],
            )
            if not exact.get("allowed", False):
                raise RuntimeError(f"exact joint check blocked sampled frame {index}: {exact}")
            solved = np.asarray(solution["joint_action"], dtype=np.float64)
            if reports and args.sequential_seed:
                solved_joint_steps_deg.append(
                    float(
                        np.max(
                            np.abs(
                                np.rad2deg(
                                    np.concatenate(
                                        (solved[:7] - sequential_seed[:7], solved[8:15] - sequential_seed[8:15])
                                    )
                                )
                            )
                        )
                    )
                )
            sequential_seed = solved
    finally:
        worker.close()

    position_errors = [
        arm["position_error_m"]
        for report in reports
        for arm in report["arms"].values()
    ]
    orientation_errors = [
        arm["orientation_error_rad"]
        for report in reports
        for arm in report["arms"].values()
    ]
    print(
        json.dumps(
            {
                "status": "PASS",
                "hdf5": str(hdf5_path),
                "frames": len(eef),
                "sampled_frame_count": int(len(indices)),
                "sampled_frames": indices.astype(int).tolist() if len(indices) <= 64 else None,
                "sampled_range": [int(indices[0]), int(indices[-1])],
                "seed_mode": "sequential" if args.sequential_seed else "recorded_per_frame",
                "curobo_scope": gate["scope"],
                "max_position_error_m": float(max(position_errors)),
                "max_orientation_error_rad": float(max(orientation_errors)),
                "max_solved_joint_step_deg": (
                    float(max(solved_joint_steps_deg)) if solved_joint_steps_deg else 0.0
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
