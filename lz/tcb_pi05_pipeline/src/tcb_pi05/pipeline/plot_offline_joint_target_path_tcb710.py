#!/usr/bin/env python3
"""Plot full-path offline predictions against recorded joint-target actions."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np


PIPELINE_ROOT = Path(__file__).resolve().parents[3]
TL_LEROBOT_PYTHON = "/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python"
REQUIRED_LD_DIR = "/home/ubuntu/miniconda3/envs/tcb705/lib"
TL_KIN_ROOT = Path("/home/ubuntu/tl_xh/spacemouse_ros2/tl_kinematics")
TL_LEROBOT_SITE_PACKAGES = Path(
    "/home/ubuntu/miniconda3/envs/tl_lerobot/lib/python3.12/site-packages"
)
TL_LEROBOT_CMEEL_SITE_PACKAGES = (
    TL_LEROBOT_SITE_PACKAGES / "cmeel.prefix/lib/python3.12/site-packages"
)
URDF_PATH = TL_KIN_ROOT / "urdf" / "tcb710_ys.urdf"
ACTION_NAMES = [f"J{index}" for index in range(1, 8)] + ["gripper"]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--frames", required=True, help="frames.jsonl from offline replay")
    result.add_argument("--output-dir", default="", help="directory for plots and metrics")
    result.add_argument(
        "--tcp",
        action="store_true",
        help="Also plot TCP xyz paths by running FK on the 7 joint target dimensions.",
    )
    return result


def ensure_tcp_runtime(args: argparse.Namespace) -> None:
    if not args.tcp:
        return
    if not Path(TL_LEROBOT_PYTHON).is_file():
        return
    current_python = os.path.realpath(sys.executable)
    target_python = os.path.realpath(TL_LEROBOT_PYTHON)
    if current_python == target_python:
        return
    env = os.environ.copy()
    ld_parts = [part for part in env.get("LD_LIBRARY_PATH", "").split(":") if part]
    if REQUIRED_LD_DIR not in ld_parts:
        env["LD_LIBRARY_PATH"] = ":".join([REQUIRED_LD_DIR, *ld_parts])
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    os.execvpe(TL_LEROBOT_PYTHON, [TL_LEROBOT_PYTHON, *sys.argv], env)


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise RuntimeError(f"No rows in {path}")
    for row in rows:
        predicted = row.get("predicted_action")
        recorded = row.get("recorded_action")
        if not isinstance(predicted, list) or not isinstance(recorded, list):
            raise RuntimeError("frames.jsonl rows must contain predicted_action and recorded_action lists")
        if len(predicted) != 8 or len(recorded) != 8:
            raise RuntimeError(
                "This plotter expects joint_target_state8_action8 rows with 8 action values"
            )
    return rows


def grouped_by_episode(rows: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(int(row["episode_index"]), []).append(row)
    for episode_rows in grouped.values():
        episode_rows.sort(key=lambda item: int(item["frame_index"]))
    return dict(sorted(grouped.items()))


def maybe_make_fk():
    if not URDF_PATH.is_file():
        print(f"TCP plot skipped: URDF not found: {URDF_PATH}", file=sys.stderr)
        return None
    old_sys_path = list(sys.path)
    old_ld = os.environ.get("LD_LIBRARY_PATH")
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    ld_parts = [part for part in current_ld.split(":") if part]
    if REQUIRED_LD_DIR not in ld_parts:
        os.environ["LD_LIBRARY_PATH"] = ":".join([REQUIRED_LD_DIR, *ld_parts])
    for path in (TL_KIN_ROOT, TL_LEROBOT_SITE_PACKAGES, TL_LEROBOT_CMEEL_SITE_PACKAGES):
        if path.is_dir() and str(path) not in sys.path:
            sys.path.insert(0, str(path))
    try:
        from tl_kinematics import RobotKinematics
    except Exception as exc:
        sys.path[:] = old_sys_path
        if old_ld is None:
            os.environ.pop("LD_LIBRARY_PATH", None)
        else:
            os.environ["LD_LIBRARY_PATH"] = old_ld
        print(f"TCP plot skipped: cannot import tl_kinematics: {exc}", file=sys.stderr)
        return None
    try:
        return RobotKinematics(
            urdf_path=str(URDF_PATH),
            base_frame="tl_robot_link0",
            end_frame="tl_robot_link7",
        )
    except Exception as exc:
        print(f"TCP plot skipped: cannot initialize FK: {exc}", file=sys.stderr)
        return None


def tcp_positions(kinematics: Any, joints_rad: np.ndarray) -> np.ndarray:
    positions = []
    for row in joints_rad:
        transform = kinematics.fkine(np.degrees(row), unit="degrees")
        positions.append(np.asarray(transform[:3, 3], dtype=np.float64))
    return np.asarray(positions, dtype=np.float64)


def plot_episode(
    output_dir: Path,
    episode: int,
    rows: list[dict[str, Any]],
    kinematics: Any | None,
) -> dict[str, Any]:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = np.asarray([int(row["frame_index"]) for row in rows], dtype=np.int64)
    predicted = np.asarray([row["predicted_action"] for row in rows], dtype=np.float64)
    recorded = np.asarray([row["recorded_action"] for row in rows], dtype=np.float64)
    error = predicted - recorded
    joint_error_deg = np.degrees(error[:, :7])
    metrics: dict[str, Any] = {
        "episode": episode,
        "frames": int(len(rows)),
        "first_frame": int(frames[0]),
        "last_frame": int(frames[-1]),
        "joint_mae_deg": float(np.mean(np.abs(joint_error_deg))),
        "joint_p95_abs_error_deg": float(np.percentile(np.abs(joint_error_deg), 95)),
        "joint_max_abs_error_deg": float(np.max(np.abs(joint_error_deg))),
        "gripper_mae": float(np.mean(np.abs(error[:, 7]))),
        "gripper_pred_closed_fraction": float(np.mean(predicted[:, 7] < 0.5)),
        "gripper_recorded_closed_fraction": float(np.mean(recorded[:, 7] < 0.5)),
    }

    fig, axes = plt.subplots(4, 2, figsize=(15, 12), sharex=True)
    axes = axes.reshape(-1)
    for index, axis in enumerate(axes):
        if index < 7:
            axis.plot(frames, np.degrees(recorded[:, index]), label="recorded", linewidth=1.8)
            axis.plot(frames, np.degrees(predicted[:, index]), label="predicted", linewidth=1.2)
            axis.set_ylabel(f"{ACTION_NAMES[index]} deg")
        else:
            axis.plot(frames, recorded[:, 7], label="recorded", linewidth=1.8)
            axis.plot(frames, predicted[:, 7], label="predicted", linewidth=1.2)
            axis.axhline(0.5, color="black", linestyle="--", linewidth=0.8)
            axis.set_ylabel("gripper")
        axis.grid(True, alpha=0.25)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("frame")
    fig.suptitle(f"Episode {episode:04d}: predicted vs recorded full joint-target path")
    fig.tight_layout()
    fig.savefig(output_dir / f"episode_{episode:04d}_joint_targets.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(15, 12), sharex=True)
    axes = axes.reshape(-1)
    for index, axis in enumerate(axes):
        if index < 7:
            axis.plot(frames, joint_error_deg[:, index], linewidth=1.2)
            axis.set_ylabel(f"{ACTION_NAMES[index]} err deg")
        else:
            axis.plot(frames, error[:, 7], linewidth=1.2)
            axis.set_ylabel("gripper err")
        axis.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
        axis.grid(True, alpha=0.25)
    axes[-1].set_xlabel("frame")
    fig.suptitle(f"Episode {episode:04d}: predicted - recorded error")
    fig.tight_layout()
    fig.savefig(output_dir / f"episode_{episode:04d}_errors.png", dpi=150)
    plt.close(fig)

    if kinematics is not None:
        recorded_tcp = tcp_positions(kinematics, recorded[:, :7])
        predicted_tcp = tcp_positions(kinematics, predicted[:, :7])
        tcp_error_mm = np.linalg.norm(predicted_tcp - recorded_tcp, axis=1) * 1000.0
        metrics.update(
            {
                "tcp_mae_mm": float(np.mean(tcp_error_mm)),
                "tcp_p95_error_mm": float(np.percentile(tcp_error_mm, 95)),
                "tcp_max_error_mm": float(np.max(tcp_error_mm)),
            }
        )

        fig = plt.figure(figsize=(14, 6))
        ax_xy = fig.add_subplot(1, 2, 1)
        ax_xy.plot(recorded_tcp[:, 0], recorded_tcp[:, 1], label="recorded", linewidth=2.0)
        ax_xy.plot(predicted_tcp[:, 0], predicted_tcp[:, 1], label="predicted", linewidth=1.5)
        ax_xy.scatter(recorded_tcp[0, 0], recorded_tcp[0, 1], s=25, label="start")
        ax_xy.set_xlabel("x m")
        ax_xy.set_ylabel("y m")
        ax_xy.set_title("TCP XY")
        ax_xy.grid(True, alpha=0.25)
        ax_xy.axis("equal")
        ax_xy.legend(loc="best")

        ax_z = fig.add_subplot(1, 2, 2)
        ax_z.plot(frames, recorded_tcp[:, 2], label="recorded z", linewidth=2.0)
        ax_z.plot(frames, predicted_tcp[:, 2], label="predicted z", linewidth=1.5)
        ax_z.set_xlabel("frame")
        ax_z.set_ylabel("z m")
        ax_z.set_title("TCP Z over time")
        ax_z.grid(True, alpha=0.25)
        ax_z.legend(loc="best")
        fig.suptitle(f"Episode {episode:04d}: TCP path from FK")
        fig.tight_layout()
        fig.savefig(output_dir / f"episode_{episode:04d}_tcp_path.png", dpi=150)
        plt.close(fig)

    return metrics


def write_metrics(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parser().parse_args()
    ensure_tcp_runtime(args)
    frames_path = Path(args.frames).expanduser().resolve()
    rows = load_rows(frames_path)
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else frames_path.parent / "path_plots"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    kinematics = maybe_make_fk() if args.tcp else None
    metrics = [
        plot_episode(output_dir, episode, episode_rows, kinematics)
        for episode, episode_rows in grouped_by_episode(rows).items()
    ]
    write_metrics(output_dir / "episode_path_metrics.csv", metrics)
    summary = {
        "frames": str(frames_path),
        "output_dir": str(output_dir),
        "episodes": [int(row["episode"]) for row in metrics],
        "mean_joint_mae_deg": float(np.mean([row["joint_mae_deg"] for row in metrics])),
        "mean_joint_p95_abs_error_deg": float(
            np.mean([row["joint_p95_abs_error_deg"] for row in metrics])
        ),
        "mean_gripper_mae": float(np.mean([row["gripper_mae"] for row in metrics])),
        "metrics": metrics,
    }
    if all("tcp_mae_mm" in row for row in metrics):
        summary["mean_tcp_mae_mm"] = float(np.mean([row["tcp_mae_mm"] for row in metrics]))
        summary["mean_tcp_p95_error_mm"] = float(
            np.mean([row["tcp_p95_error_mm"] for row in metrics])
        )
    (output_dir / "path_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "metrics"}, indent=2, ensure_ascii=False))
    print(f"Plots: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
