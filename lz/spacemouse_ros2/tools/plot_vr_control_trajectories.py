#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_CSV = Path("/home/ubuntu/Desktop/vr_control_data_20260706_141943_teleop_segment.csv")


def _read_rows(csv_path: Path, *, active_only: bool) -> dict[str, dict[str, np.ndarray]]:
    rows: dict[str, list[dict[str, float]]] = {"left": [], "right": []}
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        required = {"side", "monotonic_sec", "x", "y", "z", "active"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} missing columns: {sorted(missing)}")

        for row in reader:
            side = str(row["side"]).strip().lower()
            if side not in rows:
                continue
            active = float(row["active"])
            if active_only and active <= 0.5:
                continue
            rows[side].append(
                {
                    "t": float(row["monotonic_sec"]),
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "z": float(row["z"]),
                    "active": active,
                }
            )

    out: dict[str, dict[str, np.ndarray]] = {}
    for side, side_rows in rows.items():
        if not side_rows:
            out[side] = {
                "t": np.array([], dtype=np.float64),
                "x": np.array([], dtype=np.float64),
                "y": np.array([], dtype=np.float64),
                "z": np.array([], dtype=np.float64),
                "active": np.array([], dtype=np.float64),
            }
            continue
        out[side] = {
            key: np.asarray([r[key] for r in side_rows], dtype=np.float64)
            for key in ("t", "x", "y", "z", "active")
        }
        out[side]["t"] = out[side]["t"] - out[side]["t"][0]
    return out


def _set_axes_equal(ax, xyz: np.ndarray) -> None:
    finite = xyz[np.all(np.isfinite(xyz), axis=1)]
    if finite.size == 0:
        return
    mins = finite.min(axis=0)
    maxs = finite.max(axis=0)
    centers = (mins + maxs) / 2.0
    radius = float(np.max(maxs - mins) / 2.0)
    if radius <= 0.0:
        radius = 0.01
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)


def _plot_side_3d(side: str, data: dict[str, np.ndarray], out_path: Path) -> None:
    xyz = np.column_stack([data["x"], data["y"], data["z"]])
    fig = plt.figure(figsize=(8, 7), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    if len(xyz) > 0:
        sc = ax.scatter(
            data["x"],
            data["y"],
            data["z"],
            c=data["t"],
            s=4,
            cmap="viridis",
            alpha=0.85,
        )
        ax.plot(data["x"], data["y"], data["z"], linewidth=0.8, alpha=0.45)
        ax.scatter(data["x"][0], data["y"][0], data["z"][0], c="green", s=35, label="start")
        ax.scatter(data["x"][-1], data["y"][-1], data["z"][-1], c="red", s=35, label="end")
        fig.colorbar(sc, ax=ax, shrink=0.65, label="time from first sample (s)")
        _set_axes_equal(ax, xyz)
    ax.set_title(f"{side} VR controller trajectory")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_xyz_time(side: str, data: dict[str, np.ndarray], out_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), dpi=150, sharex=True)
    for ax, key, color in zip(axes, ("x", "y", "z"), ("tab:red", "tab:green", "tab:blue")):
        ax.plot(data["t"], data[key], color=color, linewidth=0.9)
        ax.set_ylabel(f"{key} (m)")
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("time from first sample (s)")
    fig.suptitle(f"{side} VR controller xyz vs time")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_combined_3d(all_data: dict[str, dict[str, np.ndarray]], out_path: Path) -> None:
    fig = plt.figure(figsize=(8, 7), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    colors = {"left": "tab:blue", "right": "tab:orange"}
    all_xyz = []
    for side in ("left", "right"):
        data = all_data[side]
        if len(data["x"]) == 0:
            continue
        xyz = np.column_stack([data["x"], data["y"], data["z"]])
        all_xyz.append(xyz)
        ax.plot(
            data["x"],
            data["y"],
            data["z"],
            color=colors[side],
            linewidth=0.9,
            label=f"{side} ({len(data['x'])} samples)",
        )
        ax.scatter(data["x"][0], data["y"][0], data["z"][0], color=colors[side], s=35, marker="o")
        ax.scatter(data["x"][-1], data["y"][-1], data["z"][-1], color=colors[side], s=45, marker="x")
    if all_xyz:
        _set_axes_equal(ax, np.vstack(all_xyz))
    ax.set_title("left/right VR controller trajectories")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _write_summary(all_data: dict[str, dict[str, np.ndarray]], out_path: Path) -> None:
    lines = ["side,samples,duration_sec,x_min,x_max,y_min,y_max,z_min,z_max,path_length_m"]
    for side in ("left", "right"):
        data = all_data[side]
        if len(data["x"]) == 0:
            lines.append(f"{side},0,0,,,,,,,,")
            continue
        xyz = np.column_stack([data["x"], data["y"], data["z"]])
        step = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        values: Iterable[object] = (
            side,
            len(data["x"]),
            data["t"][-1] - data["t"][0],
            data["x"].min(),
            data["x"].max(),
            data["y"].min(),
            data["y"].max(),
            data["z"].min(),
            data["z"].max(),
            step.sum(),
        )
        lines.append(",".join(str(v) for v in values))
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot left/right VR controller trajectories from recorded CSV.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="record_vr_control_data CSV path")
    parser.add_argument("--out-dir", type=Path, default=Path("/home/ubuntu/Desktop"), help="output directory")
    parser.add_argument("--prefix", default=None, help="output filename prefix; default is CSV stem")
    parser.add_argument("--active-only", action="store_true", help="only plot rows with active > 0.5")
    args = parser.parse_args()

    csv_path = args.csv.expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or csv_path.stem

    all_data = _read_rows(csv_path, active_only=args.active_only)
    outputs = []
    for side in ("left", "right"):
        side_3d = out_dir / f"{prefix}_{side}_trajectory_3d.png"
        side_xyz = out_dir / f"{prefix}_{side}_xyz_time.png"
        _plot_side_3d(side, all_data[side], side_3d)
        _plot_xyz_time(side, all_data[side], side_xyz)
        outputs.extend([side_3d, side_xyz])

    combined = out_dir / f"{prefix}_left_right_trajectory_3d.png"
    summary = out_dir / f"{prefix}_trajectory_summary.csv"
    _plot_combined_3d(all_data, combined)
    _write_summary(all_data, summary)
    outputs.extend([combined, summary])

    print("Saved:")
    for path in outputs:
        print(f"  {path}")


if __name__ == "__main__":
    main()
