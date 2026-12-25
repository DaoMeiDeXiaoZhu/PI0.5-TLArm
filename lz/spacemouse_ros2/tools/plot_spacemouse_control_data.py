#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_CSV = Path("/home/ubuntu/Desktop/spacemouse_control_data_20260707_101447.csv")
SIDES = ("left", "right")
RAW_KEYS = ("axis_x", "axis_y", "axis_z", "axis_roll", "axis_pitch", "axis_yaw")
DELTA_KEYS = ("dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper_signal")


def _empty(keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    return {key: np.array([], dtype=np.float64) for key in ("t", *keys)}


def _read_csv(csv_path: Path) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    rows: dict[str, dict[str, dict[str, list[float]]]] = {
        side: {
            "joy_raw": {key: [] for key in ("t", *RAW_KEYS, "button_left", "button_right")},
            "delta": {key: [] for key in ("t", *DELTA_KEYS)},
        }
        for side in SIDES
    }

    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        required = {"monotonic_sec", "side", "message_kind", *RAW_KEYS, *DELTA_KEYS}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} missing columns: {sorted(missing)}")

        for row in reader:
            side = row["side"].strip().lower()
            kind = row["message_kind"].strip()
            if side not in SIDES or kind not in ("joy_raw", "delta"):
                continue
            target = rows[side][kind]
            target["t"].append(float(row["monotonic_sec"]))
            keys = RAW_KEYS if kind == "joy_raw" else DELTA_KEYS
            for key in keys:
                target[key].append(float(row[key]))
            if kind == "joy_raw":
                target["button_left"].append(float(row["button_left"]))
                target["button_right"].append(float(row["button_right"]))

    out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for side in SIDES:
        out[side] = {}
        for kind in ("joy_raw", "delta"):
            converted = {
                key: np.asarray(values, dtype=np.float64)
                for key, values in rows[side][kind].items()
            }
            if len(converted["t"]) > 0:
                converted["t"] = converted["t"] - converted["t"][0]
            out[side][kind] = converted
    return out


def _plot_series(
    side: str,
    kind: str,
    data: dict[str, np.ndarray],
    keys: tuple[str, ...],
    out_path: Path,
    *,
    ylabel_suffix: str = "",
) -> None:
    n = len(keys)
    fig, axes = plt.subplots(n, 1, figsize=(11, max(6, 1.4 * n)), dpi=150, sharex=True)
    if n == 1:
        axes = [axes]
    for ax, key in zip(axes, keys):
        ax.plot(data["t"], data[key], linewidth=0.8)
        ax.set_ylabel(f"{key}{ylabel_suffix}")
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("time from first sample (s)")
    fig.suptitle(f"{side} SpaceMouse {kind}")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _set_axes_equal(ax, xyz: np.ndarray) -> None:
    finite = xyz[np.all(np.isfinite(xyz), axis=1)]
    if finite.size == 0:
        return
    mins = finite.min(axis=0)
    maxs = finite.max(axis=0)
    centers = (mins + maxs) / 2.0
    radius = float(np.max(maxs - mins) / 2.0)
    if radius <= 0.0:
        radius = 1.0
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)


def _plot_cumulative_trajectory(all_data: dict[str, dict[str, dict[str, np.ndarray]]], out_path: Path) -> None:
    fig = plt.figure(figsize=(8, 7), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    colors = {"left": "tab:blue", "right": "tab:orange"}
    all_xyz = []
    for side in SIDES:
        data = all_data[side]["delta"]
        if len(data["t"]) == 0:
            continue
        xyz = np.column_stack(
            [
                np.cumsum(data["dx"]),
                np.cumsum(data["dy"]),
                np.cumsum(data["dz"]),
            ]
        )
        all_xyz.append(xyz)
        ax.plot(
            xyz[:, 0],
            xyz[:, 1],
            xyz[:, 2],
            color=colors[side],
            linewidth=0.9,
            label=f"{side} cumulative delta ({len(xyz)} samples)",
        )
        ax.scatter(xyz[0, 0], xyz[0, 1], xyz[0, 2], color=colors[side], s=35, marker="o")
        ax.scatter(xyz[-1, 0], xyz[-1, 1], xyz[-1, 2], color=colors[side], s=45, marker="x")
    if all_xyz:
        _set_axes_equal(ax, np.vstack(all_xyz))
    ax.set_title("SpaceMouse cumulative xyz delta trajectory")
    ax.set_xlabel("cum dx (mm)")
    ax.set_ylabel("cum dy (mm)")
    ax.set_zlabel("cum dz (mm)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_raw_axis_3d(
    side: str,
    data: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(8, 7), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    if len(data["t"]) > 0:
        xyz = np.column_stack([data["axis_x"], data["axis_y"], data["axis_z"]])
        sc = ax.scatter(
            data["axis_x"],
            data["axis_y"],
            data["axis_z"],
            c=data["t"],
            s=4,
            cmap="viridis",
            alpha=0.85,
        )
        ax.plot(data["axis_x"], data["axis_y"], data["axis_z"], linewidth=0.7, alpha=0.35)
        ax.scatter(
            data["axis_x"][0],
            data["axis_y"][0],
            data["axis_z"][0],
            c="green",
            s=35,
            label="start",
        )
        ax.scatter(
            data["axis_x"][-1],
            data["axis_y"][-1],
            data["axis_z"][-1],
            c="red",
            s=35,
            label="end",
        )
        fig.colorbar(sc, ax=ax, shrink=0.65, label="time from first sample (s)")
        _set_axes_equal(ax, xyz)
    ax.set_title(f"{side} SpaceMouse raw xyz axis 3D")
    ax.set_xlabel("axis_x")
    ax.set_ylabel("axis_y")
    ax.set_zlabel("axis_z")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_combined_raw_axis_3d(
    all_data: dict[str, dict[str, dict[str, np.ndarray]]],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(8, 7), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    colors = {"left": "tab:blue", "right": "tab:orange"}
    all_xyz = []
    for side in SIDES:
        data = all_data[side]["joy_raw"]
        if len(data["t"]) == 0:
            continue
        xyz = np.column_stack([data["axis_x"], data["axis_y"], data["axis_z"]])
        all_xyz.append(xyz)
        ax.plot(
            data["axis_x"],
            data["axis_y"],
            data["axis_z"],
            color=colors[side],
            linewidth=0.8,
            label=f"{side} raw xyz ({len(data['t'])} samples)",
        )
        ax.scatter(xyz[0, 0], xyz[0, 1], xyz[0, 2], color=colors[side], s=35, marker="o")
        ax.scatter(xyz[-1, 0], xyz[-1, 1], xyz[-1, 2], color=colors[side], s=45, marker="x")
    if all_xyz:
        _set_axes_equal(ax, np.vstack(all_xyz))
    ax.set_title("SpaceMouse left/right raw xyz axis 3D")
    ax.set_xlabel("axis_x")
    ax.set_ylabel("axis_y")
    ax.set_zlabel("axis_z")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _write_summary(all_data: dict[str, dict[str, dict[str, np.ndarray]]], out_path: Path) -> None:
    lines = [
        "side,raw_samples,delta_samples,raw_duration_sec,delta_duration_sec,"
        "max_abs_axis,max_abs_delta_xyz_mm,max_abs_delta_rpy_rad,path_length_m"
    ]
    for side in SIDES:
        raw = all_data[side]["joy_raw"]
        delta = all_data[side]["delta"]
        raw_samples = len(raw["t"])
        delta_samples = len(delta["t"])
        raw_duration = float(raw["t"][-1] - raw["t"][0]) if raw_samples else 0.0
        delta_duration = float(delta["t"][-1] - delta["t"][0]) if delta_samples else 0.0
        max_abs_axis = (
            max(float(np.max(np.abs(raw[key]))) for key in RAW_KEYS) if raw_samples else 0.0
        )
        max_abs_delta_xyz = (
            max(float(np.max(np.abs(delta[key]))) for key in ("dx", "dy", "dz"))
            if delta_samples
            else 0.0
        )
        max_abs_delta_rpy = (
            max(float(np.max(np.abs(delta[key]))) for key in ("droll", "dpitch", "dyaw"))
            if delta_samples
            else 0.0
        )
        if delta_samples:
            step_mm = np.column_stack([delta["dx"], delta["dy"], delta["dz"]])
            path_length_m = float(np.sum(np.linalg.norm(step_mm, axis=1)) * 1.0e-3)
        else:
            path_length_m = 0.0
        lines.append(
            ",".join(
                str(v)
                for v in (
                    side,
                    raw_samples,
                    delta_samples,
                    raw_duration,
                    delta_duration,
                    max_abs_axis,
                    max_abs_delta_xyz,
                    max_abs_delta_rpy,
                    path_length_m,
                )
            )
        )
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot SpaceMouse raw and cartesian delta CSV.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out-dir", type=Path, default=Path("/home/ubuntu/Desktop"))
    parser.add_argument("--prefix", default=None)
    args = parser.parse_args()

    csv_path = args.csv.expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or csv_path.stem

    all_data = _read_csv(csv_path)
    outputs = []
    for side in SIDES:
        raw_path = out_dir / f"{prefix}_{side}_raw_axes_time.png"
        raw_3d_path = out_dir / f"{prefix}_{side}_raw_xyz_3d.png"
        delta_path = out_dir / f"{prefix}_{side}_delta_time.png"
        _plot_series(side, "raw axes", all_data[side]["joy_raw"], RAW_KEYS, raw_path)
        _plot_raw_axis_3d(side, all_data[side]["joy_raw"], raw_3d_path)
        _plot_series(side, "cartesian delta", all_data[side]["delta"], DELTA_KEYS, delta_path)
        outputs.extend([raw_path, raw_3d_path, delta_path])

    raw_combined_path = out_dir / f"{prefix}_left_right_raw_xyz_3d.png"
    traj_path = out_dir / f"{prefix}_left_right_cumulative_delta_3d.png"
    summary_path = out_dir / f"{prefix}_summary.csv"
    _plot_combined_raw_axis_3d(all_data, raw_combined_path)
    _plot_cumulative_trajectory(all_data, traj_path)
    _write_summary(all_data, summary_path)
    outputs.extend([raw_combined_path, traj_path, summary_path])

    print("Saved:")
    for path in outputs:
        print(f"  {path}")


if __name__ == "__main__":
    main()
