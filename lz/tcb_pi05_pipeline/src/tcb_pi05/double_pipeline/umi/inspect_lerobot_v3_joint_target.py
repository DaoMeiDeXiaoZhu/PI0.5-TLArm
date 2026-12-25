#!/usr/bin/env python3
"""Inspect a dual-arm LeRobot v3 joint-target dataset for the UMI fold-clothes flow."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python"
BASE_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = BASE_DIR.parents[3]
DEFAULT_DATASET_ROOT = (
    PIPELINE_ROOT / "data" / "lerobot_v3" / "dual_arm_fold_clothes_joint_target_state16"
)

DUAL_STATE_NAMES = [
    "left_j1",
    "left_j2",
    "left_j3",
    "left_j4",
    "left_j5",
    "left_j6",
    "left_j7",
    "left_gripper",
    "right_j1",
    "right_j2",
    "right_j3",
    "right_j4",
    "right_j5",
    "right_j6",
    "right_j7",
    "right_gripper",
]
LEFT_SLICE = slice(0, 8)
RIGHT_SLICE = slice(8, 16)
LEFT_JOINT_SLICE = slice(0, 7)
RIGHT_JOINT_SLICE = slice(8, 15)
LEFT_GRIPPER_INDEX = 7
RIGHT_GRIPPER_INDEX = 15


def ensure_runtime() -> None:
    current_python = os.path.realpath(sys.executable)
    target_python = os.path.realpath(COMBINED_PYTHON)
    if current_python == target_python or not os.path.exists(COMBINED_PYTHON):
        return
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    os.execvpe(COMBINED_PYTHON, [COMBINED_PYTHON, *sys.argv], env)


ensure_runtime()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

try:
    import pyarrow.parquet as pq  # noqa: E402
except Exception:  # pragma: no cover - optional display dependency
    pq = None


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_parquets(files: list[Path]) -> pd.DataFrame:
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def as_vector(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float32).reshape(-1)


def print_section(title: str) -> None:
    print()
    print(f"=== {title} ===")


def print_file_list(label: str, files: list[Path], root: Path) -> None:
    print(f"{label}: {len(files)} file(s)")
    for path in files:
        try:
            size_mb = path.stat().st_size / 1024 / 1024
        except OSError:
            size_mb = 0.0
        print(f"  {path.relative_to(root)}  {size_mb:.2f} MB")


def parquet_schema(path: Path) -> str:
    if pq is None:
        return "pyarrow is unavailable; schema display skipped"
    return str(pq.read_schema(path))


def feature_names(info: dict[str, Any], key: str, dim: int) -> list[str] | None:
    names = info.get("features", {}).get(key, {}).get("names")
    if isinstance(names, list) and len(names) == dim:
        return [str(name) for name in names]
    if dim == 16 and key in {"observation.state", "action"}:
        return DUAL_STATE_NAMES
    return None


def fmt_vector(names: list[str] | None, values: Any, precision: int) -> str:
    arr = as_vector(values)
    if names and len(names) == len(arr):
        return ", ".join(f"{name}={arr[index]:.{precision}f}" for index, name in enumerate(names))
    return np.array2string(arr, precision=precision, separator=", ")


def fmt_dual_state(values: Any, precision: int, names: list[str] | None = None) -> str:
    arr = as_vector(values)
    if len(arr) != 16:
        return fmt_vector(names, arr, precision)
    names = names if names and len(names) == 16 else DUAL_STATE_NAMES
    left = ", ".join(f"{names[i]}={arr[i]:.{precision}f}" for i in range(0, 8))
    right = ", ".join(f"{names[i]}={arr[i]:.{precision}f}" for i in range(8, 16))
    return f"left[{left}] | right[{right}]"


def ffprobe_video(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=nb_frames,avg_frame_rate,width,height,duration,codec_name,pix_fmt",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, check=True, text=True, capture_output=True)
        streams = json.loads(proc.stdout).get("streams", [])
        stream = streams[0] if streams else {}
        return {
            "frames": int(stream.get("nb_frames", 0) or 0),
            "fps": stream.get("avg_frame_rate", ""),
            "width": int(stream.get("width", 0) or 0),
            "height": int(stream.get("height", 0) or 0),
            "duration": float(stream.get("duration", 0.0) or 0.0),
            "codec": stream.get("codec_name", ""),
            "pix_fmt": stream.get("pix_fmt", ""),
        }
    except Exception as exc:
        return {"error": str(exc)}


def frame_stats(path: Path) -> dict[str, Any]:
    try:
        import cv2  # noqa: WPS433

        cap = cv2.VideoCapture(str(path))
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            return {"error": "unable to decode first frame"}
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return {
            "shape": list(rgb.shape),
            "mean": float(rgb.mean()),
            "std": float(rgb.std()),
            "min": int(rgb.min()),
            "max": int(rgb.max()),
        }
    except Exception as exc:
        return {"error": str(exc)}


def selected_rows(data_df: pd.DataFrame, rows: int, episodes: list[int]) -> list[int]:
    if data_df.empty:
        return []
    indices: list[int] = []
    if episodes:
        for episode in episodes:
            ep_df = data_df[data_df["episode_index"] == episode]
            if ep_df.empty:
                print(f"Warning: episode {episode} not found")
                continue
            ep_indices = ep_df.index.to_list()
            indices.extend(ep_indices[:rows])
            if len(ep_indices) > rows:
                indices.extend(ep_indices[-min(rows, len(ep_indices)) :])
    else:
        count = len(data_df)
        indices.extend(range(min(rows, count)))
        if count > rows:
            mid = count // 2
            half = max(rows // 2, 1)
            indices.extend(range(max(0, mid - half), min(count, mid + half)))
            indices.extend(range(max(0, count - rows), count))
    return sorted(set(int(index) for index in indices))


def print_dual_checks(data_df: pd.DataFrame, index: int) -> None:
    row = data_df.iloc[index]
    state = as_vector(row["observation.state"]) if "observation.state" in row else np.asarray([])
    action = as_vector(row["action"]) if "action" in row else np.asarray([])
    if len(state) != 16:
        print(f"  WARNING: observation.state dim={len(state)}, expected 16 for dual arm")
        return
    if len(action) != 16:
        print(f"  WARNING: action dim={len(action)}, expected 16 for dual-arm joint target")
        return

    print(
        "  state grippers: "
        f"left={state[LEFT_GRIPPER_INDEX]:.4f}, right={state[RIGHT_GRIPPER_INDEX]:.4f}"
    )
    print(
        "  action grippers: "
        f"left={action[LEFT_GRIPPER_INDEX]:.4f}, right={action[RIGHT_GRIPPER_INDEX]:.4f}"
    )
    print(
        "  action-current joint target delta max_abs: "
        f"left={np.max(np.abs(action[LEFT_JOINT_SLICE] - state[LEFT_JOINT_SLICE])):.8f}, "
        f"right={np.max(np.abs(action[RIGHT_JOINT_SLICE] - state[RIGHT_JOINT_SLICE])):.8f}"
    )

    same_episode_next = (
        index + 1 < len(data_df)
        and int(data_df.iloc[index + 1]["episode_index"]) == int(row["episode_index"])
    )
    if same_episode_next:
        next_state = as_vector(data_df.iloc[index + 1]["observation.state"])
        if len(next_state) == 16:
            print(
                "  check action-next_row.state max_abs: "
                f"left={np.max(np.abs(action[LEFT_SLICE] - next_state[LEFT_SLICE])):.8f}, "
                f"right={np.max(np.abs(action[RIGHT_SLICE] - next_state[RIGHT_SLICE])):.8f}"
            )
    else:
        print("  next-row continuity check skipped: row is last frame of its episode")


def print_debug_columns(row: pd.Series, precision: int) -> None:
    debug_columns = [column for column in row.index if str(column).startswith("debug.")]
    for column in sorted(debug_columns):
        value = row[column]
        if isinstance(value, (list, tuple, np.ndarray)):
            print(f"  {column}: {fmt_vector(None, value, precision)}")
        else:
            try:
                print(f"  {column}: {float(value):.{precision}f}")
            except Exception:
                print(f"  {column}: {value}")


def print_sample(data_df: pd.DataFrame, info: dict[str, Any], index: int, precision: int) -> None:
    row = data_df.iloc[index]
    state_names = feature_names(info, "observation.state", len(as_vector(row["observation.state"])))
    action_names = feature_names(info, "action", len(as_vector(row["action"])))

    print()
    print(
        f"row_index={index} global_index={int(row['index'])} "
        f"episode={int(row['episode_index'])} frame={int(row['frame_index'])} "
        f"timestamp={float(row['timestamp']):.6f} task_index={int(row['task_index'])}"
    )
    print(f"  observation.state: {fmt_dual_state(row['observation.state'], precision, state_names)}")
    print(f"  action:            {fmt_dual_state(row['action'], precision, action_names)}")
    print_dual_checks(data_df, index)
    print_debug_columns(row, precision)


def print_stats(data_df: pd.DataFrame, episode_df: pd.DataFrame, info: dict[str, Any]) -> None:
    print_section("Quick Numeric Summary")
    print(f"data rows={len(data_df)} meta_total_frames={info.get('total_frames')}")
    print(f"episodes parquet rows={len(episode_df)} meta_total_episodes={info.get('total_episodes')}")
    if not episode_df.empty and "length" in episode_df.columns:
        print(
            "episode length: "
            f"min={int(episode_df['length'].min())}, "
            f"median={float(episode_df['length'].median()):.1f}, "
            f"max={int(episode_df['length'].max())}, "
            f"sum={int(episode_df['length'].sum())}"
        )

    if "observation.state" not in data_df or "action" not in data_df:
        return
    state = np.vstack([as_vector(value) for value in data_df["observation.state"]])
    action = np.vstack([as_vector(value) for value in data_df["action"]])
    print(f"state shape={state.shape} action shape={action.shape}")
    if state.shape[1] == 16:
        print(
            "state grippers normalized/raw: "
            f"left[min={state[:, 7].min():.4f}, p50={np.percentile(state[:, 7], 50):.4f}, max={state[:, 7].max():.4f}] "
            f"right[min={state[:, 15].min():.4f}, p50={np.percentile(state[:, 15], 50):.4f}, max={state[:, 15].max():.4f}]"
        )
    if action.shape[1] == 16:
        print(
            "action grippers normalized/raw: "
            f"left[min={action[:, 7].min():.4f}, p50={np.percentile(action[:, 7], 50):.4f}, max={action[:, 7].max():.4f}] "
            f"right[min={action[:, 15].min():.4f}, p50={np.percentile(action[:, 15], 50):.4f}, max={action[:, 15].max():.4f}]"
        )
    if state.shape[1] == 16 and action.shape[1] == 16:
        left_delta = np.max(np.abs(action[:, LEFT_JOINT_SLICE] - state[:, LEFT_JOINT_SLICE]), axis=1)
        right_delta = np.max(np.abs(action[:, RIGHT_JOINT_SLICE] - state[:, RIGHT_JOINT_SLICE]), axis=1)
        print(
            "abs(action-current) joint target delta max per row: "
            f"left[p95={np.percentile(left_delta, 95):.6f}, max={left_delta.max():.6f}] "
            f"right[p95={np.percentile(right_delta, 95):.6f}, max={right_delta.max():.6f}]"
        )


def inspect_dataset(root: Path, rows: int, episodes: list[int], precision: int, decode_video: bool) -> None:
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing {info_path}")
    info = load_json(info_path)
    data_files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    episode_files = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    video_files = sorted((root / "videos").glob("**/*.mp4"))

    print_section("Dataset Root")
    print(root)
    print(f"codebase_version={info.get('codebase_version')} fps={info.get('fps')} robot_type={info.get('robot_type')}")
    print(f"splits={info.get('splits')}")
    print_file_list("data parquet", data_files, root)
    print_file_list("episode parquet", episode_files, root)
    print_file_list("video mp4", video_files, root)

    print_section("Features From meta/info.json")
    for key, feature in info.get("features", {}).items():
        names = feature.get("names")
        names_text = "" if names is None else f" names={names}"
        print(f"{key}: dtype={feature.get('dtype')} shape={feature.get('shape')}{names_text}")

    if data_files:
        print_section(f"Parquet Schema: {data_files[0].relative_to(root)}")
        print(parquet_schema(data_files[0]))

    data_df = read_parquets(data_files)
    episode_df = read_parquets(episode_files)

    print_section("Pandas Columns/Dtypes")
    print(data_df.dtypes.to_string())

    tasks_path = root / "meta" / "tasks.parquet"
    if tasks_path.exists():
        print_section("Tasks")
        tasks_df = pd.read_parquet(tasks_path)
        print(tasks_df.to_string(index=False))

    if not episode_df.empty:
        print_section("Episodes Head/Tail")
        columns = [
            column
            for column in ("episode_index", "length", "dataset_from_index", "dataset_to_index", "tasks")
            if column in episode_df.columns
        ]
        print(episode_df[columns].head(5).to_string(index=False))
        if len(episode_df) > 5:
            print("...")
            print(episode_df[columns].tail(5).to_string(index=False))

    if not data_df.empty:
        print_stats(data_df, episode_df, info)

    print_section("Concrete Sample Rows")
    for index in selected_rows(data_df, rows, episodes):
        print_sample(data_df, info, index, precision)

    print_section("Video Files")
    by_key: dict[str, list[Path]] = {}
    for path in video_files:
        key = path.parts[path.parts.index("videos") + 1] if "videos" in path.parts else "unknown"
        by_key.setdefault(key, []).append(path)
    for key, files in sorted(by_key.items()):
        total = 0
        print(f"{key}:")
        for path in files:
            meta = ffprobe_video(path)
            total += int(meta.get("frames", 0) or 0)
            decoded = frame_stats(path) if decode_video else {}
            print(
                f"  {path.relative_to(root)} "
                f"frames={meta.get('frames')} fps={meta.get('fps')} "
                f"size={meta.get('width')}x{meta.get('height')} codec={meta.get('codec')} "
                f"duration={meta.get('duration')} first_frame={decoded if decoded else '<decode skipped>'}"
            )
        print(f"  total decoded video frames by ffprobe={total}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT), help="LeRobot v3 dataset root")
    parser.add_argument("--rows", type=int, default=2, help="Rows to print from beginning/end of each selected episode")
    parser.add_argument("--episodes", type=int, nargs="*", default=[0], help="Episode indices to sample; use --episodes with no values to sample whole dataset")
    parser.add_argument("--precision", type=int, default=6)
    parser.add_argument("--decode-video", action="store_true", help="Try decoding first frame stats from each mp4 with OpenCV")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.rows < 1:
        raise RuntimeError("--rows must be >= 1")
    root = Path(args.dataset_root).expanduser().resolve()
    inspect_dataset(root, args.rows, args.episodes, args.precision, bool(args.decode_video))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
