#!/usr/bin/env python3
"""Inspect LeRobot v3 joint-target dataset storage and concrete values."""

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
    PIPELINE_ROOT / "data" / "lerobot_v3" / "single_arm_joint_target_state8_smooth_gripper"
)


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


def fmt_vector(names: list[str] | None, values: Any, precision: int) -> str:
    arr = as_vector(values)
    if names and len(names) == len(arr):
        return ", ".join(f"{name}={arr[index]:.{precision}f}" for index, name in enumerate(names))
    return np.array2string(arr, precision=precision, separator=", ")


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
    schema = pq.read_schema(path)
    return str(schema)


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


def print_sample(
    data_df: pd.DataFrame,
    info: dict[str, Any],
    index: int,
    precision: int,
) -> None:
    features = info.get("features", {})
    row = data_df.iloc[index]
    state_names = features["observation.state"].get("names")
    action_names = features["action"].get("names")
    joint_names = features["debug.joints_rad"].get("names")
    timing_names = features["debug.timing"].get("names")

    print()
    print(
        f"row_index={index} global_index={int(row['index'])} "
        f"episode={int(row['episode_index'])} frame={int(row['frame_index'])} "
        f"timestamp={float(row['timestamp']):.6f} task_index={int(row['task_index'])}"
    )
    print(f"  observation.state: {fmt_vector(state_names, row['observation.state'], precision)}")
    print(f"  action:            {fmt_vector(action_names, row['action'], precision)}")
    print(f"  debug.joints_rad:  {fmt_vector(joint_names, row['debug.joints_rad'], precision)}")
    print(f"  debug.next_joints: {fmt_vector(joint_names, row['debug.next_joints_rad'], precision)}")
    print(f"  debug.delta_rad:   {fmt_vector(joint_names, row['debug.joint_delta_rad'], precision)}")
    print(
        "  gripper raw/smooth: "
        f"raw={float(row['debug.gripper_raw']):.3f}, "
        f"next_raw={float(row['debug.next_gripper_raw']):.3f}, "
        f"smooth={float(row['debug.gripper_smooth_raw']):.3f}, "
        f"next_smooth={float(row['debug.next_gripper_smooth_raw']):.3f}"
    )
    print(f"  timing:            {fmt_vector(timing_names, row['debug.timing'], precision)}")

    state = as_vector(row["observation.state"])
    action = as_vector(row["action"])
    joints = as_vector(row["debug.joints_rad"])
    next_joints = as_vector(row["debug.next_joints_rad"])
    delta = as_vector(row["debug.joint_delta_rad"])
    print(f"  check state[:7]-debug.joints max_abs={np.max(np.abs(state[:7] - joints)):.8f}")
    print(f"  check action[:7]-debug.next_joints max_abs={np.max(np.abs(action[:7] - next_joints)):.8f}")
    print(f"  check debug.delta-(next-current) max_abs={np.max(np.abs(delta - (next_joints - joints))):.8f}")

    same_episode_next = (
        index + 1 < len(data_df)
        and int(data_df.iloc[index + 1]["episode_index"]) == int(row["episode_index"])
    )
    if same_episode_next:
        next_state = as_vector(data_df.iloc[index + 1]["observation.state"])
        print(f"  check action[:7]-next_row.state[:7] max_abs={np.max(np.abs(action[:7] - next_state[:7])):.8f}")
        print(f"  check action[7]-next_row.state[7] abs={abs(float(action[7] - next_state[7])):.8f}")
    else:
        print("  next-row continuity check skipped: row is last frame of its episode")


def print_stats(root: Path, data_df: pd.DataFrame, episode_df: pd.DataFrame, info: dict[str, Any]) -> None:
    state = np.vstack([as_vector(value) for value in data_df["observation.state"]])
    action = np.vstack([as_vector(value) for value in data_df["action"]])
    delta = np.vstack([as_vector(value) for value in data_df["debug.joint_delta_rad"]])
    max_joint_delta = np.max(np.abs(delta), axis=1)
    print_section("Quick Numeric Summary")
    print(f"data rows={len(data_df)} meta_total_frames={info.get('total_frames')}")
    print(f"episodes parquet rows={len(episode_df)} meta_total_episodes={info.get('total_episodes')}")
    print(
        "episode length: "
        f"min={int(episode_df['length'].min())}, "
        f"median={float(episode_df['length'].median()):.1f}, "
        f"max={int(episode_df['length'].max())}, "
        f"sum={int(episode_df['length'].sum())}"
    )
    print(
        "state gripper normalized: "
        f"min={state[:, 7].min():.4f}, p50={np.percentile(state[:, 7], 50):.4f}, "
        f"p99={np.percentile(state[:, 7], 99):.4f}, max={state[:, 7].max():.4f}"
    )
    print(
        "action gripper normalized: "
        f"min={action[:, 7].min():.4f}, p50={np.percentile(action[:, 7], 50):.4f}, "
        f"p99={np.percentile(action[:, 7], 99):.4f}, max={action[:, 7].max():.4f}"
    )
    print(
        "abs joint_delta_rad max per row: "
        f"p50={np.percentile(max_joint_delta, 50):.6f}, "
        f"p95={np.percentile(max_joint_delta, 95):.6f}, "
        f"p99={np.percentile(max_joint_delta, 99):.6f}, "
        f"max={max_joint_delta.max():.6f}"
    )
    stats_path = root / "meta" / "stats.json"
    if stats_path.exists():
        stats = load_json(stats_path)
        print(f"stats.json keys: {sorted(stats)[:12]}")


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
        columns = [column for column in ("episode_index", "length", "dataset_from_index", "dataset_to_index", "tasks") if column in episode_df.columns]
        print(episode_df[columns].head(5).to_string(index=False))
        if len(episode_df) > 5:
            print("...")
            print(episode_df[columns].tail(5).to_string(index=False))

    if not data_df.empty and not episode_df.empty:
        print_stats(root, data_df, episode_df, info)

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
    parser.add_argument("--rows", type=int, default=2, help="Rows to print from beginning/middle/end or each selected episode")
    parser.add_argument("--episodes", type=int, nargs="*", default=[0], help="Episode indices to sample; omit all with --episodes to sample whole dataset")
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
