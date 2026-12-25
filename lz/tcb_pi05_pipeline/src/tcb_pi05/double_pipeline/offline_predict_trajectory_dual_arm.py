#!/usr/bin/env python3
"""Predict one recorded frame's future PI0.5 action chunk and compare it to data.

This is strictly offline: images and state come from a LeRobot episode and no
ROS node or robot driver is started.  It supports the current dual-arm models:

* EEF:   xyz + quaternion(wxyz) + gripper for each arm
* joint: seven joint angles + gripper for each arm

The report directory contains the full 50-step arrays (``trajectory.npz``),
one row per step (``per_step.csv``), a compact ``summary.json``, and a PNG
comparison plot when matplotlib is available.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any


COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python"
BASE_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = BASE_DIR.parents[2]
LEROBOT_SRC_DIR = PIPELINE_ROOT / "code" / "lerobot" / "src"
DEFAULT_TOKENIZER_PATH = PIPELINE_ROOT / "cache" / "huggingface" / "paligemma-3b-pt-224"
DEFAULT_OUTPUT_ROOT = BASE_DIR / "offline_trajectory_reports"
DEFAULT_HORIZON_PREFIXES = (1, 5, 10, 25, 50)


def ensure_runtime() -> None:
    """Re-exec in the known PI0.5 environment when launched from bash."""
    current_python = os.path.realpath(sys.executable)
    target_python = os.path.realpath(COMBINED_PYTHON)
    if current_python == target_python or not os.path.exists(COMBINED_PYTHON):
        return
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    os.execvpe(COMBINED_PYTHON, [COMBINED_PYTHON, *sys.argv], env)


ensure_runtime()
# Dataset loading uses Hugging Face's parquet cache.  Keep it inside this
# pipeline so offline evaluation neither writes to a global cache nor fails in
# restricted environments where /home/ubuntu/.cache is read-only.
LOCAL_HF_CACHE = PIPELINE_ROOT / "cache" / "huggingface"
LOCAL_HF_DATASETS_CACHE = LOCAL_HF_CACHE / "datasets"
LOCAL_HF_DATASETS_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(LOCAL_HF_CACHE))
os.environ.setdefault("HF_DATASETS_CACHE", str(LOCAL_HF_DATASETS_CACHE))
if LEROBOT_SRC_DIR.is_dir() and str(LEROBOT_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(LEROBOT_SRC_DIR))

import numpy as np  # noqa: E402
import pyarrow.dataset as pads  # noqa: E402
import torch  # noqa: E402
from lerobot.configs import PreTrainedConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import make_policy, make_pre_post_processors  # noqa: E402


def load_checkpoint_config(checkpoint: Path) -> Any:
    """Accept checkpoints exported with an inert newer config field."""
    try:
        return PreTrainedConfig.from_pretrained(checkpoint)
    except Exception:
        payload = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        if payload.pop("pre_chunked_action", None) is not False:
            raise
        with tempfile.TemporaryDirectory(prefix="pi05_config_compat_") as temp_dir:
            (Path(temp_dir) / "config.json").write_text(json.dumps(payload), encoding="utf-8")
            return PreTrainedConfig.from_pretrained(temp_dir)


def episode_row(meta: Any, episode: int) -> dict[str, Any]:
    episodes = meta.episodes
    if hasattr(episodes, "select"):
        return dict(episodes.select([episode])[0])
    if hasattr(episodes, "iloc"):
        return dict(episodes.iloc[episode])
    return dict(episodes[episode])


def image_feature_keys(features: dict[str, Any]) -> list[str]:
    return sorted(key for key in features if key.startswith("observation.images."))


def action_names(features: dict[str, Any]) -> list[str]:
    names = features["action"].get("names")
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise RuntimeError("dataset action feature has no usable names")
    return names


def infer_model_kind(names: list[str]) -> str:
    if any("j1_rad" in name for name in names):
        return "joint"
    if any(name.endswith("_x_m") for name in names):
        return "eef"
    raise RuntimeError("cannot infer model kind from action names; pass --model-kind explicitly")


def make_observation(
    item: dict[str, Any], image_keys: list[str], device: torch.device, task: str
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "task": [task],
        "observation.state": item["observation.state"].unsqueeze(0).to(device),
    }
    for key in image_keys:
        if key not in item:
            raise KeyError(f"dataset item is missing {key}")
        result[key] = item[key].unsqueeze(0).to(device)
        is_pad_key = f"{key}_is_pad"
        if is_pad_key in item:
            result[is_pad_key] = item[is_pad_key].unsqueeze(0).to(device)
    return result


def percentile_summary(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def quaternion_angle_deg(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Shortest angular error for matching wxyz quaternion pairs."""
    predicted_norm = predicted / np.clip(np.linalg.norm(predicted, axis=1, keepdims=True), 1e-8, None)
    target_norm = target / np.clip(np.linalg.norm(target, axis=1, keepdims=True), 1e-8, None)
    dot = np.abs(np.sum(predicted_norm * target_norm, axis=1))
    return np.degrees(2.0 * np.arccos(np.clip(dot, -1.0, 1.0)))


def semantic_metrics(kind: str, predicted: np.ndarray, target: np.ndarray) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    error = predicted - target
    abs_error = np.abs(error)
    metrics: dict[str, Any] = {"component_mae": float(np.mean(abs_error))}
    per_step: dict[str, np.ndarray] = {"component_mae": np.mean(abs_error, axis=1)}
    for side, start in (("left", 0), ("right", 8)):
        gripper_index = start + 7
        gripper_abs = abs_error[:, gripper_index]
        metrics[f"{side}_gripper_abs_error"] = percentile_summary(gripper_abs)
        metrics[f"{side}_gripper_binary_accuracy_at_0p5"] = float(
            np.mean((predicted[:, gripper_index] >= 0.5) == (target[:, gripper_index] >= 0.5))
        )
        per_step[f"{side}_gripper_abs_error"] = gripper_abs
        if kind == "joint":
            joint_max = np.max(abs_error[:, start : start + 7], axis=1)
            metrics[f"{side}_joint_max_abs_error_rad"] = percentile_summary(joint_max)
            metrics[f"{side}_joint_max_abs_error_deg"] = percentile_summary(np.degrees(joint_max))
            per_step[f"{side}_joint_max_abs_error_rad"] = joint_max
            per_step[f"{side}_joint_max_abs_error_deg"] = np.degrees(joint_max)
        else:
            position_m = np.linalg.norm(error[:, start : start + 3], axis=1)
            rotation_deg = quaternion_angle_deg(
                predicted[:, start + 3 : start + 7], target[:, start + 3 : start + 7]
            )
            metrics[f"{side}_position_error_m"] = percentile_summary(position_m)
            metrics[f"{side}_orientation_error_deg"] = percentile_summary(rotation_deg)
            per_step[f"{side}_position_error_m"] = position_m
            per_step[f"{side}_orientation_error_deg"] = rotation_deg
    return metrics, per_step


def horizon_prefix_metrics(kind: str, predicted: np.ndarray, target: np.ndarray) -> dict[str, dict[str, Any]]:
    """Metrics for the prefixes that matter to live re-planning decisions."""
    result: dict[str, dict[str, Any]] = {}
    for horizon in DEFAULT_HORIZON_PREFIXES:
        if horizon > len(predicted):
            continue
        metrics, _ = semantic_metrics(kind, predicted[:horizon], target[:horizon])
        result[str(horizon)] = metrics
    return result


def write_step_csv(
    output_path: Path,
    action_names_: list[str],
    predicted: np.ndarray,
    target: np.ndarray,
    per_step: dict[str, np.ndarray],
) -> None:
    fieldnames = ["step"]
    fieldnames.extend(per_step)
    for name in action_names_:
        fieldnames.extend((f"predicted.{name}", f"target.{name}", f"error.{name}"))
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for step in range(len(predicted)):
            row: dict[str, Any] = {"step": step}
            row.update({name: float(values[step]) for name, values in per_step.items()})
            for index, name in enumerate(action_names_):
                row[f"predicted.{name}"] = float(predicted[step, index])
                row[f"target.{name}"] = float(target[step, index])
                row[f"error.{name}"] = float(predicted[step, index] - target[step, index])
            writer.writerow(row)


def write_plot(
    output_path: Path,
    kind: str,
    predicted: np.ndarray,
    target: np.ndarray,
    per_step: dict[str, np.ndarray],
) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    steps = np.arange(len(predicted))
    fig, axes = plt.subplots(2, 2, figsize=(15, 8), sharex=True)
    left_label = "left joint max error (deg)" if kind == "joint" else "left position error (m)"
    right_label = "right joint max error (deg)" if kind == "joint" else "right position error (m)"
    left_error = per_step["left_joint_max_abs_error_deg"] if kind == "joint" else per_step["left_position_error_m"]
    right_error = per_step["right_joint_max_abs_error_deg"] if kind == "joint" else per_step["right_position_error_m"]
    axes[0, 0].plot(steps, left_error, color="tab:red")
    axes[0, 0].set_title(left_label)
    axes[0, 1].plot(steps, right_error, color="tab:blue")
    axes[0, 1].set_title(right_label)
    if kind == "eef":
        axes[1, 0].plot(steps, per_step["left_orientation_error_deg"], color="tab:orange", label="left")
        axes[1, 0].plot(steps, per_step["right_orientation_error_deg"], color="tab:green", label="right")
        axes[1, 0].set_title("orientation error (deg)")
        axes[1, 0].legend()
    else:
        axes[1, 0].plot(steps, per_step["component_mae"], color="tab:purple")
        axes[1, 0].set_title("all-component MAE (rad/opening mixed)")
    axes[1, 1].plot(steps, predicted[:, 7], color="tab:red", label="left predicted")
    axes[1, 1].plot(steps, target[:, 7], color="tab:red", linestyle="--", label="left true")
    axes[1, 1].plot(steps, predicted[:, 15], color="tab:blue", label="right predicted")
    axes[1, 1].plot(steps, target[:, 15], color="tab:blue", linestyle="--", label="right true")
    axes[1, 1].set_title("gripper opening")
    axes[1, 1].legend(ncol=2, fontsize=8)
    for axis in axes.flat:
        axis.grid(alpha=0.3)
        axis.set_xlabel("future action step")
    fig.suptitle(f"Offline {kind.upper()} prediction vs recorded future")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return str(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="PI0.5 pretrained_model directory")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--episode", required=True, type=int, help="LeRobot episode index")
    parser.add_argument("--frame", required=True, type=int, help="0-based frame index inside the episode")
    parser.add_argument("--horizon", type=int, default=50, help="future actions to compare (default: 50)")
    parser.add_argument("--model-kind", choices=("auto", "eef", "joint"), default="auto")
    parser.add_argument("--task", default="Fold the shorts")
    parser.add_argument("--tokenizer-path", default=str(DEFAULT_TOKENIZER_PATH))
    parser.add_argument("--seed", type=int, default=0, help="diffusion noise seed")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output-dir", default="", help="must not already exist")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    tokenizer_path = Path(args.tokenizer_path).expanduser().resolve()
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"checkpoint config not found: {checkpoint / 'config.json'}")
    if not (dataset_root / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"dataset metadata not found: {dataset_root / 'meta' / 'info.json'}")
    if not (tokenizer_path / "tokenizer_config.json").is_file():
        raise FileNotFoundError(f"tokenizer not found: {tokenizer_path / 'tokenizer_config.json'}")
    if args.horizon < 1:
        raise ValueError("--horizon must be >= 1")

    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    )
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    dataset = LeRobotDataset(args.repo_id, root=dataset_root)
    if not 0 <= args.episode < dataset.meta.total_episodes:
        raise ValueError(f"episode must be in [0, {dataset.meta.total_episodes - 1}]")
    row = episode_row(dataset.meta, args.episode)
    episode_start, episode_stop = int(row["dataset_from_index"]), int(row["dataset_to_index"])
    episode_length = episode_stop - episode_start
    if not 0 <= args.frame < episode_length:
        raise ValueError(f"frame must be in [0, {episode_length - 1}] for episode {args.episode}")
    dataset_index = episode_start + args.frame
    available_horizon = episode_stop - dataset_index
    features = dataset.meta.features
    names = action_names(features)
    kind = infer_model_kind(names) if args.model_kind == "auto" else args.model_kind
    if len(names) != 16 or tuple(features["observation.state"]["shape"]) != (16,):
        raise RuntimeError("this script currently requires the dual-arm 16D state/action contract")
    image_keys = image_feature_keys(features)
    if not image_keys:
        raise RuntimeError("dataset has no observation.images.* features")

    cfg = load_checkpoint_config(checkpoint)
    # make_policy uses this field to load the actual fine-tuned checkpoint;
    # without it it would construct an uninitialized policy configuration.
    cfg.pretrained_path = str(checkpoint)
    cfg.device = str(device)
    if args.horizon > int(cfg.chunk_size):
        raise ValueError(f"horizon={args.horizon} exceeds checkpoint chunk_size={cfg.chunk_size}")
    horizon = min(args.horizon, available_horizon)
    item = dataset[dataset_index]
    action_table = pads.dataset(dataset_root / "data", format="parquet").to_table(columns=["index", "action"])
    action_indices = np.asarray(action_table["index"], dtype=np.int64)
    if not np.array_equal(action_indices, np.arange(len(action_indices))):
        raise RuntimeError("dataset parquet index is not identical to row position")
    target = np.asarray(action_table["action"].to_pylist()[dataset_index : dataset_index + horizon], dtype=np.float32)
    if target.shape != (horizon, 16):
        raise RuntimeError(f"unexpected target shape: {target.shape}")

    print(f"kind={kind} checkpoint={checkpoint}")
    print(f"episode={args.episode}, frame={args.frame}, dataset_index={dataset_index}, horizon={horizon}")
    print(f"dataset={dataset_root}")
    print(f"device={device}, image_keys={image_keys}")
    started = time.perf_counter()
    policy = make_policy(cfg, ds_meta=dataset.meta).to(device)
    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        pretrained_path=str(checkpoint),
        dataset_stats=dataset.meta.stats,
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "tokenizer_processor": {"tokenizer_name": str(tokenizer_path)},
        },
    )
    policy.eval()
    with torch.inference_mode():
        processed = preprocessor(make_observation(item, image_keys, device, args.task))
        generator = torch.Generator(device=device).manual_seed(args.seed + dataset_index)
        noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=generator, device=device)
        inference_started = time.perf_counter()
        chunk = postprocessor(policy.predict_action_chunk(processed, noise=noise))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_ms = (time.perf_counter() - inference_started) * 1000.0
    predicted = chunk[0, :horizon].detach().cpu().numpy().astype(np.float32)
    if predicted.shape != target.shape:
        raise RuntimeError(f"prediction/target shape mismatch: {predicted.shape} != {target.shape}")

    metrics, per_step = semantic_metrics(kind, predicted, target)
    prefix_metrics = horizon_prefix_metrics(kind, predicted, target)
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else DEFAULT_OUTPUT_ROOT / f"{kind}_ep{args.episode:03d}_frame{args.frame:05d}_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output_dir / "trajectory.npz",
        predicted_action=predicted,
        target_action=target,
        error=predicted - target,
        observation_state=item["observation.state"].detach().cpu().numpy(),
        action_names=np.asarray(names),
    )
    write_step_csv(output_dir / "per_step.csv", names, predicted, target, per_step)
    plot_path = write_plot(output_dir / "comparison.png", kind, predicted, target, per_step)
    summary = {
        "model_kind": kind,
        "checkpoint": str(checkpoint),
        "dataset_root": str(dataset_root),
        "repo_id": args.repo_id,
        "task": args.task,
        "seed": args.seed,
        "device": str(device),
        "episode": args.episode,
        "frame": args.frame,
        "dataset_index": dataset_index,
        "episode_length": episode_length,
        "requested_horizon": args.horizon,
        "evaluated_horizon": horizon,
        "truncated_at_episode_end": horizon != args.horizon,
        "action_names": names,
        "image_keys": image_keys,
        "inference_ms": inference_ms,
        "total_elapsed_sec": time.perf_counter() - started,
        "metrics": metrics,
        "horizon_prefix_metrics": prefix_metrics,
        "artifacts": {
            "trajectory_npz": "trajectory.npz",
            "per_step_csv": "per_step.csv",
            "comparison_png": Path(plot_path).name if plot_path else None,
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("Horizon-prefix metrics saved for: " + ", ".join(prefix_metrics))
    print(f"Saved report: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
