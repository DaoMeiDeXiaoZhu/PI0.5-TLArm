#!/usr/bin/env python3
"""Offline PI0.5 inference check for the UMI dual-arm joint-target dataset."""

from __future__ import annotations

import argparse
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
DEFAULT_DATASET_ROOT = (
    PIPELINE_ROOT / "data" / "lerobot_v3" / "dual_arm_fold_clothes_joint_target_state16"
)
DEFAULT_DATASET_REPO_ID = "local/tcb705_dual_fold_clothes_joint_target_state16"
DEFAULT_OUTPUT_DIR = BASE_DIR / "offline_infer_reports"
DEFAULT_TASK = "fold clothes"
DEFAULT_TOKENIZER_PATH = PIPELINE_ROOT / "cache" / "huggingface" / "paligemma-3b-pt-224"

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
if LEROBOT_SRC_DIR.is_dir() and str(LEROBOT_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(LEROBOT_SRC_DIR))

import numpy as np  # noqa: E402
import pyarrow.dataset as pads  # noqa: E402
import torch  # noqa: E402
from lerobot.configs import PreTrainedConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import make_policy, make_pre_post_processors  # noqa: E402


def episode_row(meta: Any, episode: int) -> dict[str, Any]:
    episodes = meta.episodes
    if hasattr(episodes, "select"):
        return dict(episodes.select([episode])[0])
    if hasattr(episodes, "iloc"):
        return dict(episodes.iloc[episode])
    return dict(episodes[episode])


def selected_indices(
    dataset: LeRobotDataset,
    episodes: list[int],
    stride: int,
    maximum: int,
) -> list[tuple[int, int, int]]:
    selected = []
    for episode in episodes:
        row = episode_row(dataset.meta, episode)
        start, end = int(row["dataset_from_index"]), int(row["dataset_to_index"])
        for dataset_index in range(start, end, stride):
            selected.append((episode, dataset_index - start, dataset_index))
            if maximum and len(selected) >= maximum:
                return selected
    return selected


def selected_indices_from_file(
    dataset: LeRobotDataset,
    indices_path: Path,
    maximum: int,
) -> list[tuple[int, int, int]]:
    payload = json.loads(indices_path.read_text(encoding="utf-8"))
    records = payload.get("indices") if isinstance(payload, dict) else payload
    if not isinstance(records, list) or not records:
        raise ValueError(f"indices file must contain a non-empty list: {indices_path}")

    selected: list[tuple[int, int, int]] = []
    seen: set[int] = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"indices file records must be objects: {indices_path}")
        episode = int(record["episode"])
        frame = int(record["frame"])
        dataset_index = int(record["dataset_index"])
        if episode < 0 or episode >= dataset.meta.total_episodes:
            raise ValueError(f"episode index out of range in {indices_path}: {episode}")
        episode_meta = episode_row(dataset.meta, episode)
        start = int(episode_meta["dataset_from_index"])
        stop = int(episode_meta["dataset_to_index"])
        expected_index = start + frame
        if frame < 0 or dataset_index != expected_index or not start <= dataset_index < stop:
            raise ValueError(
                f"invalid explicit index record episode={episode} frame={frame} "
                f"dataset_index={dataset_index}; expected {expected_index} in [{start}, {stop})"
            )
        if dataset_index in seen:
            raise ValueError(f"duplicate dataset_index in {indices_path}: {dataset_index}")
        seen.add(dataset_index)
        selected.append((episode, frame, dataset_index))
        if maximum and len(selected) >= maximum:
            break
    return selected


def image_feature_keys(features: dict[str, Any]) -> list[str]:
    return sorted(key for key in features if key.startswith("observation.images."))


def load_checkpoint_config(checkpoint: Path) -> Any:
    """Load a PI0.5 config, accepting the inert newer export flag when false."""
    try:
        return PreTrainedConfig.from_pretrained(checkpoint)
    except Exception:
        config_data = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        if config_data.pop("pre_chunked_action", None) is not False:
            raise
        with tempfile.TemporaryDirectory(prefix="pi05_config_compat_") as temp_dir:
            compat_config = Path(temp_dir) / "config.json"
            compat_config.write_text(json.dumps(config_data), encoding="utf-8")
            return PreTrainedConfig.from_pretrained(compat_config.parent)


def observation(
    item: dict[str, Any],
    image_keys: list[str],
    device: torch.device,
    task: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "task": [task],
        "observation.state": item["observation.state"].unsqueeze(0).to(device),
    }
    for key in image_keys:
        if key not in item:
            raise KeyError(f"dataset item missing image feature: {key}")
        result[key] = item[key].unsqueeze(0).to(device)
        pad_key = f"{key}_is_pad"
        if pad_key in item:
            result[pad_key] = item[pad_key].unsqueeze(0).to(device)
    return result


def percentiles(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "mean": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    predicted = np.asarray([row["predicted_action"] for row in rows], dtype=np.float64)
    target = np.asarray([row["target_action"] for row in rows], dtype=np.float64)
    error = predicted - target
    abs_error = np.abs(error)
    left_joint_abs = np.max(abs_error[:, LEFT_JOINT_SLICE], axis=1)
    right_joint_abs = np.max(abs_error[:, RIGHT_JOINT_SLICE], axis=1)
    left_gripper_abs = abs_error[:, LEFT_GRIPPER_INDEX]
    right_gripper_abs = abs_error[:, RIGHT_GRIPPER_INDEX]
    pred_left_open = predicted[:, LEFT_GRIPPER_INDEX] >= 0.5
    pred_right_open = predicted[:, RIGHT_GRIPPER_INDEX] >= 0.5
    target_left_open = target[:, LEFT_GRIPPER_INDEX] >= 0.5
    target_right_open = target[:, RIGHT_GRIPPER_INDEX] >= 0.5
    return {
        "frames": len(rows),
        "action_mae": float(np.mean(abs_error)),
        "left_joint_max_abs_error": percentiles(left_joint_abs),
        "right_joint_max_abs_error": percentiles(right_joint_abs),
        "left_gripper_abs_error": percentiles(left_gripper_abs),
        "right_gripper_abs_error": percentiles(right_gripper_abs),
        "left_gripper_binary_accuracy_at_0p5": float(np.mean(pred_left_open == target_left_open)),
        "right_gripper_binary_accuracy_at_0p5": float(np.mean(pred_right_open == target_right_open)),
    }


def summarize_chunks(rows: list[dict[str, Any]], horizons: list[int]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for horizon in horizons:
        predicted_parts = []
        target_parts = []
        for row in rows:
            predicted = np.asarray(row["predicted_action_chunk"], dtype=np.float64)
            target = np.asarray(row["target_action_chunk"], dtype=np.float64)
            length = min(horizon, len(predicted), len(target))
            if length:
                predicted_parts.append(predicted[:length])
                target_parts.append(target[:length])
        if not predicted_parts:
            continue
        predicted = np.concatenate(predicted_parts, axis=0)
        target = np.concatenate(target_parts, axis=0)
        error = np.abs(predicted - target)
        left_joint_abs = np.max(error[:, LEFT_JOINT_SLICE], axis=1)
        right_joint_abs = np.max(error[:, RIGHT_JOINT_SLICE], axis=1)
        result[str(horizon)] = {
            "valid_actions": int(len(predicted)),
            "action_mae": float(np.mean(error)),
            "left_joint_max_abs_error": percentiles(left_joint_abs),
            "right_joint_max_abs_error": percentiles(right_joint_abs),
        }
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="pretrained_model checkpoint directory")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--repo-id", default=DEFAULT_DATASET_REPO_ID)
    parser.add_argument("--episodes", type=int, nargs="*", default=[0])
    parser.add_argument("--indices-file", default="")
    parser.add_argument("--stride", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument(
        "--tokenizer-path",
        default="",
        help="Optional local PaliGemma tokenizer directory; avoids a Hub lookup during offline checks.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--chunk-eval-steps",
        type=int,
        nargs="*",
        default=[],
        help="evaluate and save action chunk prefixes, for example: 1 5 50",
    )
    parser.add_argument("--output-dir", default="")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    root = Path(args.dataset_root).expanduser().resolve()
    tokenizer_path = Path(args.tokenizer_path).expanduser().resolve() if args.tokenizer_path else None
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"checkpoint config.json not found: {checkpoint}")
    if not (root / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"dataset meta/info.json not found: {root}")
    if args.stride < 1:
        raise ValueError("--stride must be >= 1")
    if tokenizer_path is not None and not (tokenizer_path / "tokenizer_config.json").is_file():
        raise FileNotFoundError(f"local tokenizer_config.json not found: {tokenizer_path}")

    cfg = load_checkpoint_config(checkpoint)
    cfg.pretrained_path = str(checkpoint)
    chunk_horizons = sorted(set(int(value) for value in args.chunk_eval_steps))
    invalid_horizons = [value for value in chunk_horizons if value < 1 or value > cfg.chunk_size]
    if invalid_horizons:
        raise ValueError(f"chunk eval steps must be in 1..{cfg.chunk_size}: {invalid_horizons}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = LeRobotDataset(args.repo_id, root=root)
    features = dataset.meta.features
    state_shape = tuple(features["observation.state"]["shape"])
    action_shape = tuple(features["action"]["shape"])
    if state_shape != (16,) or action_shape != (16,):
        raise RuntimeError(
            f"Unsupported dataset contract: observation.state={state_shape}, action={action_shape}; "
            "expected (16,), (16,)"
        )
    image_keys = image_feature_keys(features)
    if not image_keys:
        raise RuntimeError("dataset has no observation.images.* features")
    indices_path = Path(args.indices_file).expanduser().resolve() if args.indices_file else None
    if indices_path is not None:
        if not indices_path.is_file():
            raise FileNotFoundError(f"indices file not found: {indices_path}")
        indices = selected_indices_from_file(dataset, indices_path, args.max_frames)
    else:
        invalid = [
            episode for episode in args.episodes if episode < 0 or episode >= dataset.meta.total_episodes
        ]
        if invalid:
            raise ValueError(f"episode index out of range: {invalid}")
        indices = selected_indices(dataset, sorted(set(args.episodes)), args.stride, args.max_frames)
    if not indices:
        raise RuntimeError("no frames selected")
    selected_episodes = sorted({episode for episode, _, _ in indices})
    action_data: np.ndarray | None = None
    if chunk_horizons:
        action_table = pads.dataset(root / "data", format="parquet").to_table(columns=["index", "action"])
        action_indices = np.asarray(action_table["index"], dtype=np.int64)
        if not np.array_equal(action_indices, np.arange(len(action_indices))):
            raise RuntimeError("Dataset index is not identical to parquet row position")
        action_data = np.asarray(action_table["action"].to_pylist(), dtype=np.float32)

    print(f"checkpoint={checkpoint}")
    print(f"dataset={root}")
    print(f"device={device}")
    print(f"image_keys={image_keys}")
    print(f"selected_frames={len(indices)} episodes={selected_episodes}")

    policy = make_policy(cfg, ds_meta=dataset.meta)
    preprocessor_overrides = {"device_processor": {"device": str(device)}}
    if tokenizer_path is not None:
        preprocessor_overrides["tokenizer_processor"] = {"tokenizer_name": str(tokenizer_path)}
    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        pretrained_path=str(checkpoint),
        dataset_stats=dataset.meta.stats,
        preprocessor_overrides=preprocessor_overrides,
    )
    policy = policy.to(device)
    policy.eval()

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with torch.inference_mode():
        current_episode = None
        for number, (episode, frame, dataset_index) in enumerate(indices, 1):
            if episode != current_episode:
                policy.reset()
                current_episode = episode
            item = dataset[dataset_index]
            processed = preprocessor(observation(item, image_keys, device, args.task))
            generator = torch.Generator(device=device).manual_seed(args.seed + dataset_index)
            noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=generator, device=device)
            inference_started = time.perf_counter()
            chunk = postprocessor(policy.predict_action_chunk(processed, noise=noise))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            predicted = chunk[0, 0].detach().cpu().numpy().astype(np.float32)
            target = item["action"].detach().cpu().numpy().astype(np.float32)
            if predicted.shape != (16,) or target.shape != (16,):
                raise RuntimeError(f"action shape mismatch: predicted={predicted.shape}, target={target.shape}")
            row = {
                    "episode": int(episode),
                    "frame": int(frame),
                    "dataset_index": int(dataset_index),
                    "inference_ms": (time.perf_counter() - inference_started) * 1000.0,
                    "predicted_action": predicted.tolist(),
                    "target_action": target.tolist(),
                    "error": (predicted - target).tolist(),
                }
            if chunk_horizons:
                assert action_data is not None
                episode_meta = episode_row(dataset.meta, episode)
                episode_stop = int(episode_meta["dataset_to_index"])
                length = min(max(chunk_horizons), episode_stop - dataset_index, int(chunk.shape[1]))
                predicted_chunk = chunk[0, :length].detach().cpu().numpy().astype(np.float32)
                target_chunk = action_data[dataset_index : dataset_index + length]
                if predicted_chunk.shape != target_chunk.shape:
                    raise RuntimeError(
                        f"chunk shape mismatch: predicted={predicted_chunk.shape}, target={target_chunk.shape}"
                    )
                row["observation_state"] = item["observation.state"].detach().cpu().numpy().tolist()
                row["predicted_action_chunk"] = predicted_chunk.tolist()
                row["target_action_chunk"] = target_chunk.tolist()
            rows.append(row)
            if number % 10 == 0 or number == len(indices):
                print(f"checked {number}/{len(indices)} frames")

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else DEFAULT_OUTPUT_DIR / time.strftime("%Y%m%d_%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    summary = summarize(rows)
    chunk_summary = summarize_chunks(rows, chunk_horizons) if chunk_horizons else {}
    report = {
        "checkpoint": str(checkpoint),
        "dataset_root": str(root),
        "repo_id": args.repo_id,
        "task": args.task,
        "tokenizer_path": str(tokenizer_path) if tokenizer_path is not None else None,
        "seed": args.seed,
        "episodes": selected_episodes,
        "indices_file": str(indices_path) if indices_path is not None else None,
        "stride": args.stride,
        "max_frames": args.max_frames,
        "chunk_eval_steps": chunk_horizons,
        "image_keys": image_keys,
        "elapsed_sec": time.perf_counter() - started,
        "summary": summary,
        "chunk_summary": chunk_summary,
    }
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (output_dir / "frames.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Report: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
