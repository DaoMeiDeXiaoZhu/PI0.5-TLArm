#!/usr/bin/env python3
"""Offline PI0.5 replay metrics for the TCB710 30 Hz action spaces."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python"
BASE_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = Path(__file__).resolve().parents[3]
LEROBOT_SRC = PIPELINE_ROOT / "code" / "lerobot" / "src"
DEFAULT_RUN_DIR = Path(
    PIPELINE_ROOT
    / "outputs"
    / "lerobot"
    / "pi05_tcb710_joint_target_state8_obs1_30hz_r16_bs1_lr2.5e-5_100k"
)
DEFAULT_DATASET_ROOT = (
    PIPELINE_ROOT / "data" / "lerobot_v3" / "single_arm_joint_target_state8_smooth_gripper"
)
DEFAULT_DATASET_REPO_ID = "local/tcb710_hdf5_joint_target_dual_d435_30hz_state8_smooth_gripper"
EEF_ACTION_NAMES = [
    "delta_x_mm_base",
    "delta_y_mm_base",
    "delta_z_mm_base",
    "delta_rx_rad_base",
    "delta_ry_rad_base",
    "delta_rz_rad_base",
    "gripper_command",
]
JOINT_TARGET_ACTION_NAMES = [
    "target_joint_1_rad",
    "target_joint_2_rad",
    "target_joint_3_rad",
    "target_joint_4_rad",
    "target_joint_5_rad",
    "target_joint_6_rad",
    "target_joint_7_rad",
    "target_gripper_opening",
]


def ensure_runtime() -> None:
    if os.path.realpath(sys.executable) == os.path.realpath(COMBINED_PYTHON):
        return
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    os.execvpe(COMBINED_PYTHON, [COMBINED_PYTHON, *sys.argv], env)


ensure_runtime()
for path in (BASE_DIR, LEROBOT_SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from lerobot.configs import PreTrainedConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import make_policy, make_pre_post_processors  # noqa: E402

from tcb710_eef_pipeline_common import FPS  # noqa: E402


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    result.add_argument("--checkpoint", default="100000")
    result.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    result.add_argument("--repo-id", default=DEFAULT_DATASET_REPO_ID)
    result.add_argument("--episodes", nargs="+", type=int, required=True)
    result.add_argument("--stride", type=int, default=2)
    result.add_argument("--max-frames", type=int, default=0)
    result.add_argument("--seed", type=int, default=1000)
    result.add_argument("--task", default="")
    result.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    result.add_argument("--output-dir", default="")
    result.add_argument("--require-held-out", action="store_true")
    result.add_argument("--progress-every", type=int, default=25)
    return result


def episode_row(meta: Any, episode: int) -> dict[str, Any]:
    episodes = meta.episodes
    if hasattr(episodes, "select"):
        return dict(episodes.select([episode])[0])
    if hasattr(episodes, "iloc"):
        return dict(episodes.iloc[episode])
    return dict(episodes[episode])


def selected_indices(dataset: LeRobotDataset, episodes: list[int], stride: int, maximum: int) -> list[tuple[int, int, int]]:
    selected = []
    for episode in episodes:
        row = episode_row(dataset.meta, episode)
        start, end = int(row["dataset_from_index"]), int(row["dataset_to_index"])
        for dataset_index in range(start, end, stride):
            selected.append((episode, dataset_index - start, dataset_index))
            if maximum and len(selected) >= maximum:
                return selected
    return selected


def observation(item: dict[str, Any], device: torch.device, task: str) -> dict[str, Any]:
    result = {
        "observation.state": item["observation.state"].unsqueeze(0).to(device),
        "observation.images.top": item["observation.images.top"].unsqueeze(0).to(device),
        "observation.images.wrist": item["observation.images.wrist"].unsqueeze(0).to(device),
        "task": [task or str(item["task"])],
        "robot_type": "tcb710",
    }
    for key in ("observation.images.top_is_pad", "observation.images.wrist_is_pad"):
        if key in item:
            result[key] = item[key].unsqueeze(0).to(device)
    return result


def first_sustained_close(rows: list[dict[str, Any]], key: str, length: int = 3) -> int | None:
    values = [bool(row[key]) for row in rows]
    for index in range(max(0, len(values) - length + 1)):
        if all(values[index : index + length]):
            return int(rows[index]["frame_index"])
    return None


def first_sustained_open_after(
    rows: list[dict[str, Any]], key: str, after_frame: int | None, length: int = 3
) -> int | None:
    if after_frame is None:
        return None
    eligible = [row for row in rows if int(row["frame_index"]) > after_frame]
    values = [not bool(row[key]) for row in eligible]
    for index in range(max(0, len(values) - length + 1)):
        if all(values[index : index + length]):
            return int(eligible[index]["frame_index"])
    return None


def metrics(
    rows: list[dict[str, Any]],
    action_names: list[str],
    gripper_index: int,
    action_contract: str,
) -> dict[str, Any]:
    predicted = np.asarray([row["predicted_action"] for row in rows], dtype=np.float64)
    target = np.asarray([row["recorded_action"] for row in rows], dtype=np.float64)
    error = predicted - target
    abs_error = np.abs(error)
    pred_closed = predicted[:, gripper_index] < 0.5
    target_closed = target[:, gripper_index] < 0.5

    def direction(active: np.ndarray, part: slice) -> float | None:
        predicted_part = predicted[:, part]
        target_part = target[:, part]
        return float(np.mean(np.sign(predicted_part[active]) == np.sign(target_part[active]))) if active.any() else None

    per_dimension = {}
    for index, name in enumerate(action_names):
        per_dimension[name] = {
            "mae": float(abs_error[:, index].mean()),
            "bias": float(error[:, index].mean()),
            "p95_abs_error": float(np.percentile(abs_error[:, index], 95)),
            "predicted_p95_abs": float(np.percentile(np.abs(predicted[:, index]), 95)),
            "recorded_p95_abs": float(np.percentile(np.abs(target[:, index]), 95)),
            "max_abs_error": float(abs_error[:, index].max()),
        }
    first_pred = first_sustained_close(rows, "predicted_gripper_closed")
    first_target = first_sustained_close(rows, "recorded_gripper_closed")
    release_pred = first_sustained_open_after(rows, "predicted_gripper_closed", first_pred)
    release_target = first_sustained_open_after(rows, "recorded_gripper_closed", first_target)
    target_transport = np.asarray(
        [
            first_target is not None
            and release_target is not None
            and first_target <= int(row["frame_index"]) < release_target
            for row in rows
        ],
        dtype=bool,
    )
    target_post_release = np.asarray(
        [
            release_target is not None and int(row["frame_index"]) >= release_target
            for row in rows
        ],
        dtype=bool,
    )
    common = {
        "frames": len(rows),
        "action_contract": action_contract,
        "gripper_binary_accuracy": float(np.mean(pred_closed == target_closed)),
        "false_close_count": int(np.sum(pred_closed & ~target_closed)),
        "miss_close_count": int(np.sum(~pred_closed & target_closed)),
        "predicted_first_sustained_close_frame": first_pred,
        "recorded_first_sustained_close_frame": first_target,
        "first_sustained_close_error": (
            first_pred - first_target if first_pred is not None and first_target is not None else None
        ),
        "predicted_first_sustained_release_frame": release_pred,
        "recorded_first_sustained_release_frame": release_target,
        "first_sustained_release_error": (
            release_pred - release_target
            if release_pred is not None and release_target is not None
            else None
        ),
        "predicted_gripper_cycle_complete": first_pred is not None and release_pred is not None,
        "recorded_gripper_cycle_complete": first_target is not None and release_target is not None,
        "transport_closed_accuracy": (
            float(np.mean(pred_closed[target_transport])) if target_transport.any() else None
        ),
        "post_release_open_accuracy": (
            float(np.mean(~pred_closed[target_post_release]))
            if target_post_release.any()
            else None
        ),
        "per_dimension": per_dimension,
    }
    if action_contract == "eef_delta_state10_action7":
        translation_active = np.abs(target[:, :3]) > 0.1
        rotation_active = np.abs(target[:, 3:6]) > 0.001
        common.update(
            {
                "translation_mae_mm": float(abs_error[:, :3].mean()),
                "translation_p95_abs_error_mm": float(np.percentile(abs_error[:, :3], 95)),
                "rotation_mae_rad": float(abs_error[:, 3:6].mean()),
                "rotation_p95_abs_error_rad": float(np.percentile(abs_error[:, 3:6], 95)),
                "translation_direction_accuracy": direction(translation_active, slice(0, 3)),
                "rotation_direction_accuracy": direction(rotation_active, slice(3, 6)),
            }
        )
    else:
        joint_abs_error = abs_error[:, :7]
        common.update(
            {
                "joint_target_mae_rad": float(joint_abs_error.mean()),
                "joint_target_p95_abs_error_rad": float(np.percentile(joint_abs_error, 95)),
                "joint_target_mae_deg": float(np.degrees(joint_abs_error).mean()),
                "joint_target_p95_abs_error_deg": float(
                    np.percentile(np.degrees(joint_abs_error), 95)
                ),
            }
        )
    return common


def gripper_cycle_summary(per_episode: dict[str, dict[str, Any]]) -> dict[str, Any]:
    values = list(per_episode.values())
    close_errors = [
        item["first_sustained_close_error"]
        for item in values
        if item["first_sustained_close_error"] is not None
    ]
    release_errors = [
        item["first_sustained_release_error"]
        for item in values
        if item["first_sustained_release_error"] is not None
    ]
    transport_scores = [
        item["transport_closed_accuracy"]
        for item in values
        if item["transport_closed_accuracy"] is not None
    ]
    release_scores = [
        item["post_release_open_accuracy"]
        for item in values
        if item["post_release_open_accuracy"] is not None
    ]
    return {
        "episodes": len(values),
        "predicted_cycle_complete_count": sum(
            bool(item["predicted_gripper_cycle_complete"]) for item in values
        ),
        "recorded_cycle_complete_count": sum(
            bool(item["recorded_gripper_cycle_complete"]) for item in values
        ),
        "close_error_median_frames": (
            float(np.median(close_errors)) if close_errors else None
        ),
        "release_error_median_frames": (
            float(np.median(release_errors)) if release_errors else None
        ),
        "mean_transport_closed_accuracy": (
            float(np.mean(transport_scores)) if transport_scores else None
        ),
        "mean_post_release_open_accuracy": (
            float(np.mean(release_scores)) if release_scores else None
        ),
    }


def main() -> int:
    args = parser().parse_args()
    if args.stride <= 0 or args.max_frames < 0:
        raise RuntimeError("stride must be positive and max-frames non-negative")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    root = Path(args.dataset_root).expanduser().resolve()
    checkpoint = Path(args.run_dir).expanduser().resolve() / "checkpoints" / args.checkpoint / "pretrained_model"
    train_config_path = checkpoint / "train_config.json"
    if not train_config_path.is_file():
        raise FileNotFoundError(f"Checkpoint config missing: {train_config_path}")
    train_config = json.loads(train_config_path.read_text(encoding="utf-8"))
    trained_dataset = train_config.get("dataset") or {}
    if trained_dataset.get("repo_id") != args.repo_id or Path(trained_dataset.get("root", "")).resolve() != root:
        raise RuntimeError("Checkpoint and replay dataset identities do not match")
    training_episodes = trained_dataset.get("episodes")
    overlap = sorted(set(args.episodes) & set(training_episodes or [])) if training_episodes is not None else args.episodes
    if overlap:
        message = f"Requested episodes were used for training: {overlap}"
        if args.require_held_out:
            raise RuntimeError(message)
        print(f"Warning: {message}")

    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    cfg.device = str(device)
    observation_offsets = cfg.observation_delta_indices
    delta_timestamps = None
    if observation_offsets is not None:
        features = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))["features"]
        delta_timestamps = {
            key: [offset / FPS for offset in observation_offsets]
            for key in features
            if key.startswith("observation.")
        }
    dataset = LeRobotDataset(args.repo_id, root=root, delta_timestamps=delta_timestamps)
    features = dataset.meta.features
    state_shape = tuple(features["observation.state"]["shape"])
    action_shape = tuple(features["action"]["shape"])
    if state_shape == (8,) and action_shape == (8,):
        action_contract = "joint_target_state8_action8"
        action_names = list(features["action"].get("names") or JOINT_TARGET_ACTION_NAMES)
        action_dim = 8
        gripper_index = 7
    elif state_shape == (10,) and action_shape == (7,):
        action_contract = "eef_delta_state10_action7"
        action_names = list(features["action"].get("names") or EEF_ACTION_NAMES)
        action_dim = 7
        gripper_index = 6
    else:
        raise RuntimeError(
            f"Unsupported replay dataset contract: observation.state={state_shape}, action={action_shape}"
        )
    print(f"Dataset contract: {action_contract}")
    invalid = [episode for episode in args.episodes if episode < 0 or episode >= dataset.meta.total_episodes]
    if invalid:
        raise RuntimeError(f"Episode indices out of range: {invalid}")
    indices = selected_indices(dataset, sorted(set(args.episodes)), args.stride, args.max_frames)
    if getattr(cfg, "use_peft", False):
        cfg.pretrained_path = str(checkpoint)
    policy = make_policy(cfg, ds_meta=dataset.meta)
    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        pretrained_path=str(checkpoint),
        dataset_stats=dataset.meta.stats,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    rows = []
    started = time.perf_counter()
    with torch.inference_mode():
        current_episode = None
        for number, (episode, frame, dataset_index) in enumerate(indices, 1):
            if episode != current_episode:
                policy.reset()
                current_episode = episode
            item = dataset[dataset_index]
            processed = preprocessor(observation(item, device, args.task))
            generator = torch.Generator(device=device).manual_seed(args.seed + dataset_index)
            noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=generator, device=device)
            inference_started = time.perf_counter()
            chunk = postprocessor(policy.predict_action_chunk(processed, noise=noise))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            predicted = chunk[0, 0].detach().cpu().numpy().astype(np.float32)
            target = item["action"].detach().cpu().numpy().astype(np.float32)
            if predicted.shape != (action_dim,) or target.shape != (action_dim,):
                raise RuntimeError(
                    f"Action shape mismatch for {action_contract}: "
                    f"predicted={predicted.shape}, target={target.shape}"
                )
            row = {
                "episode_index": episode,
                "frame_index": frame,
                "dataset_index": dataset_index,
                "inference_sec": time.perf_counter() - inference_started,
                "predicted_action": predicted.tolist(),
                "recorded_action": target.tolist(),
                "error": (predicted - target).tolist(),
                "predicted_gripper_closed": bool(predicted[gripper_index] < 0.5),
                "recorded_gripper_closed": bool(target[gripper_index] < 0.5),
            }
            rows.append(row)
            if args.progress_every and (number == 1 or number % args.progress_every == 0):
                print(f"{number}/{len(indices)} ep={episode} frame={frame}")

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else BASE_DIR / "offline_replay_reports" / action_contract / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "frames.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    per_episode = {
        str(episode): metrics(
            [row for row in rows if row["episode_index"] == episode],
            action_names,
            gripper_index,
            action_contract,
        )
        for episode in sorted(set(args.episodes))
    }
    report = {
        "checkpoint": str(checkpoint),
        "dataset_root": str(root),
        "repo_id": args.repo_id,
        "action_contract": action_contract,
        "gripper_action_index": gripper_index,
        "episodes": sorted(set(args.episodes)),
        "training_episode_overlap": overlap,
        "stride": args.stride,
        "seed": args.seed,
        "elapsed_sec": time.perf_counter() - started,
        "mean_inference_sec": float(np.mean([row["inference_sec"] for row in rows])),
        "overall": metrics(rows, action_names, gripper_index, action_contract),
        "per_episode": per_episode,
        "gripper_cycle_summary": gripper_cycle_summary(per_episode),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["overall"], indent=2, ensure_ascii=False))
    print(json.dumps(report["gripper_cycle_summary"], indent=2, ensure_ascii=False))
    print(f"Report: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
