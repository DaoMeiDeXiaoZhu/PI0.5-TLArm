#!/usr/bin/env python3
"""Pi0.5 process: policy inference only, no hardware imports."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import zmq

from tcb705_dual_sdk_infer.common import (
    decode_array,
    encode_array,
    load_checkpoint_config_compat,
    load_config,
    reconstruct_relative_eef_action,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--dataset-root")
    parser.add_argument("--repo-id")
    parser.add_argument("--tokenizer-path")
    parser.add_argument("--ready-file")
    parser.add_argument("--contract", choices=("joint", "eef"), default="joint")
    parser.add_argument(
        "--relative-actions",
        action="store_true",
        help=(
            "Checkpoint predicts action[i] as a per-step SE(3) delta between consecutive "
            "frames (gripper dims stay absolute); compose the chunk in order from the "
            "current state and renormalize quaternions before returning."
        ),
    )
    return parser.parse_args()


def main() -> int:
    started = time.monotonic()
    args = parse_args()
    config = load_config(args.config)
    policy_cfg = config["policy"]
    checkpoint = Path(args.checkpoint or policy_cfg["checkpoint"])
    dataset_root = args.dataset_root or policy_cfg["dataset_root"]
    repo_id = args.repo_id or policy_cfg["repo_id"]
    tokenizer_path = args.tokenizer_path or policy_cfg["tokenizer_path"]
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"checkpoint config missing: {checkpoint / 'config.json'}")

    from lerobot.configs import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    dataset = LeRobotDatasetMetadata(repo_id=repo_id, root=dataset_root)
    metadata_loaded = time.monotonic()
    expected_images = {str(c["feature_key"]) for c in config["cameras"]}
    dataset_images = {key for key in dataset.features if key.startswith("observation.images.")}
    if dataset_images != expected_images:
        raise RuntimeError(f"camera feature mismatch: dataset={sorted(dataset_images)}, config={sorted(expected_images)}")
    state_shape = tuple(dataset.features["observation.state"]["shape"])
    action_shape = tuple(dataset.features["action"]["shape"])
    if state_shape != (16,) or action_shape != (16,):
        raise RuntimeError(f"this bridge requires 16D state/action, got {state_shape}/{action_shape}")

    model_config = load_checkpoint_config_compat(PreTrainedConfig, checkpoint)
    if bool(getattr(model_config, "use_relative_actions", False)):
        raise RuntimeError("relative-action checkpoints are unsupported by this direct-SDK bridge")
    action_names = list(getattr(model_config, "action_feature_names", []) or dataset.features["action"].get("names", []))
    if args.contract == "eef":
        required = {"target_left_x_m", "target_left_qw", "target_right_x_m", "target_right_qw"}
        if not required.issubset(action_names):
            raise RuntimeError(f"EEF bridge requires xyz+quaternion action names, got {action_names}")
    else:
        forbidden = {"target_left_x_m", "target_left_qw", "target_right_x_m", "target_right_qw"}
        if forbidden.intersection(action_names):
            raise RuntimeError(
                "this is an EEF xyz+quaternion checkpoint; launch it with "
                "start_inference_eef_curobo.sh, not the joint-target launcher"
            )
    if args.relative_actions:
        if args.contract != "eef":
            raise RuntimeError("--relative-actions only applies to --contract eef")
        postprocessor_spec = json.loads((checkpoint / "policy_postprocessor.json").read_text(encoding="utf-8"))
        already_absolute = any(
            step.get("registry_name") == "absolute_actions_processor" and step.get("config", {}).get("enabled")
            for step in postprocessor_spec.get("steps", [])
        )
        if already_absolute:
            raise RuntimeError(
                "--relative-actions was requested but this checkpoint's own postprocessor already "
                "reconstructs absolute actions (absolute_actions_processor enabled); manual "
                "reconstruction on top would double-add state."
            )

    model_config.pretrained_path = str(checkpoint)
    policy = make_policy(model_config, ds_meta=dataset)
    policy_loaded = time.monotonic()
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=checkpoint,
        preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": tokenizer_path}},
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = policy.to(device).eval()
    if device == "cuda":
        torch.cuda.synchronize()
    device_ready = time.monotonic()
    print(
        f"policy ready: contract={args.contract}, checkpoint={checkpoint}, "
        f"device={device}, chunk={model_config.chunk_size}; "
        f"timing metadata={metadata_loaded - started:.1f}s "
        f"weights={policy_loaded - metadata_loaded:.1f}s "
        f"device_transfer={device_ready - policy_loaded:.1f}s total={device_ready - started:.1f}s",
        flush=True,
    )
    if args.ready_file:
        Path(args.ready_file).write_text("ready\n", encoding="utf-8")

    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind(policy_cfg["zmq_address"])
    try:
        while True:
            request = pickle.loads(socket.recv())
            try:
                state = decode_array(request["state"]).astype(np.float32, copy=False)
                if state.shape != (16,):
                    raise ValueError(f"expected state (16,), got {state.shape}")
                batch: dict[str, object] = {
                    "task": [request.get("task", policy_cfg["task"])],
                    "observation.state": torch.from_numpy(state).unsqueeze(0).to(device),
                }
                for key in expected_images:
                    image = decode_array(request["images"][key])
                    if image.ndim != 3 or image.shape[2] != 3:
                        raise ValueError(f"bad image {key}: {image.shape}")
                    batch[key] = torch.from_numpy(image).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
                with torch.inference_mode():
                    action = postprocessor(policy.predict_action_chunk(preprocessor(batch)))
                action_np = action[0].detach().cpu().float().numpy()
                if action_np.ndim != 2 or action_np.shape[1] != 16:
                    raise RuntimeError(f"expected [chunk,16], got {action_np.shape}")
                if args.relative_actions:
                    action_np = reconstruct_relative_eef_action(action_np, state)
                socket.send(pickle.dumps({"ok": True, "action": encode_array(action_np)}))
            except Exception as exc:
                print(f"inference failed: {exc}", file=sys.stderr, flush=True)
                socket.send(pickle.dumps({"ok": False, "error": str(exc)}))
    finally:
        socket.close(0)
        context.term()


if __name__ == "__main__":
    raise SystemExit(main())
