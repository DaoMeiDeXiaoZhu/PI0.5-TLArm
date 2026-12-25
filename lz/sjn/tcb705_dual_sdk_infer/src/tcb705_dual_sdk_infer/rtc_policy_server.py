#!/usr/bin/env python3
"""RTC (Real-Time Chunking) policy server with a process-isolated action frontend.

Compared to the synchronous policy_server.py, this server:
1. Runs CUDA inference in the main policy process.
2. Runs the ZMQ REP action frontend in a separate spawned process.
3. Shares a fixed-size action queue between them, so bridge polling continues at
   30 Hz even while Python/CUDA inference holds the policy process's GIL.

Architecture follows umi-RTC/umi/policy_server.py, adapted for TCB705 config
conventions (JSON config, encode_array/decode_array protocol, joint/eef contracts).

Dependencies: lerobot environment + pyzmq.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import queue as std_queue
import signal
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import zmq

# LeRobot
from lerobot.configs import PreTrainedConfig, RTCAttentionSchedule
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies import make_policy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.rtc import LatencyTracker, reanchor_relative_rtc_prefix
from lerobot.processor import NormalizerProcessorStep, RelativeActionsProcessorStep
from lerobot.policies.rtc.configuration_rtc import RTCConfig

from tcb705_dual_sdk_infer.common import (
    decode_array,
    encode_array,
    load_checkpoint_config_compat,
    load_config,
    reconstruct_relative_eef_action,
)
from tcb705_dual_sdk_infer.trajectory_smoothing import blend_action_chunks


_PROMPT_SUFFIX = ";\nAction: "


class _AdvantagePromptStep:
    """Wraps the pi0.5 prompt step so its output becomes
    'Task: ..., State: ..., Advantage: <label>;\\nAction: ' (lerobot.policies.pi05_full.processor_pi05, production_format)."""

    def __init__(self, inner: Any, label: str) -> None:
        self.inner = inner
        self.tag = f", Advantage: {label}"

    def __call__(self, transition):
        from lerobot.types import TransitionKey

        out = self.inner(transition)
        data = out[TransitionKey.COMPLEMENTARY_DATA]
        key = self.inner.task_key
        tagged = []
        for prompt in data[key]:
            if not prompt.endswith(_PROMPT_SUFFIX):
                raise ValueError(f"unexpected pi0.5 prompt format, cannot add advantage tag: {prompt!r}")
            tagged.append(prompt[: -len(_PROMPT_SUFFIX)] + self.tag + _PROMPT_SUFFIX)
        data[key] = tagged
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def _install_prompt_advantage(preprocessor: Any, label: str) -> None:
    from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep

    hits = [i for i, s in enumerate(preprocessor.steps) if isinstance(s, Pi05PrepareStateTokenizerProcessorStep)]
    if len(hits) != 1:
        raise RuntimeError(f"expected exactly one pi0.5 prompt step, found {len(hits)}")
    preprocessor.steps[hits[0]] = _AdvantagePromptStep(preprocessor.steps[hits[0]], label)
    print(f"actor prompt advantage tag enabled: ', Advantage: {label}'", flush=True)


# ── version-agnostic numpy codec ──────────────────────────────────────────────
def _enc(a: np.ndarray) -> dict[str, Any]:
    """Mirror of common.encode_array for internal use (avoids duplicate deps)."""
    a = np.ascontiguousarray(a)
    return {"bytes": a.tobytes(), "dtype": str(a.dtype), "shape": list(a.shape)}


def _dec(t: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(t["bytes"], dtype=np.dtype(t["dtype"])).reshape(t["shape"]).copy()


def _normalize_prev_actions_length(
    prev_actions: torch.Tensor, target_steps: int
) -> torch.Tensor:
    """Pad or truncate RTC prefix (leftover) to a fixed number of steps."""
    if prev_actions.ndim != 2:
        raise ValueError(f"Expected 2D [T, A] tensor, got shape={tuple(prev_actions.shape)}")
    steps, action_dim = prev_actions.shape
    if steps == target_steps:
        return prev_actions
    if steps > target_steps:
        return prev_actions[:target_steps]
    padded = torch.zeros(
        (target_steps, action_dim), dtype=prev_actions.dtype, device=prev_actions.device
    )
    padded[:steps] = prev_actions
    return padded


def _latency_to_action_steps(latency_sec: float, fps: float) -> int:
    """Convert inference wall time to 30 Hz action periods for diagnostics."""
    if fps <= 0.0:
        raise ValueError(f"fps must be positive, got {fps}")
    return max(0, int(np.ceil(max(0.0, float(latency_sec)) * float(fps))))


def _resolve_merge_delay(
    *,
    queue_size_before: int,
    consumed_during_inference: int,
    estimated_latency_steps: int,
    chunk_steps: int,
) -> tuple[int, str]:
    """Align queue replacement to actions actually removed by this adapter.

    Wall latency is only an estimate of execution progress. The independent ZMQ
    frontend counts actions actually handed to the bridge, and that monotonic
    count is the authoritative execution clock for replacement alignment.
    """
    if chunk_steps <= 0:
        raise ValueError("chunk_steps must be positive")
    if queue_size_before <= 0:
        return 0, "initial_queue"
    # Keep the latency estimate in diagnostics, but never let it advance the
    # executable queue farther than the adapter actually consumed.
    _ = estimated_latency_steps
    return (
        min(max(0, int(consumed_during_inference)), int(chunk_steps)),
        "actual_queue_consumption",
    )


def _effective_queue_threshold(
    *,
    configured_threshold: int,
    chunk_size: int,
    execution_horizon: int,
    expected_delay_steps: int,
) -> int:
    """Trigger inference early enough to replace before RTC guidance ends."""
    if chunk_size <= 0 or execution_horizon <= 0:
        raise ValueError("chunk_size and execution_horizon must be positive")
    # One extra action of margin prevents equality at the first unconstrained
    # index when poll and merge become runnable at the same instant.
    minimum = chunk_size - execution_horizon + max(0, expected_delay_steps) + 1
    return min(chunk_size - 1, max(0, int(configured_threshold), minimum))


class SharedActionQueue:
    """Small fixed-capacity RTC queue shared with the ZMQ frontend process.

    Queue replacement and bridge pops use one process-safe lock.  The total-pop
    counter is monotonic across replacements, which makes the number of actions
    physically handed to the bridge during inference authoritative and race-free.
    """

    def __init__(
        self,
        capacity: int,
        action_dim: int,
        *,
        context: mp.context.BaseContext | None = None,
    ) -> None:
        if capacity <= 0 or action_dim <= 0:
            raise ValueError("capacity and action_dim must be positive")
        ctx = context or mp.get_context("spawn")
        self.capacity = int(capacity)
        self.action_dim = int(action_dim)
        cells = self.capacity * self.action_dim
        # Two buffers let inference prepare a replacement without holding the
        # action-pop lock.  At 30 Hz the frontend must never wait behind numpy
        # copies (or a descheduled CUDA process) while the 100 Hz SDK queue is
        # draining.
        self._original = [ctx.RawArray("f", cells), ctx.RawArray("f", cells)]
        self._processed = [ctx.RawArray("f", cells), ctx.RawArray("f", cells)]
        self._active_buffer = ctx.Value("i", 0, lock=False)
        self._length = ctx.Value("i", 0, lock=False)
        self._index = ctx.Value("i", 0, lock=False)
        self._total_pops = ctx.Value("q", 0, lock=False)
        self._generation = ctx.Value("q", 0, lock=False)
        self._lock = ctx.Lock()

    def _view(self, storage: Any) -> np.ndarray:
        return np.frombuffer(storage, dtype=np.float32).reshape(
            self.capacity, self.action_dim
        )

    def qsize(self) -> int:
        with self._lock:
            return max(0, int(self._length.value) - int(self._index.value))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            length = int(self._length.value)
            index = int(self._index.value)
            active = int(self._active_buffer.value)
            original_left_over = None
            processed_left_over = None
            if length > index:
                original_left_over = self._view(self._original[active])[index:length].copy()
                processed_left_over = self._view(self._processed[active])[index:length].copy()
            return {
                "queue_size": max(0, length - index),
                "queue_action_index": index,
                "total_pops": int(self._total_pops.value),
                "generation": int(self._generation.value),
                "original_left_over": original_left_over,
                "processed_left_over": processed_left_over,
            }

    def get_with_qsize(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            length = int(self._length.value)
            index = int(self._index.value)
            if index >= length:
                return None, 0
            active = int(self._active_buffer.value)
            action = self._view(self._processed[active])[index].copy()
            index += 1
            self._index.value = index
            self._total_pops.value = int(self._total_pops.value) + 1
            return action.astype(np.float64), length - index

    def clear(self) -> dict[str, int]:
        """Invalidate queued actions and any inference started before this reset."""
        with self._lock:
            drained = max(0, int(self._length.value) - int(self._index.value))
            self._length.value = 0
            self._index.value = 0
            self._generation.value = int(self._generation.value) + 1
            return {"drained": drained, "generation": int(self._generation.value)}

    def merge(
        self,
        original_actions: np.ndarray,
        processed_actions: np.ndarray,
        *,
        total_pops_before_inference: int,
        queue_size_before_inference: int,
        estimated_latency_steps: int,
        blend_steps: int,
        eef_contract: bool,
        expected_generation: int | None = None,
    ) -> dict[str, Any]:
        original = np.asarray(original_actions, dtype=np.float32).copy()
        processed = np.asarray(processed_actions, dtype=np.float32).copy()
        if original.ndim != 2 or processed.shape != original.shape:
            raise ValueError(
                f"expected matching [T,A] chunks, got {original.shape}/{processed.shape}"
            )
        if original.shape[0] > self.capacity or original.shape[1] != self.action_dim:
            raise ValueError(
                f"chunk {original.shape} exceeds shared queue "
                f"({self.capacity}, {self.action_dim})"
            )

        # Official RTC uses no executable-space blend. Prepare its entire next
        # chunk in the inactive buffer before taking the shared lock; commit is
        # then only a few scalar assignments. Keeping ``index=delay`` avoids an
        # in-lock array shift while preserving the same executable sequence.
        if blend_steps <= 0:
            inactive = 1 - int(self._active_buffer.value)
            self._view(self._original[inactive])[: len(original)] = original
            self._view(self._processed[inactive])[: len(processed)] = processed
            with self._lock:
                if (
                    expected_generation is not None
                    and int(self._generation.value) != int(expected_generation)
                ):
                    return {
                        "discarded_by_reset": True,
                        "generation": int(self._generation.value),
                    }
                old_index = int(self._index.value)
                consumed = (
                    max(0, int(self._total_pops.value) - int(total_pops_before_inference))
                    if queue_size_before_inference > 0
                    else 0
                )
                delay, delay_source = _resolve_merge_delay(
                    queue_size_before=queue_size_before_inference,
                    consumed_during_inference=consumed,
                    estimated_latency_steps=estimated_latency_steps,
                    chunk_steps=len(processed),
                )
                self._active_buffer.value = inactive
                self._length.value = len(processed)
                self._index.value = delay
                self._generation.value = int(self._generation.value) + 1
                generation = int(self._generation.value)
            return {
                "consumed_during_inference": consumed,
                "merge_delay": delay,
                "merge_delay_source": delay_source,
                "queue_action_index_after_inference": old_index,
                "queue_size_after_merge": len(processed) - delay,
                "generation": generation,
                "blended_steps": 0,
                "original_actions_after_blend": original,
                "processed_actions_after_blend": processed,
            }

        with self._lock:
            if (
                expected_generation is not None
                and int(self._generation.value) != int(expected_generation)
            ):
                return {
                    "discarded_by_reset": True,
                    "generation": int(self._generation.value),
                }
            old_length = int(self._length.value)
            old_index = int(self._index.value)
            active = int(self._active_buffer.value)
            inactive = 1 - active
            consumed = (
                max(0, int(self._total_pops.value) - int(total_pops_before_inference))
                if queue_size_before_inference > 0
                else 0
            )
            delay, delay_source = _resolve_merge_delay(
                queue_size_before=queue_size_before_inference,
                consumed_during_inference=consumed,
                estimated_latency_steps=estimated_latency_steps,
                chunk_steps=len(processed),
            )

            blended = 0
            if blend_steps > 0 and old_length > old_index and delay < len(processed):
                old_processed = self._view(self._processed[active])[old_index:old_length].copy()
                old_original = self._view(self._original[active])[old_index:old_length].copy()
                processed[delay:] = blend_action_chunks(
                    old_processed,
                    processed[delay:],
                    blend_steps,
                    eef_contract=eef_contract,
                    smooth_weights=True,
                )
                original[delay:] = blend_action_chunks(
                    old_original,
                    original[delay:],
                    blend_steps,
                    eef_contract=False,
                    smooth_weights=True,
                )
                blended = min(
                    int(blend_steps), len(old_processed), len(processed) - delay
                )

            queued_original = original[delay:]
            queued_processed = processed[delay:]
            new_length = len(queued_processed)
            self._view(self._original[inactive])[:new_length] = queued_original
            self._view(self._processed[inactive])[:new_length] = queued_processed
            self._active_buffer.value = inactive
            self._length.value = new_length
            self._index.value = 0
            self._generation.value = int(self._generation.value) + 1
            return {
                "consumed_during_inference": consumed,
                "merge_delay": delay,
                "merge_delay_source": delay_source,
                "queue_action_index_after_inference": old_index,
                "queue_size_after_merge": new_length,
                "generation": int(self._generation.value),
                "blended_steps": blended,
                "original_actions_after_blend": original,
                "processed_actions_after_blend": processed,
            }


def _serve_action_frontend(
    address: str,
    action_queue: SharedActionQueue,
    observation_queue: Any,
    ready: Any,
    shutdown: Any,
    boundary_event: Any = None,
    awaiting_fresh_obs: Any = None,
) -> None:
    """Serve bridge polls independently from the CUDA inference process."""
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    socket.bind(address)
    poller = zmq.Poller()
    poller.register(socket, zmq.POLLIN)
    ready.set()
    try:
        while not shutdown.is_set():
            if socket not in dict(poller.poll(20)):
                continue
            raw = socket.recv()
            try:
                request = pickle.loads(raw)
                if request.get("_rtc_control") == "reset":
                    if boundary_event is not None:
                        boundary_event.set()  # episode boundary: RL hot reload may apply new weights
                    if awaiting_fresh_obs is not None:
                        # The bridge does not poll while paused/returning home, so the inference process's
                        # cached observation can be many seconds stale (still showing the pre-pause scene).
                        # Block inference until a genuinely NEW observation arrives after this reset -
                        # otherwise the first post-resume chunk would be guided from that stale context
                        # (e.g. still mid-fold) instead of where the robot actually now is.
                        awaiting_fresh_obs.set()
                    report = action_queue.clear()
                    while True:
                        try:
                            observation_queue.get_nowait()
                        except std_queue.Empty:
                            break
                    socket.send(pickle.dumps({"ok": True, **report}))
                    continue
                action, qsize = action_queue.get_with_qsize()
                reply = {
                    "ok": True,
                    "action": None if action is None else encode_array(action),
                    "qsize": qsize,
                }
                socket.send(pickle.dumps(reply))
                # Action delivery is the real-time path. Queue the observation
                # only after replying so multiprocessing.Queue contention cannot
                # add an 80-95 ms pause to the bridge poll at chunk replacement.
                # The inference process drains this unbounded queue to the newest
                # observation after every generation.
                try:
                    observation_queue.put_nowait(raw)
                except Exception as exc:
                    print(f"RTC observation enqueue failed: {exc}", file=sys.stderr, flush=True)
            except Exception as exc:
                socket.send(pickle.dumps({"ok": False, "error": str(exc)}))
    finally:
        socket.close(0)
        context.term()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RTC-enabled policy server")
    parser.add_argument("--config", required=True, help="Path to config JSON (default.json)")
    parser.add_argument("--checkpoint", help="Override policy.checkpoint from config")
    parser.add_argument("--dataset-root", help="Override policy.dataset_root from config")
    parser.add_argument("--repo-id", help="Override policy.repo_id from config")
    parser.add_argument("--tokenizer-path", help="Override policy.tokenizer_path from config")
    parser.add_argument("--ready-file", help="Touch this file when model is loaded")
    parser.add_argument(
        "--contract", choices=("joint", "eef"), default="joint",
        help="Action space contract (joint or eef xyz+quaternion)"
    )
    # ── RTC parameters ────────────────────────────────────────────────────────
    parser.add_argument("--rtc-fps", type=float, default=30.0,
                        help="Control frequency (Hz), must match training data frequency")
    parser.add_argument("--rtc-execution-horizon", type=int, default=16,
                        help="Consistency smoothing window (steps)")
    parser.add_argument("--rtc-max-guidance-weight", type=float, default=10.0,
                        help="Consistency constraint strength for 10-step flow matching")
    parser.add_argument("--rtc-queue-threshold", type=int, default=45,
                        help="Trigger next inference when queue <= this threshold")
    parser.add_argument("--rtc-num-inference-steps", type=int, default=10,
                        help="Flow-matching denoising steps (smaller = faster)")
    parser.add_argument("--rtc-attention-schedule", type=str, default="EXP",
                        choices=("EXP", "LINEAR", "ONES", "ZEROS"),
                        help="Prefix attention weight distribution")
    parser.add_argument("--rtc-disabled", action="store_true",
                        help="Disable RTC guidance (queue still used for async streaming)")
    parser.add_argument(
        "--stream-policy-mode",
        choices=("rtc", "temporal_blend", "naive"),
        default="rtc",
        help=(
            "rtc=model-space RTC prefix guidance; temporal_blend=normal inference "
            "with pose-aware overlap blending; naive=normal inference with latency-compensated replacement"
        ),
    )
    parser.add_argument(
        "--temporal-blend-steps",
        type=int,
        default=12,
        help="number of matching future steps blended in temporal_blend mode",
    )
    parser.add_argument(
        "--rtc-executable-blend-steps",
        type=int,
        default=16,
        help=(
            "pose-aware executable overlap blended after model-space RTC; "
            "0 disables the hybrid blend"
        ),
    )
    parser.add_argument(
        "--official-rtc-semantics",
        action="store_true",
        help=(
            "follow LeRobot rollout/inference/rtc.py delay and queue-replacement "
            "semantics; disables the extra executable-space overlap blend"
        ),
    )
    parser.add_argument(
        "--process-isolated-action-frontend",
        action="store_true",
        help="serve RTC polls in a spawned process so CUDA cannot stall action delivery",
    )
    parser.add_argument(
        "--weights-dir",
        help="RL async mode: directory filled by weight_receiver.py; new actor weights are hot-loaded "
             "between inferences after an episode reset (off when omitted)",
    )
    parser.add_argument(
        "--prompt-advantage", choices=("positive", "negative"),
        help="append ', Advantage: <label>' to the actor prompt, matching the RECAP learner's "
             "production_format prompt (off when omitted: plain production pi0.5 prompt)",
    )
    parser.add_argument(
        "--weights-max-rel-change", type=float, default=0.10,
        help="refuse a hot-reload update if any tensor moves more than this fraction from the production weights",
    )
    parser.add_argument(
        "--diagnostic-log",
        help="JSONL path for every generated raw/denormalized chunk and queue merge",
    )
    parser.add_argument(
        "--relative-actions",
        action="store_true",
        help=(
            "Checkpoint predicts action[i] as a per-step SE(3) delta between consecutive "
            "frames (gripper dims stay absolute). Right after this chunk's own postprocessor "
            "runs -- on the postprocessed 'processed' copy only, never on the raw 'original' "
            "copy the RTC queue keeps for the next chunk's guidance prefix -- this composes "
            "the chunk in order (T_0 = current state, T_{i+1} = T_i @ T_delta(action[i])) "
            "before the result reaches the shared execution queue. Works with "
            "--stream-policy-mode=rtc too: LeRobot's own prefix guidance (denoise_step in "
            "modeling_rtc.py) compares prev_chunk_left_over[k] to the new chunk's own step k "
            "elementwise, both raw model-space per-step deltas describing the same real "
            "time index once inference_delay lines them up -- that comparison is well-defined "
            "for this per-step-delta convention with no reconstruction needed first, and the "
            "queue's 'original' buffer (what guidance actually reads) is captured before this "
            "flag's reconstruction ever runs, so guidance never sees a reconstructed value."
        ),
    )
    parser.add_argument(
        "--lerobot-relative-actions",
        action="store_true",
        help=(
            "Checkpoint was trained with LeRobot's own use_relative_actions (anchor encoding: "
            "action - state at chunk start for every non-excluded dim, gripper absolute). The "
            "checkpoint's own pre/postprocessor then does raw -> relative -> normalize -> model "
            "-> unnormalize -> absolute, so `processed` is already absolute. In rtc mode the "
            "unexecuted tail of the previous chunk is re-expressed relative to the CURRENT state "
            "and normalized (reanchor_relative_rtc_prefix) before it is fed back as guidance. "
            "Mutually exclusive with --relative-actions (the older frame-chain convention)."
        ),
    )
    return parser.parse_args()


class RtcPolicyServer:
    """Asynchronous RTC inference service.

    Background thread continuously generates action chunks using RTC guidance.
    ZMQ main thread caches observations and pops single actions from the queue.
    """

    def __init__(self, args: argparse.Namespace, config: dict[str, Any]) -> None:
        self.args = args
        self.config = config
        self.policy_cfg = config["policy"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        checkpoint = Path(args.checkpoint or self.policy_cfg["checkpoint"])
        dataset_root = args.dataset_root or self.policy_cfg["dataset_root"]
        repo_id = args.repo_id or self.policy_cfg["repo_id"]
        tokenizer_path = args.tokenizer_path or self.policy_cfg["tokenizer_path"]

        if not (checkpoint / "config.json").is_file():
            raise FileNotFoundError(f"checkpoint config missing: {checkpoint / 'config.json'}")

        # Load dataset metadata and validate camera features
        ds_meta = LeRobotDatasetMetadata(repo_id=repo_id, root=dataset_root)
        expected_images = {str(c["feature_key"]) for c in config["cameras"]}
        dataset_images = {
            key for key in ds_meta.features if key.startswith("observation.images.")
        }
        if dataset_images != expected_images:
            raise RuntimeError(
                f"camera feature mismatch: dataset={sorted(dataset_images)}, "
                f"config={sorted(expected_images)}"
            )
        state_shape = tuple(ds_meta.features["observation.state"]["shape"])
        action_shape = tuple(ds_meta.features["action"]["shape"])
        if state_shape != (16,) or action_shape != (16,):
            raise RuntimeError(
                f"this bridge requires 16D state/action, got {state_shape}/{action_shape}"
            )

        # Validate action contract
        action_names = list(
            getattr(ds_meta, "action_feature_names", None)
            or ds_meta.features.get("action", {}).get("names", [])
        )
        if args.contract == "eef":
            required = {
                "target_left_x_m", "target_left_qw",
                "target_right_x_m", "target_right_qw",
            }
            if action_names and not required.issubset(action_names):
                raise RuntimeError(
                    f"EEF bridge requires xyz+quaternion action names, got {action_names}"
                )
        else:
            forbidden = {
                "target_left_x_m", "target_left_qw",
                "target_right_x_m", "target_right_qw",
            }
            if action_names and forbidden.intersection(action_names):
                raise RuntimeError(
                    "this is an EEF xyz+quaternion checkpoint; use --contract eef"
                )

        if args.relative_actions:
            if args.contract != "eef":
                raise RuntimeError("--relative-actions only applies to --contract eef")
            postprocessor_spec = json.loads(
                (checkpoint / "policy_postprocessor.json").read_text(encoding="utf-8")
            )
            already_absolute = any(
                step.get("registry_name") == "absolute_actions_processor"
                and step.get("config", {}).get("enabled")
                for step in postprocessor_spec.get("steps", [])
            )
            if already_absolute:
                raise RuntimeError(
                    "--relative-actions was requested but this checkpoint's own "
                    "postprocessor already reconstructs absolute actions "
                    "(absolute_actions_processor enabled); manual reconstruction on top "
                    "would double-add state."
                )

        # Build model config with RTC
        model_config = load_checkpoint_config_compat(PreTrainedConfig, checkpoint)
        ckpt_uses_lerobot_relative = bool(getattr(model_config, "use_relative_actions", False))
        if ckpt_uses_lerobot_relative and not args.lerobot_relative_actions:
            raise RuntimeError(
                "checkpoint has use_relative_actions=true; pass --lerobot-relative-actions "
                "(LeRobot anchor encoding) to run it"
            )
        if args.lerobot_relative_actions:
            if not ckpt_uses_lerobot_relative:
                raise RuntimeError(
                    "--lerobot-relative-actions given but checkpoint config has "
                    "use_relative_actions=false; refusing (would feed absolute-trained model "
                    "relative state handling)"
                )
            if args.relative_actions:
                raise RuntimeError(
                    "--lerobot-relative-actions and --relative-actions are mutually exclusive"
                )
        checkpoint_action_names = list(
            getattr(model_config, "action_feature_names", None) or []
        )
        if not checkpoint_action_names:
            raise RuntimeError(
                "checkpoint config has no action_feature_names; refusing unsafe EEF inference"
            )
        if checkpoint_action_names and action_names and checkpoint_action_names != action_names:
            raise RuntimeError(
                "checkpoint/dataset action_feature_names mismatch: "
                f"checkpoint={checkpoint_action_names}, dataset={action_names}"
            )
        effective_action_names = checkpoint_action_names
        if args.contract == "eef":
            required = {
                "target_left_x_m", "target_left_qw",
                "target_right_x_m", "target_right_qw",
            }
            if not required.issubset(effective_action_names):
                raise RuntimeError(
                    "EEF bridge requires an EEF checkpoint action contract, got "
                    f"{effective_action_names}"
                )

        model_config.pretrained_path = str(checkpoint)

        # ── RTC config ────────────────────────────────────────────────────────
        if args.rtc_disabled and args.stream_policy_mode == "rtc":
            args.stream_policy_mode = "naive"
        model_rtc_enabled = args.stream_policy_mode == "rtc"
        if args.temporal_blend_steps < 0:
            raise ValueError("--temporal-blend-steps must be non-negative")
        schedule_map = {
            "EXP": RTCAttentionSchedule.EXP,
            "LINEAR": RTCAttentionSchedule.LINEAR,
            "ONES": RTCAttentionSchedule.ONES,
            "ZEROS": RTCAttentionSchedule.ZEROS,
        }
        model_config.rtc_config = RTCConfig(
            enabled=model_rtc_enabled,
            execution_horizon=args.rtc_execution_horizon,
            max_guidance_weight=args.rtc_max_guidance_weight,
            prefix_attention_schedule=schedule_map[args.rtc_attention_schedule],
        )

        self.policy = make_policy(model_config, ds_meta=ds_meta)
        self.policy.init_rtc_processor()

        # Disable gradient checkpointing for RTC autograd performance
        model_config.gradient_checkpointing = False
        if hasattr(self.policy, "model") and hasattr(
            self.policy.model, "gradient_checkpointing_disable"
        ):
            self.policy.model.gradient_checkpointing_disable()
            print("gradient checkpointing disabled for RTC autograd performance", flush=True)

        self.policy.config.num_inference_steps = args.rtc_num_inference_steps

        preprocessor, postprocessor = make_pre_post_processors(
            self.policy.config,
            pretrained_path=checkpoint,
            preprocessor_overrides={
                "tokenizer_processor": {"tokenizer_name": tokenizer_path},
                "device_processor": {"device": self.device},
            },
        )
        if getattr(args, "prompt_advantage", None):
            _install_prompt_advantage(preprocessor, args.prompt_advantage)
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.lerobot_relative_actions = bool(args.lerobot_relative_actions)
        self._relative_step = None
        self._normalizer_step = None
        if self.lerobot_relative_actions:
            self._relative_step = next(
                (s for s in preprocessor.steps if isinstance(s, RelativeActionsProcessorStep)),
                None,
            )
            self._normalizer_step = next(
                (s for s in preprocessor.steps if isinstance(s, NormalizerProcessorStep)),
                None,
            )
            if self._relative_step is None or not self._relative_step.enabled:
                raise RuntimeError("checkpoint preprocessor has no enabled relative_actions_processor")
            abs_steps = [
                s for s in postprocessor.steps
                if type(s).__name__ == "AbsoluteActionsProcessorStep"
            ]
            if not abs_steps or not abs_steps[0].enabled or abs_steps[0].relative_step is not self._relative_step:
                raise RuntimeError(
                    "postprocessor AbsoluteActionsProcessorStep missing/disabled/not linked to the "
                    "preprocessor's RelativeActionsProcessorStep"
                )
            if self._normalizer_step is None:
                raise RuntimeError("checkpoint preprocessor has no normalizer step")
            print(
                "[RTC] LeRobot relative actions: mask="
                f"{self._relative_step._build_mask(len(effective_action_names))}",
                flush=True,
            )
        self.required_image_keys = expected_images

        self.policy = self.policy.to(self.device).eval()

        # The execution queue always replaces stale future actions and skips the
        # inference delay.  Only the ``rtc`` policy mode enables model-space
        # prefix guidance; the other modes remain ordinary Pi0.5 inference.
        self.rtc_config = model_config.rtc_config
        self.latency = LatencyTracker()
        self._recent_real_delays: deque[int] = deque(maxlen=32)
        self.fps = float(args.rtc_fps)
        self.stream_policy_mode = str(args.stream_policy_mode)
        self.relative_actions = bool(args.relative_actions)
        self.rtc_executable_blend_steps = int(
            getattr(args, "rtc_executable_blend_steps", 16)
        )
        if self.rtc_executable_blend_steps < 0:
            raise ValueError("rtc_executable_blend_steps must be non-negative")
        self.official_rtc_semantics = bool(
            getattr(args, "official_rtc_semantics", False)
        )
        self.eef_contract = args.contract == "eef"
        diagnostic_log = getattr(args, "diagnostic_log", None)
        self.diagnostic_log = Path(diagnostic_log).resolve() if diagnostic_log else None
        self.generation_index = 0
        self._mp_context = mp.get_context("spawn")
        chunk_size = int(getattr(model_config, "chunk_size", 50))
        self.chunk_size = chunk_size
        self.queue = SharedActionQueue(
            chunk_size,
            action_shape[0],
            context=self._mp_context,
        )
        self._observation_queue = (
            self._mp_context.Queue()
            if args.process_isolated_action_frontend
            else std_queue.Queue()
        )
        self._frontend_ready = self._mp_context.Event()
        self._shutdown = self._mp_context.Event()
        self._boundary_event = self._mp_context.Event()
        # Set on every RTC reset, cleared the moment a genuinely fresh (post-reset) observation is cached
        # in update_obs(). _rtc_loop refuses to run inference while this is set, so a stale cached obs
        # (e.g. from before an operator pause + ~15s return-home, during which the bridge sends nothing)
        # can never produce a chunk guided from the wrong scene.
        self._awaiting_fresh_obs = self._mp_context.Event()
        self._weight_watcher = None
        if getattr(args, "weights_dir", None):
            from tcb705_dual_sdk_infer.hot_reload import WeightWatcher
            self._weight_watcher = WeightWatcher(
                args.weights_dir, max_rel_change=args.weights_max_rel_change,
                log=lambda m: print(m, flush=True),
            )
            print(f"RL hot reload enabled: watching {args.weights_dir}", flush=True)
        self._frontend_process: mp.Process | None = None
        self._obs: dict[str, Any] | None = None

        print(
            f"RTC policy loaded: contract={args.contract}, checkpoint={checkpoint}, "
            f"device={self.device}, chunk_size={chunk_size}, "
            f"stream_policy_mode={self.stream_policy_mode}, rtc_enabled={model_rtc_enabled}, "
            f"execution_horizon={args.rtc_execution_horizon}, "
            f"max_guidance_weight={args.rtc_max_guidance_weight}, "
            f"executable_blend_steps={self.rtc_executable_blend_steps}, "
            f"official_semantics={self.official_rtc_semantics}, "
            f"fps={self.fps}, queue_threshold={args.rtc_queue_threshold}, "
            f"num_inference_steps={args.rtc_num_inference_steps}, "
            f"attention_schedule={args.rtc_attention_schedule}, "
            f"action_frontend={'spawned_process' if args.process_isolated_action_frontend else 'thread'}",
            flush=True,
        )
        if self.diagnostic_log is not None:
            print(f"RTC chunk diagnostics: {self.diagnostic_log}", flush=True)

    def _estimate_guidance_delay(self) -> tuple[int, str]:
        """Predict the next real queue consumption without retaining cold-start max.

        Actual bridge consumption is the correct clock for ActionQueue alignment.
        Once one live sample exists, use the recent 75th percentile so the prefix
        covers ordinary 3/4-step inference variation.  The latency fallback is
        used only before that and is capped at half the prefix horizon, preventing
        one CUDA warm-up from permanently turning into an 11-step delay.
        """
        if self.official_rtc_semantics:
            latency_max = float(self.latency.max() or 0.0)
            return (
                _latency_to_action_steps(latency_max, self.fps),
                "official_latency_max_ceil",
            )

        horizon = max(0, int(self.args.rtc_execution_horizon))
        if self._recent_real_delays:
            value = int(np.ceil(np.quantile(np.asarray(self._recent_real_delays), 0.75)))
            return min(max(0, value), horizon), "recent_real_p75"
        latency_p95 = float(self.latency.p95() or 0.0)
        if latency_p95 <= 0.0:
            return 0, "initial_zero"
        value = int(round(latency_p95 * self.fps))
        cold_start_cap = max(1, horizon // 2) if horizon > 0 else 0
        return min(max(0, value), cold_start_cap), "latency_p95_capped"

    # ── Observation cache (main thread writes) ─────────────────────────────────
    def update_obs(self, msg: dict[str, Any]) -> dict[str, Any]:
        """Decode and cache one bridge observation in the inference process."""
        self._obs = {
            "task": msg.get("task", self.policy_cfg["task"]),
            "state": decode_array(msg["state"]),
            "images": {k: decode_array(v) for k, v in msg["images"].items()},
        }
        self._awaiting_fresh_obs.clear()  # this IS the fresh post-reset observation _rtc_loop was waiting for
        return self._obs

    def _receive_latest_observation(self, timeout: float = 0.05) -> dict[str, Any] | None:
        """Drain frontend observations and return only the newest one."""
        try:
            raw = self._observation_queue.get(timeout=timeout)
        except std_queue.Empty:
            return self._obs
        while True:
            try:
                raw = self._observation_queue.get_nowait()
            except std_queue.Empty:
                break
        return self.update_obs(pickle.loads(raw))

    def _build_batch(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Convert cached observation into a model-ready batch (preprocessor input)."""
        batch: dict[str, Any] = {
            "task": [obs.get("task", self.policy_cfg["task"])],
            "observation.state": torch.from_numpy(obs["state"]).unsqueeze(0).to(self.device),
        }
        for key, arr in obs["images"].items():
            if key not in self.required_image_keys:
                continue
            # uint8 [H, W, 3] -> float [1, 3, H, W] normalized to [0, 1]
            tensor_img = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
            batch[key] = tensor_img.unsqueeze(0).to(self.device)
        return self.preprocessor(batch)

    def _append_chunk_diagnostic(self, record: dict[str, Any]) -> None:
        if self.diagnostic_log is None:
            return
        # The bridge creates the unique run directory before it sends the first
        # observation, so opening lazily here cannot race bridge run-dir setup.
        with self.diagnostic_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    @staticmethod
    def _observation_diagnostic(obs: dict[str, Any]) -> dict[str, Any]:
        images: dict[str, Any] = {}
        for key, value in obs["images"].items():
            array = np.ascontiguousarray(value)
            images[key] = {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "mean": float(array.mean()),
                "std": float(array.std()),
                "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
            }
        return {
            "state": np.asarray(obs["state"], dtype=np.float64).tolist(),
            "task": str(obs.get("task", "")),
            "images": images,
        }

    # ── Background RTC inference thread ────────────────────────────────────────
    def _rtc_loop(self) -> None:
        """Generate chunks while a separate process serves 30 Hz action polls."""
        consecutive_errors = 0
        print("RTC inference loop started, waiting for first observation...", flush=True)

        while not self._shutdown.is_set():
            if self._frontend_process is not None and not self._frontend_process.is_alive():
                raise RuntimeError(
                    f"RTC action frontend exited unexpectedly: "
                    f"exitcode={self._frontend_process.exitcode}"
                )
            if self._weight_watcher is not None:
                # Between two inferences (this thread is the only one that runs the model).
                if self._boundary_event.is_set():
                    self._boundary_event.clear()
                    self._weight_watcher.mark_episode_boundary()
                self._weight_watcher.maybe_reload(self.policy.model)
            obs = self._receive_latest_observation()
            if obs is None:
                continue
            if self._awaiting_fresh_obs.is_set():
                # A reset happened and no genuinely new observation has arrived yet - `obs` above is still
                # whatever was cached before the reset (possibly many seconds stale: the bridge does not
                # poll while paused or during the ~15s return-home). Refuse to guide/generate from it.
                continue

            delay, delay_source = self._estimate_guidance_delay()
            guard_delay = delay or max(
                1, int(self.args.rtc_execution_horizon) // 2
            )
            if guard_delay >= int(self.args.rtc_execution_horizon):
                raise RuntimeError(
                    "RTC inference delay no longer fits inside the guided prefix: "
                    f"delay={guard_delay}, horizon={self.args.rtc_execution_horizon}"
                )
            effective_queue_threshold = _effective_queue_threshold(
                configured_threshold=int(self.args.rtc_queue_threshold),
                chunk_size=self.chunk_size,
                execution_horizon=int(self.args.rtc_execution_horizon),
                expected_delay_steps=guard_delay,
            )
            # Back-pressure only while enough guided future remains to finish
            # the next inference. This keeps a hard ONES cutoff out of execution.
            if self.queue.qsize() > effective_queue_threshold:
                continue

            try:
                t0 = time.perf_counter()
                queue_before = self.queue.snapshot()
                idx_before = int(queue_before["queue_action_index"])
                queue_size_before = int(queue_before["queue_size"])
                prev_actions_np = (
                    queue_before["original_left_over"]
                    if self.stream_policy_mode == "rtc" else None
                )
                prev_actions = None
                if prev_actions_np is not None:
                    prev_actions = torch.from_numpy(prev_actions_np).to(self.device)

                batch = self._build_batch(obs)

                if (
                    prev_actions is not None
                    and self.lerobot_relative_actions
                    and queue_before["processed_left_over"] is not None
                ):
                    # The queue's `original` tail is normalized-relative to the PREVIOUS chunk's
                    # state; guidance compares it elementwise with the new chunk, which is
                    # relative to the CURRENT state. Rebuild it from the absolute executed tail.
                    prev_actions = reanchor_relative_rtc_prefix(
                        prev_actions_absolute=torch.from_numpy(
                            queue_before["processed_left_over"]
                        ).float(),
                        current_state=torch.from_numpy(obs["state"]).float(),
                        relative_step=self._relative_step,
                        normalizer_step=self._normalizer_step,
                        policy_device=self.device,
                    )

                if prev_actions is not None:
                    prev_actions = _normalize_prev_actions_length(
                        prev_actions, self.args.rtc_execution_horizon
                    )

                with torch.no_grad():
                    if self.stream_policy_mode == "rtc":
                        actions = self.policy.predict_action_chunk(
                            batch,
                            inference_delay=delay,
                            prev_chunk_left_over=prev_actions,
                        )
                    else:
                        actions = self.policy.predict_action_chunk(batch)

                # original: model raw output (for next RTC leftover)
                # processed: denormalized executable actions
                original = actions.squeeze(0).clone()
                processed = self.postprocessor(actions).squeeze(0)
                if self.relative_actions:
                    # `original` was captured above, before this block -- RTC guidance for
                    # the NEXT chunk reads it via queue_before["original_left_over"], so it
                    # must and does stay the raw per-step delta the whole time regardless of
                    # what happens to `processed` here. obs["state"] is this chunk's own
                    # chunk-start state (the same array _build_batch fed the policy a few
                    # lines up). Reconstruct `processed` before anything downstream
                    # (temporal_blend's pose-space overlap blend, the shared execution
                    # queue, diagnostics) ever sees it -- safe in every stream_policy_mode,
                    # rtc included: see the --relative-actions help text for why.
                    processed_np = reconstruct_relative_eef_action(
                        processed.detach().cpu().float().numpy(), obs["state"]
                    )
                    processed = torch.from_numpy(processed_np).to(
                        device=processed.device, dtype=processed.dtype
                    )
                normalized_before_blend = original.clone()
                denormalized_before_blend = processed.clone()

                new_latency = time.perf_counter() - t0
                estimated_new_delay = _latency_to_action_steps(
                    new_latency, self.fps
                )
                temporal_blend = self.stream_policy_mode == "temporal_blend"
                rtc_executable_blend = (
                    self.stream_policy_mode == "rtc"
                    and self.rtc_executable_blend_steps > 0
                    and not self.official_rtc_semantics
                )
                requested_blend_steps = 0
                if temporal_blend:
                    requested_blend_steps = int(self.args.temporal_blend_steps)
                elif rtc_executable_blend:
                    requested_blend_steps = self.rtc_executable_blend_steps

                # One lock protects consumption accounting, old-tail capture and
                # replacement. No action can disappear between those operations.
                merge_report = self.queue.merge(
                    original.detach().cpu().float().numpy(),
                    processed.detach().cpu().float().numpy(),
                    total_pops_before_inference=int(queue_before["total_pops"]),
                    queue_size_before_inference=queue_size_before,
                    estimated_latency_steps=estimated_new_delay,
                    blend_steps=requested_blend_steps,
                    eef_contract=self.eef_contract,
                    expected_generation=int(queue_before["generation"]),
                )
                if merge_report.get("discarded_by_reset"):
                    print(
                        "[RTC] discarded inference result across episode reset",
                        flush=True,
                    )
                    continue
                consumed_during_inference = int(merge_report["consumed_during_inference"])
                merge_delay = int(merge_report["merge_delay"])
                merge_delay_source = str(merge_report["merge_delay_source"])
                idx_after = int(merge_report["queue_action_index_after_inference"])
                blended_steps = int(merge_report["blended_steps"])
                original_after_blend = merge_report["original_actions_after_blend"]
                processed_after_blend = merge_report["processed_actions_after_blend"]
                if queue_size_before > 0:
                    self._recent_real_delays.append(consumed_during_inference)
                if not self.official_rtc_semantics or queue_size_before > 0:
                    self.latency.add(new_latency)
                generation_index = self.generation_index
                self.generation_index += 1
                self._append_chunk_diagnostic(
                    {
                        "generation_index": generation_index,
                        "monotonic_sec": time.monotonic(),
                        "policy_mode": self.stream_policy_mode,
                        "official_rtc_semantics": self.official_rtc_semantics,
                        "process_isolated_action_frontend": bool(
                            self.args.process_isolated_action_frontend
                        ),
                        "rtc_execution_horizon": int(self.args.rtc_execution_horizon),
                        "rtc_max_guidance_weight": float(self.args.rtc_max_guidance_weight),
                        "rtc_attention_schedule": str(self.args.rtc_attention_schedule),
                        "configured_queue_threshold": int(self.args.rtc_queue_threshold),
                        "effective_queue_threshold": effective_queue_threshold,
                        "guided_cutoff_margin_steps": (
                            int(self.args.rtc_execution_horizon)
                            - (self.chunk_size - effective_queue_threshold)
                            - guard_delay
                        ),
                        "inference_sec": new_latency,
                        "guidance_delay": delay,
                        "guidance_delay_source": delay_source,
                        "estimated_delay_from_current_inference": estimated_new_delay,
                        "queue_size_before": queue_size_before,
                        "queue_action_index_before": idx_before,
                        "queue_action_index_after_inference": idx_after,
                        "consumed_during_inference": consumed_during_inference,
                        "merge_delay": merge_delay,
                        "merge_delay_source": merge_delay_source,
                        "blended_steps": blended_steps,
                        "queue_size_after_merge": int(merge_report["queue_size_after_merge"]),
                        "observation": self._observation_diagnostic(obs),
                        "model_normalized_actions": original_after_blend.tolist(),
                        "model_normalized_actions_before_executable_blend": (
                            normalized_before_blend.detach().cpu().float().tolist()
                        ),
                        "denormalized_actions_before_blend": (
                            denormalized_before_blend.detach().cpu().float().tolist()
                        ),
                        "queued_actions_after_blend": processed_after_blend.tolist(),
                    }
                )
                consecutive_errors = 0

                print(
                    f"[stream:{self.stream_policy_mode}] latency={new_latency * 1000:.0f}ms "
                    f"guidance_delay={delay}({delay_source}) estimated_delay={estimated_new_delay} "
                    f"consumed={consumed_during_inference} merge_delay={merge_delay} "
                    f"blend={blended_steps} "
                    f"prefix={'-' if prev_actions is None else prev_actions.shape[0]} "
                    f"qsize={self.queue.qsize()}",
                    flush=True,
                )

            except Exception as e:
                consecutive_errors += 1
                print(f"[RTC] inference failed ({consecutive_errors}): {e}", file=sys.stderr)
                traceback.print_exc()
                time.sleep(0.5)

    # ── Get next action (main thread reads) ────────────────────────────────────
    # ── ZMQ service main loop ─────────────────────────────────────────────────
    def serve(self) -> None:
        if not self.args.process_isolated_action_frontend:
            self._serve_thread_frontend()
            return

        def request_shutdown(_signum: int, _frame: Any) -> None:
            self._shutdown.set()

        signal.signal(signal.SIGTERM, request_shutdown)
        self._frontend_process = self._mp_context.Process(
            target=_serve_action_frontend,
            args=(
                self.policy_cfg["zmq_address"], self.queue,
                self._observation_queue, self._frontend_ready, self._shutdown,
                self._boundary_event, self._awaiting_fresh_obs,
            ),
            name="RTCActionFrontend",
            daemon=True,
        )
        self._frontend_process.start()
        if not self._frontend_ready.wait(timeout=30.0):
            exitcode = self._frontend_process.exitcode
            self._shutdown.set()
            self._frontend_process.join(timeout=2.0)
            raise RuntimeError(
                "RTC action frontend did not bind within 30 seconds: "
                f"exitcode={exitcode}"
            )
        if self.args.ready_file:
            Path(self.args.ready_file).write_text("ready\n", encoding="utf-8")
        print(
            f"RTC action frontend ready on {self.policy_cfg['zmq_address']} "
            f"pid={self._frontend_process.pid}",
            flush=True,
        )
        try:
            self._rtc_loop()
        except KeyboardInterrupt:
            print("shutting down RTC policy server...", flush=True)
        finally:
            self._shutdown.set()
            self._frontend_process.join(timeout=5.0)
            if self._frontend_process.is_alive():
                self._frontend_process.terminate()
                self._frontend_process.join(timeout=2.0)

    def _serve_thread_frontend(self) -> None:
        """Compatibility path used by existing non-official RTC launchers."""
        infer_thread = threading.Thread(
            target=self._rtc_loop, daemon=True, name="RTCInference"
        )
        context = zmq.Context()
        socket = context.socket(zmq.REP)
        socket.bind(self.policy_cfg["zmq_address"])
        if self.args.ready_file:
            Path(self.args.ready_file).write_text("ready\n", encoding="utf-8")
        infer_thread.start()
        print(
            f"RTC thread frontend ready on {self.policy_cfg['zmq_address']}",
            flush=True,
        )
        try:
            while True:
                raw = socket.recv()
                try:
                    request = pickle.loads(raw)
                    if request.get("_rtc_control") == "reset":
                        self._boundary_event.set()  # episode boundary: RL hot reload may apply new weights
                        self._awaiting_fresh_obs.set()  # block inference on the stale cached obs (see below)
                        report = self.queue.clear()
                        while True:
                            try:
                                self._observation_queue.get_nowait()
                            except std_queue.Empty:
                                break
                        socket.send(pickle.dumps({"ok": True, **report}))
                        continue
                    self._observation_queue.put_nowait(raw)
                    action, qsize = self.queue.get_with_qsize()
                    reply = {
                        "ok": True,
                        "action": None if action is None else encode_array(action),
                        "qsize": qsize,
                    }
                    socket.send(pickle.dumps(reply))
                except Exception as exc:
                    socket.send(pickle.dumps({"ok": False, "error": str(exc)}))
        except KeyboardInterrupt:
            print("shutting down RTC policy server...", flush=True)
        finally:
            self._shutdown.set()
            socket.close(0)
            context.term()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    server = RtcPolicyServer(args, config)

    server.serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
