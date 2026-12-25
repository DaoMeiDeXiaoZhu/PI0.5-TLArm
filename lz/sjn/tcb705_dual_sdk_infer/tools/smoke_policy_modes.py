#!/usr/bin/env python3
"""GPU-only policy smoke test; never opens robot, cameras, serial, or ZMQ."""

from __future__ import annotations

import argparse
import json
import threading
import time
from argparse import Namespace

import numpy as np
import torch

from tcb705_dual_sdk_infer.common import load_config
from tcb705_dual_sdk_infer.rtc_policy_server import RtcPolicyServer


def run_queue_smoke(server, state, images, mode: str, polls: int = 90) -> dict:
    server.stream_policy_mode = mode
    server.policy.config.rtc_config.enabled = mode == "rtc"
    server.queue.clear()
    server.latency = type(server.latency)()
    server._shutdown = threading.Event()
    server._infer_thread = threading.Thread(
        target=server._rtc_loop, daemon=True, name=f"SmokeInference-{mode}"
    )
    with server._obs_lock:
        server._obs = {"task": server.policy_cfg["task"], "state": state, "images": images}
    queue_actions = 0
    startup_empty_polls = 0
    post_start_empty_polls = 0
    first_action_seen = False
    queue_sizes = []
    server._infer_thread.start()
    next_poll = time.perf_counter()
    try:
        for _ in range(polls):
            next_poll += 1.0 / 30.0
            sleep_sec = next_poll - time.perf_counter()
            if sleep_sec > 0.0:
                time.sleep(sleep_sec)
            action = server.next_action()
            queue_sizes.append(server.queue.qsize())
            if action is None:
                if first_action_seen:
                    post_start_empty_polls += 1
                else:
                    startup_empty_polls += 1
            else:
                first_action_seen = True
                queue_actions += 1
    finally:
        server._shutdown.set()
        server._infer_thread.join(timeout=5.0)
    return {
        "polls": polls,
        "actions": queue_actions,
        "startup_empty_polls": startup_empty_polls,
        "post_start_empty_polls": post_start_empty_polls,
        "min_qsize_after_start": min(queue_sizes[startup_empty_polls:], default=0),
        "max_qsize": max(queue_sizes, default=0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--official-rtc-semantics", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("this integration smoke test requires visible CUDA")

    server_args = Namespace(
        config=args.config,
        checkpoint=args.checkpoint,
        dataset_root=args.dataset_root,
        repo_id=args.repo_id,
        tokenizer_path=None,
        ready_file=None,
        contract="eef",
        rtc_fps=30.0,
        rtc_execution_horizon=10 if args.official_rtc_semantics else 16,
        rtc_max_guidance_weight=10.0,
        rtc_queue_threshold=30 if args.official_rtc_semantics else 45,
        rtc_num_inference_steps=10,
        rtc_attention_schedule="EXP",
        rtc_disabled=False,
        stream_policy_mode="rtc",
        temporal_blend_steps=12,
        rtc_executable_blend_steps=0 if args.official_rtc_semantics else 16,
        official_rtc_semantics=args.official_rtc_semantics,
        diagnostic_log=None,
    )
    server = RtcPolicyServer(server_args, load_config(args.config))
    state = np.zeros(16, dtype=np.float32)
    state[[3, 11]] = 1.0
    state[[7, 15]] = 1.0
    images = {
        key: np.zeros((224, 224, 3), dtype=np.uint8)
        for key in server.required_image_keys
    }
    batch = server._build_batch({"task": server.policy_cfg["task"], "state": state, "images": images})

    timings = {}
    started = time.perf_counter()
    first = server.policy.predict_action_chunk(
        batch, inference_delay=0, prev_chunk_left_over=None
    )
    timings["rtc_first_sec"] = time.perf_counter() - started
    prefix = first[0, :16].detach().clone()
    started = time.perf_counter()
    second = server.policy.predict_action_chunk(
        batch, inference_delay=2, prev_chunk_left_over=prefix
    )
    timings["rtc_guided_sec"] = time.perf_counter() - started

    server.policy.config.rtc_config.enabled = False
    started = time.perf_counter()
    ordinary = server.policy.predict_action_chunk(batch)
    timings["ordinary_sec"] = time.perf_counter() - started

    outputs = {"rtc_first": first, "rtc_guided": second, "ordinary": ordinary}
    # Exercise the real background inference queue for three seconds at the
    # dataset frequency.  Startup empties are expected; any empty action after
    # the first successful pop means inference failed to sustain execution.
    modes = ("rtc",) if args.official_rtc_semantics else ("rtc", "temporal_blend", "naive")
    queue_streams = {mode: run_queue_smoke(server, state, images, mode) for mode in modes}

    report = {
        "device": server.device,
        "timings": timings,
        "outputs": {
            name: {
                "shape": list(tensor.shape),
                "finite": bool(torch.isfinite(tensor).all().item()),
                "postprocessed_shape": list(server.postprocessor(tensor).shape),
            }
            for name, tensor in outputs.items()
        },
        "queue_streams": queue_streams,
    }
    print(json.dumps(report, indent=2))
    if any(not item["finite"] for item in report["outputs"].values()):
        return 1
    if any(item["shape"] != [1, 50, 16] for item in report["outputs"].values()):
        return 1
    if any(
        item["actions"] == 0 or item["post_start_empty_polls"] != 0
        for item in queue_streams.values()
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
