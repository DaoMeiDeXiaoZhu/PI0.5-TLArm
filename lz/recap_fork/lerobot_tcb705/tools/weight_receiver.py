#!/usr/bin/env python
"""Robot-side weight receiver for the original fully asynchronous RL mode.

Connects to the learner's gRPC `StreamParameters` (the fork's own protocol: the learner pushes `{"policy": {name: tensor}}` every
`policy_parameters_push_frequency` seconds), keeps only the NEWEST push, and stores it atomically for the inference server:

    <weights_dir>/v000017/actor_trainable.safetensors     (written to a temp name, fsynced, renamed)
    <weights_dir>/CURRENT.json                            (replaced atomically; the inference process polls it: hot_reload.WeightWatcher)

    python tools/weight_receiver.py --learner 198.51.100.100:50051 --weights-dir ~/rl_weights [--keep 3]

Safety: only tensors that are inside the expected trainable scope are stored (a learner bug cannot smuggle anything else in), old versions beyond
`--keep` are pruned, `touch <weights_dir>/PAUSED` stops the inference server from applying new versions (receiving continues),
`touch <weights_dir>/RESET_TO_BASELINE` makes it restore the production weights immediately. Reconnects forever with back-off.
Run it in the fork venv (needs lerobot.transport + grpcio). The inference server only needs torch + safetensors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from pathlib import Path

SCOPE = re.compile(r"^(paligemma_with_expert\.gemma_expert\.|paligemma_with_expert\.paligemma\.model\.language_model\.(layers\.\d+\.|norm\.)|"
                   r"paligemma_with_expert\.paligemma\.model\.(vision_tower|multi_modal_projector)|action_in_proj|action_out_proj|time_mlp_in|time_mlp_out)")


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def publish(weights_dir: Path, version: int, tensors: dict, keep: int) -> dict:
    """Write one version atomically and move the CURRENT pointer. Returns the pointer record."""
    from safetensors.torch import save_file

    vdir = weights_dir / f"v{version:06d}"
    vdir.mkdir(parents=True, exist_ok=True)
    final, tmp = vdir / "actor_trainable.safetensors", vdir / ".actor_trainable.safetensors.tmp"
    save_file({k: v.detach().to("cpu").contiguous() for k, v in tensors.items()}, str(tmp))
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, final)
    rec = dict(version=version, file=f"{vdir.name}/{final.name}", sha256=sha256(final), time=time.strftime("%Y-%m-%d %H:%M:%S"),
               tensors=len(tensors), bytes=final.stat().st_size)
    ptr_tmp = weights_dir / ".CURRENT.json.tmp"
    ptr_tmp.write_text(json.dumps(rec))
    os.replace(ptr_tmp, weights_dir / "CURRENT.json")                        # readers see the old or the new pointer, never a half-written one
    for old in sorted(weights_dir.glob("v[0-9]*"))[:-keep]:
        shutil.rmtree(old, ignore_errors=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--learner", required=True, help="host:port of the learner's gRPC server")
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--keep", type=int, default=3, help="versions kept on disk (2.2 GB each)")
    ap.add_argument("--skip-first-full-push", action="store_true",
                    help="ignore pushes bigger than 4 GB (the learner's very first push is the WHOLE actor; the robot already has those weights)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    wd = Path(args.weights_dir).expanduser(); wd.mkdir(parents=True, exist_ok=True)

    import grpc
    from lerobot.transport import services_pb2, services_pb2_grpc
    from lerobot.transport.utils import bytes_to_state_dict, grpc_channel_options, receive_bytes_in_chunks

    ptr = wd / "CURRENT.json"
    version = json.loads(ptr.read_text())["version"] if ptr.exists() else 0
    # CURRENT.json can go missing (e.g. wiped between sessions) while old vNNNNNN dirs from a
    # previous run are still on disk; restarting the counter from 0 would number the next publish
    # below those stale dirs, and publish()'s name-sorted prune would then delete the brand-new
    # version (that CURRENT.json now points to) as "older" than the stale leftovers.
    existing = [int(m.group(1)) for p in wd.glob("v[0-9]*") if (m := re.match(r"v(\d+)$", p.name))]
    if existing:
        version = max(version, max(existing))
    stop, backoff = threading.Event(), 2.0
    while not stop.is_set():
        try:
            channel = grpc.insecure_channel(args.learner, options=grpc_channel_options())
            stub = services_pb2_grpc.LearnerServiceStub(channel)
            stub.Ready(services_pb2.Empty())
            logging.info(f"[weights] connected to the learner at {args.learner}; newest stored version = {version}")
            backoff = 2.0
            call = stub.StreamParameters(services_pb2.Empty())
            while not stop.is_set():
                t0 = time.time()
                buf = receive_bytes_in_chunks(call, None, stop, "[weights]")
                if buf is None:
                    break
                t_rx = time.time() - t0
                if args.skip_first_full_push and len(buf) > 4e9:
                    logging.info(f"[weights] skipped a {len(buf)/1e9:.2f} GB push (the initial full push)"); continue
                policy_sd = bytes_to_state_dict(buf)["policy"]
                kept = {k: v for k, v in policy_sd.items() if SCOPE.match(k)}
                if len(kept) != len(policy_sd):
                    logging.warning(f"[weights] dropped {len(policy_sd) - len(kept)} tensors outside the trainable scope, e.g. "
                                    f"{[k for k in policy_sd if not SCOPE.match(k)][:2]}")
                if not kept:
                    logging.error("[weights] push contained nothing usable, ignored"); continue
                version += 1
                rec = publish(wd, version, kept, args.keep)
                logging.info(f"[weights] stored version {version}: {rec['tensors']} tensors, {rec['bytes']/1e9:.2f} GB, received in {t_rx:.0f}s, "
                             f"published in {time.time() - t0 - t_rx:.0f}s")
        except grpc.RpcError as exc:
            logging.warning(f"[weights] connection problem ({exc.code() if hasattr(exc, 'code') else exc}); retrying in {backoff:.0f}s")
        except KeyboardInterrupt:
            return 0
        time.sleep(backoff); backoff = min(backoff * 2, 60.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
