"""Learner-side ingest daemon: TCB705 recorder episodes (.npz + per-camera .mp4, see rl_transition_recorder.py) -> the running learner, over gRPC.

Robot side rsyncs finished episodes into `--inbox` (tools/upload_episodes.py; rsync writes a hidden temp file and renames, so the inbox
only ever contains complete files, and dot-files are ignored here). For every `episode_*.npz` this daemon
  1. validates it strictly (bad data silently poisons RL training: dead cameras, NaN/Inf, wrong shapes, too short for one action chunk),
  2. converts it to the fork's per-step Transitions (lerobot.rl.tcb705_episodes) and sends ALL of them in ONE SendTransitions message
     (atomic: the learner either receives the whole episode or nothing, so a dropped connection can never leave half an episode in the buffer),
  3. sends one interaction message and moves the file to `--archive` (kept forever: it is training data); rejected files go to
     `<archive>/rejected/` with a `.reason.txt`, duplicates (same sha256) to `<archive>/duplicates/`, unlabeled ones stay in the inbox
     (label them with tools/label_episode.py) unless --include-unlabeled.
`<archive>/ingest_log.jsonl` records everything; the daemon is restart-safe (state = the archive + the log).

Run on the learner machine (module form: this directory contains queue.py which shadows the stdlib when run as a script):
    python -m lerobot.rl.ingest_episodes --inbox ~/rl/inbox --archive ~/rl/archive [--host 127.0.0.1 --port 50051]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import threading
import time
from pathlib import Path

import av
import numpy as np

CAMERAS = ("global", "left_wrist", "right_wrist")
VALID_OUTCOMES = ("success", "failure", "timeout", "unlabeled")


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _video_path(npz_path: Path, camera: str) -> Path:
    """Mirrors tcb705_dual_sdk_infer.rl_transition_recorder.video_path (separate repo/env, kept in sync by convention)."""
    return npz_path.with_name(npz_path.stem + f".{camera}.mp4")


def _probe_video(path: Path, n: int, image_size: int) -> tuple[int, float]:
    """Returns (frame_count, std of a handful of sampled frames) without decoding the whole thing into RAM
    twice (ingest only needs to validate here; the real per-frame decode happens once, at send time, in
    lerobot.rl.tcb705_episodes)."""
    container = av.open(str(path))
    try:
        count, stds = 0, []
        stride = max(1, n // 16)
        for i, frame in enumerate(container.decode(video=0)):
            count += 1
            if i % stride == 0:
                arr = frame.to_ndarray(format="rgb24")
                if arr.shape != (image_size, image_size, 3):
                    raise ValueError(f"frame shape {arr.shape}, expected ({image_size}, {image_size}, 3)")
                stds.append(float(arr.std()))
        return count, (sum(stds) / len(stds) if stds else 0.0)
    finally:
        container.close()


def validate_episode(path: Path, min_steps: int, action_dim: int = 16, image_size: int = 224) -> tuple[dict | None, str | None]:
    """Returns (meta, None) if the episode is usable, else (meta_or_None, reason)."""
    try:
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
    except Exception as exc:  # noqa: BLE001
        return None, f"unreadable npz: {exc}"
    try:
        n = int(meta["steps"])
        if meta.get("outcome") not in VALID_OUTCOMES:
            return meta, f"unknown outcome {meta.get('outcome')!r}"
        state, action, interv = z["state"], z["action"], z["is_intervention"]
        if state.shape != (n, 16) or action.shape != (n, action_dim):
            return meta, f"state/action shape {state.shape}/{action.shape}, expected ({n}, 16)/({n}, {action_dim})"
        if interv.shape != (n,):
            return meta, f"is_intervention shape {interv.shape}"
        if n < min_steps:
            return meta, f"only {n} steps (< {min_steps}: shorter than one action chunk + next state)"
        if not (np.isfinite(state).all() and np.isfinite(action).all()):
            return meta, "NaN/Inf in state or action"
        for cam in CAMERAS:
            vp = _video_path(path, cam)
            if not vp.exists():
                return meta, f"missing video file {vp.name}"
            try:
                frame_count, mean_std = _probe_video(vp, n, image_size)
            except Exception as exc:  # noqa: BLE001
                return meta, f"{cam} video unreadable: {exc}"
            if frame_count != n:
                return meta, f"{cam} video has {frame_count} frames, meta says {n} steps"
            if mean_std < 1.0:
                return meta, f"camera {cam} looks dead/constant (pixel std {mean_std:.2f})"
        # quaternion parts of the state must be roughly unit length (left = dims 3..6, right = dims 11..14)
        for name, sl in (("left", slice(3, 7)), ("right", slice(11, 15))):
            qn = np.linalg.norm(state[:, sl], axis=1)
            if float(np.median(qn)) < 0.5 or float(np.median(qn)) > 1.5:
                return meta, f"{name} quaternion norm median {float(np.median(qn)):.2f} (state layout wrong?)"
    except KeyError as exc:
        return meta, f"missing array {exc}"
    return meta, None


class LearnerClient:
    """Thin wrapper over the fork's LearnerService stub (loopback in production)."""

    def __init__(self, host: str, port: int, drain_weights: bool = True):
        import grpc

        from lerobot.transport import services_pb2, services_pb2_grpc
        from lerobot.transport.utils import grpc_channel_options

        self.grpc, self.pb = grpc, services_pb2
        self.channel = grpc.insecure_channel(f"{host}:{port}", options=grpc_channel_options())
        self.stub = services_pb2_grpc.LearnerServiceStub(self.channel)
        self.drain_weights = drain_weights
        self._stop = threading.Event()
        self._drain_thread: threading.Thread | None = None

    def wait_ready(self, timeout: float) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                self.stub.Ready(self.pb.Empty())
                if self.drain_weights and self._drain_thread is None:
                    self._start_drain()
                return True
            except self.grpc.RpcError:
                time.sleep(2)
        return False

    def _start_drain(self) -> None:
        """The learner queues every weight push for an actor. Nobody consumes them here (round-based: weights are exported from
        checkpoints), so read and discard them to keep the learner's queue from growing."""
        from lerobot.transport.utils import receive_bytes_in_chunks

        def loop():
            while not self._stop.is_set():
                try:
                    call = self.stub.StreamParameters(self.pb.Empty())
                    while not self._stop.is_set():
                        buf = receive_bytes_in_chunks(call, None, self._stop, "[ingest]")
                        if buf is None:
                            break
                        logging.info(f"[ingest] discarded a {len(buf)/1e9:.2f} GB weight push")
                except self.grpc.RpcError:
                    time.sleep(2)

        self._drain_thread = threading.Thread(target=loop, daemon=True)
        self._drain_thread.start()

    def send_episode(self, transitions: list, interaction_step: int) -> None:
        from lerobot.transport.utils import python_object_to_bytes, send_bytes_in_chunks, transitions_to_bytes

        blob = transitions_to_bytes(transitions)
        self.stub.SendTransitions(send_bytes_in_chunks(blob, self.pb.Transition))       # ONE message per episode -> atomic on the learner
        msg = python_object_to_bytes({"Interaction step": interaction_step, "Episodic reward": 0.0})
        self.stub.SendInteractions(send_bytes_in_chunks(msg, self.pb.InteractionMessage))

    def close(self) -> None:
        self._stop.set()
        self.channel.close()


def _log(archive: Path, record: dict) -> None:
    with open(archive / "ingest_log.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **record}) + "\n")


def _move(src: Path, dst_dir: Path, reason: str | None = None) -> Path:
    """Moves the npz AND its companion per-camera videos together - they are one episode, and leaving the
    (much bigger) videos behind in the inbox would silently orphan them there forever."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    disambiguator = ""
    if dst.exists():
        disambiguator = f".{int(time.time())}"
        dst = dst_dir / f"{src.stem}{disambiguator}{src.suffix}"
    for cam in CAMERAS:
        vsrc = _video_path(src, cam)
        if vsrc.exists():
            shutil.move(str(vsrc), str(dst_dir / f"{src.stem}{disambiguator}.{cam}.mp4"))
    side = src.with_name(src.stem + ".subtasks.json")
    if side.exists():
        shutil.move(str(side), str(dst_dir / f"{src.stem}{disambiguator}.subtasks.json"))
    shutil.move(str(src), str(dst))
    if reason:
        dst.with_suffix(".reason.txt").write_text(reason + "\n")
    return dst


def ingest_once(inbox: Path, archive: Path, client, min_steps: int, include_unlabeled: bool, tokenizer_max_length: int = 200) -> dict:
    from lerobot.rl.tcb705_episodes import episode_to_transitions

    stats = dict(sent=0, rejected=0, duplicates=0, unlabeled_waiting=0, steps=0)
    seen_file = archive / "seen_sha256.json"
    seen = set(json.loads(seen_file.read_text())) if seen_file.exists() else set()
    state_file = archive / "interaction_step.txt"
    interaction_step = int(state_file.read_text()) if state_file.exists() else 0

    for path in sorted(inbox.glob("episode_*.npz"), key=lambda p: (p.stat().st_mtime, p.name)):
        if path.name.startswith("."):
            continue
        digest = sha256_file(path)
        if digest in seen:
            _move(path, archive / "duplicates"); stats["duplicates"] += 1
            _log(archive, dict(file=path.name, status="duplicate", sha256=digest)); continue
        meta, reason = validate_episode(path, min_steps)
        if reason:
            _move(path, archive / "rejected", reason); stats["rejected"] += 1
            logging.warning(f"[ingest] REJECTED {path.name}: {reason}")
            _log(archive, dict(file=path.name, status="rejected", reason=reason, sha256=digest)); continue
        if meta["outcome"] == "unlabeled" and not include_unlabeled:
            stats["unlabeled_waiting"] += 1
            logging.info(f"[ingest] {path.name} is unlabeled -> waiting in the inbox (tools/label_episode.py)"); continue
        transitions = list(episode_to_transitions(path, tokenizer_max_length=tokenizer_max_length, skip_unlabeled=False))
        n_interv = int(sum(float(t["complementary_info"]["is_intervention"]) for t in transitions))
        interaction_step += len(transitions)
        t0 = time.time()
        client.send_episode(transitions, interaction_step)              # raises on failure -> file stays in the inbox and is retried
        seen.add(digest); seen_file.write_text(json.dumps(sorted(seen))); state_file.write_text(str(interaction_step))
        _move(path, archive); stats["sent"] += 1; stats["steps"] += len(transitions)
        logging.info(f"[ingest] sent {path.name}: {len(transitions)} steps, outcome={meta['outcome']}, intervention steps={n_interv}, {time.time()-t0:.1f}s")
        _log(archive, dict(file=path.name, status="sent", steps=len(transitions), outcome=meta["outcome"], intervention_steps=n_interv,
                       policy_version=meta.get("policy_version", "unknown"), sha256=digest))
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inbox", required=True)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=50051)
    ap.add_argument("--poll", type=float, default=5.0)
    ap.add_argument("--min-steps", type=int, default=51, help="at least action_chunk_size + 1 (one chunk plus its next state)")
    ap.add_argument("--include-unlabeled", action="store_true", help="ingest unlabeled episodes too (reward 0, no terminal): usually NOT wanted")
    ap.add_argument("--no-drain-weights", action="store_true")
    ap.add_argument("--once", action="store_true", help="process what is in the inbox and exit")
    ap.add_argument("--connect-timeout", type=float, default=900.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    inbox, archive = Path(args.inbox).expanduser(), Path(args.archive).expanduser()
    inbox.mkdir(parents=True, exist_ok=True); archive.mkdir(parents=True, exist_ok=True)

    client = LearnerClient(args.host, args.port, drain_weights=not args.no_drain_weights)
    if not client.wait_ready(args.connect_timeout):
        logging.error("learner never became ready"); return 2
    logging.info(f"[ingest] connected to the learner at {args.host}:{args.port}; watching {inbox}")
    while True:
        try:
            stats = ingest_once(inbox, archive, client, args.min_steps, args.include_unlabeled)
            if any(stats[k] for k in ("sent", "rejected", "duplicates")):
                logging.info(f"[ingest] pass done: {stats}")
        except client.grpc.RpcError as exc:                             # learner restarting / network blip: retry, file is still in the inbox
            logging.warning(f"[ingest] gRPC error, will retry: {exc.code() if hasattr(exc, 'code') else exc}")
            client.wait_ready(args.connect_timeout)
        if args.once:
            client.close(); return 0
        time.sleep(args.poll)


if __name__ == "__main__":
    raise SystemExit(main())
