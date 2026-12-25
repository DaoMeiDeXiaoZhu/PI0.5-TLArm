"""Agent review / correction layer for the RTC EEF pipeline (opt-in, off by default).

Division of labour (after "GPT-6 Astra as Embodied Policies", arXiv:2609.38537, hybrid mode):
the policy (pi0.5) keeps producing every action; an external reviewer (an LLM agent) looks at
periodic snapshots and may *accept* (do nothing), *correct* (a short EEF move on one or both
arms, then control returns to the policy) or *hold* (freeze the arm briefly).

Everything here is asynchronous and fail-open towards the policy:

* The 30 Hz tick never waits for the reviewer.  A snapshot is written by a background
  thread; a decision is picked up by another background thread.
* A decision that arrives later than ``decision_max_age_sec`` after its request is dropped.
* A correction is bounded (distance, rotation, speed, duration, per-episode budget) and
  expressed relative to the pose the reviewer *saw*, so a decision for a scene that has
  moved on is rejected instead of being applied blindly.
* The corrected target is only a replacement for the policy's EEF action.  It still goes
  through the bridge's normal EEF step limit, CuRobo IK, joint limits, LocalMotion and
  self-collision gate exactly like a policy or VR action.
* An ``ABORT`` file in the review directory releases agent control immediately.
* A side owned by the human (DAgger VR) is never touched.

File protocol (all writes are atomic: write to a temp name, then rename):

  <dir>/requests/req_<id>/{global,left_wrist,right_wrist}.jpg + meta.json
  <dir>/decisions/dec_<id>.json      (written by the reviewer; renamed to .done once consumed)
  <dir>/events.jsonl                 (append-only audit log)
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")
_IMAGE_ROLES = ("global", "left_wrist", "right_wrist")


def side_slice(side: str) -> slice:
    return slice(0, 8) if side == "left" else slice(8, 16)


@dataclass(frozen=True)
class AgentReviewConfig:
    review_dir: str
    publish_interval_sec: float = 3.0
    decision_max_age_sec: float = 12.0
    max_delta_m: float = 0.06
    max_rotation_rad: float = 0.35
    max_speed_m_s: float = 0.12
    min_duration_sec: float = 0.3
    max_duration_sec: float = 2.0
    max_hold_sec: float = 5.0
    settle_sec: float = 0.3
    max_corrections_per_episode: int = 20
    recent_actions_kept: int = 30
    jpeg_quality: int = 92
    # (xmin, ymin, zmin, xmax, ymax, zmax) in the EEF action frame; None = unchecked.
    workspace: tuple[float, float, float, float, float, float] | None = None

    def validate(self) -> None:
        if not self.review_dir:
            raise ValueError("agent review dir must be set")
        if self.publish_interval_sec <= 0.0:
            raise ValueError("publish interval must be positive")
        if self.decision_max_age_sec <= 0.0:
            raise ValueError("decision max age must be positive")
        for name in ("max_delta_m", "max_rotation_rad", "max_speed_m_s"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 < self.min_duration_sec <= self.max_duration_sec:
            raise ValueError("need 0 < min_duration_sec <= max_duration_sec")
        if self.max_hold_sec <= 0.0 or self.settle_sec < 0.0:
            raise ValueError("hold/settle times invalid")
        if self.max_corrections_per_episode < 0:
            raise ValueError("max_corrections_per_episode must be >= 0")
        if self.workspace is not None:
            lo, hi = np.asarray(self.workspace[:3]), np.asarray(self.workspace[3:])
            if len(self.workspace) != 6 or np.any(lo >= hi):
                raise ValueError("workspace must be (xmin,ymin,zmin,xmax,ymax,zmax) with min < max")


def parse_workspace(text: str | None) -> tuple[float, ...] | None:
    if not text:
        return None
    values = tuple(float(v) for v in text.replace(" ", "").split(","))
    if len(values) != 6:
        raise ValueError("AGENT_REVIEW_WORKSPACE needs 6 comma-separated numbers")
    return values  # type: ignore[return-value]


class _Side:
    def __init__(self) -> None:
        self.mode = "policy"  # policy | agent
        self.start_t = 0.0
        self.duration = 0.0
        self.end_t = 0.0  # end of motion + settle
        self.start_pose: np.ndarray | None = None  # 7: xyz + quat wxyz
        self.target_pose: np.ndarray | None = None
        self.gripper: float | None = None
        self.kind = "correct"
        self.decision_id = -1
        self.created_t = 0.0

    def clear(self) -> None:
        self.mode = "policy"
        self.start_pose = None
        self.target_pose = None
        self.gripper = None


def _smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _quat_wxyz_to_rot(q: np.ndarray) -> Rotation:
    return Rotation.from_quat(np.asarray(q, dtype=np.float64)[[1, 2, 3, 0]])


def _rot_to_quat_wxyz(r: Rotation) -> np.ndarray:
    return r.as_quat()[[3, 0, 1, 2]]


class AgentReview:
    def __init__(
        self,
        config: AgentReviewConfig,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        start_threads: bool = True,
    ) -> None:
        config.validate()
        self.config = config
        self._clock = clock
        self._wall = wall
        self.root = Path(config.review_dir).expanduser()
        self.requests_dir = self.root / "requests"
        self.decisions_dir = self.root / "decisions"
        self.requests_dir.mkdir(parents=True, exist_ok=True)
        self.decisions_dir.mkdir(parents=True, exist_ok=True)
        self._events_path = self.root / "events.jsonl"
        self._log_lock = threading.Lock()
        self._sides = {side: _Side() for side in SIDES}
        self._next_id = self._scan_next_id()
        self._last_publish_mono = -1e9
        self._latest_request_id = -1
        self._request_meta: dict[int, dict[str, Any]] = {}
        self._pending: queue.Queue[dict[str, Any]] = queue.Queue()  # decisions from watcher
        self._write_queue: queue.Queue[tuple[int, dict[str, Any], dict[str, np.ndarray]]] = queue.Queue(maxsize=1)
        self._recent: list[list[float]] = []
        self._corrections_this_episode = 0
        self._stop = threading.Event()
        self._abort_cached = False
        self._abort_checked_mono = -1e9
        self._threads: list[threading.Thread] = []
        if start_threads:
            for target, name in ((self._writer_loop, "agent-review-writer"), (self._watcher_loop, "agent-review-watcher")):
                thread = threading.Thread(target=target, name=name, daemon=True)
                thread.start()
                self._threads.append(thread)
        self.log({"event": "ready", "dir": str(self.root)})

    # ------------------------------------------------------------------ logging
    def log(self, record: dict[str, Any]) -> None:
        record = {"t_wall": self._wall(), **record}
        line = json.dumps(record, ensure_ascii=False, default=float)
        with self._log_lock:
            with open(self._events_path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def _scan_next_id(self) -> int:
        ids = [-1]
        for path in self.requests_dir.glob("req_*"):
            try:
                ids.append(int(path.name.split("_", 1)[1]))
            except ValueError:
                pass
        return max(ids) + 1

    # ------------------------------------------------------------------ publishing
    def note_policy_action(self, action: np.ndarray) -> None:
        self._recent.append(np.asarray(action, dtype=np.float64).reshape(16).tolist())
        if len(self._recent) > self.config.recent_actions_kept:
            del self._recent[0]

    def maybe_publish(
        self,
        images: dict[str, np.ndarray],
        eef_state: np.ndarray,
        planned_eef: np.ndarray,
        task: str,
        extra: dict[str, Any] | None = None,
    ) -> int | None:
        """Queue a snapshot if due.  Never blocks; returns the request id or None."""
        now = self._clock()
        if now - self._last_publish_mono < self.config.publish_interval_sec:
            return None
        if self.owned() or self._aborted():
            return None
        if self._corrections_this_episode >= self.config.max_corrections_per_episode:
            return None
        if self._write_queue.full():
            return None
        rid = self._next_id
        self._next_id += 1
        self._last_publish_mono = now
        meta = {
            "id": rid,
            "t_wall": self._wall(),
            "task": task,
            "eef_state": np.asarray(eef_state, dtype=np.float64).reshape(16).tolist(),
            "planned_eef": np.asarray(planned_eef, dtype=np.float64).reshape(16).tolist(),
            "recent_policy_actions": list(self._recent),
            "frame_note": "EEF per arm: xyz(m) + quat wxyz + gripper(0=closed,1=open); same frame as the policy action",
            "limits": {
                "max_delta_m": self.config.max_delta_m,
                "max_rotation_rad": self.config.max_rotation_rad,
                "max_duration_sec": self.config.max_duration_sec,
                "decision_max_age_sec": self.config.decision_max_age_sec,
            },
            "corrections_used": self._corrections_this_episode,
            "corrections_budget": self.config.max_corrections_per_episode,
        }
        if extra:
            meta["extra"] = extra
        self._request_meta[rid] = meta
        for old in [k for k in self._request_meta if k < rid - 6]:
            del self._request_meta[old]
        self._latest_request_id = rid
        copies = {}
        for key, value in images.items():
            role = key.split(".")[-1]
            if role in _IMAGE_ROLES:
                copies[role] = np.array(value, copy=True)
        try:
            self._write_queue.put_nowait((rid, meta, copies))
        except queue.Full:
            return None
        return rid

    def _writer_loop(self) -> None:
        import cv2

        while not self._stop.is_set():
            try:
                rid, meta, images = self._write_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                tmp = self.requests_dir / f".tmp_req_{rid:06d}"
                final = self.requests_dir / f"req_{rid:06d}"
                tmp.mkdir(parents=True, exist_ok=True)
                for role, image in images.items():
                    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.config.jpeg_quality])
                    if ok:
                        (tmp / f"{role}.jpg").write_bytes(buf.tobytes())
                (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
                os.rename(tmp, final)
                self.log({"event": "request", "id": rid})
            except Exception as exc:  # never let I/O trouble reach the control loop
                self.log({"event": "request_write_failed", "id": rid, "error": repr(exc)})

    # ------------------------------------------------------------------ decisions in
    def _watcher_loop(self) -> None:
        while not self._stop.is_set():
            try:
                for path in sorted(self.decisions_dir.glob("dec_*.json")):
                    self._consume_decision_file(path)
            except Exception as exc:
                self.log({"event": "watcher_error", "error": repr(exc)})
            self._stop.wait(0.05)

    def _consume_decision_file(self, path: Path) -> None:
        try:
            decision = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self.log({"event": "decision_unreadable", "file": path.name, "error": repr(exc)})
            self._retire(path)
            return
        self._retire(path)
        if isinstance(decision, dict):
            decision["_received_wall"] = self._wall()
            self._pending.put(decision)

    @staticmethod
    def _retire(path: Path) -> None:
        try:
            os.replace(path, path.with_suffix(".done"))
        except OSError:
            pass

    # ------------------------------------------------------------------ state machine
    def owned(self) -> bool:
        return any(state.mode != "policy" for state in self._sides.values())

    def agent_sides(self) -> list[str]:
        return [side for side in SIDES if self._sides[side].mode != "policy"]

    def _aborted(self) -> bool:
        now = self._clock()
        if now - self._abort_checked_mono >= 0.2:
            self._abort_checked_mono = now
            self._abort_cached = (self.root / "ABORT").exists()
        return self._abort_cached

    def reset(self) -> None:
        for state in self._sides.values():
            state.clear()
        while not self._pending.empty():
            try:
                self._pending.get_nowait()
            except queue.Empty:
                break
        self._corrections_this_episode = 0
        self._recent.clear()
        self._last_publish_mono = self._clock()
        self.log({"event": "reset"})

    def update_modes(
        self,
        reference_eef: np.ndarray,
        blocked_sides: tuple[str, ...] = (),
        now: float | None = None,
    ) -> dict[str, Any]:
        """Advance per-side ownership.  ``queue_flush_required`` mirrors DaggerTakeover."""
        t = self._clock() if now is None else float(now)
        reference = np.asarray(reference_eef, dtype=np.float64).reshape(16)
        transitions: list[dict[str, str]] = []

        if self._aborted():
            for side in SIDES:
                if self._sides[side].mode != "policy":
                    self._sides[side].clear()
                    transitions.append({"side": side, "from": "agent", "to": "policy"})
            if transitions:
                self.log({"event": "abort_released", "transitions": transitions})
            while not self._pending.empty():
                self._pending.get_nowait()
            return self._report(transitions)

        for side in blocked_sides:  # human owns it: agent steps back at once
            state = self._sides[side]
            if state.mode != "policy":
                state.clear()
                transitions.append({"side": side, "from": "agent", "to": "policy"})
                self.log({"event": "released_for_human", "side": side})

        for side in SIDES:
            state = self._sides[side]
            # Armed on the first merge() after the queue flush; if that never happens
            # (should not), do not stay "agent" forever.
            unarmed_too_long = state.start_pose is None and t - state.created_t > 1.0
            if state.mode == "agent" and (unarmed_too_long or (state.start_pose is not None and t >= state.end_t)):
                state.clear()
                transitions.append({"side": side, "from": "agent", "to": "policy"})
                self.log({"event": "released", "side": side, "decision": state.decision_id})

        while True:
            try:
                decision = self._pending.get_nowait()
            except queue.Empty:
                break
            transitions.extend(self._apply_decision(decision, reference, t, blocked_sides))
        return self._report(transitions)

    def _report(self, transitions: list[dict[str, str]]) -> dict[str, Any]:
        return {
            "modes": {side: self._sides[side].mode for side in SIDES},
            "transitions": transitions,
            "queue_flush_required": bool(transitions),
            "agent_owned": self.agent_sides(),
        }

    def _reject(self, decision: dict[str, Any], reason: str, **extra: Any) -> list[dict[str, str]]:
        self.log({"event": "decision_rejected", "id": decision.get("id"), "reason": reason, **extra})
        return []

    def _apply_decision(
        self,
        decision: dict[str, Any],
        reference: np.ndarray,
        t: float,
        blocked_sides: tuple[str, ...],
    ) -> list[dict[str, str]]:
        rid = decision.get("id")
        action = decision.get("action")
        if not isinstance(rid, int) or rid not in self._request_meta:
            return self._reject(decision, "unknown_request_id")
        if rid != self._latest_request_id:
            return self._reject(decision, "superseded_by_newer_request")
        meta = self._request_meta[rid]
        age = float(decision.get("_received_wall", self._wall())) - float(meta["t_wall"])
        if age > self.config.decision_max_age_sec:
            return self._reject(decision, "stale", age_sec=age)
        if action == "accept":
            self.log({"event": "accepted", "id": rid, "age_sec": age, "reason": decision.get("reason", "")})
            return []
        if action not in ("correct", "hold"):
            return self._reject(decision, "unknown_action", got=str(action))
        if self._corrections_this_episode >= self.config.max_corrections_per_episode:
            return self._reject(decision, "episode_budget_exhausted")

        request_pose = np.asarray(meta["planned_eef"], dtype=np.float64)
        built: dict[str, _Side] = {}
        if action == "hold":
            sides = decision.get("sides") or list(SIDES)
            duration = float(decision.get("duration_sec", 2.0))
            if not 0.0 < duration <= self.config.max_hold_sec:
                return self._reject(decision, "hold_duration_out_of_range", duration=duration)
            for side in sides:
                if side not in SIDES:
                    return self._reject(decision, "bad_side", side=str(side))
                built[side] = self._make_state(rid, "hold", t, duration, None, None, None)
        else:
            corrections = decision.get("corrections")
            if not isinstance(corrections, dict) or not corrections:
                return self._reject(decision, "no_corrections")
            for side, spec in corrections.items():
                if side not in SIDES or not isinstance(spec, dict):
                    return self._reject(decision, "bad_side_or_spec", side=str(side))
                current = reference[side_slice(side)][:7]
                built_state, error = self._build_correction(rid, side, spec, request_pose, current, t)
                if error is not None:
                    return self._reject(decision, error, side=side)
                assert built_state is not None
                built[side] = built_state

        for side in built:
            if side in blocked_sides:
                return self._reject(decision, "side_owned_by_human", side=side)
        transitions = []
        for side, state in built.items():
            previous = self._sides[side].mode
            self._sides[side] = state
            if previous != "agent":
                transitions.append({"side": side, "from": previous, "to": "agent"})
        self._corrections_this_episode += 1
        self.log(
            {
                "event": "applied",
                "id": rid,
                "action": action,
                "age_sec": age,
                "reason": decision.get("reason", ""),
                "sides": {
                    s: {
                        "kind": st.kind,
                        "duration": st.duration,
                        "target": None if st.target_pose is None else st.target_pose.tolist(),
                        "gripper": st.gripper,
                    }
                    for s, st in built.items()
                },
            }
        )
        return transitions

    def _make_state(
        self,
        rid: int,
        kind: str,
        t: float,
        duration: float,
        start: np.ndarray | None,
        target: np.ndarray | None,
        gripper: float | None,
    ) -> _Side:
        """Build a not-yet-armed state.  The start pose and clock are taken by the first
        merge() after the bridge has flushed its queue and rebased ``planned_eef``
        (same anchoring order as DaggerTakeover), so there is no jump at the handover."""
        state = _Side()
        state.mode = "agent"
        state.kind = kind
        state.decision_id = rid
        state.created_t = t
        state.duration = duration
        state.target_pose = None if target is None else np.asarray(target, dtype=np.float64).copy()
        state.gripper = gripper
        return state

    def _build_correction(
        self,
        rid: int,
        side: str,
        spec: dict[str, Any],
        request_pose: np.ndarray,
        current: np.ndarray,
        t: float,
    ) -> tuple[_Side | None, str | None]:
        cfg = self.config
        mode = spec.get("mode", "delta")
        base_slice = side_slice(side)
        try:
            if mode == "delta":
                # Relative to the pose the reviewer SAW (request time), not to "now".
                base = request_pose[base_slice][:7]
                dxyz = np.asarray(spec.get("xyz", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
                drot = np.asarray(spec.get("rotvec", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
                if np.linalg.norm(dxyz) > cfg.max_delta_m:
                    return None, "delta_too_large"
                if np.linalg.norm(drot) > cfg.max_rotation_rad:
                    return None, "rotation_too_large"
                target = np.empty(7)
                target[:3] = base[:3] + dxyz
                target[3:] = _rot_to_quat_wxyz(Rotation.from_rotvec(drot) * _quat_wxyz_to_rot(base[3:]))
            elif mode == "absolute":
                target = np.empty(7)
                target[:3] = np.asarray(spec["xyz"], dtype=np.float64).reshape(3)
                if "quat_wxyz" in spec:
                    quat = np.asarray(spec["quat_wxyz"], dtype=np.float64).reshape(4)
                    if not np.all(np.isfinite(quat)) or np.linalg.norm(quat) < 1e-6:
                        return None, "bad_quaternion"
                    target[3:] = quat / np.linalg.norm(quat)
                else:
                    target[3:] = current[3:]
            else:
                return None, "unknown_mode"
            gripper = spec.get("gripper")
            gripper = None if gripper is None else float(gripper)
            requested_duration = float(spec.get("duration_sec", 1.0))
        except (KeyError, TypeError, ValueError):
            return None, "malformed_spec"

        if not np.all(np.isfinite(target)) or (gripper is not None and not 0.0 <= gripper <= 1.0):
            return None, "non_finite_or_gripper_out_of_range"
        if cfg.workspace is not None:
            lo, hi = np.asarray(cfg.workspace[:3]), np.asarray(cfg.workspace[3:])
            if np.any(target[:3] < lo) or np.any(target[:3] > hi):
                return None, "outside_workspace"
        # The arm may have moved on since the reviewer looked: bound the jump from NOW.
        distance = float(np.linalg.norm(target[:3] - current[:3]))
        rotation = float(np.linalg.norm((_quat_wxyz_to_rot(target[3:]) * _quat_wxyz_to_rot(current[3:]).inv()).as_rotvec()))
        if distance > cfg.max_delta_m:
            return None, "scene_moved_on_target_too_far_from_current"
        if rotation > cfg.max_rotation_rad:
            return None, "scene_moved_on_rotation_too_far_from_current"
        duration = max(requested_duration, cfg.min_duration_sec, distance / cfg.max_speed_m_s)
        if duration > cfg.max_duration_sec:
            return None, "would_exceed_max_duration_or_speed"
        return self._make_state(rid, "correct", t, duration, current, target, gripper), None

    # ------------------------------------------------------------------ action out
    def merge(
        self,
        policy_action: np.ndarray | None,
        reference_eef: np.ndarray,
        now: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Replace the owned arms' EEF action; untouched arms keep the policy action."""
        t = self._clock() if now is None else float(now)
        reference = np.asarray(reference_eef, dtype=np.float64).reshape(16)
        base = reference if policy_action is None else np.asarray(policy_action, dtype=np.float64).reshape(16)
        merged = base.copy()
        sources: dict[str, str] = {}
        for side in SIDES:
            state = self._sides[side]
            if state.mode != "agent":
                sources[side] = "policy"
                continue
            if state.start_pose is None:  # arm now: reference is already rebased
                state.start_pose = reference[side_slice(side)][:7].copy()
                if state.target_pose is None:  # hold
                    state.target_pose = state.start_pose.copy()
                state.start_t = t
                state.end_t = t + state.duration + self.config.settle_sec
            s = _smoothstep((t - state.start_t) / state.duration) if state.duration > 0 else 1.0
            sl = side_slice(side)
            pose = np.empty(7)
            pose[:3] = (1.0 - s) * state.start_pose[:3] + s * state.target_pose[:3]
            r0 = _quat_wxyz_to_rot(state.start_pose[3:])
            r1 = _quat_wxyz_to_rot(state.target_pose[3:])
            pose[3:] = _rot_to_quat_wxyz(Rotation.from_rotvec(s * (r1 * r0.inv()).as_rotvec()) * r0)
            merged[sl][:7] = pose
            if state.gripper is not None:
                merged[sl][7] = state.gripper
            elif policy_action is None:
                merged[sl][7] = reference[sl][7]
            sources[side] = state.kind
        return merged, {"sources": sources, "agent_owned": self.agent_sides()}

    def close(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=1.0)
        self.log({"event": "closed"})


# =====================================================================================
# Pause-and-review ("gate") mode -- aligned with the paper's hybrid loop:
#   observe -> pi0.5 proposes a chunk -> reviewer accepts a prefix of k steps OR replaces it
#   with a short EEF correction -> robot moves -> observe again.
# The paper pauses simulation time while the model deliberates; on the real robot we get
# the same semantics by HOLDING both arms still while waiting.  Nothing moves unless the
# reviewer explicitly accepted it, and only the exact proposal the reviewer saw is executed.
# =====================================================================================


@dataclass(frozen=True)
class GateConfig:
    proposal_len: int = 50  # pi0.5 chunk shown to the reviewer (paper: 50)
    max_accept_steps: int = 50
    default_accept_steps: int = 15  # paper: prefixes of 1-15
    settle_sec: float = 0.6  # let queued SDK points drain before observing
    collect_timeout_sec: float = 5.0
    min_proposal_len: int = 10

    def validate(self) -> None:
        if not 1 <= self.min_proposal_len <= self.proposal_len:
            raise ValueError("need 1 <= min_proposal_len <= proposal_len")
        if not 1 <= self.default_accept_steps <= self.max_accept_steps <= self.proposal_len:
            raise ValueError("need 1 <= default_accept_steps <= max_accept_steps <= proposal_len")
        if self.settle_sec < 0.0 or self.collect_timeout_sec <= 0.0:
            raise ValueError("settle/collect times invalid")


class AgentGate(AgentReview):
    """Hold -> propose -> review -> execute exactly what was accepted -> hold."""

    PHASES = ("settle", "collect", "await", "execute", "correct", "stopped")

    def __init__(
        self,
        config: AgentReviewConfig,
        gate: GateConfig = GateConfig(),
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        start_threads: bool = True,
    ) -> None:
        gate.validate()
        self.gate = gate
        super().__init__(config, clock=clock, wall=wall, start_threads=start_threads)
        self._phase = "settle"
        self._phase_t = self._clock()
        self._hold_pose: np.ndarray | None = None  # 16
        self._proposal: list[np.ndarray] = []
        self._exec_queue: list[np.ndarray] = []
        self._request_id = -1
        self._history: list[dict[str, Any]] = []
        self._executed_policy_steps = 0
        self._episode_t0 = self._clock()
        # RTC continuity: True only right after the reviewer accepted the WHOLE proposal.
        # Then the RTC queue (frozen while we were not polling) continues exactly where the
        # executed chunk ended, so the next proposal must NOT start with an rtc_reset.
        self._continuity = False
        self.log({"event": "gate_ready", "gate": gate.__dict__})

    # -- public ------------------------------------------------------------------------
    @property
    def phase(self) -> str:
        return self._phase

    def wants_poll(self) -> bool:
        """The bridge polls the RTC queue ONLY while collecting a proposal.

        Not polling while holding/awaiting/executing freezes the policy's queue and RTC
        prefix state -- the real-robot analogue of the paper pausing simulation time.
        Polling there would consume (and discard) actions and silently advance pi0.5's
        notion of where the robot is."""
        return self._phase == "collect"

    def owned(self) -> bool:
        """True whenever the executed action is NOT an accepted policy action."""
        return self._phase != "execute"

    def reset(self) -> None:
        super().reset()
        self._enter("settle", None)
        # After return-home the old hold pose is meaningless: re-capture on the next tick.
        self._hold_pose = None
        self._proposal.clear()
        self._exec_queue.clear()
        self._history.clear()
        self._executed_policy_steps = 0
        self._episode_t0 = self._clock()
        self._continuity = False

    def gate_step(
        self,
        policy_action: np.ndarray | None,
        reference_eef: np.ndarray,
        images: dict[str, np.ndarray],
        eef_state: np.ndarray,
        task: str,
        now: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """One 30 Hz tick.  Returns the action to execute (never None) and control flags.

        ctl["rtc_reset"] -> the bridge must call policy.rtc_reset() right after this tick
        so the next polled actions form a fresh chunk from the current (static) observation.
        """
        t = self._clock() if now is None else float(now)
        reference = np.asarray(reference_eef, dtype=np.float64).reshape(16)
        ctl: dict[str, Any] = {"rtc_reset": False}
        self._last_from_policy = False
        if self._hold_pose is None:
            self._hold_pose = reference.copy()

        if self._phase not in ("stopped",) and self._aborted():
            self.log({"event": "gate_abort_freeze", "phase": self._phase})
            self._enter("stopped", reference)

        if self._phase == "settle":
            if t - self._phase_t >= self.gate.settle_sec:
                self._proposal.clear()
                self._enter("collect", None)
                # Reset only when the queue no longer matches the robot (start, partial
                # accept, correction, resample). After a full accept, continue the chunk.
                ctl["rtc_reset"] = not self._continuity  # polls from the NEXT tick on
                ctl["rtc_continued"] = self._continuity
                self.log({"event": "gate_collect", "rtc_reset": not self._continuity})
                self._continuity = False
            action = self._hold_pose.copy()

        elif self._phase == "collect":
            if policy_action is not None:
                self._proposal.append(np.asarray(policy_action, dtype=np.float64).reshape(16).copy())
            timed_out = t - self._phase_t >= self.gate.collect_timeout_sec
            if len(self._proposal) >= self.gate.proposal_len or timed_out:
                if len(self._proposal) >= self.gate.min_proposal_len:
                    self._publish_gate_request(images, eef_state, task)
                    self._enter("await", None)
                else:
                    self.log({"event": "gate_collect_retry", "got": len(self._proposal)})
                    self._proposal.clear()
                    self._enter("collect", None)
                    ctl["rtc_reset"] = True
            action = self._hold_pose.copy()

        elif self._phase == "await":
            self._process_gate_decisions(reference, t)
            if self._phase == "execute":  # start the accepted prefix on this very tick
                action = self._pop_exec()
            elif self._phase == "correct":
                action = self._correction_action(reference, t)
            else:
                action = self._hold_pose.copy()

        elif self._phase == "execute":
            action = self._pop_exec()

        elif self._phase == "correct":
            action = self._correction_action(reference, t)
            if all(self._sides[s].mode == "policy" for s in SIDES):
                self._enter("settle", reference)

        else:  # stopped
            action = self._hold_pose.copy()

        # owned = this tick's action is NOT an accepted policy action (recording flag).
        ctl.update(phase=self._phase, owned=not self._last_from_policy, request_id=self._request_id)
        return action, ctl

    # -- internals ---------------------------------------------------------------------
    def _enter(self, phase: str, hold_pose: np.ndarray | None) -> None:
        if hold_pose is not None:
            self._hold_pose = np.asarray(hold_pose, dtype=np.float64).reshape(16).copy()
        if phase != self._phase:
            self.log({"event": "gate_phase", "from": self._phase, "to": phase})
        self._phase = phase
        self._phase_t = self._clock()

    def _publish_gate_request(self, images: dict[str, np.ndarray], eef_state: np.ndarray, task: str) -> None:
        rid = self._next_id
        self._next_id += 1
        self._request_id = rid
        self._latest_request_id = rid
        hold = self._hold_pose.copy()
        proposal = np.stack(self._proposal)
        summary = {}
        for side in SIDES:
            sl = side_slice(side)
            rel = proposal[:, sl][:, :3] - hold[sl][:3]
            summary[side] = {
                "displacement_m_at_step": {
                    str(k): [round(float(v), 4) for v in rel[min(k, len(rel)) - 1]]
                    for k in (5, 10, 15, 30, 50)
                    if k <= len(rel) or k == 5
                },
                "path_length_m": round(float(np.linalg.norm(np.diff(proposal[:, sl][:, :3], axis=0), axis=1).sum()), 4),
                "gripper_plan": [round(float(v), 2) for v in proposal[:, sl][:, 7][:: max(1, len(proposal) // 10)]],
            }
        meta = {
            "id": rid,
            "mode": "gate",
            "t_wall": self._wall(),
            "task": task,
            "hold_eef": hold.tolist(),
            "eef_state": np.asarray(eef_state, dtype=np.float64).reshape(16).tolist(),
            "planned_eef": hold.tolist(),  # corrections ('delta') are relative to this
            "proposal": proposal.tolist(),
            "proposal_summary": summary,
            "history": self._history[-10:],
            "progress": {
                "executed_policy_steps": self._executed_policy_steps,
                "episode_elapsed_sec": round(self._clock() - self._episode_t0, 1),
                "corrections_used": self._corrections_this_episode,
                "corrections_budget": self.config.max_corrections_per_episode,
            },
            "frame_note": "EEF per arm: xyz(m) + quat wxyz + gripper(0=closed,1=open); same frame as the policy action",
            "decisions": "accept --steps k (1..%d) | correct | resample | hold | stop" % self.gate.max_accept_steps,
        }
        self._request_meta[rid] = meta
        for old in [k for k in self._request_meta if k < rid - 6]:
            del self._request_meta[old]
        copies = {key.split(".")[-1]: np.array(v, copy=True) for key, v in images.items() if key.split(".")[-1] in _IMAGE_ROLES}
        try:
            self._write_queue.put(( rid, meta, copies), timeout=1.0)
        except queue.Full:
            self.log({"event": "request_write_queue_full", "id": rid})

    def _process_gate_decisions(self, reference: np.ndarray, t: float) -> None:
        while self._phase == "await":
            try:
                decision = self._pending.get_nowait()
            except queue.Empty:
                return
            rid = decision.get("id")
            action = decision.get("action")
            if rid != self._request_id:
                self._reject(decision, "not_the_current_request", current=self._request_id)
                continue
            record = {"id": rid, "action": action, "reason": decision.get("reason", "")}
            if action == "accept":
                k = int(decision.get("steps", self.gate.default_accept_steps))
                if not 1 <= k <= min(self.gate.max_accept_steps, len(self._proposal)):
                    self._reject(decision, "accept_steps_out_of_range", steps=k)
                    continue
                self._exec_queue = [a.copy() for a in self._proposal[:k]]
                # Every polled action of this proposal will be executed -> the frozen RTC
                # queue continues seamlessly. A partial prefix leaves consumed-but-unexecuted
                # actions behind, so the next proposal needs a fresh (reset) chunk.
                self._continuity = k == len(self._proposal)
                record["steps"] = k
                record["rtc_continuity"] = self._continuity
                self._history.append(record)
                self.log({"event": "gate_accept", **record})
                self._enter("execute", None)
            elif action == "correct":
                if self._corrections_this_episode >= self.config.max_corrections_per_episode:
                    self._reject(decision, "episode_budget_exhausted")
                    continue
                corrections = decision.get("corrections")
                if not isinstance(corrections, dict) or not corrections:
                    self._reject(decision, "no_corrections")
                    continue
                hold = self._hold_pose
                built: dict[str, _Side] = {}
                error = None
                for side, spec in corrections.items():
                    if side not in SIDES or not isinstance(spec, dict):
                        error = "bad_side_or_spec"
                        break
                    state, error = self._build_correction(rid, side, spec, hold, hold[side_slice(side)][:7], t)
                    if error:
                        break
                    built[side] = state
                if error:
                    self._reject(decision, error)
                    continue
                for side, state in built.items():
                    self._sides[side] = state
                self._corrections_this_episode += 1
                self._continuity = False  # robot leaves the policy's trajectory
                record["sides"] = {s: st.target_pose.tolist() for s, st in built.items()}
                self._history.append(record)
                self.log({"event": "gate_correct", **record})
                self._enter("correct", None)
            elif action == "resample":
                self._continuity = False  # explicitly ask for a fresh chunk
                self._history.append(record)
                self.log({"event": "gate_resample", **record})
                self._enter("settle", None)
            elif action == "hold":
                self.log({"event": "gate_hold", **record})
            elif action == "stop":
                self._history.append(record)
                self.log({"event": "gate_stop", **record})
                self._enter("stopped", None)
            else:
                self._reject(decision, "unknown_action", got=str(action))

    def _pop_exec(self) -> np.ndarray:
        action = self._exec_queue.pop(0)
        self._executed_policy_steps += 1
        self._last_from_policy = True
        if not self._exec_queue:
            # Hold at the last accepted target, not at a stale reference.
            self._enter("settle", action.copy())
        return action

    def _correction_action(self, reference: np.ndarray, t: float) -> np.ndarray:
        # Uncorrected arm(s) hold; corrected arms interpolate from the hold pose.
        merged, _ = self.merge(self._hold_pose.copy(), self._hold_pose, now=t)
        for side in SIDES:
            state = self._sides[side]
            if state.mode == "agent" and state.start_pose is not None and t >= state.end_t:
                state.clear()
                self.log({"event": "released", "side": side, "decision": state.decision_id})
        return merged
