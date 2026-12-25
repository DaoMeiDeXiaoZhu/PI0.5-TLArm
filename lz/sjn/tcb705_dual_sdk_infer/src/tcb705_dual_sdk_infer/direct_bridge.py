#!/usr/bin/env python3
"""Camera/state bridge that preserves umi-chunk's execute-then-replan token."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import zmq

from tcb705_dual_sdk_infer.common import decode_array, encode_array, load_config
from tcb705_dual_sdk_infer.local_motion_control import (
    LocalMotionConfig,
    LocalMotionController,
)


class JsonWorker:
    def __init__(self, command: list[str], environment: dict[str, str]) -> None:
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            env=environment,
        )
        self.request_id = 0

    def call(self, command: str, **payload: Any) -> dict[str, Any]:
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("SDK worker pipes are unavailable")
        self.request_id += 1
        message = {"id": self.request_id, "command": command, **payload}
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()
        response_line = self.process.stdout.readline()
        if not response_line:
            try:
                return_code = self.process.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                return_code = self.process.poll()
            raise RuntimeError(f"SDK worker exited unexpectedly: rc={return_code}")
        response = json.loads(response_line)
        if response.get("id") != self.request_id or not response.get("ok"):
            raise RuntimeError(f"SDK worker {command} failed: {response.get('error', response)}")
        return response["result"]

    def close(self) -> None:
        try:
            if self.process.poll() is None:
                self.call("shutdown")
        except Exception:
            pass
        finally:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()


def resize_rgb_for_policy(image: np.ndarray, size: int, mode: str = "pi05_pad") -> np.ndarray:
    """Resize one RGB image using the same geometry as the training dataset.

    ``pi05_pad`` preserves aspect ratio, uses bilinear resize, and fills the
    unused rows/columns with black.  This matches the geometry of
    ``resize_with_pad_torch`` used to build the Pi0.5 224 dataset.  ``stretch``
    remains available only as an explicit rollback/debug mode.
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected RGB [H,W,3], got {image.shape}")
    size = int(size)
    if size <= 0:
        raise ValueError(f"image size must be positive, got {size}")
    if mode == "stretch":
        return np.ascontiguousarray(
            cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA),
            dtype=np.uint8,
        )
    if mode != "pi05_pad":
        raise ValueError(f"unknown image resize mode: {mode!r}")

    height, width = image.shape[:2]
    ratio = max(width / size, height / size)
    resized_height = max(1, int(height / ratio))
    resized_width = max(1, int(width / ratio))
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )
    top = (size - resized_height) // 2
    left = (size - resized_width) // 2
    output = np.zeros((size, size, 3), dtype=np.uint8)
    output[top : top + resized_height, left : left + resized_width] = resized
    return np.ascontiguousarray(output)


class RealSenseRig:
    def __init__(
        self,
        cameras: list[dict[str, Any]],
        image_size: int,
        start_timeout_sec: float = 10.0,
        start_retries: int = 3,
        open_retries: int = 3,
        reopen_delay_sec: float = 3.0,
        image_resize_mode: str = "pi05_pad",
    ) -> None:
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError("pyrealsense2 is required in BRIDGE_PYTHON; see README") from exc
        self.rs = rs
        self.image_size = int(image_size)
        self.cameras = cameras
        self.start_timeout_ms = max(1000, int(float(start_timeout_sec) * 1000))
        self.start_retries = max(1, int(start_retries))
        self.open_retries = max(1, int(open_retries))
        self.reopen_delay_sec = max(0.0, float(reopen_delay_sec))
        self.image_resize_mode = str(image_resize_mode)
        if self.image_resize_mode not in {"pi05_pad", "stretch"}:
            raise ValueError(
                "image_resize_mode must be 'pi05_pad' or 'stretch', "
                f"got {self.image_resize_mode!r}"
            )
        self.pipelines: dict[str, Any] = {}

    def start(self) -> None:
        serials = [str(camera["serial"]) for camera in self.cameras]
        if len(serials) != 3 or len(set(serials)) != 3 or any(serial.startswith("REPLACE_") for serial in serials):
            raise RuntimeError("config must contain three distinct, real RealSense serial numbers")
        for camera in self.cameras:
            self._open_and_stabilize(camera)

    def _open_and_stabilize(self, camera: dict[str, Any]) -> None:
        role = str(camera["role"])
        last_error: Exception | None = None
        for attempt in range(1, self.open_retries + 1):
            pipeline = self.rs.pipeline()
            configuration = self.rs.config()
            configuration.enable_device(str(camera["serial"]))
            configuration.enable_stream(
                self.rs.stream.color,
                int(camera["width"]),
                int(camera["height"]),
                self.rs.format.bgr8,
                int(camera["fps"]),
            )
            try:
                profile = pipeline.start(configuration)
                self._configure_color_exposure(profile, camera)
                self.pipelines[role] = pipeline
                # D455 occasionally misses its first frames if all UVC streams
                # are requested at once. Stabilize each before opening the next.
                self._wait_for_initial_frame(camera)
                self._warmup_auto_exposure(camera)
                return
            except Exception as exc:
                last_error = exc
                self.pipelines.pop(role, None)
                try:
                    pipeline.stop()
                except Exception:
                    pass
                if attempt < self.open_retries:
                    time.sleep(self.reopen_delay_sec)
        raise RuntimeError(
            f"failed to open/stabilize {role} ({camera['serial']}) at "
            f"{camera['width']}x{camera['height']}@{camera['fps']} after "
            f"{self.open_retries} full reopen attempts: {last_error}"
        ) from last_error

    def _configure_color_exposure(self, profile: Any, camera: dict[str, Any]) -> None:
        """Reset persisted RealSense color exposure state before inference."""
        role = str(camera["role"])
        sensors = profile.get_device().query_sensors()
        color_sensor = next((sensor for sensor in sensors if sensor.is_color_sensor()), None)
        if color_sensor is None:
            # D405 exposes its RGB profiles from the sensor named "Stereo
            # Module".  That sensor reports is_color_sensor() == False even
            # after a color stream has been opened, so use the stream profile
            # as the authoritative capability check.
            color_sensor = next(
                (
                    sensor
                    for sensor in sensors
                    if any(
                        stream_profile.stream_type() == self.rs.stream.color
                        for stream_profile in sensor.get_stream_profiles()
                    )
                ),
                None,
            )
        if color_sensor is None:
            raise RuntimeError(f"RealSense {role} has no color sensor")
        auto_exposure = bool(camera.get("auto_exposure", True))
        option = self.rs.option.enable_auto_exposure
        if not color_sensor.supports(option):
            print(f"camera {role}: color auto exposure option is unavailable", flush=True)
            return
        color_sensor.set_option(option, 1.0 if auto_exposure else 0.0)
        # Optional fixed values are intentionally applied only when auto
        # exposure is disabled; otherwise stale Viewer/manual settings are
        # cleared and the device is allowed to converge on live frames.
        if not auto_exposure:
            for field, rs_option in (("exposure_us", self.rs.option.exposure), ("gain", self.rs.option.gain)):
                value = camera.get(field)
                if value is not None and color_sensor.supports(rs_option):
                    color_sensor.set_option(rs_option, float(value))
        mode = "auto" if auto_exposure else "manual"
        print(f"camera {role}: color exposure={mode}", flush=True)

    def _warmup_auto_exposure(self, camera: dict[str, Any]) -> None:
        if not bool(camera.get("auto_exposure", True)):
            return
        role = str(camera["role"])
        frames = max(0, int(camera.get("auto_exposure_warmup_frames", 30)))
        for _ in range(frames):
            self.pipelines[role].wait_for_frames(timeout_ms=self.start_timeout_ms)

    def _wait_for_initial_frame(self, camera: dict[str, Any]) -> None:
        role = str(camera["role"])
        last_error: Exception | None = None
        for attempt in range(1, self.start_retries + 1):
            try:
                self.pipelines[role].wait_for_frames(timeout_ms=self.start_timeout_ms)
                return
            except Exception as exc:
                last_error = exc
                if attempt < self.start_retries:
                    time.sleep(0.5)
        raise RuntimeError(
            f"no frames from {role} ({camera['serial']}) at "
            f"{camera['width']}x{camera['height']}@{camera['fps']} after "
            f"{self.start_retries} attempts x {self.start_timeout_ms / 1000:g}s: {last_error}"
        ) from last_error

    def frames(self) -> dict[str, np.ndarray]:
        result: dict[str, np.ndarray] = {}
        for camera in self.cameras:
            role = str(camera["role"])
            frames = self.pipelines[role].wait_for_frames(timeout_ms=3000)
            color = frames.get_color_frame()
            if not color:
                raise RuntimeError(f"RealSense {role} returned no color frame")
            rgb = cv2.cvtColor(np.asanyarray(color.get_data()), cv2.COLOR_BGR2RGB)
            crop = camera.get("crop")
            if crop is not None:
                x, y, width, height = [int(value) for value in crop]
                rgb = rgb[y : y + height, x : x + width]
                if rgb.size == 0:
                    raise RuntimeError(f"invalid crop for {role}: {crop}")
            rgb = resize_rgb_for_policy(rgb, self.image_size, self.image_resize_mode)
            result[str(camera["feature_key"])] = np.ascontiguousarray(rgb, dtype=np.uint8)
        return result

    def close(self) -> None:
        for pipeline in self.pipelines.values():
            try:
                pipeline.stop()
            except Exception:
                pass
        self.pipelines.clear()

    def publish_return_home_status(self, status: str) -> None:
        """No ROS status topic on the direct_realsense backend - _execute_return_home() calls this
        unconditionally regardless of camera backend, so it must exist here as a no-op."""
        pass


class CameraMonitor:
    """Single window showing the exact cropped/resized images sent to Pi0.5."""

    WINDOW_NAME = "TCB705 direct-SDK inference - model inputs"

    def __init__(self, cameras: list[dict[str, Any]], enabled: bool) -> None:
        self.cameras = cameras
        self.enabled = bool(enabled)

    def _read_key(self) -> int | None:
        if not self.enabled:
            return None
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            raise KeyboardInterrupt("camera monitor closed by user")
        return None if key == 255 else key

    def show(self, images: dict[str, np.ndarray]) -> int | None:
        if not self.enabled:
            return None
        panels: list[np.ndarray] = []
        for camera in self.cameras:
            role = str(camera["role"])
            image = images[str(camera["feature_key"])]
            panel = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            panel = cv2.resize(panel, (448, 448), interpolation=cv2.INTER_NEAREST)
            crop = camera.get("crop")
            label = f"{role} | model input 224x224"
            if crop is not None:
                label += f" | crop {','.join(str(value) for value in crop)}"
            cv2.putText(panel, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1, cv2.LINE_AA)
            panels.append(panel)
        cv2.imshow(self.WINDOW_NAME, np.hstack(panels))
        return self._read_key()

    def poll_key(self) -> int | None:
        """Process pending window events without rendering a new camera frame."""
        return self._read_key()

    def close(self) -> None:
        if self.enabled:
            try:
                cv2.destroyWindow(self.WINDOW_NAME)
            except Exception:
                pass


class PolicyClient:
    def __init__(self, address: str) -> None:
        self.address = address
        self.context = zmq.Context()
        self.socket = self._socket()

    def _socket(self):
        socket = self.context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, 30000)
        socket.connect(self.address)
        return socket

    def predict(self, task: str, state: np.ndarray, images: dict[str, np.ndarray]) -> np.ndarray:
        request = {"task": task, "state": encode_array(state.astype(np.float32)), "images": {key: encode_array(value) for key, value in images.items()}}
        try:
            self.socket.send(pickle.dumps(request))
            reply = pickle.loads(self.socket.recv())
        except Exception:
            self.socket.close(0)
            self.socket = self._socket()
            raise
        if not reply.get("ok"):
            raise RuntimeError(f"policy server rejected observation: {reply.get('error')}")
        return decode_array(reply["action"])

    def rtc_poll(self, task: str, state: np.ndarray, images: dict[str, np.ndarray]) -> tuple[np.ndarray | None, int]:
        """Send observation to RTC policy server, receive single action + queue size.

        Returns (action, qsize) where action is [16] float64 array, or (None, 0) if
        the server queue is empty (first inference still running).
        """
        request = {
            "task": task,
            "state": encode_array(state.astype(np.float32)),
            "images": {key: encode_array(value) for key, value in images.items()},
        }
        try:
            self.socket.send(pickle.dumps(request))
            reply = pickle.loads(self.socket.recv())
        except Exception:
            self.socket.close(0)
            self.socket = self._socket()
            raise
        if not reply.get("ok"):
            raise RuntimeError(f"RTC policy server error: {reply.get('error')}")
        action_enc = reply.get("action")
        if action_enc is None:
            return None, reply.get("qsize", 0)
        return decode_array(action_enc), reply.get("qsize", 0)

    def rtc_reset(self) -> dict[str, Any]:
        """Clear stale RTC actions/observations at an episode gate boundary."""
        try:
            self.socket.send(pickle.dumps({"_rtc_control": "reset"}))
            reply = pickle.loads(self.socket.recv())
        except Exception:
            self.socket.close(0)
            self.socket = self._socket()
            raise
        if not reply.get("ok"):
            raise RuntimeError(f"RTC policy reset failed: {reply.get('error')}")
        return dict(reply)

    def close(self) -> None:
        self.socket.close(0)
        self.context.term()


def _check_curobo_target(curobo_worker: JsonWorker, safe_action: list[float]) -> dict[str, Any]:
    """Validate one 16-D safe action without turning a rejection into a crash."""
    try:
        return curobo_worker.call(
            "check",
            left_joints_rad=safe_action[:7],
            right_joints_rad=safe_action[8:15],
        )
    except Exception as exc:
        # Fail closed: a broken collision RPC is equivalent to a rejected
        # target. The outer rollout loop will take fresh observations and
        # retry instead of sending an unchecked servoJ command.
        return {"allowed": False, "arms": {}, "error": f"{type(exc).__name__}: {exc}"}


def _execute_actions_with_curobo_gate(
    hardware_worker: JsonWorker,
    curobo_worker: JsonWorker,
    actions: list[list[float]],
    control_hz: float,
    max_joint_step_deg: float,
    dry_run: bool,
    apply_gripper: bool,
    state_before: np.ndarray,
    local_motion: LocalMotionController,
) -> dict[str, Any]:
    """Validate then execute each policy action against freshly read joint state.

    Splitting an N-step chunk here keeps the original policy replan cadence while
    ensuring every actual servoJ target—not merely a simulated chunk endpoint—is
    checked by cuRobo immediately before it is sent.
    """
    executed: list[list[float]] = []
    collision_checks: list[dict[str, Any]] = []
    state_after = state_before.astype(np.float32).tolist()
    for action in actions:
        preview = hardware_worker.call(
            "preview_action", action=action, max_joint_step_deg=max_joint_step_deg
        )
        safe_action = [float(value) for value in preview["safe_action"]]
        collision = _check_curobo_target(curobo_worker, safe_action)
        collision_checks.append(collision)
        if not collision["allowed"]:
            return {
                "executed": executed,
                "state_after": state_after,
                "curobo_checks": collision_checks,
                "curobo_blocked": True,
            }
        local_plan = local_motion.plan_batch(
            [safe_action],
            lambda point: _check_curobo_target(curobo_worker, point),
        )
        collision_checks.extend(
            report["collision"] for report in local_plan["reports"]
        )
        if not local_plan["allowed"]:
            return {
                "executed": executed,
                "state_after": state_after,
                "curobo_checks": collision_checks,
                "local_motion": local_plan["telemetry"],
                "curobo_blocked": True,
            }
        execute_payload: dict[str, Any] = {
            "actions": local_plan["actions"],
            "control_hz": control_hz,
            "dry_run": dry_run,
            "require_local_motion_interface": True,
            "local_motion_checked": True,
        }
        if not apply_gripper:
            execute_payload["cached_gripper_openings"] = {
                "left": float(state_after[7]),
                "right": float(state_after[15]),
            }
        result = hardware_worker.call(
            "execute_preplanned_chunk", **execute_payload
        )
        executed.extend(result["executed"])
        state_after = result["state_after"]
    return {
        "executed": executed,
        "state_after": state_after,
        "curobo_checks": collision_checks,
        "curobo_blocked": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--sdk-python", required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--control-hz", type=float)
    parser.add_argument("--execution-horizon", type=int)
    parser.add_argument("--max-joint-step-deg", type=float)
    parser.add_argument("--apply-gripper", action="store_true")
    parser.add_argument("--show-cameras", action="store_true", help="show the exact cropped/resized model inputs; q/Esc exits")
    parser.add_argument(
        "--image-resize-mode",
        choices=("pi05_pad", "stretch"),
        default=os.environ.get("IMAGE_RESIZE_MODE", "pi05_pad"),
        help="pi05_pad matches training geometry; stretch is rollback/debug only",
    )
    parser.add_argument("--enable-curobo", action="store_true", help="gate each servoJ target with cuRobo self-collision checking")
    parser.add_argument("--curobo-python", help="Python executable from the cuRobo Conda environment")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--run-dir")
    parser.add_argument(
        "--local-motion-lowpass-alpha",
        type=float,
        default=float(os.environ.get("LOCAL_MOTION_LOWPASS_ALPHA", "0.90")),
    )
    parser.add_argument(
        "--local-motion-spline-horizon-samples",
        type=float,
        default=float(os.environ.get("LOCAL_MOTION_SPLINE_HORIZON_SAMPLES", "1.5")),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dry_run and args.execute:
        raise ValueError("--dry-run and --execute are mutually exclusive")
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    rollout = config["rollout"]
    dry_run = True if args.dry_run else (False if args.execute else bool(rollout["dry_run"]))
    steps = int(args.steps if args.steps is not None else rollout["steps"])
    control_hz = float(args.control_hz if args.control_hz is not None else rollout["control_hz"])
    horizon = int(args.execution_horizon if args.execution_horizon is not None else rollout["execution_horizon"])
    max_joint_step = float(args.max_joint_step_deg if args.max_joint_step_deg is not None else rollout["max_joint_step_deg"])
    apply_gripper = bool(args.apply_gripper or rollout["apply_gripper"])
    show_cameras = bool(args.show_cameras or rollout.get("show_cameras", False))
    initialize_grippers = not dry_run and bool(config["grippers"].get("initialize_before_inference", False))
    curobo_config = config["curobo"]
    curobo_enabled = bool(args.enable_curobo or curobo_config.get("enabled", False))
    curobo_python = Path(args.curobo_python or curobo_config["python"]).resolve()
    if steps <= 0 or horizon <= 0 or control_hz <= 0:
        raise ValueError("steps, control_hz and execution_horizon must all be positive")
    if not dry_run and max_joint_step <= 0:
        raise ValueError("live execution requires max_joint_step_deg > 0")
    if not dry_run and not curobo_enabled:
        raise RuntimeError(
            "live LocalMotion requires --enable-curobo; use start_inference_curobo.sh"
        )

    run_dir = Path(args.run_dir or Path(__file__).resolve().parents[2] / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=False)
    run_config = {
        "config": str(config_path), "steps": steps, "control_hz": control_hz,
        "execution_horizon": horizon, "max_joint_step_deg": max_joint_step,
        "dry_run": dry_run, "apply_gripper": apply_gripper, "show_cameras": show_cameras,
        "image_preprocessing": {
            "resize_mode": args.image_resize_mode,
            "image_size": int(config["policy"]["image_size"]),
            "crop_before_resize": True,
        },
        "initialize_grippers": initialize_grippers,
        "curobo_enabled": curobo_enabled,
        "curobo_python": str(curobo_python) if curobo_enabled else None,
        "curobo_retry_sec": float(curobo_config.get("retry_sec", 0.2)) if curobo_enabled else None,
        "local_motion": {
            "enabled": curobo_enabled,
            "lowpass_alpha": args.local_motion_lowpass_alpha,
            "spline_horizon_samples": args.local_motion_spline_horizon_samples,
            "exact_output_curobo_required": bool(curobo_enabled),
        },
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")

    project_src = str(Path(__file__).resolve().parents[2] / "src")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = project_src + os.pathsep + environment.get("PYTHONPATH", "")
    sdk_lib = Path(args.sdk_python).resolve().parent.parent / "lib"
    sdk_libpython = sdk_lib / "libpython3.10.so.1.0"
    if not sdk_libpython.is_file():
        raise FileNotFoundError(f"TCB SDK requires {sdk_libpython}; set SDK_PYTHON to its Python-3.10 environment")
    environment["LD_LIBRARY_PATH"] = str(sdk_lib) + os.pathsep + environment.get("LD_LIBRARY_PATH", "")
    curobo_worker: JsonWorker | None = None
    curobo_environment: dict[str, str] | None = None
    if curobo_enabled:
        if not curobo_python.is_file():
            raise FileNotFoundError(f"cuRobo Python not found: {curobo_python}")
        curobo_root = Path(curobo_config["root"]).resolve()
        if not curobo_root.is_dir():
            raise FileNotFoundError(f"CUROBO_ROOT not found: {curobo_root}")
        curobo_environment = os.environ.copy()
        curobo_environment["PYTHONPATH"] = os.pathsep.join(
            [str(curobo_root), project_src, curobo_environment.get("PYTHONPATH", "")]
        )
    worker = JsonWorker([args.sdk_python, "-u", str(Path(__file__).with_name("sdk_worker.py")), "--config", str(config_path)], environment)
    if curobo_enabled:
        assert curobo_environment is not None
        curobo_worker = JsonWorker(
            [str(curobo_python), "-u", str(Path(__file__).with_name("curobo_collision_worker.py")), "--config", str(config_path)],
            curobo_environment,
        )
    rig = RealSenseRig(
        config["cameras"],
        int(config["policy"]["image_size"]),
        rollout.get("camera_start_timeout_sec", 10.0),
        rollout.get("camera_start_retries", 3),
        rollout.get("camera_open_retries", 3),
        rollout.get("camera_reopen_delay_sec", 3.0),
        args.image_resize_mode,
    )
    monitor = CameraMonitor(config["cameras"], show_cameras)
    policy = PolicyClient(config["policy"]["zmq_address"])
    try:
        if curobo_worker is not None:
            status = curobo_worker.call("init")
            print(f"cuRobo collision gate ready: {status['scope']}", flush=True)
        init = worker.call("init")
        state = np.asarray(init["state"], dtype=np.float32)
        if curobo_worker is not None:
            current_collision = _check_curobo_target(curobo_worker, state.astype(np.float64).tolist())
            if not current_collision["allowed"]:
                print("cuRobo reports the current joint state as blocked; waiting for an allowed policy target", flush=True)
        # Camera availability is checked before moving either gripper. A bad
        # UVC device must not cause repeated physical initialization cycles.
        rig.start()
        if initialize_grippers:
            print("initializing grippers before inference: open -> close -> open", flush=True)
            gripper_init = worker.call("initialize_grippers")
            state = np.asarray(gripper_init["state"], dtype=np.float32)
            print("gripper initialization complete", flush=True)
        local_motion = (
            LocalMotionController(
                state,
                LocalMotionConfig(
                    lowpass_alpha=args.local_motion_lowpass_alpha,
                    spline_horizon_samples=args.local_motion_spline_horizon_samples,
                    require_curobo=True,
                ),
            )
            if curobo_worker is not None
            else None
        )
        print(f"direct bridge ready: dry_run={dry_run}, steps={steps}, horizon={horizon}", flush=True)
        with (run_dir / "rollout.jsonl").open("w", encoding="utf-8") as log:
            executed_steps = 0
            chunk_index = 0
            while executed_steps < steps:
                images = rig.frames()
                monitor.show(images)
                started = time.monotonic()
                action_chunk = policy.predict(config["policy"]["task"], state, images)
                take = min(horizon, steps - executed_steps, len(action_chunk))
                if take <= 0:
                    raise RuntimeError(f"policy returned empty chunk: {action_chunk.shape}")
                raw_actions = action_chunk[:take].astype(np.float64).tolist()
                if curobo_worker is None:
                    result = worker.call(
                        "execute_chunk", actions=raw_actions, control_hz=control_hz,
                        max_joint_step_deg=max_joint_step, dry_run=dry_run, apply_gripper=apply_gripper,
                    )
                else:
                    assert local_motion is not None
                    result = _execute_actions_with_curobo_gate(
                        worker, curobo_worker, raw_actions, control_hz, max_joint_step,
                        dry_run, apply_gripper, state, local_motion,
                    )
                state = np.asarray(result["state_after"], dtype=np.float32)
                executed_now = len(result["executed"])
                curobo_blocked = bool(result.get("curobo_blocked", False))
                record = {
                    "chunk_index": chunk_index, "requested_steps": take, "executed_steps": executed_now,
                    "raw_first_action": raw_actions[0], "safe_actions": result["executed"],
                    "state_after": state.tolist(), "elapsed_sec": time.monotonic() - started,
                    "camera_features": sorted(images), "dry_run": dry_run,
                }
                if "curobo_checks" in result:
                    record["curobo_checks"] = result["curobo_checks"]
                log.write(json.dumps(record) + "\n")
                log.flush()
                executed_steps += executed_now
                chunk_index += 1
                print(
                    f"chunk={chunk_index} executed={executed_steps}/{steps} "
                    f"requested={take} blocked_by_curobo={curobo_blocked} "
                    f"elapsed={record['elapsed_sec']:.3f}s",
                    flush=True,
                )
                if curobo_blocked:
                    time.sleep(max(0.0, float(curobo_config.get("retry_sec", 0.2))))
    except KeyboardInterrupt:
        print("inference stopped by user", flush=True)
        return 0
    finally:
        policy.close()
        monitor.close()
        rig.close()
        worker.close()
        if curobo_worker is not None:
            curobo_worker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
