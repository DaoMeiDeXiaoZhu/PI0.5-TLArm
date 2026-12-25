"""ROS 2 topic camera/state adapter for official RTC DAgger collection."""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from tcb705_dual_sdk_infer.direct_bridge import resize_rgb_for_policy


class RecordingGate:
    """Fail closed unless the legacy DAgger recorder publishes an active heartbeat."""

    def __init__(self, enabled: bool, stale_sec: float, require_capture_active: bool) -> None:
        self.enabled = bool(enabled)
        self.stale_sec = max(0.1, float(stale_sec))
        self.require_capture_active = bool(require_capture_active)
        self._active = not self.require_capture_active
        self._seen = False
        self._updated_at = 0.0
        self._lock = threading.Lock()

    def update(self, active: bool) -> None:
        with self._lock:
            self._active = bool(active)
            self._seen = True
            self._updated_at = time.monotonic()

    def active(self) -> bool:
        if not self.enabled:
            return True
        with self._lock:
            if not self._seen:
                return not self.require_capture_active
            return self._active and time.monotonic() - self._updated_at <= self.stale_sec


class RosTopicRig:
    """Own the ROS RealSense launch and consume only sensor_msgs/Image topics."""

    DEFAULT_TOPICS = {
        "global": "/global_camera/color/image_raw",
        "left_wrist": "/left_wrist_camera/color/image_raw",
        "right_wrist": "/right_wrist_camera/color/image_raw",
    }
    DEFAULT_RECORDING_TOPICS = {
        "joint_state_16d": "/tlibot_vr_direct_sdk/current_joint_state_16d",
        "eef_pose_16d": "/tlibot_vr_direct_sdk/current_eef_pose_16d",
        "legacy_joint_state": "/tlibot_vr_direct_sdk/current_joint_states",
        "legacy_left_pose": "/tlibot_vr_direct_sdk/arm_pose_left",
        "legacy_right_pose": "/tlibot_vr_direct_sdk/arm_pose_right",
        "legacy_left_opening": "/fd_robot/manipulator/left_current_opening_left",
        "legacy_right_opening": "/fd_robot/manipulator/right_current_opening_right",
    }

    def __init__(
        self,
        cameras: list[dict[str, Any]],
        image_size: int,
        ros_cfg: dict[str, Any],
        recording_topics: dict[str, Any],
        recording_gate: dict[str, Any],
        return_home: dict[str, Any],
        *,
        max_camera_age_sec: float,
        start_retries: int,
        reopen_delay_sec: float,
        image_resize_mode: str,
    ) -> None:
        os.environ.setdefault("ROS_LOG_DIR", "/tmp/tcb705-rtc-ros-log")
        try:
            import rclpy
            from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
            from sensor_msgs.msg import Image, JointState
            from std_msgs.msg import Bool, Float32, Float64MultiArray, String
            from std_srvs.srv import Trigger
        except ImportError as exc:
            raise RuntimeError(
                "ROS-topic cameras require rclpy, sensor_msgs, std_msgs and std_srvs"
            ) from exc

        self.rclpy = rclpy
        self.Image = Image
        self.JointState = JointState
        self.Bool = Bool
        self.Float32 = Float32
        self.Float64MultiArray = Float64MultiArray
        self.String = String
        self.Trigger = Trigger
        self.cameras = cameras
        self.image_size = int(image_size)
        self.image_resize_mode = str(image_resize_mode)
        self.max_camera_age_sec = max(0.01, float(max_camera_age_sec))
        self.topic_wait_timeout_sec = max(1.0, float(ros_cfg.get("topic_wait_timeout_sec", 20.0)))
        self.start_retries = max(1, int(start_retries))
        self.reopen_delay_sec = max(0.0, float(reopen_delay_sec))
        self.ros_distro = str(ros_cfg.get("ros_distro", "jazzy"))
        self.workspace_setup = Path(str(ros_cfg["workspace_setup"])).expanduser()
        self.launch_file = Path(str(ros_cfg["launch_file"])).expanduser()
        if not self.workspace_setup.is_file():
            raise FileNotFoundError(f"ROS camera workspace setup is missing: {self.workspace_setup}")
        if not self.launch_file.is_file():
            raise FileNotFoundError(f"ROS camera launch file is missing: {self.launch_file}")

        serials = [str(camera["serial"]) for camera in cameras]
        if len(serials) != 3 or len(set(serials)) != 3:
            raise RuntimeError("ROS camera config requires three distinct serial numbers")

        if not self.rclpy.ok():
            self.rclpy.init(args=None)
            self._owns_context = True
        else:
            self._owns_context = False
        self.node = self.rclpy.create_node("tcb705_rtc_ros_topic_bridge")
        self._spin_lock = threading.Lock()
        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
        )
        self._latest: dict[str, tuple[float, np.ndarray]] = {}
        self._decode_errors: dict[str, str] = {}
        self._subscriptions: list[Any] = []
        for camera in cameras:
            role = str(camera["role"])
            topic = str(camera.get("topic") or self.DEFAULT_TOPICS.get(role, ""))
            if not topic:
                raise ValueError(f"camera {role} has no ROS topic")
            self._subscriptions.append(
                self.node.create_subscription(self.Image, topic, self._callback(role), qos)
            )

        gate_cfg = {
            "enabled": True,
            "topic": "/tcb705_hybrid/recording_active",
            "stale_sec": 1.0,
            "require_capture_active": True,
            **recording_gate,
        }
        self.capture_gate_required = bool(gate_cfg["enabled"] and gate_cfg["require_capture_active"])
        self.recording_gate_topic = str(gate_cfg["topic"])
        self._gate = RecordingGate(
            gate_cfg["enabled"], gate_cfg["stale_sec"], gate_cfg["require_capture_active"]
        )
        if self._gate.enabled:
            gate_qos = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                history=HistoryPolicy.KEEP_LAST,
            )
            self._subscriptions.append(
                self.node.create_subscription(
                    self.Bool, self.recording_gate_topic, self._gate_callback, gate_qos
                )
            )

        topics = {**self.DEFAULT_RECORDING_TOPICS, **recording_topics}
        self._joint16_pub = self.node.create_publisher(
            self.Float64MultiArray, str(topics["joint_state_16d"]), 10
        )
        self._eef16_pub = self.node.create_publisher(
            self.Float64MultiArray, str(topics["eef_pose_16d"]), 10
        )
        self._joint_pub = self.node.create_publisher(
            self.JointState, str(topics["legacy_joint_state"]), 10
        )
        self._left_pose_pub = self.node.create_publisher(
            self.Float64MultiArray, str(topics["legacy_left_pose"]), 10
        )
        self._right_pose_pub = self.node.create_publisher(
            self.Float64MultiArray, str(topics["legacy_right_pose"]), 10
        )
        self._left_opening_pub = self.node.create_publisher(
            self.Float32, str(topics["legacy_left_opening"]), 10
        )
        self._right_opening_pub = self.node.create_publisher(
            self.Float32, str(topics["legacy_right_opening"]), 10
        )

        home_cfg = {
            "enabled": True,
            "service": "/tcb705_hybrid/return_home",
            "status_topic": "/tcb705_hybrid/return_home_status",
            **return_home,
        }
        self.return_home_enabled = bool(home_cfg["enabled"])
        self.return_home_service = str(home_cfg["service"])
        self.return_home_status_topic = str(home_cfg["status_topic"])
        home_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
        )
        self._home_status_pub = self.node.create_publisher(
            self.String, self.return_home_status_topic, home_qos
        )
        self._home_handler: Callable[[], tuple[bool, str]] | None = None
        self._home_service = self.node.create_service(
            self.Trigger, self.return_home_service, self._return_home_callback
        )
        self.publish_return_home_status("idle")
        self.process: subprocess.Popen[str] | None = None

    def _gate_callback(self, message: Any) -> None:
        self._gate.update(bool(message.data))

    def recording_active(self) -> bool:
        return self._gate.active()

    def set_return_home_handler(self, handler: Callable[[], tuple[bool, str]]) -> None:
        self._home_handler = handler

    def _return_home_callback(self, _request: Any, response: Any) -> Any:
        if not self.return_home_enabled:
            response.success = False
            response.message = "return-home service is disabled"
        elif self._home_handler is None:
            response.success = False
            response.message = "RTC bridge return-home handler is not ready"
        else:
            try:
                response.success, response.message = self._home_handler()
            except Exception as exc:
                response.success = False
                response.message = f"return-home request failed: {exc}"
        return response

    def publish_return_home_status(self, status: str) -> None:
        message = self.String()
        message.data = str(status)
        self._home_status_pub.publish(message)

    def spin_once(self, timeout_sec: float = 0.0) -> None:
        with self._spin_lock:
            self.rclpy.spin_once(self.node, timeout_sec=max(0.0, float(timeout_sec)))

    def publish_robot_state(self, joint_state16: Any, eef_state16_wxyz: Any) -> None:
        state = np.asarray(joint_state16, dtype=np.float64).reshape(16)
        eef = np.asarray(eef_state16_wxyz, dtype=np.float64).reshape(16)
        if not np.all(np.isfinite(state)) or not np.all(np.isfinite(eef)):
            raise ValueError("recording state contains NaN or inf")

        joint16 = self.Float64MultiArray()
        joint16.data = state.astype(float).tolist()
        self._joint16_pub.publish(joint16)
        eef16 = self.Float64MultiArray()
        eef16.data = eef.astype(float).tolist()
        self._eef16_pub.publish(eef16)

        joint = self.JointState()
        joint.header.stamp = self.node.get_clock().now().to_msg()
        joint.name = [
            *[f"left_tl_robot_joint{i}" for i in range(1, 8)],
            *[f"right_tl_robot_joint{i}" for i in range(1, 8)],
        ]
        joint.position = [*state[:7].tolist(), *state[8:15].tolist()]
        self._joint_pub.publish(joint)

        for publisher, start in ((self._left_pose_pub, 0), (self._right_pose_pub, 8)):
            pose = self.Float64MultiArray()
            # Legacy data_to_hdf5_double expects xyz + quaternion xyzw.
            pose.data = [
                *eef[start : start + 3].tolist(),
                *eef[start + 4 : start + 7].tolist(),
                float(eef[start + 3]),
            ]
            publisher.publish(pose)
        left_opening = self.Float32()
        left_opening.data = float(np.clip(state[7] * 1000.0, 0.0, 1000.0))
        self._left_opening_pub.publish(left_opening)
        right_opening = self.Float32()
        right_opening.data = float(np.clip(state[15] * 1000.0, 0.0, 1000.0))
        self._right_opening_pub.publish(right_opening)

    def _callback(self, role: str):
        def receive(message: Any) -> None:
            try:
                encoding = str(message.encoding).lower()
                if encoding not in ("rgb8", "bgr8"):
                    raise ValueError(f"unsupported encoding {message.encoding!r}")
                width, height, step = int(message.width), int(message.height), int(message.step)
                if width <= 0 or height <= 0 or step < width * 3:
                    raise ValueError(f"invalid Image {width}x{height}, step={step}")
                raw = np.frombuffer(message.data, dtype=np.uint8)
                if raw.size < height * step:
                    raise ValueError(f"Image data too short: {raw.size} < {height * step}")
                image = raw[: height * step].reshape(height, step)[:, : width * 3]
                image = image.reshape(height, width, 3)
                if encoding == "bgr8":
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                self._latest[role] = (time.monotonic(), np.ascontiguousarray(image))
                self._decode_errors.pop(role, None)
            except Exception as exc:
                self._decode_errors[role] = str(exc)

        return receive

    def _launch_command(self) -> str:
        by_role = {str(camera["role"]): camera for camera in self.cameras}
        arguments: list[str] = []
        for role in ("global", "left_wrist", "right_wrist"):
            camera = by_role[role]
            profile = f"{int(camera['width'])}x{int(camera['height'])}x{int(camera['fps'])}"
            arguments.extend(
                (f"{role}_serial:='{camera['serial']}'", f"{role}_profile:={profile}")
            )
        return "\n".join(
            (
                "set -e",
                f"source {shlex.quote(f'/opt/ros/{self.ros_distro}/setup.bash')}",
                f"source {shlex.quote(str(self.workspace_setup))}",
                "export ROS_LOG_DIR=${ROS_LOG_DIR:-/tmp/tcb705-rtc-ros-log}",
                f"exec ros2 launch {shlex.quote(str(self.launch_file))} "
                + " ".join(shlex.quote(value) for value in arguments),
            )
        )

    def _stop_launch(self) -> None:
        if self.process is None:
            return
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=3.0)
            except ProcessLookupError:
                pass
        self.process = None

    def start(self) -> None:
        last_error: Exception | None = None
        for attempt in range(1, self.start_retries + 1):
            try:
                print(f"ROS RealSense startup round {attempt}/{self.start_retries}", flush=True)
                self.process = subprocess.Popen(
                    ["/bin/bash", "-lc", self._launch_command()],
                    start_new_session=True,
                    text=True,
                )
                pending = {str(camera["role"]) for camera in self.cameras}
                deadline = time.monotonic() + self.topic_wait_timeout_sec
                while pending and time.monotonic() < deadline:
                    if self.process.poll() is not None:
                        raise RuntimeError(f"ROS camera launch exited: rc={self.process.returncode}")
                    self.spin_once(timeout_sec=0.1)
                    pending = {role for role in pending if role not in self._latest}
                if pending:
                    details = "; ".join(
                        f"{role}: {self._decode_errors.get(role, 'no Image message')}"
                        for role in sorted(pending)
                    )
                    raise RuntimeError(f"camera topic timeout ({details})")
                print("ROS RealSense topics ready: global, left_wrist, right_wrist", flush=True)
                return
            except Exception as exc:
                last_error = exc
                self._stop_launch()
                if attempt < self.start_retries:
                    time.sleep(self.reopen_delay_sec)
        raise RuntimeError(f"failed to start ROS RealSense topics: {last_error}") from last_error

    def frames(self) -> dict[str, np.ndarray]:
        deadline = time.monotonic() + 3.0
        while True:
            self.spin_once(timeout_sec=0.03)
            now = time.monotonic()
            missing = [
                str(camera["role"])
                for camera in self.cameras
                if str(camera["role"]) not in self._latest
                or now - self._latest[str(camera["role"])][0] > self.max_camera_age_sec
            ]
            if not missing:
                break
            if now >= deadline:
                raise RuntimeError(f"ROS camera frame timeout: {missing}")
        result: dict[str, np.ndarray] = {}
        for camera in self.cameras:
            role = str(camera["role"])
            rgb = self._latest[role][1]
            crop = camera.get("crop")
            if crop is not None:
                x, y, width, height = [int(value) for value in crop]
                rgb = rgb[y : y + height, x : x + width]
                if rgb.size == 0:
                    raise RuntimeError(f"invalid crop for {role}: {crop}")
            result[str(camera["feature_key"])] = resize_rgb_for_policy(
                rgb, self.image_size, self.image_resize_mode
            )
        return result

    def close(self) -> None:
        self._stop_launch()
        try:
            self.node.destroy_node()
        finally:
            if self._owns_context:
                self.rclpy.shutdown()


class RosRobotStatePublisher:
    """Repeat the newest actual SDK/FK sample at the old recorder's 90 Hz rate."""

    def __init__(self, rig: RosTopicRig, publish_hz: float) -> None:
        self.rig = rig
        self.publish_hz = max(1.0, float(publish_hz))
        self._lock = threading.Lock()
        self._joint: np.ndarray | None = None
        self._eef: np.ndarray | None = None
        self._running = False
        self._thread: threading.Thread | None = None

    def update(self, joint_state: Any, eef_state: Any) -> None:
        joint = np.asarray(joint_state, dtype=np.float64).reshape(16)
        eef = np.asarray(eef_state, dtype=np.float64).reshape(16)
        with self._lock:
            self._joint = joint.copy()
            self._eef = eef.copy()

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="rtc-ros-state-publisher")
        self._thread.start()

    def _run(self) -> None:
        period = 1.0 / self.publish_hz
        next_tick = time.monotonic()
        while self._running:
            with self._lock:
                joint = None if self._joint is None else self._joint.copy()
                eef = None if self._eef is None else self._eef.copy()
            if joint is not None and eef is not None:
                self.rig.publish_robot_state(joint, eef)
            next_tick += period
            time.sleep(max(0.0, next_tick - time.monotonic()))
            if next_tick < time.monotonic() - period:
                next_tick = time.monotonic()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
