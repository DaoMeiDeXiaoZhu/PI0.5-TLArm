#!/usr/bin/env python3
"""Run the proven VR/IK mapping as a ROS joint-target producer only.

The source teleop module is imported without modification.  Its SDK bridge is
replaced at runtime by a ROS adapter, so every resulting arm target is executed
by ``ros_local_motion_bridge.py`` instead of calling servoJ directly.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray


class RosTargetBridge:
    """Drop-in replacement for the source module's ReferenceNrcBridge."""

    def __init__(self, _sdk_python: Path, _sdk_dir: Path) -> None:
        self.node = Node("vr_local_motion_target_adapter")
        self._condition = threading.Condition()
        self._state: np.ndarray | None = None
        self._publishers = {
            side: self.node.create_publisher(
                Float64MultiArray,
                f"/tcb705_local_motion/{side}_joint_target",
                10,
            )
            for side in ("left", "right")
        }
        self.node.create_subscription(
            JointState,
            "/tcb705_local_motion/current_joint_states",
            self._on_state,
            10,
        )
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._thread = threading.Thread(
            target=self._executor.spin,
            name="vr-local-motion-state-client",
            daemon=True,
        )
        self._thread.start()

    def _on_state(self, msg: JointState) -> None:
        values = np.asarray(msg.position, dtype=np.float64)
        if values.shape != (14,) or not np.all(np.isfinite(values)):
            return
        with self._condition:
            self._state = values.copy()
            self._condition.notify_all()

    def _wait_state(self, timeout_sec: float = 10.0) -> np.ndarray:
        deadline = time.monotonic() + timeout_sec
        with self._condition:
            while self._state is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError(
                        "waiting for /tcb705_local_motion/current_joint_states"
                    )
                self._condition.wait(timeout=remaining)
            return self._state.copy()

    @staticmethod
    def _slice(side: str) -> slice:
        return slice(0, 7) if side == "left" else slice(7, 14)

    def init_arm(self, side: str, _ip: str, _speed: int) -> np.ndarray:
        return np.rad2deg(self._wait_state()[self._slice(side)])

    def get_q(self, side: str) -> np.ndarray:
        return np.rad2deg(self._wait_state()[self._slice(side)])

    def servo_j(self, side: str, q_deg: np.ndarray) -> int:
        values = np.asarray(q_deg, dtype=np.float64)
        if values.shape != (7,) or not np.all(np.isfinite(values)):
            raise ValueError(f"{side} target must be finite [7]")
        msg = Float64MultiArray()
        msg.data = [*np.deg2rad(values).astype(float).tolist(), 1.0]
        self._publishers[side].publish(msg)
        return 0

    def shutdown(self) -> None:
        # Explicit inactive edges stop new LocalMotion generation immediately.
        for publisher in self._publishers.values():
            msg = Float64MultiArray()
            msg.data = [0.0] * 7 + [0.0]
            publisher.publish(msg)
        time.sleep(0.05)
        self._executor.shutdown(timeout_sec=1.0)
        self._thread.join(timeout=1.0)
        self.node.destroy_node()


def load_source(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("tcb705_vr_target_source", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    wrapper = argparse.ArgumentParser(add_help=False)
    wrapper.add_argument(
        "--source",
        type=Path,
        default=Path(
            "/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/tl_kinematics/"
            "tl_vr_direct_sdk_teleop_dual.py"
        ),
    )
    wrapper.add_argument("--validate-only", action="store_true")
    args, remaining = wrapper.parse_known_args()
    source = args.source.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    module = load_source(source)
    required = ("ReferenceNrcBridge", "VrDirectSdkTeleopNode", "main")
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise RuntimeError(f"VR source contract changed; missing {missing}")
    if args.validate_only:
        print(f"VALID: VR source can be adapted to LocalMotion: {source}")
        return
    module.ReferenceNrcBridge = RosTargetBridge
    sys.argv = [str(source), *remaining]
    module.main()


if __name__ == "__main__":
    main()
