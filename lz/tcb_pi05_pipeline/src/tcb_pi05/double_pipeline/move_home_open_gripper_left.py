#!/usr/bin/env python3
"""回到指定位置并打开夹爪."""

from __future__ import annotations

import argparse
import math
import os
import shlex
import subprocess
import sys
import time
from typing import List, Optional, Tuple


ROBOT_IP = "192.0.2.14"
CONTROL_PORT = "6001"

HOME_JOINTS = [
    0,
    0,
    0,
    0,
    0,
    -90,
    -90,
]

GLOBAL_SPEED_PERCENT = 60
MOVE_VELOCITY = 60
MOVE_ACC = 20
MOVE_DEC = 20
MOVE_PL = 0
POSE_TOLERANCE_DEG = 0.5
POLL_INTERVAL_SEC = 0.2
MOVE_TIMEOUT_SEC = 120.0

ROS_SETUP = "/opt/ros/jazzy/setup.bash"
GRIPPER_UNDERLAY_SETUP = "/home/ubuntu/lz/gripper/gripper_single/install/setup.bash"
GRIPPER_SETUP = "/home/ubuntu/lz/gripper/gripper_fh/fd_manipulator_cpp_pkg_double_hands/install/setup.bash"
GRIPPER_SERVICE = "/fd_robot/manipulator/left_Setmovemax"
GRIPPER_SERVICE_TYPE = "fd_msgs/srv/Setmovemax"
GRIPPER_ID = 1
GRIPPER_OPEN_SPEED = 300


def ensure_sdk_runtime() -> None:
    required = "libpython3.10.so.1.0"
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    if required in current_ld:
        return

    for lib_dir in (
        "/home/ubuntu/miniconda3/envs/tcb705/lib",
        "/home/ubuntu/miniconda3/pkgs/python-3.10.20-h3c07f61_0_cpython/lib",
    ):
        if os.path.exists(os.path.join(lib_dir, required)):
            os.environ["LD_LIBRARY_PATH"] = f"{lib_dir}:{current_ld}" if current_ld else lib_dir
            if os.environ.get("_TCB_SDK_BOOTSTRAPPED") != "1":
                os.environ["_TCB_SDK_BOOTSTRAPPED"] = "1"
                os.execvpe(sys.executable, [sys.executable, *sys.argv], os.environ)
            return


ensure_sdk_runtime()

import nrc_interface as nrc  # noqa: E402


ERROR_TEXT = {
    getattr(nrc, "SUCCESS", 0): "SUCCESS",
    getattr(nrc, "RECEIVE_FAILED", -1): "RECEIVE_FAILED",
    getattr(nrc, "DISCONNECT", -2): "DISCONNECT",
    getattr(nrc, "PARAM_ERR", -3): "PARAM_ERR",
    getattr(nrc, "OPERATION_NOT_ALLOWED", -4): "OPERATION_NOT_ALLOWED",
    getattr(nrc, "EXCEPTION", -5): "EXCEPTION",
    getattr(nrc, "TIMEOUT", -6): "TIMEOUT",
}


def require_success(ret: int, action: str) -> None:
    if ret != getattr(nrc, "SUCCESS", 0):
        meaning = ERROR_TEXT.get(ret, "UNKNOWN_ERROR")
        raise RuntimeError(f"{action} failed: ret={ret} ({meaning})")


def read_scalar(func_name: str, socket_fd: int) -> int:
    result = getattr(nrc, func_name)(socket_fd, 0)
    if not isinstance(result, list) or len(result) < 2:
        raise RuntimeError(f"{func_name} returned unexpected value: {result}")
    require_success(result[0], func_name)
    return int(result[1])


def read_joint_position(socket_fd: int) -> List[float]:
    values = nrc.VectorDouble()
    ret = nrc.get_current_position(socket_fd, 0, values)
    require_success(ret, "get_current_position")
    joints = [float(v) for v in values]
    if len(joints) != len(HOME_JOINTS):
        raise RuntimeError(f"Expected {len(HOME_JOINTS)} joints, got {len(joints)}")
    return joints


def read_joint_limit(socket_fd: int, joint_id: int) -> Optional[Tuple[float, float]]:
    param = nrc.RobotJointParam()
    ret = nrc.get_robot_joint_param(socket_fd, joint_id, param)
    if ret != getattr(nrc, "SUCCESS", 0):
        return None
    low = float(param.negSWLimit)
    high = float(param.posSWLimit)
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        return None
    return low, high


def validate_home(socket_fd: int) -> None:
    for joint_id, target in enumerate(HOME_JOINTS, start=1):
        limits = read_joint_limit(socket_fd, joint_id)
        if limits is None:
            raise RuntimeError(f"Could not read software limit for J{joint_id}")
        low, high = limits
        if not low <= target <= high:
            raise RuntimeError(f"HOME J{joint_id}={target:.6f} is outside [{low:.6f}, {high:.6f}]")


def send_movej(socket_fd: int, target: List[float]) -> None:
    cmd = nrc.MoveCmd()
    cmd.targetPosType = nrc.PosType_data
    cmd.targetPosValue.resize(len(target))
    for index, value in enumerate(target):
        cmd.targetPosValue[index] = value
    cmd.coord = 0
    cmd.velocity = MOVE_VELOCITY
    cmd.acc = MOVE_ACC
    cmd.dec = MOVE_DEC
    cmd.pl = MOVE_PL
    require_success(nrc.robot_movej(socket_fd, cmd), "robot_movej")


def wait_until_home(socket_fd: int) -> None:
    start = time.time()
    while True:
        current = read_joint_position(socket_fd)
        errors = [abs(a - b) for a, b in zip(current, HOME_JOINTS)]
        max_error = max(errors)
        if max_error <= POSE_TOLERANCE_DEG:
            print(f"HOME reached. max_error={max_error:.4f} deg")
            return
        if time.time() - start > MOVE_TIMEOUT_SEC:
            raise RuntimeError(f"Move HOME timed out. max_error={max_error:.4f} deg")
        print(f"\rMoving HOME... max_error={max_error:.4f} deg", end="", flush=True)
        time.sleep(POLL_INTERVAL_SEC)


def run_ros2(args: List[str], timeout_sec: float = 10.0) -> str:
    setup = (
        f"source {shlex.quote(ROS_SETUP)} && "
        f"source {shlex.quote(GRIPPER_UNDERLAY_SETUP)} && "
        f"source {shlex.quote(GRIPPER_SETUP)}"
    )
    command = setup + " && " + " ".join(shlex.quote(arg) for arg in args)
    result = subprocess.run(
        ["bash", "-lc", command],
        text=True,
        capture_output=True,
        timeout=timeout_sec,
        check=False,
        env={**os.environ, "ROS_LOG_DIR": os.environ.get("ROS_LOG_DIR", "/tmp/ros-log")},
    )
    output = (result.stdout + "\n" + result.stderr).strip()
    if result.returncode != 0:
        raise RuntimeError(output or f"ROS2 command failed: {' '.join(args)}")
    return output


def open_gripper() -> None:
    services = run_ros2(["ros2", "service", "list"], timeout_sec=5.0)
    if GRIPPER_SERVICE not in services.splitlines():
        raise RuntimeError(f"Gripper service is not available: {GRIPPER_SERVICE}")

    request = f"{{status: set_movemax, gripper_id: {GRIPPER_ID}, speed: {GRIPPER_OPEN_SPEED}}}"
    output = run_ros2(
        ["ros2", "service", "call", GRIPPER_SERVICE, GRIPPER_SERVICE_TYPE, request],
        timeout_sec=8.0,
    )
    normalized = output.lower().replace(" ", "")
    if "movemax_accepted=true" not in normalized and "movemax_accepted:true" not in normalized:
        raise RuntimeError(f"Gripper open was not accepted: {output}")
    print("Gripper open command accepted.")


def confirm_or_abort(args: argparse.Namespace) -> None:
    if args.yes:
        return
    answer = input("Type MOVE_HOME after confirming the path to HOME is clear: ").strip()
    if answer != "MOVE_HOME":
        raise RuntimeError("Canceled by user.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes", action="store_true", help="skip confirmation prompt")
    parser.add_argument("--skip-gripper", action="store_true", help="move HOME without opening the gripper")
    args = parser.parse_args()

    socket_fd = -1
    try:
        confirm_or_abort(args)
        socket_fd = nrc.connect_robot(ROBOT_IP, CONTROL_PORT)
        if socket_fd <= 0:
            raise RuntimeError(f"connect_robot failed: socket_fd={socket_fd}")

        mode = read_scalar("get_current_mode", socket_fd)
        servo = read_scalar("get_servo_state", socket_fd)
        print(f"Current mode={mode} (need 2), servo={servo} (need 3)")
        if mode != 2 or servo != 3:
            raise RuntimeError("Robot is not ready. Run servo_power_on.py first.")

        print("HOME target:", ", ".join(f"{v:.6f}" for v in HOME_JOINTS))
        print("Current joints:", ", ".join(f"{v:.6f}" for v in read_joint_position(socket_fd)))
        validate_home(socket_fd)

        require_success(nrc.set_speed(socket_fd, GLOBAL_SPEED_PERCENT), "set_speed")
        send_movej(socket_fd, HOME_JOINTS)
        wait_until_home(socket_fd)
        print("")

        if not args.skip_gripper:
            open_gripper()

        print("Move HOME complete. Servo state is left unchanged.")
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 1
    except subprocess.TimeoutExpired:
        print("\nMove-home failed: ROS2 gripper command timed out.")
        return 1
    except Exception as exc:
        print(f"\nMove-home failed: {exc}")
        return 1
    finally:
        if socket_fd > 0:
            nrc.disconnect_robot(socket_fd)
            print("Controller disconnected. Servo state is left unchanged.")


if __name__ == "__main__":
    raise SystemExit(main())
