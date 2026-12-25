#!/usr/bin/env python3
"""Power off the TCB arm servo and switch back to teach mode."""

from __future__ import annotations

import argparse
import os
import sys
import time


ROBOT_IP = "198.51.100.15"
CONTROL_PORT = "6001"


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
    1: "SERVO_READY",
    2: "SERVO_ALARM",
    3: "SERVO_RUNNING",
}


def ret_text(ret: int) -> str:
    return ERROR_TEXT.get(ret, "UNKNOWN_ERROR")


def require_success(ret: int, action: str) -> None:
    if ret != getattr(nrc, "SUCCESS", 0):
        raise RuntimeError(f"{action} failed: ret={ret} ({ret_text(ret)})")


def read_scalar(func_name: str, socket_fd: int) -> int:
    result = getattr(nrc, func_name)(socket_fd, 0)
    if not isinstance(result, list) or len(result) < 2:
        raise RuntimeError(f"{func_name} returned unexpected value: {result}")
    require_success(result[0], func_name)
    return int(result[1])


def read_state(socket_fd: int, label: str) -> tuple[int, int]:
    mode = read_scalar("get_current_mode", socket_fd)
    servo = read_scalar("get_servo_state", socket_fd)
    print(f"{label}: mode={mode} (0=teach,1=remote,2=run), servo={servo} (0=stop,1=ready,2=alarm,3=run)")
    return mode, servo


def confirm_or_abort(args: argparse.Namespace) -> None:
    if args.yes:
        return
    answer = input("Type POWER_OFF_SERVO after confirming the robot can be powered off: ").strip()
    if answer != "POWER_OFF_SERVO":
        raise RuntimeError("Canceled by user.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes", action="store_true", help="skip confirmation prompt")
    args = parser.parse_args()

    socket_fd = -1
    try:
        confirm_or_abort(args)
        socket_fd = nrc.connect_robot(ROBOT_IP, CONTROL_PORT)
        if socket_fd <= 0:
            raise RuntimeError(f"connect_robot failed: socket_fd={socket_fd}")

        print(f"Controller connected: socket_fd={socket_fd}")
        mode, servo = read_state(socket_fd, "Before")

        if servo == 2:
            ret = nrc.clear_error(socket_fd)
            print(f"clear_error ret={ret} ({ret_text(ret)})")
            time.sleep(0.5)
            mode, servo = read_state(socket_fd, "After clear_error")

        if mode != 0:
            require_success(nrc.set_current_mode(socket_fd, 0), "set_current_mode(0)")
            time.sleep(1.0)
            mode, servo = read_state(socket_fd, "After set_current_mode(0)")

        if servo == 3:
            raise RuntimeError("Servo is still running after switching to teach mode.")

        if servo == 1:
            require_success(nrc.set_servo_state(socket_fd, 0), "set_servo_state(0)")
            time.sleep(0.5)
        elif servo == 0:
            print("Servo is already stopped.")
        else:
            raise RuntimeError(f"Servo is not in a stoppable state: servo={servo}")

        mode, servo = read_state(socket_fd, "After")
        if mode != 0 or servo != 0:
            raise RuntimeError(f"Power-off not confirmed: mode={mode}, servo={servo}")

        print("Servo is powered off and controller is in teach mode.")
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 1
    except Exception as exc:
        print(f"\nPower-off failed: {exc}")
        return 1
    finally:
        if socket_fd > 0:
            nrc.disconnect_robot(socket_fd)
            print("Controller disconnected.")


if __name__ == "__main__":
    raise SystemExit(main())
