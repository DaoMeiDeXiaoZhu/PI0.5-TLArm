#!/usr/bin/env python3
"""
使用 3D 鼠标进行 TCB710 单臂最小数据采集。

第一版目标：
- 3D 鼠标控制关节空间遥操作
- 两个按钮控制夹爪开 / 闭
- 同步保存：
  - 双相机图像
  - 当前关节状态
  - 当前动作目标
  - 时间戳
  - 3D 鼠标原始输入

当前数据不是正式 LeRobot 数据集格式。
先用于录 1 条最小 episode 并检查内容是否正确。
"""

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import importlib.util
import json
import math
import os
import select
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Dict, List, Optional


COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python"
REQUIRED_LD_DIR = "/home/ubuntu/miniconda3/envs/tcb705/lib"
BASE_DIR = Path(__file__).resolve().parent
STEP1_SCRIPT = BASE_DIR / "05_step1_arm_gripper_integration_test.py"
STEP2_SCRIPT = BASE_DIR / "06_step2_dual_d435_stability_test.py"

DEFAULT_SPACEMOUSE_DEVICE = "/dev/input/by-id/usb-3Dconnexion_SpaceMouse_Wireless_BT-event-joystick"
DEFAULT_EPISODE_ROOT = BASE_DIR / "teleop_episodes"

CONTROL_HZ = 20.0
RECORD_HZ = 10.0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
SERVOJ_PORT = "7000"

SPACEMOUSE_DEADZONE = 0.12
SPACEMOUSE_FILTER_ALPHA = 0.25
MAX_CONTROL_DT_SEC = 0.1
CAMERA_WARMUP_TIMEOUT_SEC = 8.0
CAMERA_OPEN_ATTEMPTS = 4
CAMERA_STARTUP_SETTLE_SEC = 0.35
CAMERA_RETRY_DELAY_SEC = 1
MAX_CONSECUTIVE_CAMERA_MISSES = 20
JOINT_SPEED_DEG_PER_SEC = [8.0, 8.0, 8.0, 10.0, 10.0, 10.0, 0.0]

GRIPPER_OPEN_BUTTON = 256   # BTN_0
GRIPPER_CLOSE_BUTTON = 257  # BTN_1

SERVOJ_VMAX = [40.0] * 7
SERVOJ_AMAX = [3000.0] * 7
SERVOJ_JMAX = [50000.0] * 7

AXIS_CODE_TO_NAME = {
    0: "ABS_X",
    1: "ABS_Y",
    2: "ABS_Z",
    3: "ABS_RX",
    4: "ABS_RY",
    5: "ABS_RZ",
}

AXIS_NAME_TO_INDEX = {
    "ABS_X": 0,
    "ABS_Y": 1,
    "ABS_Z": 2,
    "ABS_RX": 3,
    "ABS_RY": 4,
    "ABS_RZ": 5,
}


def ensure_combined_runtime() -> None:
    current_python = os.path.realpath(sys.executable)
    target_python = os.path.realpath(COMBINED_PYTHON)
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")

    if current_python == target_python and REQUIRED_LD_DIR in current_ld:
        return

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        f"{REQUIRED_LD_DIR}:{current_ld}" if current_ld else REQUIRED_LD_DIR
    )
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env["_TCB705_PY310_BOOTSTRAPPED"] = "1"
    os.execvpe(COMBINED_PYTHON, [COMBINED_PYTHON, *sys.argv], env)


ensure_combined_runtime()

from evdev import InputDevice, ecodes  # noqa: E402
from PIL import Image  # noqa: E402
import numpy as np  # noqa: E402


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模块: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


step1 = load_module("step1_module", STEP1_SCRIPT)
step2 = load_module("step2_module", STEP2_SCRIPT)


@dataclass
class AxisCalibration:
    minimum: int
    maximum: int
    center: float

    def normalize(self, value: int) -> float:
        if value >= self.center:
            denom = max(self.maximum - self.center, 1.0)
        else:
            denom = max(self.center - self.minimum, 1.0)
        norm = float(value - self.center) / float(denom)
        return max(-1.0, min(1.0, norm))


def build_axis_calibration(device: InputDevice) -> Dict[str, AxisCalibration]:
    calibrations: Dict[str, AxisCalibration] = {}
    for code, name in AXIS_CODE_TO_NAME.items():
        info = device.absinfo(code)
        if info is None:
            continue
        center = (float(info.min) + float(info.max)) / 2.0
        calibrations[name] = AxisCalibration(
            minimum=int(info.min),
            maximum=int(info.max),
            center=center,
        )
    return calibrations


def apply_deadzone(value: float, deadzone: float = SPACEMOUSE_DEADZONE) -> float:
    if abs(value) < deadzone:
        return 0.0
    scale = (abs(value) - deadzone) / max(1.0 - deadzone, 1e-6)
    return math.copysign(scale, value)


def safe_name_timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def save_rgb_image(path: Path, rgb_array: np.ndarray) -> None:
    Image.fromarray(rgb_array).save(path, format="JPEG", quality=90)


def drain_latest_frame(handle) -> Optional[object]:
    latest = None
    while True:
        frame = handle.queue.poll_for_frame()
        if not frame:
            break
        latest = frame
    return latest


def wait_for_camera_pair(top_handle, wrist_handle) -> None:
    deadline = time.monotonic() + CAMERA_WARMUP_TIMEOUT_SEC
    top_seen = False
    wrist_seen = False

    while time.monotonic() < deadline:
        if drain_latest_frame(top_handle) is not None:
            top_seen = True
        if drain_latest_frame(wrist_handle) is not None:
            wrist_seen = True
        if top_seen and wrist_seen:
            print("双相机预检通过：top / wrist 均已收到图像。")
            return
        time.sleep(0.01)

    missing = []
    if not top_seen:
        missing.append("top")
    if not wrist_seen:
        missing.append("wrist")
    raise RuntimeError(f"双相机预检失败，未收到图像: {', '.join(missing)}")


def wait_for_first_frame(handle, timeout_sec: float) -> None:
    deadline = time.monotonic() + timeout_sec
    last_error: Optional[Exception] = None

    while time.monotonic() < deadline:
        frame = drain_latest_frame(handle)
        if frame is not None:
            return

        try:
            frame = handle.queue.wait_for_frame(250)
        except Exception as exc:
            last_error = exc
            time.sleep(0.02)
            continue

        if frame is not None:
            return

    if last_error is not None:
        raise RuntimeError(f"{handle.role} 相机等待首帧失败: {last_error}") from last_error
    raise RuntimeError(f"{handle.role} 相机等待首帧超时")


def close_camera_quietly(handle) -> None:
    try:
        step2.close_camera(handle)
    except Exception:
        pass


def make_episode_dirs(root: Path) -> Dict[str, Path]:
    episode_dir = root / safe_name_timestamp()
    images_top = episode_dir / "images" / "top"
    images_wrist = episode_dir / "images" / "wrist"
    episode_dir.mkdir(parents=True, exist_ok=True)
    images_top.mkdir(parents=True, exist_ok=True)
    images_wrist.mkdir(parents=True, exist_ok=True)
    return {
        "episode": episode_dir,
        "top": images_top,
        "wrist": images_wrist,
    }


def read_spacemouse_events(
    device: InputDevice,
    axis_values: Dict[str, int],
    button_states: Dict[int, int],
) -> List[Dict[str, int]]:
    events_out = []
    ready, _, _ = select.select([device.fd], [], [], 0)
    if not ready:
        return events_out

    for event in device.read():
        if event.type == ecodes.EV_ABS:
            name = AXIS_CODE_TO_NAME.get(event.code)
            if name is not None:
                axis_values[name] = int(event.value)
                events_out.append(
                    {"type": "abs", "code": int(event.code), "name": name, "value": int(event.value)}
                )
        elif event.type == ecodes.EV_KEY:
            button_states[int(event.code)] = int(event.value)
            events_out.append(
                {
                    "type": "key",
                    "code": int(event.code),
                    "name": ecodes.KEY.get(event.code, str(event.code)),
                    "value": int(event.value),
                }
            )
    return events_out


def compute_joint_action(
    current_target: List[float],
    normalized_axes: Dict[str, float],
    dt: float,
    joint_limits: List[tuple],
) -> List[float]:
    next_target = current_target.copy()
    axis_order = ["ABS_X", "ABS_Y", "ABS_Z", "ABS_RX", "ABS_RY", "ABS_RZ"]

    for joint_idx, axis_name in enumerate(axis_order):
        delta = normalized_axes.get(axis_name, 0.0) * JOINT_SPEED_DEG_PER_SEC[joint_idx] * dt
        next_target[joint_idx] += delta

    for idx, limits in enumerate(joint_limits):
        low, high = limits
        next_target[idx] = min(max(next_target[idx], low), high)

    return next_target


def filter_dominant_axis(
    normalized_axes: Dict[str, float],
    filtered_axes: Dict[str, float],
) -> Dict[str, float]:
    for axis_name, value in normalized_axes.items():
        previous = filtered_axes.get(axis_name, 0.0)
        filtered_axes[axis_name] = (
            SPACEMOUSE_FILTER_ALPHA * value
            + (1.0 - SPACEMOUSE_FILTER_ALPHA) * previous
        )

    dominant_axis = max(filtered_axes, key=lambda name: abs(filtered_axes[name]))
    dominant_value = filtered_axes[dominant_axis]
    return {
        axis_name: dominant_value if axis_name == dominant_axis else 0.0
        for axis_name in filtered_axes
    }


def open_cameras():
    last_error: Optional[Exception] = None

    for attempt in range(1, CAMERA_OPEN_ATTEMPTS + 1):
        top_handle = None
        wrist_handle = None
        try:
            print(f"双相机启动尝试 {attempt}/{CAMERA_OPEN_ATTEMPTS}")
            devices = step2.enumerate_devices()
            top_info = devices.get(step2.TOP_SERIAL)
            wrist_info = devices.get(step2.WRIST_SERIAL)
            if top_info is None or wrist_info is None:
                raise RuntimeError("未找到 top 或 wrist 相机。")

            print(
                f"  top   serial={step2.TOP_SERIAL}, usb={top_info['usb_type']}\n"
                f"  wrist serial={step2.WRIST_SERIAL}, usb={wrist_info['usb_type']}"
            )

            top_handle = step2.open_camera(
                "top",
                step2.TOP_SERIAL,
                top_info,
                CAMERA_WIDTH,
                CAMERA_HEIGHT,
                CAMERA_FPS,
            )
            step2.maybe_improve_color_sensor(top_handle.sensor)
            time.sleep(CAMERA_STARTUP_SETTLE_SEC)
            wait_for_first_frame(top_handle, CAMERA_WARMUP_TIMEOUT_SEC)
            print("  top 首帧正常。")

            wrist_handle = step2.open_camera(
                "wrist",
                step2.WRIST_SERIAL,
                wrist_info,
                CAMERA_WIDTH,
                CAMERA_HEIGHT,
                CAMERA_FPS,
            )
            step2.maybe_improve_color_sensor(wrist_handle.sensor)
            time.sleep(CAMERA_STARTUP_SETTLE_SEC)
            wait_for_first_frame(wrist_handle, CAMERA_WARMUP_TIMEOUT_SEC)
            print("  wrist 首帧正常。")

            wait_for_camera_pair(top_handle, wrist_handle)
            return top_handle, wrist_handle
        except Exception as exc:
            last_error = exc
            print(f"  双相机启动失败: {exc}")
            if wrist_handle is not None:
                close_camera_quietly(wrist_handle)
                wrist_handle = None
            if top_handle is not None:
                close_camera_quietly(top_handle)
                top_handle = None
            gc.collect()
            if attempt < CAMERA_OPEN_ATTEMPTS:
                retry_delay = CAMERA_RETRY_DELAY_SEC + 0.75 * (attempt - 1)
                print(f"  关闭相机并等待 {retry_delay:.1f} 秒后重试。")
                time.sleep(retry_delay)

    raise RuntimeError(f"双相机连续 {CAMERA_OPEN_ATTEMPTS} 次启动失败: {last_error}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Use a 3D mouse to teleoperate TCB710 and record a minimal episode."
    )
    parser.add_argument(
        "--spacemouse-device",
        default=DEFAULT_SPACEMOUSE_DEVICE,
        help="evdev path for the 3D mouse",
    )
    parser.add_argument(
        "--episode-root",
        default=str(DEFAULT_EPISODE_ROOT),
        help="output directory for recorded episodes",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    socket_fd = -1
    servoj_fd = -1
    servo_enabled = False
    powered_on = False
    servoj_opened = False
    top_handle = None
    wrist_handle = None
    gripper_executor: Optional[ThreadPoolExecutor] = None
    gripper_future: Optional[Future] = None

    try:
        print("=" * 72)
        print("TCB710 3D 鼠标最小数据采集")
        print("控制方式：3D 鼠标 6 轴 -> J1..J6，J7 当前版本固定不动")
        print("按钮映射：BTN_0 打开夹爪，BTN_1 闭合夹爪")
        print("结束方式：Ctrl+C 结束并保存当前 episode")
        print("=" * 72)

        spacemouse_device = str(args.spacemouse_device)
        episode_root = Path(args.episode_root).expanduser().resolve()

        if not os.path.exists(spacemouse_device):
            raise RuntimeError(f"3D 鼠标设备不存在: {spacemouse_device}")

        device = InputDevice(spacemouse_device)
        axis_calib = build_axis_calibration(device)
        axis_values = {name: 0 for name in AXIS_NAME_TO_INDEX}
        filtered_axes = {name: 0.0 for name in AXIS_NAME_TO_INDEX}
        button_states: Dict[int, int] = {}
        print(f"3D 鼠标设备: {device.path} | {device.name}")

        episode_dirs = make_episode_dirs(episode_root)
        records_path = episode_dirs["episode"] / "records.jsonl"
        metadata_path = episode_dirs["episode"] / "metadata.json"

        socket_fd = step1.nrc.connect_robot(step1.ROBOT_IP, step1.CONTROL_PORT)
        if socket_fd <= 0:
            raise RuntimeError(f"机械臂连接失败，socket_fd={socket_fd}")
        print(f"机械臂连接成功: socket_fd={socket_fd}")

        current_joints = step1.read_current_position(socket_fd, 0, "当前关节坐标")
        joint_limits = []
        for joint_id in range(1, len(current_joints) + 1):
            limits = step1.read_joint_soft_limits(socket_fd, joint_id)
            if limits is None:
                raise RuntimeError(f"读取 J{joint_id} 软件限位失败。")
            joint_limits.append(limits)

        target_joints = current_joints.copy()
        commanded_gripper = 1.0  # 1=open, 0=close

        step1.confirm_or_abort(
            "1",
            "\n确认进入采集流程，输入 1 才继续: ",
        )
        servo_enabled, powered_on = step1.ensure_robot_ready(socket_fd)

        step1.confirm_or_abort(
            "2",
            "\n确认开始录制 episode，输入 2 才开始: ",
        )

        top_handle, wrist_handle = open_cameras()
        print("双相机已打开。")

        servoj_fd = step1.nrc.connect_robot(step1.ROBOT_IP, SERVOJ_PORT)
        if servoj_fd <= 0:
            raise RuntimeError(f"servoJ 端口连接失败，socket_fd={servoj_fd}")
        print(f"servoJ 端口连接成功: {step1.ROBOT_IP}:{SERVOJ_PORT}, socket_fd={servoj_fd}")

        open_ret = step1.nrc.open_servoJ(servoj_fd, SERVOJ_VMAX, SERVOJ_AMAX, SERVOJ_JMAX)
        step1.require_success(open_ret, "打开 servoJ")
        servoj_opened = True
        print("servoJ 已打开。")

        initial_ret = step1.nrc.set_servoJ_pos(servoj_fd, target_joints)
        step1.require_success(initial_ret, "发送 servoJ 初始保持目标")

        metadata = {
            "schema_version": 1,
            "control_mode": "spacemouse_joint_teleop_v1",
            "spacemouse_device": spacemouse_device,
            "image_keys": ["top", "wrist"],
            "state_dim": 8,
            "action_dim": 8,
            "joint_axis_mapping": {
                "ABS_X": "J1",
                "ABS_Y": "J2",
                "ABS_Z": "J3",
                "ABS_RX": "J4",
                "ABS_RY": "J5",
                "ABS_RZ": "J6",
                "J7": "fixed",
            },
            "gripper_buttons": {
                "open": GRIPPER_OPEN_BUTTON,
                "close": GRIPPER_CLOSE_BUTTON,
            },
            "camera_serials": {
                "top": step2.TOP_SERIAL,
                "wrist": step2.WRIST_SERIAL,
            },
            "camera_resolution": [CAMERA_WIDTH, CAMERA_HEIGHT],
            "camera_fps": CAMERA_FPS,
            "control_hz": CONTROL_HZ,
            "record_hz": RECORD_HZ,
            "spacemouse_deadzone": SPACEMOUSE_DEADZONE,
            "spacemouse_filter_alpha": SPACEMOUSE_FILTER_ALPHA,
            "dominant_axis_only": True,
            "joint_speed_deg_per_sec": JOINT_SPEED_DEG_PER_SEC,
        }
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

        frame_index = 0
        start_time = time.time()
        last_loop = start_time
        last_record = start_time
        consecutive_camera_misses = 0
        gripper_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gripper")

        print("\n开始录制。Ctrl+C 结束。")

        with records_path.open("w", encoding="utf-8") as records_file:
            while True:
                now = time.time()
                dt = min(max(now - last_loop, 0.0), MAX_CONTROL_DT_SEC)
                last_loop = now

                event_batch = read_spacemouse_events(device, axis_values, button_states)

                normalized_axes = {}
                for axis_name in AXIS_NAME_TO_INDEX:
                    raw_value = axis_values.get(axis_name, 0)
                    calib = axis_calib.get(axis_name)
                    if calib is None:
                        normalized_axes[axis_name] = 0.0
                        continue
                    normalized_axes[axis_name] = apply_deadzone(calib.normalize(raw_value))

                control_axes = filter_dominant_axis(normalized_axes, filtered_axes)

                if gripper_future is not None and gripper_future.done():
                    gripper_future.result()
                    gripper_future = None

                open_pressed = any(
                    event["type"] == "key"
                    and event["code"] == GRIPPER_OPEN_BUTTON
                    and event["value"] == 1
                    for event in event_batch
                )
                close_pressed = any(
                    event["type"] == "key"
                    and event["code"] == GRIPPER_CLOSE_BUTTON
                    and event["value"] == 1
                    for event in event_batch
                )

                if open_pressed and gripper_future is None:
                    gripper_future = gripper_executor.submit(step1.gripper_open)
                    commanded_gripper = 1.0
                if close_pressed and gripper_future is None:
                    gripper_future = gripper_executor.submit(step1.gripper_close)
                    commanded_gripper = 0.0

                target_joints = compute_joint_action(target_joints, control_axes, dt, joint_limits)
                servo_ret = step1.nrc.set_servoJ_pos(servoj_fd, target_joints)
                step1.require_success(servo_ret, "发送 servoJ 目标")

                if now - last_record >= 1.0 / RECORD_HZ:
                    actual_joints = step1.read_current_position(socket_fd, 0, "当前关节坐标")
                    top_frame = drain_latest_frame(top_handle)
                    wrist_frame = drain_latest_frame(wrist_handle)

                    if top_frame is None or wrist_frame is None:
                        consecutive_camera_misses += 1
                        if consecutive_camera_misses >= MAX_CONSECUTIVE_CAMERA_MISSES:
                            raise RuntimeError(
                                "双相机连续缺帧，停止录制，禁止生成单路相机 episode。"
                            )
                        last_record = now
                        continue

                    consecutive_camera_misses = 0
                    top_array = np.asanyarray(top_frame.get_data())
                    wrist_array = np.asanyarray(wrist_frame.get_data())
                    top_path = episode_dirs["top"] / f"{frame_index:06d}.jpg"
                    wrist_path = episode_dirs["wrist"] / f"{frame_index:06d}.jpg"
                    save_rgb_image(top_path, top_array)
                    save_rgb_image(wrist_path, wrist_array)

                    image_paths = {
                        "top": str(top_path.relative_to(episode_dirs["episode"])),
                        "wrist": str(wrist_path.relative_to(episode_dirs["episode"])),
                    }
                    image_timestamps_ms = {
                        "top": float(top_frame.get_timestamp()),
                        "wrist": float(wrist_frame.get_timestamp()),
                    }

                    record = {
                        "frame_index": frame_index,
                        "timestamp_wall_sec": now,
                        "elapsed_sec": now - start_time,
                        "observation": {
                            "state": actual_joints + [commanded_gripper],
                            "images": image_paths,
                            "image_timestamps_ms": image_timestamps_ms,
                        },
                        "action": target_joints + [commanded_gripper],
                        "spacemouse": {
                            "normalized_axes": normalized_axes,
                            "control_axes": control_axes,
                            "raw_axes": axis_values.copy(),
                            "buttons": button_states.copy(),
                            "events": event_batch,
                        },
                    }
                    records_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    records_file.flush()

                    frame_index += 1
                    last_record = now

                sleep_time = max(0.0, (1.0 / CONTROL_HZ) - (time.time() - now))
                if sleep_time > 0:
                    time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，结束本次 episode。")
        return 0

    except Exception as exc:
        print(f"\n采集中止: {exc}")
        print("若机械臂发生异常运动，请立即按物理急停。")
        return 1

    finally:
        if gripper_future is not None:
            try:
                gripper_future.result(timeout=5.0)
            except Exception as exc:
                print(f"夹爪后台命令异常: {exc}")

        if gripper_executor is not None:
            gripper_executor.shutdown(wait=False, cancel_futures=True)

        if servoj_opened and servoj_fd > 0:
            try:
                step1.nrc.close_servoJ(servoj_fd)
                print("servoJ 已关闭。")
            except Exception as exc:
                print(f"关闭 servoJ 异常: {exc}")

        if servoj_fd > 0:
            try:
                step1.nrc.disconnect_robot(servoj_fd)
                print("已断开 servoJ 7000 端口连接。")
            except Exception as exc:
                print(f"断开 servoJ 连接异常: {exc}")

        if top_handle is not None:
            try:
                step2.close_camera(top_handle)
            except Exception as exc:
                print(f"关闭 top 相机异常: {exc}")

        if wrist_handle is not None:
            try:
                step2.close_camera(wrist_handle)
            except Exception as exc:
                print(f"关闭 wrist 相机异常: {exc}")

        if socket_fd > 0:
            print("说明：本采集脚本结束时不再尝试软件停伺服，只关闭 servoJ 并断开连接。")
            try:
                step1.nrc.disconnect_robot(socket_fd)
                print("已断开控制器连接。")
            except Exception as exc:
                print(f"断开连接调用异常: {exc}")


if __name__ == "__main__":
    sys.exit(main())
