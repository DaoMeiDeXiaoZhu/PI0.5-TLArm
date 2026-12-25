#!/usr/bin/env python3
"""
第二步：双 D435 稳定性测试

目标：
1. 固定 top / wrist 两个 serial
2. 连续取流指定时长
3. 统计超时、时间戳间隔、估计掉帧
4. 可选保存两张首帧快照，便于核对角色是否写反

实现说明：
- 不再使用 pipeline 轮询两台相机
- 改为每台相机直接打开 color sensor，并用 frame_queue 收帧
- 这更适合双相机并发检测，也更容易看清是哪一路本身不稳定
"""

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


ALT_PYTHON = "/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python"
TOP_SERIAL = "900000000004"
WRIST_SERIAL = "900000000005"
DEFAULT_DURATION_SEC = 180.0
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 30
PIPELINE_ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = PIPELINE_ROOT / "runs" / "single_arm_pick_place" / "camera_test_reports"


def ensure_realsense_python() -> None:
    try:
        import pyrealsense2  # noqa: F401
        return
    except Exception:
        pass

    if (
        os.path.exists(ALT_PYTHON)
        and os.environ.get("_D435_TEST_REEXEC") != "1"
        and os.path.realpath(sys.executable) != os.path.realpath(ALT_PYTHON)
    ):
        env = os.environ.copy()
        env["_D435_TEST_REEXEC"] = "1"
        os.execvpe(ALT_PYTHON, [ALT_PYTHON, *sys.argv], env)


ensure_realsense_python()

import pyrealsense2 as rs


@dataclass
class CameraStats:
    role: str
    serial: str
    frames: int = 0
    timeout_count: int = 0
    first_timestamp_ms: Optional[float] = None
    last_timestamp_ms: Optional[float] = None
    max_gap_ms: float = 0.0
    estimated_dropped_frames: int = 0
    width: int = 0
    height: int = 0
    fps: int = 0
    usb_type: str = "unknown"
    no_frame_intervals: int = 0


@dataclass
class CameraHandle:
    role: str
    serial: str
    device: object
    sensor: object
    profile: object
    queue: object


def write_ppm(path: Path, rgb_image) -> None:
    height, width, channels = rgb_image.shape
    if channels != 3:
        raise ValueError(f"Expected 3 channels, got {channels}")
    with path.open("wb") as f:
        f.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        f.write(rgb_image.tobytes())


def enumerate_devices() -> Dict[str, Dict[str, object]]:
    ctx = rs.context()
    devices: Dict[str, Dict[str, object]] = {}
    for dev in ctx.query_devices():
        serial = dev.get_info(rs.camera_info.serial_number)
        devices[serial] = {
            "device": dev,
            "name": dev.get_info(rs.camera_info.name),
            "usb_type": dev.get_info(rs.camera_info.usb_type_descriptor),
        }
    return devices


def find_color_profile(sensor, width: int, height: int, fps: int):
    exact_rgb = []
    fallback_color = []

    for profile in sensor.profiles:
        if profile.stream_type() != rs.stream.color:
            continue
        if profile.fps() != fps:
            continue
        try:
            video = profile.as_video_stream_profile()
        except Exception:
            continue
        if video.width() != width or video.height() != height:
            continue
        if profile.format() == rs.format.rgb8:
            exact_rgb.append(profile)
        else:
            fallback_color.append(profile)

    if exact_rgb:
        return exact_rgb[0]
    if fallback_color:
        return fallback_color[0]

    raise RuntimeError(
        f"No color profile found for {width}x{height}@{fps}"
    )


def open_camera(
    role: str,
    serial: str,
    device_info: Dict[str, object],
    width: int,
    height: int,
    fps: int,
) -> CameraHandle:
    device = device_info["device"]
    sensor = device.first_color_sensor()
    profile = find_color_profile(sensor, width, height, fps)
    queue = rs.frame_queue(capacity=10, keep_frames=False)
    sensor.open(profile)
    sensor.start(queue)
    return CameraHandle(
        role=role,
        serial=serial,
        device=device,
        sensor=sensor,
        profile=profile,
        queue=queue,
    )


def close_camera(handle: CameraHandle) -> None:
    try:
        handle.sensor.stop()
    finally:
        handle.sensor.close()


def maybe_improve_color_sensor(sensor) -> None:
    # Keep this conservative. We only disable auto-exposure priority when supported,
    # because it can cause unstable frame cadence under changing light.
    try:
        if sensor.supports(rs.option.auto_exposure_priority):
            sensor.set_option(rs.option.auto_exposure_priority, 0.0)
    except Exception:
        pass


def poll_one_camera(
    handle: CameraHandle,
    stats: CameraStats,
    expected_period_ms: float,
    save_snapshot_dir: Optional[Path],
) -> bool:
    frame = handle.queue.poll_for_frame()
    if not frame:
        return False

    timestamp_ms = float(frame.get_timestamp())
    if stats.first_timestamp_ms is None:
        stats.first_timestamp_ms = timestamp_ms

        if save_snapshot_dir is not None:
            save_snapshot_dir.mkdir(parents=True, exist_ok=True)
            import numpy as np

            image = np.asanyarray(frame.get_data())
            write_ppm(save_snapshot_dir / f"{handle.role}_first_frame.ppm", image)

    if stats.last_timestamp_ms is not None:
        gap_ms = timestamp_ms - stats.last_timestamp_ms
        if gap_ms > stats.max_gap_ms:
            stats.max_gap_ms = gap_ms
        if gap_ms > expected_period_ms * 1.5:
            missed = max(int(round(gap_ms / expected_period_ms)) - 1, 1)
            stats.estimated_dropped_frames += missed

    stats.last_timestamp_ms = timestamp_ms
    stats.frames += 1
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dual D435 stability test")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_SEC, help="capture duration in seconds")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--top-serial", default=TOP_SERIAL)
    parser.add_argument("--wrist-serial", default=WRIST_SERIAL)
    parser.add_argument("--save-snapshots", action="store_true", help="save first RGB frame of each camera as ppm")
    parser.add_argument("--report-dir", default=str(REPORT_DIR))
    return parser


def print_summary_line(elapsed: float, top_stats: CameraStats, wrist_stats: CameraStats) -> None:
    print(
        f"[{elapsed:6.1f}s] "
        f"top frames={top_stats.frames}, timeout={top_stats.timeout_count}, drop_est={top_stats.estimated_dropped_frames} | "
        f"wrist frames={wrist_stats.frames}, timeout={wrist_stats.timeout_count}, drop_est={wrist_stats.estimated_dropped_frames}"
    )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Step 2: dual D435 stability test")
    print(f"top serial   : {args.top_serial}")
    print(f"wrist serial : {args.wrist_serial}")
    print(f"stream       : color {args.width}x{args.height} @ {args.fps} FPS")
    print(f"duration     : {args.duration:.1f}s")
    print("=" * 72)

    devices = enumerate_devices()
    print("\nDetected RealSense devices:")
    for serial, info in devices.items():
        print(f"  serial={serial} | name={info['name']} | usb={info['usb_type']}")

    missing = [serial for serial in (args.top_serial, args.wrist_serial) if serial not in devices]
    if missing:
        print(f"\nERROR: expected serials not found: {missing}")
        print("先检查 USB 连接、供电和 serial 是否写错。")
        return 1

    top_stats = CameraStats(
        role="top",
        serial=args.top_serial,
        width=args.width,
        height=args.height,
        fps=args.fps,
        usb_type=str(devices[args.top_serial]["usb_type"]),
    )
    wrist_stats = CameraStats(
        role="wrist",
        serial=args.wrist_serial,
        width=args.width,
        height=args.height,
        fps=args.fps,
        usb_type=str(devices[args.wrist_serial]["usb_type"]),
    )

    expected_period_ms = 1000.0 / float(args.fps)
    snapshot_dir = report_dir / time.strftime("%Y%m%d_%H%M%S") if args.save_snapshots else None

    top_handle = None
    wrist_handle = None

    try:
        top_handle = open_camera(
            "top",
            args.top_serial,
            devices[args.top_serial],
            args.width,
            args.height,
            args.fps,
        )
        maybe_improve_color_sensor(top_handle.sensor)

        wrist_handle = open_camera(
            "wrist",
            args.wrist_serial,
            devices[args.wrist_serial],
            args.width,
            args.height,
            args.fps,
        )
        maybe_improve_color_sensor(wrist_handle.sensor)

        print("\nSensors started. Warming up 2 seconds...")
        time.sleep(2.0)

        start_time = time.time()
        top_last_frame_wall = time.time()
        wrist_last_frame_wall = time.time()
        last_print = 0.0
        timeout_threshold_sec = 3.0

        while True:
            elapsed = time.time() - start_time
            if elapsed >= args.duration:
                break

            top_got = poll_one_camera(top_handle, top_stats, expected_period_ms, snapshot_dir)
            wrist_got = poll_one_camera(wrist_handle, wrist_stats, expected_period_ms, snapshot_dir)

            now = time.time()

            if top_got:
                top_last_frame_wall = now
            else:
                top_stats.no_frame_intervals += 1

            if wrist_got:
                wrist_last_frame_wall = now
            else:
                wrist_stats.no_frame_intervals += 1

            if now - top_last_frame_wall >= timeout_threshold_sec:
                top_stats.timeout_count += 1
                top_last_frame_wall = now

            if now - wrist_last_frame_wall >= timeout_threshold_sec:
                wrist_stats.timeout_count += 1
                wrist_last_frame_wall = now

            if elapsed - last_print >= 5.0:
                print_summary_line(elapsed, top_stats, wrist_stats)
                last_print = elapsed

            time.sleep(0.001)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        if top_handle is not None:
            close_camera(top_handle)
        if wrist_handle is not None:
            close_camera(wrist_handle)

    results: List[CameraStats] = [top_stats, wrist_stats]
    print("\nFinal report:")
    all_ok = True
    for stats in results:
        print(
            f"  {stats.role}: serial={stats.serial}, usb={stats.usb_type}, "
            f"frames={stats.frames}, timeout={stats.timeout_count}, "
            f"max_gap_ms={stats.max_gap_ms:.2f}, drop_est={stats.estimated_dropped_frames}"
        )
        if stats.timeout_count > 0:
            all_ok = False

    summary = {
        "test_name": "step2_dual_d435_stability_test",
        "duration_sec": args.duration,
        "config": {
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
            "top_serial": args.top_serial,
            "wrist_serial": args.wrist_serial,
        },
        "results": [asdict(stats) for stats in results],
        "pass": all_ok,
    }

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    report_path = report_dir / f"{timestamp}_dual_d435_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nReport saved to: {report_path}")
    if snapshot_dir is not None:
        print(f"Snapshots saved to: {snapshot_dir}")

    if all_ok:
        print("\nPASS: no frame timeout detected in this run.")
        return 0

    print("\nFAIL: timeout detected. 先检查 USB 线、供电、viewer 表现，以及该路 color sensor 本身是否稳定。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
