"""Minimal SpaceMouse input wrapper for robot teleoperation demos.

This module keeps the hardware-facing logic separate from MuJoCo or robot
control code. It prefers raw HID access when available, and falls back to the
Linux joystick interface when HID permissions are unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import glob
import os
import struct
import sys
import threading
import time

import numpy as np

# PyPI `hidapi` ships two Linux backends: default `hid` (libusb) often cannot open
# kernel-bound 3Dconnexion devices; `hidraw` uses /dev/hidraw* and matches udev plugdev rules.
try:
    if sys.platform.startswith("linux"):
        try:
            import hidraw as hid
        except ImportError:
            import hid
    else:
        import hid
except ImportError as exc:  # pragma: no cover - exercised at runtime.
    hid = None
    _HID_IMPORT_ERROR = exc
else:
    _HID_IMPORT_ERROR = None


SUPPORTED_DEVICES = {
    (0x256F, 0xC63A): "SpaceMouse Wireless BT",
    (0x256F, 0xC62E): "SpaceMouse Wireless",
    (0x256F, 0xC652): "3Dconnexion Universal Receiver",
    (0x256F, 0xC635): "SpaceMouse Compact",
    (0x256F, 0xC641): "SpaceMouse USB",
}

AXIS_SCALE = 350.0
HID_READ_SIZE = 64
KNOWN_REPORT_IDS = {1, 2, 3}
JS_FULL_SCALE = 32767.0
JS_LOW_RANGE_THRESHOLD = 1024
JS_EVENT_SIZE = struct.calcsize("IhBB")
EVDEV_EVENT_SIZE_32 = struct.calcsize("IIHHi")
EVDEV_EVENT_SIZE_64 = struct.calcsize("llHHi")
EV_KEY = 0x01
EV_ABS = 0x03
EV_ABS_AXIS_TO_INDEX = {
    0: 0,  # ABS_X
    1: 1,  # ABS_Y
    2: 2,  # ABS_Z
    3: 3,  # ABS_RX
    4: 4,  # ABS_RY
    5: 5,  # ABS_RZ
}


def _signed_16(low_byte: int, high_byte: int) -> float:
    value = low_byte | (high_byte << 8)
    if value >= 32768:
        value -= 65536
    return float(value)


def _normalize_axis(low_byte: int, high_byte: int) -> float:
    return np.clip(_signed_16(low_byte, high_byte) / AXIS_SCALE, -1.0, 1.0)


def _normalize_hid_packet(packet: list[int]) -> list[int]:
    """Normalize packet shape across hidapi backends."""
    if not packet:
        return packet
    if packet[0] in KNOWN_REPORT_IDS:
        return packet
    # Some backends prepend a zero report byte: [0, rid, ...]
    if len(packet) >= 2 and packet[0] == 0 and packet[1] in KNOWN_REPORT_IDS:
        return packet[1:]
    return packet


@dataclass(slots=True)
class SpaceMouseState:
    """Latest normalized device state."""

    translation: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    rotation: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    buttons: dict[str, bool] = field(
        default_factory=lambda: {"left": False, "right": False, "raw_mask": 0}
    )
    timestamp: float = 0.0
    connected: bool = False
    device_name: str | None = None

    def copy(self) -> "SpaceMouseState":
        return SpaceMouseState(
            translation=self.translation.copy(),
            rotation=self.rotation.copy(),
            buttons=dict(self.buttons),
            timestamp=self.timestamp,
            connected=self.connected,
            device_name=self.device_name,
        )


def list_spacemouse_hid_devices() -> list[dict]:
    """枚举 HID 路径（按 path 排序后的 index 与 spacemouse_node 的 hid_device_index 一致）。"""
    if hid is None:
        return []
    matches: list[dict] = []
    for device_info in hid.enumerate():
        vid = device_info.get("vendor_id")
        pid = device_info.get("product_id")
        if (vid, pid) not in SUPPORTED_DEVICES:
            continue
        matches.append(device_info)

    def _path_sort_key(d: dict) -> bytes:
        p = d.get("path")
        if p is None:
            return b""
        if isinstance(p, (bytes, bytearray)):
            return bytes(p)
        return str(p).encode("utf-8", errors="replace")

    matches.sort(key=_path_sort_key)
    out: list[dict] = []
    for i, entry in enumerate(matches):
        name = entry.get("product_string") or SUPPORTED_DEVICES.get(
            (entry.get("vendor_id"), entry.get("product_id")), "SpaceMouse"
        )
        path = entry.get("path")
        path_s = path.decode("utf-8", errors="replace") if isinstance(path, (bytes, bytearray)) else str(path or "")
        out.append({"index": i, "name": name, "path": path_s})
    return out


class SpaceMouseInput:
    """Background reader for 3Dconnexion SpaceMouse devices."""

    def __init__(
        self,
        backend: str = "auto",
        device_name: str | None = None,
        poll_hz: float = 250.0,
        *,
        hid_device_index: int = 0,
    ) -> None:
        if backend not in {"auto", "hid", "js"}:
            raise ValueError(f"Unsupported backend: {backend}")
        if backend == "hid" and hid is None:
            raise ImportError(
                "The Python 'hid' module is required. Install 'hidapi' in the target "
                "environment before running the SpaceMouse demo."
            ) from _HID_IMPORT_ERROR

        self._backend = backend
        self._auto_backend_requested = backend == "auto"
        self._requested_name = device_name
        self._hid_device_index = int(hid_device_index)
        if self._hid_device_index < 0:
            raise ValueError(f"hid_device_index must be >= 0, got {hid_device_index}")
        self._sleep_s = 1.0 / max(poll_hz, 1.0)
        self._hid_empty_read_count = 0
        self._hid_read_fallback_threshold = max(20, int(2.0 / self._sleep_s))
        self._js_empty_read_count = 0
        self._js_read_fallback_threshold = max(20, int(1.5 / self._sleep_s))
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._state = SpaceMouseState()
        self._hid_device: hid.device | None = None
        self._js_device = None
        self._linux_input_kind = "js"
        self._ev_button_code_map: dict[int, str] = {}
        self._thread: threading.Thread | None = None
        self._device_key: str | None = None

        self._open_device()
        self._thread = threading.Thread(target=self._run, daemon=True, name="SpaceMouseInput")
        self._thread.start()

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._hid_device is not None:
            try:
                self._hid_device.close()
            except OSError:
                pass
            self._hid_device = None
        if self._js_device is not None:
            try:
                self._js_device.close()
            except OSError:
                pass
            self._js_device = None
        with self._lock:
            self._state.connected = False

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup.
        try:
            self.close()
        except Exception:
            pass

    @property
    def device_name(self) -> str | None:
        return self._state.device_name

    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def device_key(self) -> str | None:
        """用于多实例去重（HID path 或 linux input 路径）。"""
        return self._device_key

    def get_state(self) -> SpaceMouseState:
        with self._lock:
            return self._state.copy()

    def _open_device(self) -> None:
        errors = []
        if self._backend in {"auto", "hid"}:
            try:
                self._open_hid_device()
                self._backend = "hid"
                return
            except (ImportError, OSError) as exc:
                errors.append(f"HID backend: {exc}")
                if self._backend == "hid":
                    raise

        if self._backend == "js":
            try:
                self._open_js_device()
                self._backend = "js"
                return
            except OSError as js_exc:
                errors.append(f"Joystick backend: {js_exc}")
                # Some BT setups do not expose /dev/input js/event nodes,
                # while HID is still readable.
                try:
                    self._open_hid_device()
                    self._backend = "hid"
                    return
                except (ImportError, OSError) as hid_exc:
                    errors.append(f"HID fallback: {hid_exc}")
                    raise OSError(" ; ".join(errors))

        if self._backend == "auto":
            try:
                self._open_js_device()
                self._backend = "js"
                return
            except OSError as exc:
                errors.append(f"Joystick backend: {exc}")

        raise OSError(" ; ".join(errors) if errors else "No supported SpaceMouse device found.")

    def _open_hid_device(self) -> None:
        if hid is None:
            raise ImportError(
                "The Python 'hid' module is required. Install 'hidapi' in the target environment."
            ) from _HID_IMPORT_ERROR

        matches = []
        for device_info in hid.enumerate():
            vendor_id = device_info.get("vendor_id")
            product_id = device_info.get("product_id")
            if (vendor_id, product_id) not in SUPPORTED_DEVICES:
                continue

            product_string = device_info.get("product_string") or SUPPORTED_DEVICES[(vendor_id, product_id)]
            if self._requested_name is not None and product_string != self._requested_name:
                continue
            matches.append(device_info)

        if not matches:
            if self._requested_name is None:
                raise OSError("No supported SpaceMouse device found.")
            raise OSError(f"SpaceMouse device '{self._requested_name}' not found.")

        def _path_sort_key(d: dict) -> bytes:
            p = d.get("path")
            if p is None:
                return b""
            if isinstance(p, (bytes, bytearray)):
                return bytes(p)
            return str(p).encode("utf-8", errors="replace")

        matches.sort(key=_path_sort_key)

        idx = self._hid_device_index
        if idx >= len(matches):
            paths_dbg = ", ".join(repr(m.get("path")) for m in matches)
            raise OSError(
                f"hid_device_index={idx} but only {len(matches)} HID path(s) matched "
                f"(after device_name filter). Valid indices: 0..{len(matches) - 1}. Paths: [{paths_dbg}]"
            )

        selected = matches[idx]
        open_errors: list[str] = []

        def _try_open_hid_entry(entry: dict):
            dev = hid.device()
            path = entry.get("path")
            try:
                if path:
                    p = path.encode("utf-8") if isinstance(path, str) else path
                    dev.open_path(p)
                else:
                    dev.open(entry["vendor_id"], entry["product_id"])
                dev.set_nonblocking(True)
                return dev
            except OSError as exc:
                open_errors.append(
                    f"{hex(entry['vendor_id'])}:{hex(entry['product_id'])} "
                    f"path={entry.get('path')!r} open failed: {exc}"
                )
                try:
                    dev.close()
                except OSError:
                    pass
                return None

        device = _try_open_hid_entry(selected)
        if device is None:
            # VID/PID-only fallback for this single entry (some stacks need it).
            dev2 = hid.device()
            try:
                dev2.open(selected["vendor_id"], selected["product_id"])
                dev2.set_nonblocking(True)
                device = dev2
            except OSError as exc:
                open_errors.append(
                    f"{hex(selected['vendor_id'])}:{hex(selected['product_id'])} "
                    f"open(vid,pid) failed: {exc}"
                )
                try:
                    dev2.close()
                except OSError:
                    pass

        if device is None:
            raise OSError(
                f"Unable to open HID device at hid_device_index={idx}. " + " | ".join(open_errors)
            )

        path = selected.get("path")
        path_s = path.decode("utf-8", errors="replace") if isinstance(path, (bytes, bytearray)) else str(path or "")
        with self._lock:
            self._hid_device = device
            self._device_key = path_s or f"hid:{selected['vendor_id']:04x}:{selected['product_id']:04x}"
            self._state.connected = True
            self._state.device_name = selected.get("product_string") or SUPPORTED_DEVICES[
                (selected["vendor_id"], selected["product_id"])
            ]
            self._state.timestamp = time.monotonic()

    def _open_js_device(self) -> None:
        candidates: list[tuple[str, str, str]] = []

        # Prefer classic joydev path first.
        for link_path in sorted(glob.glob("/dev/input/by-id/*3Dconnexion*joystick")):
            real_path = os.path.realpath(link_path)
            if os.path.basename(real_path).startswith("js"):
                candidates.append(("js", link_path, real_path))

        # BT models may expose only event-joystick reliably.
        for link_path in sorted(glob.glob("/dev/input/by-id/*3Dconnexion*event-joystick")):
            real_path = os.path.realpath(link_path)
            if os.path.basename(real_path).startswith("event"):
                candidates.append(("event", link_path, real_path))

        if not candidates:
            for js_path in sorted(glob.glob("/dev/input/js*")):
                candidates.append(("js", js_path, js_path))

        if not candidates:
            raise OSError("No SpaceMouse linux input device found under /dev/input.")

        idx = self._hid_device_index
        if idx >= len(candidates):
            names = ", ".join(c[1] for c in candidates)
            raise OSError(
                f"linux input index={idx} but only {len(candidates)} device(s): [{names}]"
            )
        kind, display_path, open_path = candidates[idx]
        self._open_linux_input_one(kind, display_path, open_path)

    def _open_event_device(self) -> None:
        candidates: list[tuple[str, str, str]] = []
        for link_path in sorted(glob.glob("/dev/input/by-id/*3Dconnexion*event-joystick")):
            real_path = os.path.realpath(link_path)
            if os.path.basename(real_path).startswith("event"):
                candidates.append(("event", link_path, real_path))

        if not candidates:
            raise OSError("No SpaceMouse event-joystick node found.")

        kind, display_path, open_path = candidates[0]
        self._open_linux_input_one(kind, display_path, open_path)

    def _open_linux_input_one(self, kind: str, display_path: str, open_path: str) -> None:
        try:
            device = open(open_path, "rb", buffering=0)
            os.set_blocking(device.fileno(), False)
        except OSError as exc:
            raise OSError(f"Failed to open linux input {open_path!r}: {exc}") from exc

        with self._lock:
            self._js_device = device
            self._linux_input_kind = kind
            self._device_key = open_path
            self._state.connected = True
            self._state.device_name = os.path.basename(display_path)
            self._state.timestamp = time.monotonic()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            if self._backend == "hid":
                self._run_hid_once()
            elif self._backend == "js":
                self._run_js_once()
            else:
                break

    def _run_hid_once(self) -> None:
        if self._hid_device is None:
            time.sleep(self._sleep_s)
            return
        try:
            packet = self._hid_device.read(HID_READ_SIZE)
        except OSError:
            packet = []

        if not packet:
            self._hid_empty_read_count += 1
            if (
                self._auto_backend_requested
                and self._backend == "hid"
                and self._hid_empty_read_count >= self._hid_read_fallback_threshold
            ):
                self._fallback_hid_to_js()
            time.sleep(self._sleep_s)
            return

        self._hid_empty_read_count = 0
        with self._lock:
            self._process_hid_packet(_normalize_hid_packet(packet))

    def _fallback_hid_to_js(self) -> None:
        if self._js_device is not None:
            with self._lock:
                self._backend = "js"
            return

        try:
            self._open_js_device()
        except OSError:
            return

        if self._hid_device is not None:
            try:
                self._hid_device.close()
            except OSError:
                pass
            self._hid_device = None

        with self._lock:
            self._backend = "js"

    def _run_js_once(self) -> None:
        if self._js_device is None:
            time.sleep(self._sleep_s)
            return
        read_size = JS_EVENT_SIZE if self._linux_input_kind == "js" else EVDEV_EVENT_SIZE_64
        try:
            packet = self._js_device.read(read_size)
        except BlockingIOError:
            packet = b""
        except OSError:
            packet = b""

        if not packet:
            self._js_empty_read_count += 1
            if (
                self._backend == "js"
                and self._linux_input_kind == "js"
                and self._js_empty_read_count >= self._js_read_fallback_threshold
            ):
                self._fallback_js_to_event()
            time.sleep(self._sleep_s)
            return

        self._js_empty_read_count = 0

        with self._lock:
            if self._linux_input_kind == "js":
                if len(packet) == JS_EVENT_SIZE:
                    self._process_js_packet(packet)
            else:
                self._process_evdev_packet(packet)

    def _fallback_js_to_event(self) -> None:
        old_device = self._js_device
        try:
            self._open_event_device()
        except OSError:
            return

        if old_device is not None:
            try:
                old_device.close()
            except OSError:
                pass

        self._js_empty_read_count = 0

    def _process_hid_packet(self, packet: list[int]) -> None:
        report_id = packet[0]

        if report_id == 1 and len(packet) >= 7:
            self._state.translation[1] = _normalize_axis(packet[1], packet[2])
            self._state.translation[0] = _normalize_axis(packet[3], packet[4])
            self._state.translation[2] = -_normalize_axis(packet[5], packet[6])

            if len(packet) >= 13:
                self._state.rotation[1] = _normalize_axis(packet[7], packet[8])
                self._state.rotation[0] = _normalize_axis(packet[9], packet[10])
                self._state.rotation[2] = -_normalize_axis(packet[11], packet[12])

        elif report_id == 2 and len(packet) >= 7:
            self._state.rotation[1] = _normalize_axis(packet[1], packet[2])
            self._state.rotation[0] = _normalize_axis(packet[3], packet[4])
            self._state.rotation[2] = -_normalize_axis(packet[5], packet[6])

        elif report_id == 3 and len(packet) >= 2:
            mask = int(packet[1])
            self._state.buttons["left"] = bool(mask & 0x01)
            self._state.buttons["right"] = bool(mask & 0x02)
            self._state.buttons["raw_mask"] = mask

        self._state.timestamp = time.monotonic()

    def _process_js_packet(self, packet: bytes) -> None:
        _, value, event_type, number = struct.unpack("IhBB", packet)
        event_type &= ~0x80

        if event_type == 0x02:
            abs_value = abs(int(value))
            # SpaceMouse joydev often reports roughly [-350, 350] instead of [-32767, 32767].
            scale = AXIS_SCALE if abs_value <= JS_LOW_RANGE_THRESHOLD else JS_FULL_SCALE
            normalized = np.clip(float(value) / scale, -1.0, 1.0)
            if number == 0:
                self._state.translation[0] = normalized
            elif number == 1:
                self._state.translation[1] = normalized
            elif number == 2:
                self._state.translation[2] = normalized
            elif number == 3:
                self._state.rotation[0] = normalized
            elif number == 4:
                self._state.rotation[1] = normalized
            elif number == 5:
                self._state.rotation[2] = normalized
        elif event_type == 0x01:
            if number == 0:
                self._state.buttons["left"] = bool(value)
            elif number == 1:
                self._state.buttons["right"] = bool(value)
            self._state.buttons["raw_mask"] = (
                int(self._state.buttons["left"]) | (int(self._state.buttons["right"]) << 1)
            )

        self._state.timestamp = time.monotonic()

    def _process_evdev_packet(self, packet: bytes) -> None:
        if len(packet) == EVDEV_EVENT_SIZE_64:
            _, _, event_type, code, value = struct.unpack("llHHi", packet)
        elif len(packet) == EVDEV_EVENT_SIZE_32:
            _, _, event_type, code, value = struct.unpack("IIHHi", packet)
        else:
            return

        if event_type == EV_ABS:
            axis_index = EV_ABS_AXIS_TO_INDEX.get(int(code))
            if axis_index is not None:
                abs_value = abs(int(value))
                scale = AXIS_SCALE if abs_value <= JS_LOW_RANGE_THRESHOLD else JS_FULL_SCALE
                normalized = float(np.clip(float(value) / scale, -1.0, 1.0))
                if axis_index < 3:
                    self._state.translation[axis_index] = normalized
                else:
                    self._state.rotation[axis_index - 3] = normalized
        elif event_type == EV_KEY:
            code = int(code)
            if code not in self._ev_button_code_map:
                if "left" not in self._ev_button_code_map.values():
                    self._ev_button_code_map[code] = "left"
                elif "right" not in self._ev_button_code_map.values():
                    self._ev_button_code_map[code] = "right"

            button_name = self._ev_button_code_map.get(code)
            if button_name is not None:
                self._state.buttons[button_name] = bool(value)
                self._state.buttons["raw_mask"] = (
                    int(self._state.buttons["left"]) | (int(self._state.buttons["right"]) << 1)
                )

        self._state.timestamp = time.monotonic()
