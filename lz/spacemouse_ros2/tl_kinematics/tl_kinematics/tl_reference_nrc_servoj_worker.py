#!/usr/bin/env python3
"""
Small Python-3.10 worker for the 22.07 Tianlian NRC SDK.

ROS Jazzy runs with Python 3.12, while the reference SDK extension in
22.07/TCB_SDK/example/.../2403_SDK_x86 depends on libpython3.10.  This worker
keeps the SDK calls in a Python-3.10 process and exposes a line-delimited JSON
protocol to the ROS node.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ArmHandles:
    ctrl_fd: int
    socket_fd: int


class NrcServoJWorker:
    def __init__(self, sdk_dir: Path) -> None:
        sys.path.insert(0, str(sdk_dir))
        import nrc_interface as nrc  # type: ignore

        self.nrc = nrc
        self.arms: dict[str, ArmHandles] = {}

    def _get_current_q_deg(self, side: str) -> list[float] | None:
        arm = self.arms[side]
        pos = self.nrc.VectorDouble(7)
        ret = self.nrc.get_current_position(arm.ctrl_fd, 0, pos)
        if ret != self.nrc.SUCCESS:
            return None
        return [round(float(pos[i]), 4) for i in range(7)]

    def init_arm(self, req: dict[str, Any]) -> dict[str, Any]:
        side = str(req["side"])
        ip = str(req["ip"])
        ctrl_port = str(req.get("ctrl_port", "6001"))
        servo_port = str(req.get("servo_port", "7000"))
        speed = int(req.get("speed", 60))
        vmax = [float(x) for x in req["vmax"]]
        amax = [float(x) for x in req["amax"]]
        jmax = [float(x) for x in req["jmax"]]

        ctrl_fd = self.nrc.connect_robot(ip, ctrl_port)
        if ctrl_fd <= 0:
            raise RuntimeError(f"{side} 6001 connect failed: ctrl_fd={ctrl_fd}")

        socket_fd = self.nrc.connect_robot(ip, servo_port)
        if socket_fd <= 0:
            self.nrc.disconnect_robot(ctrl_fd)
            raise RuntimeError(f"{side} 7000 connect failed: socket_fd={socket_fd}")

        self.nrc.set_servo_state(socket_fd, 1)
        self.nrc.set_current_mode(socket_fd, 2)
        ret_ctrl = self.nrc.clear_error(ctrl_fd)
        ret_servo = self.nrc.clear_error(socket_fd)
        print(f"[{side}] clear_error ctrl={ret_ctrl} servo={ret_servo}", file=sys.stderr, flush=True)

        self.nrc.set_servo_state(ctrl_fd, 1)
        time.sleep(1.0)
        self.nrc.set_current_mode(ctrl_fd, 2)
        self.nrc.set_speed(ctrl_fd, speed)
        self.nrc.set_servo_poweron(socket_fd)
        self.nrc.open_servoJ(socket_fd, vmax, amax, jmax)
        time.sleep(0.2)

        self.arms[side] = ArmHandles(ctrl_fd=ctrl_fd, socket_fd=socket_fd)
        q_deg = self._get_current_q_deg(side)
        if q_deg is None:
            self.shutdown_arm(side)
            raise RuntimeError(f"{side} failed to read current joint position")
        return {"q_deg": q_deg}

    def servo_j(self, req: dict[str, Any]) -> dict[str, Any]:
        side = str(req["side"])
        q_deg = [round(float(x), 3) for x in req["q_deg"]]
        ret = self.nrc.set_servoJ_pos(self.arms[side].socket_fd, q_deg)
        return {"ret": int(ret) if isinstance(ret, int) else ret}

    def get_q(self, req: dict[str, Any]) -> dict[str, Any]:
        side = str(req["side"])
        q_deg = self._get_current_q_deg(side)
        if q_deg is None:
            raise RuntimeError(f"{side} failed to read current joint position")
        return {"q_deg": q_deg}

    def shutdown_arm(self, side: str) -> None:
        arm = self.arms.pop(side, None)
        if arm is None:
            return
        try:
            self.nrc.close_servoJ(arm.socket_fd)
        except Exception:
            pass
        try:
            self.nrc.disconnect_robot(arm.socket_fd)
        except Exception:
            pass
        try:
            self.nrc.disconnect_robot(arm.ctrl_fd)
        except Exception:
            pass

    def shutdown(self) -> None:
        for side in list(self.arms):
            self.shutdown_arm(side)

    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        cmd = req.get("cmd")
        if cmd == "init":
            return self.init_arm(req)
        if cmd == "servoj":
            return self.servo_j(req)
        if cmd == "get_q":
            return self.get_q(req)
        if cmd == "shutdown":
            self.shutdown()
            return {}
        raise ValueError(f"unknown cmd: {cmd}")

    def run(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                req_id = req.get("id")
                result = self.handle(req)
                resp = {"id": req_id, "ok": True, "result": result}
            except Exception as exc:
                resp = {"id": req.get("id") if isinstance(req, dict) else None, "ok": False, "error": str(exc)}
            print(json.dumps(resp, ensure_ascii=True), flush=True)
        self.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sdk-dir",
        type=Path,
        default=Path("/home/ubuntu/lz/22.07/TCB_SDK/example/天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86"),
    )
    args = parser.parse_args()
    worker = NrcServoJWorker(args.sdk_dir.expanduser().resolve())
    worker.run()


if __name__ == "__main__":
    main()
