#!/usr/bin/env python3
"""Bridge Pico UDP pose packets into TCB705 ROS teleop topics."""

from __future__ import annotations

import argparse
import json
import socket
import time
from typing import Optional

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, UInt16


class PicoUdpToControllerPoseDual(Node):
    def __init__(
        self,
        *,
        udp_host: str,
        udp_port: int,
        queue_size: int,
        stale_timeout_sec: float,
    ) -> None:
        super().__init__("pico_udp_to_controller_pose_dual")
        self._stale_timeout_sec = float(stale_timeout_sec)
        self._last_packet_t: Optional[float] = None
        self._last_warn_t = 0.0
        self._last_seq: Optional[int] = None

        self._left_pose_pub = self.create_publisher(
            Float64MultiArray, "/left/rollout/vr_controller_pose_raw", queue_size
        )
        self._right_pose_pub = self.create_publisher(
            Float64MultiArray, "/right/rollout/vr_controller_pose_raw", queue_size
        )
        self._left_reset_pub = self.create_publisher(UInt16, "/fd_robot/reset_cmd_single_left", 1)
        self._right_reset_pub = self.create_publisher(UInt16, "/fd_robot/reset_cmd_single_right", 1)

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._sock.bind((udp_host, int(udp_port)))
        self._timer = self.create_timer(0.002, self._poll_udp)
        self._stale_timer = self.create_timer(0.5, self._check_stale)

        self.get_logger().info(
            f"Pico UDP bridge listening on {udp_host}:{udp_port}; publishing "
            "/left|right/rollout/vr_controller_pose_raw"
        )

    def _publish_pose(self, pub, values) -> None:
        data = list(values)
        if len(data) < 9:
            data = data + [0.0] * (9 - len(data))
            data[6] = 1.0
        msg = Float64MultiArray()
        msg.data = [float(v) for v in data[:9]]
        pub.publish(msg)

    def _handle_packet(self, packet: bytes) -> None:
        try:
            payload = json.loads(packet.decode("utf-8"))
        except Exception as exc:
            self.get_logger().warn(f"Ignore invalid Pico UDP packet: {exc}")
            return

        seq = payload.get("seq")
        if isinstance(seq, int) and self._last_seq is not None and seq <= self._last_seq:
            return
        if isinstance(seq, int):
            self._last_seq = seq

        self._publish_pose(self._left_pose_pub, payload.get("left_pose", []))
        self._publish_pose(self._right_pose_pub, payload.get("right_pose", []))
        if bool(payload.get("left_reset", False)):
            self._left_reset_pub.publish(UInt16(data=1))
        if bool(payload.get("right_reset", False)):
            self._right_reset_pub.publish(UInt16(data=1))
        self._last_packet_t = time.monotonic()

    def _poll_udp(self) -> None:
        while True:
            try:
                packet, _addr = self._sock.recvfrom(65535)
            except BlockingIOError:
                return
            self._handle_packet(packet)

    def _check_stale(self) -> None:
        now = time.monotonic()
        if self._last_packet_t is None:
            if now - self._last_warn_t >= 2.0:
                self._last_warn_t = now
                self.get_logger().warn("Waiting for Pico UDP packets")
            return
        age = now - self._last_packet_t
        if age > self._stale_timeout_sec and now - self._last_warn_t >= 2.0:
            self._last_warn_t = now
            self.get_logger().warn(f"Pico UDP packets stale: age={age:.2f}s")

    def destroy_node(self) -> bool:
        try:
            self._sock.close()
        except Exception:
            pass
        return super().destroy_node()


def main() -> None:
    parser = argparse.ArgumentParser(description="Bridge Pico UDP poses to ROS2 teleop topics")
    parser.add_argument("--udp-host", default="127.0.0.1")
    parser.add_argument("--udp-port", type=int, default=17061)
    parser.add_argument("--queue", type=int, default=10)
    parser.add_argument("--stale-timeout-sec", type=float, default=1.0)
    args = parser.parse_args()

    rclpy.init()
    node = PicoUdpToControllerPoseDual(
        udp_host=args.udp_host,
        udp_port=args.udp_port,
        queue_size=args.queue,
        stale_timeout_sec=args.stale_timeout_sec,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
