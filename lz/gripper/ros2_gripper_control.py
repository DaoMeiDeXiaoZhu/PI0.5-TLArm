#!/usr/bin/env python3

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Optional

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, UInt16

from fd_msgs.srv import (
    Getcopen,
    Getstatus,
    Setclearerror,
    Setestop,
    Setmovemax,
    Setmoveminhold,
    Setmovetgt,
)


@dataclass(frozen=True)
class GripperNames:
    service_prefix: str
    binary_topic: str
    position_topic: str
    opening_topic: str


def resolve_names(hand: str) -> GripperNames:
    if hand == "single":
        return GripperNames(
            service_prefix="/fd_robot/manipulator/",
            binary_topic="/fd_robot/fd_gripper_single",
            position_topic="/fd_robot/manipulator/receive_movetgt_single",
            opening_topic="/fd_robot/manipulator/current_opening_single",
        )
    if hand == "left":
        return GripperNames(
            service_prefix="/fd_robot/manipulator/left_",
            binary_topic="/fd_robot/fd_gripper_left",
            position_topic="/fd_robot/manipulator/receive_movetgt_left",
            opening_topic="/fd_robot/manipulator/left_current_opening_left",
        )
    if hand == "right":
        return GripperNames(
            service_prefix="/fd_robot/manipulator/right_",
            binary_topic="/fd_robot/fd_gripper_right",
            position_topic="/fd_robot/manipulator/receive_movetgt_right",
            opening_topic="/fd_robot/manipulator/right_current_opening_right",
        )
    raise ValueError(f"Unsupported hand: {hand}")


class GripperControlNode(Node):
    def __init__(self, names: GripperNames):
        super().__init__("ros2_gripper_control")
        self.names = names
        self.binary_pub = self.create_publisher(UInt16, names.binary_topic, 1)
        self.position_pub = self.create_publisher(Float32, names.position_topic, 1)
        self._latest_opening: Optional[float] = None
        self.create_subscription(Float32, names.opening_topic, self._opening_cb, 10)

    def _opening_cb(self, msg: Float32) -> None:
        self._latest_opening = float(msg.data)

    def _wait_for_subscriber(self, topic_name: str, timeout_sec: float = 1.0) -> int:
        deadline = time.monotonic() + timeout_sec
        subscriber_count = self.count_subscribers(topic_name)
        while subscriber_count == 0 and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            subscriber_count = self.count_subscribers(topic_name)
        return subscriber_count

    def _publish_repeated(self, publisher, topic_name: str, msg, label: str) -> None:
        subscriber_count = self._wait_for_subscriber(topic_name)
        if subscriber_count == 0:
            print(f"WARNING: no subscribers discovered for {topic_name}; publishing anyway")
        for _ in range(10):
            publisher.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.05)
        print(f"published {topic_name} -> {label} (subscribers={subscriber_count})")

    def call_service(self, srv_type, service_name: str, request):
        client = self.create_client(srv_type, service_name)
        if not client.wait_for_service(timeout_sec=3.0):
            raise RuntimeError(f"Service not available: {service_name}")
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        if not future.done() or future.result() is None:
            raise RuntimeError(f"Service call failed or timed out: {service_name}")
        return future.result()

    def clear_error(self, gripper_id: int) -> None:
        req = Setclearerror.Request()
        req.status = "set_clearerror"
        req.gripper_id = gripper_id
        resp = self.call_service(Setclearerror, self.names.service_prefix + "Setclearerror", req)
        print(f"clear_error accepted={resp.clearerror_accepted}")

    def estop(self, gripper_id: int) -> None:
        req = Setestop.Request()
        req.status = "set_estop"
        req.gripper_id = gripper_id
        resp = self.call_service(Setestop, self.names.service_prefix + "Setestop", req)
        print(f"estop accepted={resp.estop_accepted}")

    def open_service(self, gripper_id: int, speed: int) -> None:
        req = Setmovemax.Request()
        req.status = "set_movemax"
        req.gripper_id = gripper_id
        req.speed = speed
        resp = self.call_service(Setmovemax, self.names.service_prefix + "Setmovemax", req)
        print(f"open accepted={resp.movemax_accepted}, speed={speed}")

    def close_service(self, gripper_id: int, speed: int, power: int) -> None:
        req = Setmoveminhold.Request()
        req.status = "set_moveminhold"
        req.gripper_id = gripper_id
        req.speed = speed
        req.power = power
        resp = self.call_service(Setmoveminhold, self.names.service_prefix + "Setmoveminhold", req)
        print(f"close accepted={resp.moveminhold_accepted}, speed={speed}, power={power}")

    def set_position_service(self, gripper_id: int, position: int) -> None:
        req = Setmovetgt.Request()
        req.status = "set_move_tgt"
        req.gripper_id = gripper_id
        req.movetgt = position
        resp = self.call_service(Setmovetgt, self.names.service_prefix + "Setmovetgt", req)
        print(f"position accepted={resp.movetgt_accepted}, target={position}")

    def get_opening(self, gripper_id: int) -> None:
        req = Getcopen.Request()
        req.status = "get_copen"
        req.gripper_id = gripper_id
        resp = self.call_service(Getcopen, self.names.service_prefix + "Getcopen", req)
        print(f"opening={resp.copen}")

    def get_status(self, gripper_id: int) -> None:
        req = Getstatus.Request()
        req.status = "get_status"
        req.gripper_id = gripper_id
        resp = self.call_service(Getstatus, self.names.service_prefix + "Getstatus", req)
        print(f"status={resp.status}, error={resp.error}, temp={resp.temp}")

    def open_topic(self) -> None:
        msg = UInt16()
        msg.data = 0
        self._publish_repeated(self.binary_pub, self.names.binary_topic, msg, "0 (open)")

    def close_topic(self) -> None:
        msg = UInt16()
        msg.data = 1
        self._publish_repeated(self.binary_pub, self.names.binary_topic, msg, "1 (close)")

    def position_topic(self, position: float) -> None:
        msg = Float32()
        msg.data = float(position)
        self._publish_repeated(self.position_pub, self.names.position_topic, msg, str(position))

    def watch_opening(self, seconds: float) -> None:
        end_time = self.get_clock().now().nanoseconds + int(seconds * 1e9)
        print(f"watching {self.names.opening_topic} for {seconds:.1f}s")
        while self.get_clock().now().nanoseconds < end_time:
            rclpy.spin_once(self, timeout_sec=0.2)
            if self._latest_opening is not None:
                print(f"opening_topic={self._latest_opening}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ROS 2 gripper controller for fd_manipulator_cpp_pkg")
    parser.add_argument("--hand", choices=["single", "left", "right"], default="single")
    parser.add_argument("--gripper-id", type=int, default=1)
    parser.add_argument("--interface", choices=["service", "topic"], default="service")
    parser.add_argument("--speed", type=int, default=500, help="Open/close speed, 1-1000")
    parser.add_argument("--power", type=int, default=800, help="Close force/power, 50-1000")
    parser.add_argument("--watch", type=float, default=0.0, help="Watch opening topic for N seconds after command")

    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--open", action="store_true")
    action.add_argument("--close", action="store_true")
    action.add_argument("--position", type=int, help="Target opening, 0-1000")
    action.add_argument("--get-opening", action="store_true")
    action.add_argument("--get-status", action="store_true")
    action.add_argument("--clear-error", action="store_true")
    action.add_argument("--estop", action="store_true")
    action.add_argument("--smoke-test", action="store_true", help="Run status -> clear -> open -> close -> mid-position test sequence")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.interface == "topic" and args.get_status:
        parser.error("--get-status only supports --interface service")
    if args.interface == "topic" and args.get_opening:
        parser.error("--get-opening only supports --interface service")
    if args.interface == "topic" and args.clear_error:
        parser.error("--clear-error only supports --interface service")
    if args.interface == "topic" and args.estop:
        parser.error("--estop only supports --interface service")
    names = resolve_names(args.hand)
    rclpy.init()
    node = GripperControlNode(names)

    try:
        if args.smoke_test:
            if args.interface != "service":
                parser.error("--smoke-test only supports --interface service")
            node.get_status(args.gripper_id)
            node.clear_error(args.gripper_id)
            node.get_status(args.gripper_id)
            node.open_service(args.gripper_id, args.speed)
            node.close_service(args.gripper_id, args.speed, args.power)
            node.set_position_service(args.gripper_id, 500 if args.position is None else args.position)
            node.get_opening(args.gripper_id)
        elif args.clear_error:
            node.clear_error(args.gripper_id)
        elif args.estop:
            node.estop(args.gripper_id)
        elif args.get_status:
            node.get_status(args.gripper_id)
        elif args.get_opening:
            node.get_opening(args.gripper_id)
        elif args.open:
            if args.interface == "service":
                node.open_service(args.gripper_id, args.speed)
            else:
                node.open_topic()
        elif args.close:
            if args.interface == "service":
                node.close_service(args.gripper_id, args.speed, args.power)
            else:
                node.close_topic()
        elif args.position is not None:
            if args.interface == "service":
                node.set_position_service(args.gripper_id, args.position)
            else:
                node.position_topic(args.position)

        if args.watch > 0:
            node.watch_opening(args.watch)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
