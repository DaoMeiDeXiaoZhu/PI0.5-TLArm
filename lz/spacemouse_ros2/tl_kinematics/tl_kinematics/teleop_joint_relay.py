#!/usr/bin/env python3
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_system_default

from builtin_interfaces.msg import Duration
from sensor_msgs.msg import JointState
from std_msgs.msg import UInt16
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


class TeleopJointRelay(Node):
    def __init__(self):
        super().__init__('teleop_joint_relay')

        # 与 TestControl.publish_trajectory(target_ref, 10.0) 一致
        self.declare_parameter("reset_trajectory_duration_sec", 10.0)
        self._reset_traj_duration_sec = float(
            self.get_parameter("reset_trajectory_duration_sec").value
        )
        self.declare_parameter("handle_reset_cmd", False)
        self._handle_reset_cmd = bool(self.get_parameter("handle_reset_cmd").value)
        self._left_teleop_blocked_until = 0.0
        self._right_teleop_blocked_until = 0.0
        self._latest_name_to_q: dict[str, float] = {}

        # ===================== 映射表 =====================
        self.get_logger().info("TeleopJointRelay node started")
        # joint_states -> joint_states_teleop
        self.joint_state_remap = {
            # right arm
            'joint_arm_right_wristy': 'joint_arm_right_wristy',
            'joint_arm_right_wristp': 'joint_arm_right_wristp',
            'joint_arm_left_wristr': 'joint_arm_left_wristr',
            'joint_arm_right_humeralp': 'joint_arm_right_humeralp',
            'joint_arm_right_wristr': 'joint_arm_right_wristr',
            'joint_arm_right_elbow': 'joint_arm_right_elbow',
            'joint_arm_right_humeraly': 'joint_arm_right_humeraly',
            'joint_arm_left_elbow': 'joint_arm_left_elbow',
            'joint_arm_right_humeralr': 'joint_arm_right_humeralr',
            'joint_arm_left_wristy': 'joint_arm_left_wristy',  
            'joint_arm_left_humeraly': 'joint_arm_left_humeraly',
            'joint_arm_left_humeralp': 'joint_arm_left_humeralp',
            'joint_arm_left_wristp': 'joint_arm_left_wristp',
            'joint_arm_left_humeralr': 'joint_arm_left_humeralr',   
        }

        # teleop left -> real robot left
        self.left_teleop_to_robot = {
            'joint_arm_left_humeralp': 'joint_arm_left_humeralp',
            'joint_arm_left_humeralr': 'joint_arm_left_humeralr',
            'joint_arm_left_humeraly': 'joint_arm_left_humeraly',
            'joint_arm_left_elbow':    'joint_arm_left_elbow',
            'joint_arm_left_wristr':   'joint_arm_left_wristr',
            'joint_arm_left_wristp':   'joint_arm_left_wristp',
            'joint_arm_left_wristy':   'joint_arm_left_wristy',
        }

        # teleop right -> real robot right
        self.right_teleop_to_robot = {
            'joint_arm_right_humeralp': 'joint_arm_right_humeralp',
            'joint_arm_right_humeralr': 'joint_arm_right_humeralr',
            'joint_arm_right_humeraly': 'joint_arm_right_humeraly',
            'joint_arm_right_elbow':    'joint_arm_right_elbow',
            'joint_arm_right_wristr':   'joint_arm_right_wristr',
            'joint_arm_right_wristp':   'joint_arm_right_wristp',
            'joint_arm_right_wristy':   'joint_arm_right_wristy',
        }
        
        # ===================== ROS 接口 =====================
        self.get_logger().info("接收本体话题: /joint_states")
        # self.get_logger().info("发布遥操作话题: /teleop/joint_states").
        self.get_logger().info("*"*50)
        # self.get_logger().info("接收遥操作话题: /teleop/joint_targets_left")
        # self.get_logger().info("                /teleop/joint_targets_right")
        self.get_logger().info("接收复位命令: /fd_robot/reset_cmd_single_left (UInt16)")
        self.get_logger().info("              /fd_robot/reset_cmd_single_right (UInt16)")
        self.get_logger().info(
            f"handle_reset_cmd={self._handle_reset_cmd} "
            f"（默认 False：由 tl_delta_action_to_joints_ik_spacemouse_* 发布复位轨迹）"
        )
        # self.get_logger().info("发布本体话题: /fdr_humarobot_controller/joint_trajectory")
        #self.get_logger().info("              /arm_right_device_container/joint_trajectory1")
        self.get_logger().info(
            f"复位轨迹: stamp=0（与遥操作一致），两点 t=0 当前角 -> t={self._reset_traj_duration_sec:g}s 全 0"
        )
        self.get_logger().info("*"*50)
        # self.sub_joint_states = self.create_subscription(
        #     JointState,
        #     '/joint_states',
        #     self.joint_states_cb,
        #     10
        # )

        # self.sub_left = self.create_subscription(
        #     JointState,
        #     '/teleop/joint_targets_left',
        #     self.left_cb,
        #     10
        # )

        # self.sub_right = self.create_subscription(
        #     JointState,
        #     '/teleop/joint_targets_right',
        #     self.right_cb,
        #     10
        # )

        # self.pub_joint_states_teleop = self.create_publisher(
        #     JointState,
        #     '/teleop/joint_states',
        #     10
        # )

        self.pub_left_traj = self.create_publisher(
            JointTrajectory,
            '/arm_left_joint_trajectory_controller/joint_trajectory',
            qos_profile_system_default,
        )

        self.pub_right_traj = self.create_publisher(
            JointTrajectory,
            '/arm_right_joint_trajectory_controller/joint_trajectory',
            qos_profile_system_default,
        )

        if self._handle_reset_cmd:
            self.sub_reset_left = self.create_subscription(
                UInt16,
                '/fd_robot/reset_cmd_single_left',
                self._on_reset_cmd_left,
                10,
            )
            self.sub_reset_right = self.create_subscription(
                UInt16,
                '/fd_robot/reset_cmd_single_right',
                self._on_reset_cmd_right,
                10,
            )
        else:
            self.sub_reset_left = None
            self.sub_reset_right = None

    # ===================== 回调函数 =====================

    def _on_reset_cmd_left(self, msg: UInt16) -> None:
        if int(msg.data) == 0:
            return
        self._publish_reset(self.pub_left_traj, self.left_teleop_to_robot, "Left", "_left_teleop_blocked_until")

    def _on_reset_cmd_right(self, msg: UInt16) -> None:
        if int(msg.data) == 0:
            return
        self._publish_reset(self.pub_right_traj, self.right_teleop_to_robot, "Right", "_right_teleop_blocked_until")

    def _publish_reset(self, publisher, mapping: dict, side: str, block_attr: str) -> None:
        dur = self._reset_traj_duration_sec
        traj = self._make_zero_trajectory(mapping)
        publisher.publish(traj)
        setattr(self, block_attr, time.monotonic() + dur)
        self.get_logger().info(
            f"{side} arm reset: stamp=0, 2 points over {dur:g}s -> {publisher.topic_name}"
        )

    # def joint_states_cb(self, msg: JointState):
    #     if msg.name and msg.position and len(msg.name) == len(msg.position):
    #         self._latest_name_to_q = dict(zip(msg.name, msg.position))

    #     out = JointState()
    #     out.header = msg.header

    #     name_to_pos = dict(zip(msg.name, msg.position))

    #     for src_name, dst_name in self.joint_state_remap.items():
    #         if src_name in name_to_pos:
    #             out.name.append(dst_name)
    #             out.position.append(name_to_pos[src_name])

    #     if out.name:
    #         self.pub_joint_states_teleop.publish(out)

    # def left_cb(self, msg: JointState):
    #     if time.monotonic() < self._left_teleop_blocked_until:
    #         return
    #     traj = self.build_trajectory(
    #         msg,
    #         self.left_teleop_to_robot
    #     )
    #     if traj is not None:
    #         self.pub_left_traj.publish(traj)

    # def right_cb(self, msg: JointState):
    #     if time.monotonic() < self._right_teleop_blocked_until:
    #         return
    #     traj = self.build_trajectory(
    #         msg,
    #         self.right_teleop_to_robot
    #     )
    #     if traj is not None:
    #         self.pub_right_traj.publish(traj)

    # ===================== 工具函数 =====================

    def build_trajectory(self, msg: JointState, mapping: dict):
        name_to_pos = dict(zip(msg.name, msg.position))

        joint_names = []
        positions = []

        for teleop_name, robot_name in mapping.items():
            if teleop_name not in name_to_pos:
                return None
            joint_names.append(robot_name)
            positions.append(name_to_pos[teleop_name])

        traj = JointTrajectory()
        traj.header.stamp.sec = 0 #self.get_clock().now().to_msg()
        traj.header.stamp.nanosec = 0
        traj.joint_names = joint_names

        point = JointTrajectoryPoint()
        point.positions = positions
        point.time_from_start.sec = 0
        point.time_from_start.nanosec = 0  # 0.2s

        traj.points.append(point)
        return traj

    def _make_zero_trajectory(self, mapping: dict) -> JointTrajectory:
        """与 build_trajectory 相同 header.stamp=0；两点避免 JTC 报 ends in the past。"""
        joint_names = [robot_name for _, robot_name in mapping.items()]
        n = len(joint_names)
        start_pos = [float(self._latest_name_to_q.get(jn, 0.0)) for jn in joint_names]

        if not any(jn in self._latest_name_to_q for jn in joint_names):
            self.get_logger().warn(
                "复位: /joint_states 尚无本臂关节角，起点用 0；请确认驱动在发 joint_states。"
            )

        traj = JointTrajectory()
        traj.header.stamp.sec = 0
        traj.header.stamp.nanosec = 0
        traj.joint_names = joint_names

        p0 = JointTrajectoryPoint()
        p0.positions = start_pos
        p0.time_from_start = Duration(sec=0, nanosec=0)

        dur_sec = self._reset_traj_duration_sec
        sec = int(dur_sec)
        p1 = JointTrajectoryPoint()
        p1.positions = [0.0] * n
        p1.time_from_start = Duration(sec=sec, nanosec=int((dur_sec - sec) * 1e9))

        traj.points = [p0, p1]
        return traj


def main():
    rclpy.init()
    node = TeleopJointRelay()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

