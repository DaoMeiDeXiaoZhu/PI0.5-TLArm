#!/usr/bin/env python3
"""
arm_control_teleop_node.py - 遥操作模式

订阅 /pika_pose (PoseStamped, 7D) 和 /sensor/gripper/data (Gripper)，
实时控制机械臂末端位姿和夹爪开合。

控制逻辑：
  T_target = T_robot_start @ inv(T_pika_start) @ T_pika_current
  即：以 pika 初始姿态为基准，将相对运动叠加到机械臂初始位姿上。
"""
import os
import sys
import time
import threading
import queue

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float32MultiArray, Float32
from geometry_msgs.msg import PoseStamped
from scipy.spatial.transform import Rotation

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(current_dir, '..')))

from robotarm_sdk import RobotArmSDK
from utils.robotarm_function import RobotArmFunction
from tracikpy import TracIKSolver

try:
    from data_msgs.msg import Gripper as GripperMsg
    _GRIPPER_FIELD = 'angle'
except ImportError:
    from std_msgs.msg import Float32 as GripperMsg
    _GRIPPER_FIELD = 'data'

# --- 话题配置 ---
PIKA_POSE_TOPIC   = '/pika_pose'
GRIPPER_IN_TOPIC  = '/sensor/gripper/data'
STATE_TOPIC       = '/model/observation_state'
GRIPPER_CMD_TOPIC = '/hardware/gripper_cmd'

ROBOT_IP   = '192.0.2.13'
SPEED      = 100
IK_RETRIES = 50

# 夹爪开合阈值：pika gripper angle > 此值视为张开（可按实际标定值调整）
GRIPPER_OPEN_THRESHOLD = 0.5
GRIPPER_HW_OPEN  = 0.1   # 硬件全张开（m）
GRIPPER_HW_CLOSE = 0.01  # 硬件全夹紧（m）

# 末端执行器世界坐标补偿（米）
EEF_CORRECTION = np.array([0.005, 0.0, 0.0])


class ArmTeleopNode(Node):

    def __init__(self):
        super().__init__('arm_teleop_node')

        # ── 1. 机械臂 SDK ─────────────────────────────────────────
        self.arm6001   = RobotArmSDK(ROBOT_IP, 6001, 0)
        self.arm_func  = RobotArmFunction()

        # ── 2. TracIK ────────────────────────────────────────────
        urdf_path = os.path.abspath(os.path.join(
            current_dir,
            '../models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf'
        ))
        self.ik_solver = TracIKSolver(
            urdf_path,
            'tl_robot_link0',
            'tl_robot_link_end',
            solve_type='Distance'
        )
        self.JOINT_LIMITS = np.array([
            [-360.,  360.], [-135.,  135.], [-360.,  360.],
            [-235.,   55.], [-360.,  360.], [-200.,   35.], [-360.,  360.],
        ])
        self.MAX_DELTA_DEG = 40.0

        # ── 3. 状态 ───────────────────────────────────────────────
        self.T_robot_start     = None
        self.T_robot_start_inv = None
        self.q_current_rad     = None
        self.q_current_deg     = None
        self.current_gripper_val = GRIPPER_HW_OPEN

        # pika 初始位姿，第一帧到来后锁定
        self.T_pika_start     = None
        self.T_pika_start_inv = None
        self._pika_init_lock  = threading.Lock()

        # 运动队列（小缓冲，保持低延迟）
        self.pose_queue    = queue.Queue(maxsize=3)
        self.gripper_queue = queue.Queue(maxsize=100)

        # ── 4. 机械臂初始化并锚定起始位姿 ─────────────────────────
        self._init_robot()

        # ── 5. 订阅 / 发布 / 定时器 ──────────────────────────────
        self.create_subscription(
            PoseStamped, PIKA_POSE_TOPIC,
            self._pika_pose_callback, qos_profile_sensor_data
        )
        self.create_subscription(
            GripperMsg, GRIPPER_IN_TOPIC,
            self._gripper_callback, qos_profile_sensor_data
        )

        self.state_pub   = self.create_publisher(Float32MultiArray, STATE_TOPIC, 10)
        self.gripper_pub = self.create_publisher(Float32, GRIPPER_CMD_TOPIC, 10)

        self.declare_parameter('gripper_pub_interval', 0.05)
        gripper_interval = self.get_parameter('gripper_pub_interval').value

        self.create_timer(1.0 / 30.0, self._publish_state_timer)
        self.create_timer(gripper_interval, self._publish_gripper_timer)

        # ── 6. IK 工作线程 ────────────────────────────────────────
        threading.Thread(target=self._ik_worker, daemon=True).start()

        self.get_logger().info(
            f'arm_teleop_node 已启动，监听 {PIKA_POSE_TOPIC} 和 {GRIPPER_IN_TOPIC}'
        )

    def _init_robot(self):
        self.arm6001.connect()
        self.arm6001.fault_reset(1)
        time.sleep(0.5)
        self.arm_func.robot_init_repeat(self.arm6001, SPEED)
        self.arm6001.deadman_status_set(1)
        self.arm6001.servo_status_set(1)
        time.sleep(1)

        if not self.arm6001.directmotion_mode_inquire():
            self.arm6001.directmotion_mode_set(True)
            time.sleep(1)

        real_q_deg = self.arm6001.currentpos_inquiry(0)
        if real_q_deg is not None:
            self.q_current_rad     = np.radians(real_q_deg)
            self.q_current_deg     = np.array(real_q_deg, dtype=float)
            self.T_robot_start     = self.ik_solver.fk(self.q_current_rad)
            self.T_robot_start_inv = np.linalg.inv(self.T_robot_start)
            self.get_logger().info('>>> 已锚定机械臂初始位姿 <<<')
        else:
            self.get_logger().error('初始化失败：无法读取机械臂关节角！')

    # ── 回调：pika 位姿 ───────────────────────────────────────────
    def _pika_pose_callback(self, msg: PoseStamped):
        p = msg.pose.position
        o = msg.pose.orientation
        quat = np.array([o.x, o.y, o.z, o.w])
        norm = np.linalg.norm(quat)
        if norm < 1e-6:
            return
        quat /= norm

        T_pika = np.eye(4)
        T_pika[:3, :3] = Rotation.from_quat(quat).as_matrix()
        T_pika[:3, 3]  = [p.x, p.y, p.z]

        with self._pika_init_lock:
            if self.T_pika_start is None:
                self.T_pika_start     = T_pika.copy()
                self.T_pika_start_inv = np.linalg.inv(T_pika)
                self.get_logger().info('>>> 已锁定 pika 初始位姿，开始遥操作 <<<')
                return
            T_pika_start_inv = self.T_pika_start_inv

        if self.T_robot_start is None:
            return

        T_target = self.T_robot_start @ T_pika_start_inv @ T_pika
        try:
            self.pose_queue.put_nowait(T_target)
        except queue.Full:
            pass  # 丢弃旧帧，保持低延迟

    # ── 回调：夹爪 ───────────────────────────────────────────────
    def _gripper_callback(self, msg):
        angle = getattr(msg, _GRIPPER_FIELD, 0.0)
        try:
            self.gripper_queue.put_nowait(float(angle))
        except queue.Full:
            pass

    # ── 定时器：发布 8D 状态 ──────────────────────────────────────
    def _publish_state_timer(self):
        if self.q_current_rad is None or self.T_robot_start_inv is None:
            return
        T_curr = self.ik_solver.fk(self.q_current_rad)
        T_rel  = self.T_robot_start_inv @ T_curr

        pos  = T_rel[:3, 3]
        quat = Rotation.from_matrix(T_rel[:3, :3]).as_quat()
        if quat[3] < 0:
            quat = -quat

        msg = Float32MultiArray()
        msg.data = np.concatenate([pos, quat, [self.current_gripper_val]]).astype(np.float32).tolist()
        self.state_pub.publish(msg)

    # ── 定时器：平滑发布夹爪指令 ───────────────────────────────────
    def _publish_gripper_timer(self):
        try:
            angle    = self.gripper_queue.get_nowait()
            hw_dist  = GRIPPER_HW_OPEN if angle > GRIPPER_OPEN_THRESHOLD else GRIPPER_HW_CLOSE
            msg      = Float32()
            msg.data = hw_dist
            self.gripper_pub.publish(msg)
            self.current_gripper_val = angle
        except queue.Empty:
            pass

    # ── IK 验证 ───────────────────────────────────────────────────
    def _ik_valid(self, q_deg: np.ndarray, q_prev_deg: np.ndarray) -> bool:
        in_limits  = (np.all(q_deg >= self.JOINT_LIMITS[:, 0]) and
                      np.all(q_deg <= self.JOINT_LIMITS[:, 1]))
        continuous = np.all(np.abs(q_deg - q_prev_deg) <= self.MAX_DELTA_DEG)
        return in_limits and continuous

    # ── IK 工作线程 ────────────────────────────────────────────────
    def _ik_worker(self):
        rng = np.random.default_rng()
        while rclpy.ok():
            try:
                T_target = self.pose_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            if self.q_current_rad is None:
                continue

            T_target[:3, 3] += EEF_CORRECTION

            q_cur_rad = self.q_current_rad.copy()
            q_cur_deg = self.q_current_deg.copy()

            q_next_rad = self.ik_solver.ik(T_target, q_cur_rad)
            q_next_deg = np.degrees(q_next_rad) if q_next_rad is not None else None

            if q_next_deg is not None and not self._ik_valid(q_next_deg, q_cur_deg):
                q_next_deg = None

            if q_next_deg is None:
                for _ in range(IK_RETRIES):
                    noise     = rng.uniform(-5, 5, len(q_cur_deg))
                    q_try_rad = self.ik_solver.ik(T_target, np.radians(q_cur_deg + noise))
                    if q_try_rad is not None:
                        q_try_deg = np.degrees(q_try_rad)
                        if self._ik_valid(q_try_deg, q_cur_deg):
                            q_next_deg = q_try_deg
                            break

            if q_next_deg is None:
                self.get_logger().warn('IK 求解失败，跳过此帧', throttle_duration_sec=1.0)
                continue

            try:
                self.arm6001.directmotion_insert_instrvec(
                    [q_next_deg.round(3).tolist()], pl=5
                )
                self.q_current_rad = np.radians(q_next_deg)
                self.q_current_deg = q_next_deg
            except Exception as e:
                self.get_logger().error(f'发送轨迹失败: {e}')
                real_q = self.arm6001.currentpos_inquiry(0)
                if real_q is not None:
                    self.q_current_rad = np.radians(real_q)
                    self.q_current_deg = np.array(real_q, dtype=float)

    def shutdown(self):
        self.arm6001.directmotion_mode_set(False)
        time.sleep(0.2)
        self.arm_func.robot_stop(self.arm6001)
        self.arm6001.disconnect()


def main(args=None):
    rclpy.init(args=args)
    node = ArmTeleopNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('收到停止信号')
    finally:
        node.shutdown()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
