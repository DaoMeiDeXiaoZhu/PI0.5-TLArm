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
from sensor_msgs.msg import JointState
from scipy.spatial.transform import Rotation
import signal

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(current_dir, '..')))
SDK_DIR = os.path.join(current_dir, "天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86")
sys.path.insert(0, SDK_DIR)

import nrc_interface as nrc
from tl_kinematics import RobotKinematics

try:
    from data_msgs.msg import Gripper as GripperMsg
    _GRIPPER_FIELD = 'angle'
except ImportError:
    from std_msgs.msg import Float32 as GripperMsg
    _GRIPPER_FIELD = 'data'

# --- 话题配置 ---
PIKA_POSE_TOPIC    = '/pika_pose'
GRIPPER_IN_TOPIC   = '/sensor/gripper/data'
STATE_TOPIC        = '/model/observation_state'
GRIPPER_CMD_TOPIC  = '/hardware/gripper/ctrl'
JOINT_TOPIC  = '/machineArm/joint'
EEFPOSE_TOPIC  = '/machineArm/eefPose'

ROBOT_IP    = '192.0.2.13'
CTRL_PORT   = '6001'
SERVO_PORT  = '7000'
SPEED       = 100
IK_RETRIES  = 50

SERVO_VMAX = [60,    60,    60,    60,    60,    60,    60]
SERVO_AMAX = [3000,  3000,  3000,  3000,  3000,  3000,  3000]
SERVO_JMAX = [50000, 50000, 50000, 50000, 50000, 50000, 50000]

# 夹爪开合阈值：pika gripper angle > 此值视为张开（可按实际标定值调整）
GRIPPER_OPEN_THRESHOLD = 0.5
GRIPPER_HW_OPEN  = 0.1   # 硬件全张开（m）
GRIPPER_HW_CLOSE = 0.01  # 硬件全夹紧（m）

# 末端执行器世界坐标补偿（米）
EEF_CORRECTION = np.array([0.005, 0.0, 0.0])


class ArmTeleopNode(Node):

    def __init__(self):
        super().__init__('arm_teleop_node')

        # ── 1. nrc 连接句柄 ───────────────────────────────────────
        self.ctrl_fd   = None  # 6001 端口：位置查询
        self.socket_fd = None  # 7000 端口：servoJ 控制

        # ── 2. TracIK ────────────────────────────────────────────
        urdf_path = os.path.abspath(os.path.join(
            current_dir,
            '../models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf'
        ))
        self.ik_solver = RobotKinematics(
            urdf_path,
            'tl_robot_link0',
            'tl_robot_link_end' ,
            publish_ik_values = False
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

        # 订阅回调只存最新值，30Hz 定时器统一读取
        self._latest_T_pika      = None
        self._latest_gripper_angle = None
        self._latest_lock        = threading.Lock()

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

        self.state_pub      = self.create_publisher(Float32MultiArray, STATE_TOPIC, 10)
        self.gripper_pub    = self.create_publisher(Float32, GRIPPER_CMD_TOPIC, 10)
        self.joint_angle_pub = self.create_publisher(JointState, JOINT_TOPIC, 10)
        self.eef_pose_pub    = self.create_publisher(PoseStamped, EEFPOSE_TOPIC, 10)

        # 30Hz 定时器：统一处理位姿+夹爪，发布状态
        self.create_timer(1.0 / 30.0, self._control_timer)
        # 60Hz 定时器：发布当前关节角（度）
        self.create_timer(1.0 / 60.0, self._joint_angle_timer)

        # ── 6. IK 工作线程 ────────────────────────────────────────
        threading.Thread(target=self._ik_worker, daemon=True).start()

        self.get_logger().info(
            f'arm_teleop_node 已启动，监听 {PIKA_POSE_TOPIC} 和 {GRIPPER_IN_TOPIC}'
        )

    def _get_current_q_deg(self):
        pos = nrc.VectorDouble(7)
        ret = nrc.get_current_position(self.ctrl_fd, 0, pos)
        if ret == nrc.SUCCESS:
            return [round(pos[i], 4) for i in range(7)]
        return None

    def _init_robot(self):
        # ── 6001 控制端口（位置查询）─────────────────────────────
        self.ctrl_fd = nrc.connect_robot(ROBOT_IP, CTRL_PORT)
        if self.ctrl_fd <= 0:
            self.get_logger().error(f'6001 连接失败: ctrl_fd={self.ctrl_fd}')
            return

        # ── 7000 servoJ 端口 ─────────────────────────────────────
        self.socket_fd = nrc.connect_robot(ROBOT_IP, SERVO_PORT)
        if self.socket_fd <= 0:
            self.get_logger().error(f'nrc 连接失败: socket_fd={self.socket_fd}')
            return
        nrc.set_servo_state(self.socket_fd, 1)
        nrc.set_current_mode(self.socket_fd, 2)

        ret_ctrl = nrc.clear_error(self.ctrl_fd)
        ret_servo = nrc.clear_error(self.socket_fd)

        print(f"清除错误返回值(ret_ctrl) = {ret_ctrl}")
        print(f"清除错误返回值(ret_servo) = {ret_servo}")

        nrc.set_servo_state(self.ctrl_fd, 1)
        time.sleep(1)
        nrc.set_current_mode(self.ctrl_fd, 2)
        nrc.set_speed(self.ctrl_fd, 30)
        nrc.set_servo_poweron(self.socket_fd)
        nrc.open_servoJ(self.socket_fd, SERVO_VMAX, SERVO_AMAX, SERVO_JMAX)
        time.sleep(0.2)
        self.get_logger().info('>>> servoJ 模式已打开 <<<')

        real_q_deg = self._get_current_q_deg()
        if real_q_deg is not None:
            self.q_current_rad     = np.radians(real_q_deg)
            self.q_current_deg     = np.array(real_q_deg, dtype=float)
            self.T_robot_start     = self.ik_solver.fkine(self.q_current_rad,unit='radians')
            self.T_robot_start_inv = np.linalg.inv(self.T_robot_start)
            self.get_logger().info('>>> 已锚定机械臂初始位姿 <<<')
            parent_pid = os.environ.get('PARENT_PID')
            if parent_pid:
                os.kill(int(parent_pid), signal.SIGUSR1)
        else:
            self.get_logger().error('初始化失败：无法读取机械臂关节角！')

    # ── 回调：只存最新值，不做任何处理 ──────────────────────────────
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
        with self._latest_lock:
            self._latest_T_pika = T_pika

    def _gripper_callback(self, msg):
        angle = getattr(msg, _GRIPPER_FIELD, 0.0)
        with self._latest_lock:
            self._latest_gripper_angle = float(angle)

    # ── 60Hz 定时器：发布当前关节角（度）──────────────────────────────
    def _joint_angle_timer(self):
        q_rad = self.q_current_rad
        if q_rad is None:
            return
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = ['j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'j7']
        msg.position = q_rad.tolist()
        self.joint_angle_pub.publish(msg)
        T_curr = self.ik_solver.fkine(q_rad, unit='radians')
        pos    = T_curr[:3, 3]
        quat    = Rotation.from_matrix(T_curr[:3, :3]).as_quat()  # [x, y, z, w]
        msg_eef = PoseStamped()
        msg_eef.header.stamp = self.get_clock().now().to_msg()
        msg_eef.pose.position.x = pos[0]
        msg_eef.pose.position.y = pos[1]
        msg_eef.pose.position.z = pos[2]
        msg_eef.pose.orientation.x = quat[0]
        msg_eef.pose.orientation.y = quat[1]
        msg_eef.pose.orientation.z = quat[2]
        msg_eef.pose.orientation.w = quat[3]
        self.eef_pose_pub.publish(msg_eef)


    # ── 30Hz 定时器：统一读取最新数据，发布状态+夹爪指令+入 IK 队列 ──
    def _control_timer(self):
        with self._latest_lock:
            T_pika = self._latest_T_pika
            gripper_angle = self._latest_gripper_angle

        # ── 位姿处理 ──
        if T_pika is not None:
            with self._pika_init_lock:
                if self.T_pika_start is None:
                    self.T_pika_start     = T_pika.copy()
                    self.T_pika_start_inv = np.linalg.inv(T_pika)
                    self.get_logger().info('>>> 已锁定 pika 初始位姿，开始遥操作 <<<')
                else:
                    T_pika_start_inv = self.T_pika_start_inv
                    if self.T_robot_start is not None:
                        T_rel_pika = T_pika_start_inv @ T_pika
                        delta_pos = np.linalg.norm(T_rel_pika[:3, 3])
                        self.get_logger().info(
                            f'pika 位移: {delta_pos*1000:.1f}mm  '
                            f'dt=[{T_rel_pika[0,3]*1000:.1f},{T_rel_pika[1,3]*1000:.1f},{T_rel_pika[2,3]*1000:.1f}]mm',
                            throttle_duration_sec=1.0
                        )
                        T_target = self.T_robot_start @ T_rel_pika
                        try:
                            self.pose_queue.put_nowait((time.time(), T_target))
                        except queue.Full:
                            pass

        # ── 夹爪指令 ──
        if gripper_angle is not None:
            # hw_dist = GRIPPER_HW_OPEN if gripper_angle > GRIPPER_OPEN_THRESHOLD else GRIPPER_HW_CLOSE
            # self.get_logger().info(f'夹爪指令: angle={gripper_angle:.3f} -> hw_dist={hw_dist:.3f}')
            msg = Float32()
            msg.data = gripper_angle / (17.1)
            # self.get_logger().info(f'夹爪指令: angle={gripper_angle / (17.1):.3f}')
            self.gripper_pub.publish(msg)
            self.current_gripper_val = gripper_angle

        # ── 发布 8D 状态 ──
        if self.q_current_rad is not None and self.T_robot_start_inv is not None:
            T_curr = self.ik_solver.fkine(self.q_current_rad, unit='radians')
            T_rel  = self.T_robot_start_inv @ T_curr
            pos    = T_rel[:3, 3]
            quat   = Rotation.from_matrix(T_rel[:3, :3]).as_quat()
            if quat[3] < 0:
                quat = -quat
            state_msg = Float32MultiArray()
            state_msg.data = np.concatenate([pos, quat, [self.current_gripper_val]]).astype(np.float32).tolist()
            self.state_pub.publish(state_msg)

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
                enqueue_time, T_target = self.pose_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            wait_ms = (time.time() - enqueue_time) * 1000
            self.get_logger().info(
                f'队列等待: {wait_ms:.1f}ms  队列剩余: {self.pose_queue.qsize()}',
                throttle_duration_sec=1.0
            )

            if self.q_current_rad is None:
                continue

            T_target[:3, 3] += EEF_CORRECTION

            q_cur_rad = self.q_current_rad.copy()
            q_cur_deg = self.q_current_deg.copy()

            # ── IK 计时 ──
            t_ik_start = time.time()
            q_next_deg = self.ik_solver.ikine(T_target, q_cur_deg)
            # q_next_deg = np.degrees(q_next_rad) if q_next_rad is not None else None

            if q_next_deg is not None and not self._ik_valid(q_next_deg, q_cur_deg):
                q_next_deg = None

            retries_used = 0
            if q_next_deg is None:
                for retries_used in range(1, IK_RETRIES + 1):
                    noise     = rng.uniform(-5, 5, len(q_cur_deg))
                    q_try_deg = self.ik_solver.ikine(T_target, q_cur_deg + noise)
                    if q_try_deg is not None:
                        if self._ik_valid(q_try_deg, q_cur_deg):
                            q_next_deg = q_try_deg
                            break

            t_ik_ms = (time.time() - t_ik_start) * 1000

            if q_next_deg is None:
                self.get_logger().warn(
                    f'IK 求解失败，跳过此帧 (耗时 {t_ik_ms:.1f}ms, 重试 {retries_used} 次)',
                    throttle_duration_sec=1.0
                )
                continue

            self.get_logger().info(
                f'IK 耗时: {t_ik_ms:.1f}ms  重试: {retries_used} 次  目标: {q_next_deg.round(1).tolist()}',
                throttle_duration_sec=1.0
            )

            try:
                ret = nrc.set_servoJ_pos(self.socket_fd, q_next_deg.round(3).tolist())
                self.get_logger().info(
                    f'→ servoJ 已发送 ret={ret}  目标={q_next_deg.round(1).tolist()}',
                    throttle_duration_sec=1.0
                )
                self.q_current_rad = np.radians(q_next_deg)
                self.q_current_deg = q_next_deg
            except Exception as e:
                self.get_logger().error(f'servoJ 发送失败: {e}')
                real_q = self._get_current_q_deg()
                if real_q is not None:
                    self.q_current_rad = np.radians(real_q)
                    self.q_current_deg = np.array(real_q, dtype=float)

    def shutdown(self):
        if self.socket_fd is not None and self.socket_fd > 0:
            nrc.close_servoJ(self.socket_fd)
            nrc.disconnect_robot(self.socket_fd)
        if self.ctrl_fd is not None and self.ctrl_fd > 0:
            nrc.disconnect_robot(self.ctrl_fd)


def main(args=None):
    rclpy.init(args=args)
    node = ArmTeleopNode()
    stop_event = threading.Event()

    def _wait_for_enter():
        print('>>> 按回车键退出控制 <<<')
        sys.stdin.readline()
        stop_event.set()

    threading.Thread(target=_wait_for_enter, daemon=True).start()

    try:
        while rclpy.ok() and not stop_event.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info('收到停止信号，正在关闭...')
        node.shutdown()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
