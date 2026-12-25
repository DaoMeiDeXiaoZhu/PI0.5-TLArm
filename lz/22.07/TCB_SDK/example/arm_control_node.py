#!/usr/bin/env python3
"""
arm_trajectory_node.py (Ego-Centric 8D Vector 版)

功能说明:
1. 启动时锚定初始位姿 (t=0)。
2. 高频发布 8D 相对状态 (State) 供模型推理订阅。
3. 订阅模型下发的 8D 动作序列 (Action Chunk)，解算 IK 推入直接运动队列。
4. 使用独立定时器平滑下发夹爪角度，实现与机械臂速度的完美对齐。
"""
import os
import sys
import time
import threading
import queue

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, Float32MultiArray, Float32, Bool
from scipy.spatial.transform import Rotation
import time

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(current_dir, '..')))

from robotarm_sdk import RobotArmSDK
from utils.robotarm_function import RobotArmFunction
from tracikpy import TracIKSolver

# --- 话题配置 ---
ACTION_TOPIC = '/arm_trajectory'           # 订阅：模型输出的 8D Action Chunk
DONE_TOPIC   = '/chunk_done'               # 发布：执行完成信号
STATE_TOPIC  = '/model/observation_state'  # 发布：给模型看的 8D 实时相对状态
GRIPPER_TOPIC = '/hardware/gripper_cmd'    # 发布：发给硬件节点的夹爪实际控制指令

ROBOT_IP     = '192.0.2.13'
SPEED        = 100
IK_RETRIES   = 50
POINTS_PER_MSG = 20
DIM_PER_POINT  = 8   # 【核心修改】维度由 14 改为 8 (3平移 + 4四元数 + 1夹爪)

# 世界坐标系下的 IK 目标补偿（单位：米），用于修正 FK tip frame 与训练 SLAM 采集点的系统性偏差
# X: 修正水平面内前后偏差 (正 = 往机器人前方移)
# Z: 正值抬高目标点，防止下扎太深 (若夹爪戳穿垫子，加大Z值)
EEF_CORRECTION = np.array([0.005, 0.0, 0.0])  # [X, Y, Z]


class ArmTrajectoryNode(Node):

    def __init__(self):
        super().__init__('arm_trajectory_node')

        # ── 1. 机械臂 SDK 初始化 ──────────────────────
        self.arm6001 = RobotArmSDK(ROBOT_IP, 6001, 0)
        self.arm_func = RobotArmFunction()
        self.is_close = False
        self.start_time = time.time()

        # ── 2. TracIK 初始化 ──────────────────────────────────────────────────
        urdf_path = os.path.abspath(os.path.join(
            current_dir,
            '../models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf'
        ))
        import hashlib
        with open(urdf_path, 'rb') as _f:
            _md5 = hashlib.md5(_f.read()).hexdigest()[:8]
        self.get_logger().info(f'URDF: {urdf_path}  md5={_md5}')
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

        # ── 3. 核心状态与参考系 (Ego-Centric) ────────────────────────────────
        self.T_robot_start     = None   # t=0 时的位姿矩阵
        self.T_robot_start_inv = None   # t=0 时的逆矩阵 (用于算相对状态)
        self.q_current_rad     = None   
        self.q_current_deg     = None
        self.current_gripper_val = 1.71  # 训练数据均以全开夹爪起始，初始化为全开

        # 运动队列
        self.pose_queue: queue.Queue = queue.Queue(maxsize=5)
        # 夹爪指令队列 (用于平滑发布)
        self.gripper_queue: queue.Queue = queue.Queue(maxsize=200)

        self.declare_parameter('gripper_pub_interval', 0.05)  # 默认 50ms 一次
        gripper_interval = self.get_parameter('gripper_pub_interval').value

        # 执行机械臂初始化，并锚定 t=0 坐标系
        self._init_robot()

        # ── 5. ROS 订阅、发布与定时器 ───────────────────────────────────────────
        self.create_subscription(Float64MultiArray, ACTION_TOPIC, self._action_callback, 10)

        self.chunk_done_pub = self.create_publisher(Bool, DONE_TOPIC, 10)
        self.state_pub      = self.create_publisher(Float32MultiArray, STATE_TOPIC, 10)
        self.gripper_pub    = self.create_publisher(Float32, GRIPPER_TOPIC, 10)

        # 定时器 1: 高频发布 8D 状态 (30Hz)
        self.create_timer(1.0 / 30.0, self._publish_state_timer)
        # 定时器 2: 按照指定间隔平滑发布夹爪指令
        self.create_timer(gripper_interval, self._publish_gripper_timer)

        # ── 6. IK 工作线程（后台）───────────────────────────────────────
        threading.Thread(target=self._ik_worker, daemon=True).start()

        # 启动后立即打开夹爪，与训练数据初始状态保持一致
        self.create_timer(1.0, self._open_gripper_once)
        self._gripper_opened = False

        self.get_logger().info('arm_trajectory_node (Ego-Centric + 平滑夹爪) 已启动')

    def _init_robot(self):
        self.arm6001.connect()
        self.arm6001.fault_reset(1)
        time.sleep(0.5)
        self.arm_func.robot_init_repeat(self.arm6001, SPEED)
        self.arm6001.deadman_status_set(1)
        self.arm6001.servo_status_set(1)
        time.sleep(1)

        open_status = self.arm6001.directmotion_mode_inquire()
        if not open_status:
            self.arm6001.directmotion_mode_set(True)
            time.sleep(1)

        # 初始化时，读取机械臂当前关节角，正运动学算一次，作为世界原点 T_robot_start
        real_q_deg = self.arm6001.currentpos_inquiry(0)
        if real_q_deg is not None:
            self.q_current_rad = np.radians(real_q_deg)
            self.q_current_deg = np.array(real_q_deg, dtype=float)
            
            # 使用 TracIK 计算正运动学 (FK) 得到 4x4 矩阵
            self.T_robot_start = self.ik_solver.fk(self.q_current_rad)
            self.T_robot_start_inv = np.linalg.inv(self.T_robot_start)
            self.get_logger().info('>>> 已锚定 t=0 初始位姿 (Ego-Centric) <<<')
        else:
            self.get_logger().error('初始化失败：无法读取机械臂关节角！')

    def _open_gripper_once(self):
        if not self._gripper_opened:
            self._gripper_opened = True
            msg = Float32()
            msg.data = 0.1  # 硬件全开 = 0.1m
            self.gripper_pub.publish(msg)
            self.get_logger().info('>>> 夹爪已打开 (初始化) <<<')

    def _publish_done(self):
        done_msg = Bool()
        done_msg.data = True
        self.chunk_done_pub.publish(done_msg)

    def _resync_state_from_robot(self):
        real_q_deg = self.arm6001.currentpos_inquiry(0)
        if real_q_deg is not None:
            self.q_current_rad = np.radians(real_q_deg)
            self.q_current_deg = np.array(real_q_deg, dtype=float)

    # ─────────────────────────────────────────────────────────
    # 核心模块 1：发布实时 8D 状态供模型推理
    # ─────────────────────────────────────────────────────────
    def _publish_state_timer(self):
        if self.T_robot_start_inv is None:
            return

        # 1. 获取最新关节角并算 FK，得到 T_curr
        # 注意：为避免高频读取 SDK 阻塞，直接使用 _ik_worker 中维护的 self.q_current_rad 
        # (如果机械臂在静止，也可调 SDK. 为了稳妥这里用内部状态)
        if self.q_current_rad is None: return
        T_curr = self.ik_solver.fk(self.q_current_rad)

        # 2. 计算相对矩阵 T_rel
        T_rel = self.T_robot_start_inv @ T_curr

        # 3. 提取平移和四元数，强制 qw>=0（与训练数据保持一致）
        state_pos = T_rel[:3, 3]
        state_quat = Rotation.from_matrix(T_rel[:3, :3]).as_quat()
        if state_quat[3] < 0:
            state_quat = -state_quat

        # 4. 组装 8D 向量: [dx, dy, dz, dqx, dqy, dqz, dqw, gripper]
        state_8d = np.concatenate([state_pos, state_quat, [self.current_gripper_val]])

        msg = Float32MultiArray()
        msg.data = state_8d.astype(np.float32).tolist()
        self.state_pub.publish(msg)

    # ─────────────────────────────────────────────────────────
    # 核心模块 2：平滑夹爪发布队列
    # ─────────────────────────────────────────────────────────
    def _publish_gripper_timer(self):
        """按照固定间隔，从队列中取出一个夹爪动作下发"""
        try:
            target_gripper = self.gripper_queue.get_nowait()
            GRIPPER_MODEL_MAX = 1.71
            GRIPPER_HW_MAX    = 0.1
            # 二值化：超过一半全开，不超过一半全夹紧
            if float(target_gripper) > 0.70 and not self.is_close:
                hw_distance = GRIPPER_HW_MAX  # 完全张开
                self.is_close = False
            elif float(target_gripper) >1.1 and self.is_close:
                hw_distance = GRIPPER_HW_MAX
                self.is_close = False
            else:
                self.is_close = True
                hw_distance = 0.01             # 完全夹紧
            msg = Float32()
            msg.data = hw_distance
            self.gripper_pub.publish(msg)
            self.current_gripper_val = float(target_gripper)
        except queue.Empty:
            pass

    # ─────────────────────────────────────────────────────────
    # 核心模块 3：处理 Action Chunk
    # ─────────────────────────────────────────────────────────
    def _action_callback(self, msg: Float64MultiArray):
        expected = POINTS_PER_MSG * DIM_PER_POINT
        if len(msg.data) != expected:
            self.get_logger().warn(f'消息长度异常: 期望 {expected}，实际 {len(msg.data)}')
            return

        # Reshape 为 (10, 8) 的矩阵
        actions_8d = np.array(msg.data).reshape(POINTS_PER_MSG, DIM_PER_POINT)

        try:
            self.pose_queue.put(actions_8d, block=False)
        except queue.Full:
            self.get_logger().warn('队列已满，丢弃并发送 Done。')
            self._publish_done()

    def _ik_valid(self, q_deg: np.ndarray, q_prev_deg: np.ndarray) -> bool:
        in_limits = (np.all(q_deg >= self.JOINT_LIMITS[:, 0]) and
                     np.all(q_deg <= self.JOINT_LIMITS[:, 1]))
        continuous = np.all(np.abs(q_deg - q_prev_deg) <= self.MAX_DELTA_DEG)
        return in_limits and continuous

    def _solve_ik_batch(self, actions: np.ndarray) -> tuple[list, list]:
        """将 8D 相对动作解析为绝对 Joint 轨迹和夹爪序列"""
        q_cur_rad = self.q_current_rad.copy()
        q_cur_deg = self.q_current_deg.copy()
        rng = np.random.default_rng()

        # chunk 开始时刻的真实 FK，作为整个 chunk 的固定基准
        # chunk-relative 格式：action[j] = delta(chunk_start → chunk_start+j+1)
        # T_abs_j = T_base @ T_delta_j，每步直接相对基准而非链式累加
        T_base = self.ik_solver.fk(q_cur_rad)

        joint_traj  = []
        gripper_traj = []

        for i, action in enumerate(actions):
            action_pos  = action[0:3]
            action_quat = action[3:7]
            gripper_cmd = action[7]

            action_quat = action_quat / np.linalg.norm(action_quat)

            T_delta = np.eye(4)
            T_delta[:3, :3] = Rotation.from_quat(action_quat).as_matrix()
            T_delta[:3, 3]  = action_pos

            # chunk-relative: 直接将 delta 叠加到 chunk 起始绝对位姿
            T_target = T_base @ T_delta
            if time.time() - self.start_time < 20:  # 60秒后启用补偿，给足时间让机械臂移动到位
                T_target[:3, 3] += EEF_CORRECTION   # 世界坐标系补偿

            q_next_rad = self.ik_solver.ik(T_target, q_cur_rad)
            q_next_deg = np.degrees(q_next_rad) if q_next_rad is not None else None

            if q_next_deg is not None and not self._ik_valid(q_next_deg, q_cur_deg):
                q_next_deg = None

            if q_next_deg is None:
                for _ in range(IK_RETRIES):
                    noise = rng.uniform(-5, 5, len(q_cur_deg))
                    q_try_rad = self.ik_solver.ik(T_target, np.radians(q_cur_deg + noise))
                    if q_try_rad is not None:
                        q_try_deg = np.degrees(q_try_rad)
                        if self._ik_valid(q_try_deg, q_cur_deg):
                            q_next_deg = q_try_deg
                            break

            if q_next_deg is None:
                self.get_logger().warn(f'IK 第 {i} 点求解失败，阻断当前 Chunk')
                self._resync_state_from_robot()
                self._publish_done()
                return None, None

            joint_traj.append(np.round(q_next_deg, 3).tolist())
            gripper_traj.append(gripper_cmd)
            # q_cur_rad 只用作 IK seed（给求解器提供邻近初值），不用于 T_target 计算
            q_cur_rad = np.radians(q_next_deg)
            q_cur_deg = q_next_deg

        # 不在这里更新 self.q_current_rad，等 chunk 实际执行完后由 _wait_for_execution 重读
        return joint_traj, gripper_traj

    def _ik_worker(self):
        while rclpy.ok():
            try:
                actions_8d = self.pose_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            joint_traj, gripper_traj = self._solve_ik_batch(actions_8d)
            if joint_traj is None:
                continue

            try:
                # 1. 将所有夹爪指令塞入定时器队列，由定时器平缓发布
                for g_cmd in gripper_traj:
                    self.gripper_queue.put(g_cmd)

                # 2. 将手臂轨迹分批推给底层队列（SDK 单包上限 65535 字节，每批最多 10 点）
                BATCH = 10
                for i in range(0, len(joint_traj), BATCH):
                    self.arm6001.directmotion_insert_instrvec(joint_traj[i:i + BATCH], pl=5)
                self.get_logger().info('Chunk 动作入队，开始执行...')

                target_q_deg = joint_traj[-1]
                self._wait_for_execution(target_q_deg)

            except Exception as e:
                self.get_logger().error(f'执行异常: {e}')
                self._resync_state_from_robot() 
                self._publish_done()

    def _wait_for_execution(self, target_q_deg, tolerance=0.5, timeout=10.0):
        start_time = time.time()
        while rclpy.ok():
            current_q = self.arm6001.currentpos_inquiry(0)
            if current_q is None:
                continue

            max_diff = np.max(np.abs(np.array(current_q) - np.array(target_q_deg)))
            if max_diff < tolerance or (time.time() - start_time) > timeout:
                time.sleep(0.1)  # 停稳缓冲
                self._resync_state_from_robot()
                self._publish_done()
                break

            time.sleep(0.05)

    def shutdown(self):
        self.T_robot_start = None
        self.T_robot_start_inv = None
        self.arm6001.directmotion_mode_set(False)
        time.sleep(0.2)
        self.arm_func.robot_stop(self.arm6001)
        self.arm6001.disconnect()

def main(args=None):
    rclpy.init(args=args)
    node = ArmTrajectoryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('收到停止信号')
    finally:
        node.shutdown()
        rclpy.shutdown()

if __name__ == '__main__':
    main()