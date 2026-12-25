#!/usr/bin/env python3
import os
import sys
import time
import numpy as np
import h5py
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
current_dir = os.path.dirname(os.path.abspath(__file__))

# =========================================================
# SDK 导入
# =========================================================
lib_path = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(lib_path)

from robotarm_sdk import RobotArmSDK
from utils.robotarm_function import RobotArmFunction

# =========================================================
# 运动学库导入
# =========================================================
kinematics_path = os.path.abspath(os.path.join(current_dir, '..')) + "/utils"
sys.path.append(kinematics_path)

import tl_kinematics


class HDF5TrajectoryRunner:

    def __init__(self):

        # =====================================================
        # 机械臂配置
        # =====================================================
        self.robotarm_IP = "198.51.100.15"

        self.robotarm_port1 = 6001
        self.robotarm_port2 = 7000

        self.speed = 100

        self.robotarm6001 = RobotArmSDK(
            self.robotarm_IP,
            self.robotarm_port1,
            0
        )

        self.robotarm7000 = RobotArmSDK(
            self.robotarm_IP,
            self.robotarm_port2,
            0
        )

        self.robotarm_func = RobotArmFunction()

        # =====================================================
        # URDF 与运动学
        # =====================================================
        self.urdf_path = os.path.abspath(
            os.path.join(
                current_dir,
                '../models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf'
            )
        )

        base_frame = "tl_robot_link0"
        end_frame = "tl_robot_link_end"

        self.robot = tl_kinematics.RobotKinematics(
            self.urdf_path,
            base_frame,
            end_frame
        )

        # 关节限位（度）[lower, upper]，对应关节 1-7（来自 joint_cfg.yaml）
        self.JOINT_LIMITS = np.array([
            [-360.,  360.],  # J1
            [-135.,  135.],  # J2
            [-360.,  360.],  # J3
            [-235.,   55.],  # J4
            [-360.,  360.],  # J5
            [-200.,   35.],  # J6
            [-360.,  360.],  # J7
        ])
        # 相邻帧最大允许关节跳变（度），超过则视为解不连续
        self.MAX_DELTA_DEG = 40.0

    def _ik_valid(self, q: np.ndarray, q_prev: np.ndarray) -> bool:
        """关节限位 + 连续性双重校验"""
        in_limits = (np.all(q >= self.JOINT_LIMITS[:, 0]) and
                     np.all(q <= self.JOINT_LIMITS[:, 1]))
        continuous = np.all(np.abs(q - q_prev) <= self.MAX_DELTA_DEG)
        return in_limits and continuous

    # =========================================================
    # RPY -> 齐次矩阵（ZYX 内旋，单位 m / rad）
    # =========================================================
    @staticmethod
    def rpy_to_matrix(x, y, z, roll, pitch, yaw):
        R = Rotation.from_euler('zyx', [yaw, pitch, roll], degrees=False).as_matrix()
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [x, y, z]
        return T

    # =========================================================
    # HDF5 -> IK
    # q_init_deg: 从机械臂实时读取的当前关节角（度），保证在 URDF 限位内
    # ========================================================1
    def calc_trajectory_from_hdf5(self, h5_filepath, dataset_name, q_init_deg, ik_step=3,exec_step=3, use_spline=True):

        print(f"正在加载 HDF5 数据: {h5_filepath}")

        with h5py.File(h5_filepath, 'r') as f:
            ef_pose_data = np.array(f[dataset_name])

        left_arm_poses = ef_pose_data[:, 0:6]   # [x, y, z, roll, pitch, yaw]  单位: m, rad
        left_gripper   = ef_pose_data[:, 6]
        
        total_points = len(left_arm_poses)

        # 采集器世界坐标系 -> 机械臂基坐标系 的对齐旋转矩阵
        theta = np.radians(135) # 将 145度 转换为弧度
        ALIGN_R = np.array([
            [ np.cos(theta), -np.sin(theta),  0.0],
            [ np.sin(theta),  np.cos(theta),  0.0],
            [           0.0,            0.0,  1.0]
        ])

        # fkine 默认单位为度
        q_init_deg = np.array(q_init_deg)
        T_robot_start = self.robot.fkine(q_init_deg)
        P_robot_start = T_robot_start[:3, 3]
        R_robot_start = T_robot_start[:3, :3]

        # 采集器起始位姿
        T_hdf5_start    = self.rpy_to_matrix(*left_arm_poses[0])
        P_tracker_start = T_hdf5_start[:3, 3]
        R_tracker_start = T_hdf5_start[:3, :3]

        print(f"机械臂起始末端位置(m): {np.round(P_robot_start, 4)}")
        
        # 1. 提取需要进行 IK 解算的稀疏索引 (确保包含首尾点)
        sparse_indices = list(range(0, total_points, ik_step))
        if sparse_indices[-1] != total_points - 1:
            sparse_indices.append(total_points - 1)

        print(f"原始轨迹共 {total_points} 个路点，降采样步长={ik_step}，仅需解算 {len(sparse_indices)} 次 IK...")

        q_sparse_deg = []
        sparse_indices_solved = []   # 记录实际解算成功的稀疏索引
        q_current = q_init_deg.copy()   # ikine 期望度数

        start_time = time.time()

        # 2. 仅对稀疏点进行解算
        for idx in sparse_indices:

            T_hdf5_curr    = self.rpy_to_matrix(*left_arm_poses[idx])
            P_tracker_curr = T_hdf5_curr[:3, 3]
            R_tracker_curr = T_hdf5_curr[:3, :3]

            # 平移增量：采集器空间 -> 机械臂基坐标系
            Delta_P_tracker = P_tracker_curr - P_tracker_start
            Delta_P_robot   = ALIGN_R @ Delta_P_tracker
            P_target        = P_robot_start + Delta_P_robot

            # 旋转增量：采集器空间的相对转动直接映射到机械臂世界系
            # 注意：不对旋转增量做 ALIGN_R 共轭变换，否则 ALIGN_R 的 90° Z 旋转
            # 会把俯仰轴(Y)变换成横滚轴(X)，导致俯仰与横滚互换。
            Delta_R_tracker = R_tracker_curr @ R_tracker_start.T
            R_target        = Delta_R_tracker @ R_robot_start

            T_target = np.eye(4)
            T_target[:3, :3] = R_target
            T_target[:3,  3] = P_target

            # ikine 接收度数初值，返回度数
            q_next = self.robot.ikine(T_target, q_current)

            # 机制①：超限或跳变则丢弃，触发 retry
            if q_next is not None and not self._ik_valid(q_next, q_current):
                q_next = None

            if q_next is None:
                # 机制②：在 q_current 附近随机扰动，找满足限位+连续性的解
                rng = np.random.default_rng()
                for _ in range(200):
                    noise = rng.uniform(-10, 10, len(q_current))
                    q_try = self.robot.ikine(T_target, q_current + noise)
                    if q_try is not None and self._ik_valid(q_try, q_current):
                        q_next = q_try
                        break
                if q_next is None:
                    print(f"[WARN] 原始索引 {idx} 处 IK 彻底失败（含约束），跳过此点")
                    continue   # 跳过，不终止整个解算

            q_sparse_deg.append(q_next)
            sparse_indices_solved.append(idx)
            q_current = q_next   # 保持度数，供下一帧 ikine 使用

        print(f"稀疏 IK 解算完成，耗时: {time.time() - start_time:.2f} 秒")

        n_skipped = len(sparse_indices) - len(q_sparse_deg)
        if n_skipped:
            print(f"[WARN] 共跳过 {n_skipped} 个稀疏点，插值将绕过这些位置")

        if len(q_sparse_deg) < 2:
            print("[ERROR] 成功解算的稀疏点不足 2 个，无法插值")
            return np.array([]), left_gripper

        # use_spline=None 时自动判断：有稀疏采样或有跳过点才需要插值
        need_spline = (ik_step > 1 or n_skipped > 0) if use_spline is None else use_spline

        if need_spline:
            exec_indices = np.arange(0, total_points, exec_step)
            if exec_indices[-1] != total_points - 1:
                exec_indices = np.append(exec_indices, total_points - 1)
            print(f"正在进行关节空间三次样条插值，输出 {len(exec_indices)} 个执行点...")
            cs = CubicSpline(sparse_indices_solved, q_sparse_deg, axis=0)
            q_trajectory_deg_dense = cs(exec_indices)
        else:
            print(f"跳过样条插值，直接使用 {len(q_sparse_deg)} 个 IK 解")
            q_trajectory_deg_dense = np.array(q_sparse_deg)

        return q_trajectory_deg_dense, left_gripper

    # =========================================================
    # 核心：运行到真实机械臂
    # =========================================================
    def run_on_real_robot(self, h5_filepath, dataset_name="eef_pose"):

        try:
            # =========================================================
            # 第一步：连接并初始化机械臂，读取真实关节角
            # =========================================================
            self.robotarm6001.connect()

            print("正在执行机械臂初始化与使能...")
            self.robotarm6001.fault_reset(1)
            time.sleep(0.5)
            self.robotarm_func.robot_init_repeat(self.robotarm6001, self.speed)
            self.robotarm6001.deadman_status_set(1)
            self.robotarm6001.servo_status_set(1)
            time.sleep(1)

            # 读取当前关节角（度），保证在 URDF 限位内
            q_init_deg = self.robotarm6001.currentpos_inquiry(0)
            print(f"当前关节角(deg): {[round(v, 3) for v in q_init_deg]}")

            # =========================================================
            # 第二步：离线解算 IK 轨迹
            # =========================================================
            joint_traj_deg, gripper_traj = self.calc_trajectory_from_hdf5(
                h5_filepath, dataset_name, q_init_deg
            )

            if len(joint_traj_deg) == 0:
                return

            # ikine 已返回度数，直接保留3位小数
            joint_traj_deg = np.round(joint_traj_deg, 3).tolist()
            total_points = len(joint_traj_deg)
            print(f"解算完成！共 {total_points} 个点位。")

            # =========================================================
            # 第三步：逐点下发队列指令
            # =========================================================
            open_status = self.robotarm6001.directmotion_mode_inquire()
            if not open_status:
                print(">>> 开启直接控制(队列)运动模式 <<<")
                self.robotarm6001.directmotion_mode_set(True)
                time.sleep(1)

            # SDK 底层用 uint16 存包长度（上限 65535 字节），单批约 20 点是安全边界
            BATCH_SIZE = 20
            n_batches = (total_points + BATCH_SIZE - 1) // BATCH_SIZE
            print(f">>> 分 {n_batches} 批推送共 {total_points} 个点位至控制器队列 <<<")
            for i in range(0, total_points, BATCH_SIZE):
                batch = joint_traj_deg[i:i + BATCH_SIZE]
                self.robotarm6001.directmotion_insert_instrvec(batch, pl=5)
                print(f"-> 已入队 {min(i + BATCH_SIZE, total_points)}/{total_points}")

            wait_time = 500
            print(f"所有点位推送完毕！等待机械臂执行 {wait_time} 秒...")
            for i in range(wait_time):
                time.sleep(1)
                print(f"执行中... {i+1}s")

        except Exception as e:
            print(f"机械臂执行过程中发生错误: {e}")

        finally:
            print(">>> 退出队列模式并安全断开 <<<")
            self.robotarm6001.directmotion_mode_set(False)
            self.robotarm_func.robot_stop(self.robotarm6001)
            self.robotarm6001.disconnect()


# =============================================================
# main
# =============================================================
if __name__ == '__main__':

    runner = HDF5TrajectoryRunner()

    hdf5_file = "data.hdf5"

    runner.run_on_real_robot(
        hdf5_file,
        dataset_name="eef_pose"
    )
