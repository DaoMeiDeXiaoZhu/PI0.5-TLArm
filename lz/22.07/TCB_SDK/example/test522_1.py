#!/usr/bin/env python3
"""
test522(1)_fixed.py

改进思路：完全去掉手动 IK，改为：
  1. 连接后用 currentpos_inquiry(1) 读取机械臂当前真实笛卡尔位姿作为 T_robot_start
  2. 对 HDF5 每帧计算 Delta_T，平移和旋转解耦叠加到 T_robot_start 得到 T_target
  3. 将 T_target 转为 [x_mm, y_mm, z_mm, a_rad, b_rad, c_rad]
  4. 以 coord="MCS" 发送，由机械臂控制器内部完成 IK

旋转约定：统一使用 scipy 的 'zyx' (内旋)，彻底解决手写矩阵与 scipy 解析不匹配的问题。
"""

import os
import sys
import time
import numpy as np
import h5py
from scipy.spatial.transform import Rotation

current_dir = os.path.dirname(os.path.abspath(__file__))
lib_path = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(lib_path)

from robotarm_sdk import RobotArmSDK
from utils.robotarm_function import RobotArmFunction


class HDF5TrajectoryRunner:

    def __init__(self):
        self.robotarm_IP    = "192.0.2.13"
        self.robotarm_port1 = 6001
        self.robotarm_port2 = 7000
        self.speed          = 30

        self.robotarm6001   = RobotArmSDK(self.robotarm_IP, self.robotarm_port1, 0)
        self.robotarm7000   = RobotArmSDK(self.robotarm_IP, self.robotarm_port2, 0)
        self.robotarm_func  = RobotArmFunction()

    # =========================================================
    # [x_mm, y_mm, z_mm, a_rad, b_rad, c_rad] -> 4x4 矩阵
    # =========================================================
    @staticmethod
    def mcs_to_matrix(mcs):
        x  = mcs[0] / 1000.0    # mm -> m
        y  = mcs[1] / 1000.0
        z  = mcs[2] / 1000.0
        rx = mcs[3]
        ry = mcs[4]
        rz = mcs[5]

        # 【修复】：使用 scipy 严格对应逆向分解的 'zyx' 顺序
        R = Rotation.from_euler('zyx', [rz, ry, rx], degrees=False).as_matrix()

        T = np.eye(4)
        T[:3, :3] = R
        T[:3,  3] = [x, y, z]
        return T

    # =========================================================
    # 4x4 矩阵 -> [x_mm, y_mm, z_mm, a_rad, b_rad, c_rad]
    # =========================================================
    @staticmethod
    def matrix_to_mcs(T):
        x, y, z = T[:3, 3] * 1000   # m -> mm

        r = Rotation.from_matrix(T[:3, :3])
        rz, ry, rx = r.as_euler('zyx', degrees=False)

        return [round(x, 3), round(y, 3), round(z, 3),
                round(rx, 4), round(ry, 4), round(rz, 4)]

    # =========================================================
    # HDF5 位姿 -> 4x4 矩阵
    # =========================================================
    @staticmethod
    def hdf5_pose_to_matrix(x, y, z, roll, pitch, yaw):
        # 【修复】：同样使用 scipy 生成旋转矩阵，避免手写公式产生的偏差
        R = Rotation.from_euler('zyx', [yaw, pitch, roll], degrees=False).as_matrix()

        T = np.eye(4)
        T[:3, :3] = R
        T[:3,  3] = [x, y, z]
        return T

    # =========================================================
    # HDF5 -> 笛卡尔轨迹（平移与旋转解耦）
    # =========================================================
    def calc_cartesian_trajectory(self, h5_filepath, dataset_name, T_robot_start):
        print(f"正在加载 HDF5 数据: {h5_filepath}")

        # ---------------------------------------------------------
        # 3x3 空间坐标系对齐矩阵 (追踪器世界 -> 机械臂基座)
        # 解耦后只需 3x3 旋转矩阵，无需 4x4 齐次矩阵
        # ---------------------------------------------------------
        ALIGN_R = np.array([
            [0.0,  -1.0,  0.0],
            [ 1.0, 0.0,  0.0],
            [ 0.0,  0.0,  1.0]
        ])

        with h5py.File(h5_filepath, 'r') as f:
            ef_pose_data = np.array(f[dataset_name])

        left_arm_poses = ef_pose_data[:, 0:6]   # [x, y, z, roll, pitch, yaw]  单位: m, rad
        left_gripper   = ef_pose_data[:, 6]

        # 提取 Tracker 起始状态
        T_hdf5_start = self.hdf5_pose_to_matrix(*left_arm_poses[0])
        P_tracker_start = T_hdf5_start[:3, 3]
        R_tracker_start = T_hdf5_start[:3, :3]

        # 提取 Robot 起始状态
        P_robot_start = T_robot_start[:3, 3]
        R_robot_start = T_robot_start[:3, :3]

        print(f"共 {len(left_arm_poses)} 个路点，开始生成笛卡尔轨迹...")

        cart_trajectory = []
        for i in range(len(left_arm_poses)):
            T_hdf5_curr = self.hdf5_pose_to_matrix(*left_arm_poses[i])
            P_tracker_curr = T_hdf5_curr[:3, 3]
            R_tracker_curr = T_hdf5_curr[:3, :3]

            # 1. 【平移映射】：只计算移动增量，映射对齐方向后，叠加到机械臂当前坐标上
            Delta_P_tracker = P_tracker_curr - P_tracker_start
            Delta_P_robot = ALIGN_R @ Delta_P_tracker 
            P_target = P_robot_start + Delta_P_robot

            # 2. 【旋转映射】：计算姿态增量，映射对齐方向后，作用于机械臂当前姿态上
            # Delta_R_tracker = R_curr * R_start^-1
            Delta_R_tracker = R_tracker_curr @ R_tracker_start.T
            
            # 将旋转变换映射到机械臂坐标系：R_align * Delta_R * R_align^-1
            Delta_R_robot = ALIGN_R @ Delta_R_tracker @ ALIGN_R.T
            
            # 叠加到机械臂起始姿态：R_target = Delta_R_robot * R_robot_start
            R_target = Delta_R_robot @ R_robot_start

            # 3. 重新组装 4x4 目标矩阵
            T_target = np.eye(4)
            T_target[:3, :3] = R_target
            T_target[:3,  3] = P_target

            cart_trajectory.append(self.matrix_to_mcs(T_target))

        return cart_trajectory, left_gripper

    # =========================================================
    # 核心：运行到真实机械臂
    # =========================================================
    def run_on_real_robot(self, h5_filepath, dataset_name="eef_pose"):
        try:
            print("\n==============================")
            print("连接机械臂")
            print("==============================")

            self.robotarm6001.connect()
            self.robotarm7000.connect()

            self.robotarm_func.robot_init_repeat(self.robotarm6001, self.speed)

            current_cart = self.robotarm6001.currentpos_inquiry(1)
            print(f"\n当前末端笛卡尔位姿(MCS): {current_cart}")
            print(f"  位置(mm): x={current_cart[0]:.3f}  y={current_cart[1]:.3f}  z={current_cart[2]:.3f}")
            print(f"  姿态(rad): a={current_cart[3]:.4f}  b={current_cart[4]:.4f}  c={current_cart[5]:.4f}")

            T_robot_start = self.mcs_to_matrix(current_cart)

            # 验证：round-trip 应完全还原当前位姿
            rt = self.matrix_to_mcs(T_robot_start)
            print(f"  round-trip 验证: {[round(v, 3) for v in rt]}")

            cart_traj, gripper_traj = self.calc_cartesian_trajectory(
                h5_filepath, dataset_name, T_robot_start
            )

            if len(cart_traj) == 0:
                print("[ERROR] 轨迹为空")
                return

            print(f"\n解算完成！共 {len(cart_traj)} 个路点")
            print(f"  首点: {[round(v, 3) for v in cart_traj[0]]}")
            print(f"  末点: {[round(v, 3) for v in cart_traj[-1]]}")

            print("\n>>> 启动 tlibot")
            self.robotarm6001.jobsend_done("tlibot")

            print(f"\n>>> 发送笛卡尔轨迹（MCS，{len(cart_traj)} 个点）")
            self.robotarm7000.motion_control(cart_traj, coord="MCS")

            print(">>> 轨迹已下发，等待执行完成...")
            time.sleep(600)

        except Exception as e:
            print(f"\n[EXCEPTION] {e}")

        finally:
            print("\n==============================")
            print("安全关闭")
            print("==============================")
            for fn in [
                lambda: self.robotarm6001.stop_job_run(),
                lambda: self.robotarm_func.robot_stop(self.robotarm6001),
                lambda: self.robotarm6001.disconnect(),
                lambda: self.robotarm7000.disconnect(),
            ]:
                try:
                    fn()
                except Exception:
                    pass


# =============================================================
# main
# =============================================================
if __name__ == '__main__':
    runner = HDF5TrajectoryRunner()
    runner.run_on_real_robot("data.hdf5", dataset_name="eef_pose")