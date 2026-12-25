#!/usr/bin/env python3
"""
test522(1).py

改进思路：完全去掉手动 IK，改为：
  1. 连接后用 currentpos_inquiry(1) 读取机械臂当前真实笛卡尔位姿作为 T_robot_start
  2. 对 HDF5 每帧计算 Delta_T，叠加到 T_robot_start 得到 T_target
  3. 将 T_target 转为 [x_mm, y_mm, z_mm, rx_deg, ry_deg, rz_deg]
  4. 以 coord="MCS" 发送，由机械臂控制器内部完成 IK

注意：currentpos_inquiry(1) 返回的位置单位假设为 mm，角度为度(deg)。
      如果实际返回单位不同，修改 mcs_to_matrix / matrix_to_mcs 中的 scale 即可。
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
    # [x_mm, y_mm, z_mm, rx_deg, ry_deg, rz_deg] -> 4x4 矩阵
    # 旋转约定：ZYX 欧拉角，与 SDK _matrix_to_pose 一致
    # =========================================================
    @staticmethod
    def mcs_to_matrix(mcs):
        x   = mcs[0] / 1000.0      # mm -> m
        y   = mcs[1] / 1000.0
        z   = mcs[2] / 1000.0
        rx  = np.radians(mcs[3])   # deg -> rad
        ry  = np.radians(mcs[4])
        rz  = np.radians(mcs[5])

        cr, sr = np.cos(rx), np.sin(rx)
        cp, sp = np.cos(ry), np.sin(ry)
        cy, sy = np.cos(rz), np.sin(rz)

        R = np.array([
            [cy*cp,  cy*sp*sr - sy*cr,  cy*sp*cr + sy*sr],
            [sy*cp,  sy*sp*sr + cy*cr,  sy*sp*cr - cy*sr],
            [  -sp,           cp*sr,             cp*cr  ]
        ])

        T = np.eye(4)
        T[:3, :3] = R
        T[:3,  3] = [x, y, z]
        return T

    # =========================================================
    # 4x4 矩阵 -> [x_mm, y_mm, z_mm, rx_deg, ry_deg, rz_deg]
    # =========================================================
    @staticmethod
    def matrix_to_mcs(T):
        x, y, z = T[:3, 3] * 1000.0   # m -> mm

        r = Rotation.from_matrix(T[:3, :3])
        rz, ry, rx = r.as_euler('zyx', degrees=True)   # ZYX，与 SDK 一致

        return [round(x, 3), round(y, 3), round(z, 3),
                round(rx, 4), round(ry, 4), round(rz, 4)]

    # =========================================================
    # HDF5 位姿 -> 4x4 矩阵（增加单位适配）
    # =========================================================
    @staticmethod
    def hdf5_pose_to_matrix(x, y, z, roll, pitch, yaw, xyz_scale=1.0, is_degree=False):
        # 1. 统一平移单位到 米(m)
        x_m = x * xyz_scale
        y_m = y * xyz_scale
        z_m = z * xyz_scale

        # 2. 统一旋转单位到 弧度(rad)
        if is_degree:
            r_rad, p_rad, y_rad = np.radians([roll, pitch, yaw])
        else:
            r_rad, p_rad, y_rad = roll, pitch, yaw

        cr, sr = np.cos(r_rad), np.sin(r_rad)
        cp, sp = np.cos(p_rad), np.sin(p_rad)
        cy, sy = np.cos(y_rad), np.sin(y_rad)

        R = np.array([
            [cy*cp,  cy*sp*sr - sy*cr,  cy*sp*cr + sy*sr],
            [sy*cp,  sy*sp*sr + cy*cr,  sy*sp*cr - cy*sr],
            [  -sp,           cp*sr,             cp*cr  ]
        ])

        T = np.eye(4)
        T[:3, :3] = R
        T[:3,  3] = [x_m, y_m, z_m]
        return T

    # =========================================================
    # HDF5 -> 笛卡尔轨迹（手持采集器映射法）
    # =========================================================
    def calc_cartesian_trajectory(self, h5_filepath, dataset_name, T_robot_start):
        print(f"正在加载 HDF5 数据: {h5_filepath}")

        # ---------------------------------------------------------
        # 【极其重要的参数配置区】根据你的手持采集器实际情况修改！
        # ---------------------------------------------------------
        # 1. 如果采集器的 xyz 是 mm，请改为 0.001；如果是 m，保持 1.0
        TRACKER_XYZ_SCALE = 1.0  
        
        # 2. 如果采集器的 RPY 是角度（比如 90, 180），请改为 True；如果是弧度（如 1.57, 3.14），保持 False
        TRACKER_RPY_IS_DEGREE = False  

        # 3. 空间坐标系对齐矩阵 (追踪器世界 -> 机械臂基座)
        # 如果追踪器往前推(X增加)，机械臂刚好也往前(X增加)，则保持 np.eye(3)
        # 如果追踪器往前推(Z增加)，机械臂是往前(X增加)，你需要在这里填入旋转映射
        ALIGN_ROTATION = np.array([
            [-1.0,  0.0,  0.0],
            [ 0.0, -1.0,  0.0],
            [ 0.0,  0.0,  1.0]
        ])
        # ---------------------------------------------------------

        with h5py.File(h5_filepath, 'r') as f:
            ef_pose_data = np.array(f[dataset_name])

        left_arm_poses = ef_pose_data[:, 0:6]
        left_gripper   = ef_pose_data[:, 6]

        # 提取手持采集器 第一帧 的基准位置与姿态
        T_tracker_start = self.hdf5_pose_to_matrix(
            *left_arm_poses[0], 
            xyz_scale=TRACKER_XYZ_SCALE, 
            is_degree=TRACKER_RPY_IS_DEGREE
        )
        P_tracker_start = T_tracker_start[:3, 3]
        R_tracker_start = T_tracker_start[:3, :3]
        R_tracker_start_inv = np.linalg.inv(R_tracker_start)

        # 提取真实机械臂 起始 的基准位置与姿态
        P_robot_start = T_robot_start[:3, 3]
        R_robot_start = T_robot_start[:3, :3]

        print(f"共 {len(left_arm_poses)} 个路点，开始生成映射轨迹...")

        cart_trajectory = []
        for i in range(len(left_arm_poses)):
            T_tracker_curr = self.hdf5_pose_to_matrix(
                *left_arm_poses[i], 
                xyz_scale=TRACKER_XYZ_SCALE, 
                is_degree=TRACKER_RPY_IS_DEGREE
            )
            P_tracker_curr = T_tracker_curr[:3, 3]
            R_tracker_curr = T_tracker_curr[:3, :3]

            # =======================================================
            # 1. 计算平移（解耦计算）
            # =======================================================
            # 计算采集器在世界坐标系下的纯位移增量
            Delta_P_tracker = P_tracker_curr - P_tracker_start
            
            # 将该位移对齐到机械臂的坐标系，并叠加到机械臂当前起始位置上
            P_target = P_robot_start + (ALIGN_ROTATION @ Delta_P_tracker)

            # =======================================================
            # 2. 计算旋转（解耦计算）
            # =======================================================
            # 计算手持采集器【相对于它自身初始姿态】的旋转增量
            Delta_R_tracker = R_tracker_curr @ R_tracker_start_inv
            
            # 将这个旋转变化作用于机械臂当前的初始姿态
            R_target = Delta_R_tracker @ R_robot_start

            # =======================================================
            # 组装并保存路点
            # =======================================================
            T_target = np.eye(4)
            T_target[:3, :3] = R_target
            T_target[:3, 3]  = P_target

            cart_trajectory.append(self.matrix_to_mcs(T_target))

        return cart_trajectory, left_gripper
    
    def run_on_real_robot(self, h5_filepath, dataset_name="eef_pose"):

        try:
            print("\n==============================")
            print("连接机械臂")
            print("==============================")

            self.robotarm6001.connect()
            self.robotarm7000.connect()

            # 初始化
            self.robotarm_func.robot_init_repeat(self.robotarm6001, self.speed)

            # 读取机械臂当前真实笛卡尔位姿，作为轨迹起点基准
            # coord=1 : 直角坐标(MCS)，返回 [x_mm, y_mm, z_mm, rx_deg, ry_deg, rz_deg]
            current_cart = self.robotarm6001.currentpos_inquiry(1)
            print(f"\n当前末端笛卡尔位姿(MCS): {current_cart}")

            T_robot_start = self.mcs_to_matrix(current_cart)

            # 生成笛卡尔轨迹
            cart_traj, gripper_traj = self.calc_cartesian_trajectory(
                h5_filepath, dataset_name, T_robot_start
            )

            if len(cart_traj) == 0:
                print("[ERROR] 轨迹为空")
                return

            print(f"\n解算完成！共 {len(cart_traj)} 个路点")
            print(f"  首点: {cart_traj[0]}")
            print(f"  末点: {cart_traj[-1]}")

            # 启动 tlibot，以 MCS 笛卡尔坐标发送轨迹
            print("\n>>> 启动 tlibot")
            self.robotarm6001.jobsend_done("tlibot")

            print(f"\n>>> 发送笛卡尔轨迹（MCS，{len(cart_traj)} 个点）")
            self.robotarm7000.motion_control(cart_traj, coord="MCS")

            print(">>> 轨迹已下发，等待执行完成...")
            time.sleep(30)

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
