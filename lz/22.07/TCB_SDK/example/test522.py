#!/usr/bin/env python3
import os
import sys
import time
import numpy as np
import h5py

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
        self.robotarm_IP = "192.0.2.13"

        self.robotarm_port1 = 6001
        self.robotarm_port2 = 7000

        self.speed = 30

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

        # =====================================================
        # 初始关节角
        # =====================================================
        self.q_init_deg = [
            3.836,
            0.015,
            16.322,
            85.146,
            -3.238,
            0.013,
            91.018
        ]

        self.q_init_rad = np.radians(self.q_init_deg)

    # =========================================================
    # RPY -> 齐次矩阵
    # =========================================================
    @staticmethod
    def rpy_to_matrix(x, y, z, roll, pitch, yaw):

        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)

        R = np.array([
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]
        ])

        T = np.eye(4)

        T[0:3, 0:3] = R
        T[0:3, 3] = [x, y, z]

        return T

    # =========================================================
    # HDF5 -> IK
    # =========================================================
    def calc_trajectory_from_hdf5(
        self,
        h5_filepath,
        dataset_name
    ):

        print(f"正在加载 HDF5 数据: {h5_filepath}")

        with h5py.File(h5_filepath, 'r') as f:
            ef_pose_data = np.array(f[dataset_name])

        left_arm_poses = ef_pose_data[:, 0:6]
        left_gripper = ef_pose_data[:, 6]

        q_trajectory_rad = []

        # =====================================================
        # 轨迹基准
        # =====================================================
        x0, y0, z0, r0, p0, yaw0 = left_arm_poses[0]

        T_hdf5_start = self.rpy_to_matrix(
            x0, y0, z0,
            r0, p0, yaw0
        )

        # 用 HDF5 第一帧反解出机械臂应在的起始关节角，
        # 使 T_robot_start == T_hdf5_start，保证 body-frame 方向一致
        q_start = self.robot.ikine(T_hdf5_start, self.q_init_rad)
        if q_start is None:
            print("[WARN] 起始点 IK 失败，尝试 retry")
            q_start = self.robot.ikine_retry(T_hdf5_start)
        if q_start is None:
            print("[ERROR] 无法解算起始关节角，中止")
            return np.array([]), left_gripper

        q_current = q_start
        T_robot_start = self.robot.fkine(q_start)   # 现在 T_robot_start == T_hdf5_start

        self.q_start_deg = np.degrees(q_start).tolist()  # 供 run_on_real_robot 先运动到起点

        T_hdf5_start_inv = np.linalg.inv(T_hdf5_start)

        print("开始进行逆向运动学解算...")

        for i in range(len(left_arm_poses)):

            x, y, z, r, p, yaw = left_arm_poses[i]

            T_hdf5_curr = self.rpy_to_matrix(
                x, y, z,
                r, p, yaw
            )

            Delta_T = np.dot(
                T_hdf5_start_inv,
                T_hdf5_curr
            )

            T_target = np.dot(
                T_robot_start,
                Delta_T
            )

            q_next = self.robot.ikine(
                T_target,
                q_current
            )

            if q_next is None:

                print(f"[WARN] 第 {i} 个点 IK失败，尝试 retry")

                q_next = self.robot.ikine_retry(T_target)

                if q_next is None:
                    print(f"[ERROR] IK彻底失败，终止")
                    break

            q_trajectory_rad.append(q_next)

            q_current = q_next

        return np.array(q_trajectory_rad), left_gripper

    # =========================================================
    # 核心：运行到真实机械臂
    # =========================================================
    def run_on_real_robot(
        self,
        h5_filepath,
        dataset_name="eef_pose"
    ):

        # =====================================================
        # 轨迹求解
        # =====================================================
        joint_traj_rad, gripper_traj = self.calc_trajectory_from_hdf5(
            h5_filepath,
            dataset_name
        )

        if len(joint_traj_rad) == 0:
            print("[ERROR] 轨迹为空")
            return

        joint_traj_deg = np.round(
            np.degrees(joint_traj_rad),
            3
        )

        traj_list_for_sdk = joint_traj_deg.tolist()

        print(f"解算完成！共 {len(traj_list_for_sdk)} 个点")

        # =====================================================
        # 开始连接
        # =====================================================
        try:

            print("\n==============================")
            print("连接机械臂")
            print("==============================")

            self.robotarm6001.connect()
            self.robotarm7000.connect()

            # =================================================
            # 初始化（和 motion_control_test 完全相同）
            # =================================================
            self.robotarm_func.robot_init_repeat(
                self.robotarm6001,
                self.speed
            )

            # =================================================
            # 先移动到轨迹起始关节角，保证方向正确
            # =================================================
            print("\n>>> 移动到轨迹起始关节角")
            self.robotarm6001.movj(50, 0, self.q_start_deg)
            time.sleep(5)

            # =================================================
            # 启动 tlibot，发送轨迹
            # =================================================
            print("\n>>> 启动 tlibot")
            self.robotarm6001.jobsend_done("tlibot")

            print(f"\n>>> 发送轨迹（{len(traj_list_for_sdk)} 个点）")
            self.robotarm7000.motion_control(traj_list_for_sdk, coord="ACS")

            print(">>> 轨迹已下发，等待执行完成...")
            time.sleep(30)

        except Exception as e:

            print("\n[EXCEPTION]")
            print(e)

        finally:

            print("\n==============================")
            print("安全关闭")
            print("==============================")

            try:
                self.robotarm6001.stop_job_run()
            except:
                pass

            try:
                self.robotarm_func.robot_stop(self.robotarm6001)
            except:
                pass

            try:
                self.robotarm6001.disconnect()
            except:
                pass

            try:
                self.robotarm7000.disconnect()
            except:
                pass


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