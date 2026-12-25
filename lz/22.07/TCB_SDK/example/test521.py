#!/usr/bin/env python3
import os
import sys
import time
import numpy as np
import h5py
from scipy.spatial.transform import Rotation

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
    # =========================================================
    def calc_trajectory_from_hdf5(self, h5_filepath, dataset_name, q_init_deg):

        print(f"正在加载 HDF5 数据: {h5_filepath}")

        with h5py.File(h5_filepath, 'r') as f:
            ef_pose_data = np.array(f[dataset_name])

        left_arm_poses = ef_pose_data[:, 0:6]   # [x, y, z, roll, pitch, yaw]  单位: m, rad
        left_gripper   = ef_pose_data[:, 6]

        # 采集器世界坐标系 -> 机械臂基坐标系 的对齐旋转矩阵
        ALIGN_R = np.array([
            [0.0, -1.0,  0.0],
            [1.0,  0.0,  0.0],
            [0.0,  0.0,  1.0]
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
        print(f"共 {len(left_arm_poses)} 个路点，开始进行逆向运动学解算...")

        q_trajectory_deg = []
        q_current = q_init_deg.copy()   # ikine 期望度数

        for i in range(len(left_arm_poses)):

            T_hdf5_curr    = self.rpy_to_matrix(*left_arm_poses[i])
            P_tracker_curr = T_hdf5_curr[:3, 3]
            R_tracker_curr = T_hdf5_curr[:3, :3]

            # 平移增量：采集器空间 -> 机械臂基坐标系
            Delta_P_tracker = P_tracker_curr - P_tracker_start
            Delta_P_robot   = ALIGN_R @ Delta_P_tracker
            P_target        = P_robot_start + Delta_P_robot

            # 旋转增量：Delta_R_tracker = R_curr * R_start^T，再变换到机械臂坐标系
            Delta_R_tracker = R_tracker_curr @ R_tracker_start.T
            Delta_R_robot   = ALIGN_R @ Delta_R_tracker @ ALIGN_R.T
            R_target        = Delta_R_robot @ R_robot_start

            T_target = np.eye(4)
            T_target[:3, :3] = R_target
            T_target[:3,  3] = P_target

            # ikine 接收度数初值，返回度数
            q_next = self.robot.ikine(T_target, q_current)

            if q_next is None:
                print(f"[WARN] 第 {i} 个点 IK 失败，尝试 retry")
                q_next = self.robot.ikine_retry(T_target)
                if q_next is None:
                    print(f"[ERROR] IK 彻底失败，终止")
                    break

            q_trajectory_deg.append(q_next)
            q_current = q_next   # 保持度数，供下一帧 ikine 使用

            if (i + 1) % 100 == 0:
                print(f"  已解算 {i+1}/{len(left_arm_poses)} 个点")

        return np.array(q_trajectory_deg), left_gripper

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

            print(">>> 开始向控制器推送点位 <<<")
            for idx, point in enumerate(joint_traj_deg):
                self.robotarm6001.directmotion_insert_instrvec([point])

                if (idx + 1) % 50 == 0 or (idx + 1) == total_points:
                    print(f"-> 已塞入 {idx+1}/{total_points} 个点")

                time.sleep(0.01)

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
