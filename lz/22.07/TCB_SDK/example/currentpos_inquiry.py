#!/usr/bin/env python3
import os
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation as R

current_dir = os.path.dirname(os.path.abspath(__file__))

# =========================================================
# SDK 与 运动学库导入
# =========================================================
lib_path = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(lib_path)

from robotarm_sdk import RobotArmSDK
from utils.robotarm_function import RobotArmFunction

# 【修复1】一定要导入 TracIKSolver
from tracikpy import TracIKSolver 

class RobotPoseReader:
    def __init__(self):
        # =====================================================
        # 机械臂配置
        # =====================================================
        self.robotarm_IP = "192.0.2.13"
        self.robotarm_port1 = 6001
        self.speed = 100

        self.robotarm6001 = RobotArmSDK(
            self.robotarm_IP,
            self.robotarm_port1,
            0
        )
        self.robotarm_func = RobotArmFunction()

        # =====================================================
        # 【修复2】初始化 URDF 运动学模型，让 self.robot 生效
        # =====================================================
        self.urdf_path = os.path.abspath(
            os.path.join(
                current_dir,
                '../models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf'
            )
        )
        base_frame = "tl_robot_link0"
        end_frame = "tl_robot_link_end"

        self.robot = TracIKSolver(
            self.urdf_path,
            base_frame,
            end_frame
        )

    # 【修复3】去掉 @staticmethod！因为它内部调用了 self.robot
    def get_tcp_pose_via_fk(self, q_deg):
        """
        通过当前的关节角度，配合 URDF 模型进行正运动学解算，获取绝对准确的末端位姿
        """
        # 1. 将真机读到的角度（度）转换为弧度
        q_rad = np.radians(q_deg)
        
        # 2. 调用 TracIKSolver 内部集成的正运动学(FK)解算
        T_matrix = self.robot.fk(q_rad)
        
        # 3. 提取位置并转为毫米 (mm)
        position_mm = T_matrix[:3, 3] * 1000.0
        
        # 4. 提取 3x3 旋转矩阵并转换为 [Rx, Ry, Rz]
        rotation_matrix = T_matrix[:3, :3]
        r = R.from_matrix(rotation_matrix)
        euler_rad = r.as_euler('xyz', degrees=False)
        
        # 5. 组合输出
        tcp_pose = position_mm.tolist() + euler_rad.tolist()
        return [round(v, 4) for v in tcp_pose]

    def read_and_print_pose(self):
        try:
            self.robotarm6001.connect()
            print("正在执行机械臂初始化与使能...")
            self.robotarm6001.fault_reset(1)
            time.sleep(0.5)
            self.robotarm_func.robot_init_repeat(self.robotarm6001, self.speed)
            self.robotarm6001.deadman_status_set(1)
            self.robotarm6001.servo_status_set(1)
            time.sleep(1)

            print("\n" + "="*60)
            
            # 1. 仅读取当前的关节角 (0)
            q_init_deg = self.robotarm6001.currentpos_inquiry(0)
            print(f"实时关节角(deg): {q_init_deg}")
            
            # 2. 用关节角 + URDF 解算正运动学
            final_tcp = self.get_tcp_pose_via_fk(q_init_deg)
            print(f"依据 URDF 算出的真实夹爪位姿(TCP): {final_tcp}")
            
            print("="*60 + "\n")

        except Exception as e:
            print(f"读取过程中发生错误: {e}")

        finally:
            print(">>> 读取完毕，安全断开 <<<")
            self.robotarm_func.robot_stop(self.robotarm6001)
            self.robotarm6001.disconnect()

# =============================================================
# main
# =============================================================
if __name__ == '__main__':
    reader = RobotPoseReader()
    reader.read_and_print_pose()