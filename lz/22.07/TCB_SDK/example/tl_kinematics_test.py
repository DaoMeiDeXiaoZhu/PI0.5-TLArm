#!/usr/bin/env python3
import numpy as np
import sys, os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..')) + "/utils"
sys.path.append(parent_dir)
import tl_kinematics

class Test():
    def __init__(self):
        self.current_dir = os.path.dirname(os.path.abspath(__file__))
        self.parent_dir = os.path.abspath(os.path.join(self.current_dir, '..'))

        # TCB605_05
        self.urdf_path = self.parent_dir + "/models/TCB605_05N_urdf/urdf/TCB605_05N_urdf.urdf"
        base_frame = "tl_robot_link0"
        end_frame = "tl_robot_link_end"
        self.robot = tl_kinematics.RobotKinematics(self.urdf_path, base_frame, end_frame)
        self.q_target = np.array([10., 0., 0., 0., 0., 0.])
        self.q_init = np.array([0., 0., 0., 0., 0., 0.])

        # TCB610_06
        # self.urdf_path = self.parent_dir + "/models/TCB610_06N_urdf/urdf/TCB610_06N_urdf.urdf"
        # base_fame = "tl_robot_link0"
        # end_frame = "tl_robot_link_end"
        # self.robot = tl_kinematics.RobotKinematics(self.urdf_path, base_frame, end_frame)
        # self.q_target = np.array([10., 0., 0., 0., 0., 0.])
        # self.q_init = np.array([0., 0., 0., 0., 0., 0.])

        # TCB705_05
        # self.urdf_path = self.parent_dir + "/models/TCB705_05N_urdf/urdf/TCB705_05N_urdf.urdf"
        # base_frame = "tl_robot_link0"
        # end_frame = "tl_robot_link_end"
        # self.robot = tl_kinematics.RobotKinematics(self.urdf_path, base_frame, end_frame)
        # self.q_target = np.array([41.440, -33.645, 0., 0., 0., 0., 0.])
        # self.q_init = np.array([0., 0., 0., 0., 0., 0., 0.])

        # TCB710
        self.urdf_path = self.parent_dir + "/models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf"
        base_frame = "tl_robot_link0"
        end_frame = "tl_robot_link_end"
        self.robot = tl_kinematics.RobotKinematics(self.urdf_path, base_frame, end_frame)
        self.q_target = np.array([10., 0., 0., 0., 0., 0., 0.])
        self.q_init = np.array([0., 0., 0., 0., 0., 0., 0.])

    def fkine_test(self):
        """正向运动学"""
        T1 = self.robot.fkine(self.q_target)
        print(f"正向运动学解算的齐次变换矩阵: \n{T1}\n")
        return T1

    def ikfine_test(self):
        """逆向运动学"""
        T_end = self.robot.fkine(self.q_target)
        print(f"逆解前的齐次变换矩阵: \n{T_end}\n")
        q_ik = self.robot.ikine(T_end, self.q_init)
        print(f"逆向运动学解算的关节角度值:\n{q_ik}\n")
        T1 = self.robot.fkine(q_ik)
        print(f"逆解之后再正解的齐次变换矩阵: \n{T1}\n")
        return q_ik
    
    def ikine_retry_test(self):
        """逆向运动学（不用参考角度）"""
        T_end = self.robot.fkine(self.q_target)
        q_ik_retry = self.robot.ikine_retry(T_end)
        print(f"逆向运动学(不用参考角度)的解算结果:\n{q_ik_retry}\n")
        return q_ik_retry

    def jacobian_test(self):
        """雅可比矩阵计算"""
        J = self.robot.jacobian(self.q_target)
        print(f"计算得出的雅可比矩阵: \n{J}\n")
        return J
    
    def straightline_test(self):
        T_end = self.robot.fkine(self.q_target)
        traj = self.robot.straightline(T_desire=T_end, q_initial=self.q_init)
        print(f"直线轨迹:")
        print(traj)

if __name__ == "__main__":
    test = Test()
    T = test.fkine_test()
    test.ikfine_test()
    test.ikine_retry_test()
    test.jacobian_test()
    test.straightline_test()