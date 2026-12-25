#!/usr/bin/env python3
"""
robotarm_function_test.py

功能：
    本示例脚本用于测试机器人机械臂的多种运动控制方式，包含以下内容：
    1. robot_move_test: 控制机械臂执行运动，并检测是否到达目标位置, 主要采用movj、movs控制机械臂关节空间下的移动
    2. robot_direction_move_test: 机械臂的门型移动，以机械臂基座坐标轴为基准进行直线移动
    3. robot_servo_move_test: 伺服运动控制
    4. robot_queue_move_test: 队列运动控制
    5. motion_control_move_test: 7000端口的运动控制
    6. robot_disable_test: 机器人打开抱闸
    7. robot_enable_test: 机器人关闭抱闸

使用方法：
    python3 robotarm_function_test.py
"""
import os, sys
import time

current_dir = os.path.dirname(os.path.abspath(__file__))
lib_path = os.path.abspath(os.path.join(current_dir, f'..'))
sys.path.append(lib_path)
from robotarm_sdk import RobotArmSDK
from utils.robotarm_function import RobotArmFunction

class RobotArmTest:
    def __init__(self):
        self.robotarm_IP    = "192.0.2.13" # 根据实际情况填写
        self.robotarm_port1 = 6001
        self.robotarm_port2 = 7000
        self.speed          = 25
        self.robotarm6001   = RobotArmSDK(self.robotarm_IP, self.robotarm_port1, 1)
        self.robotarm7000   = RobotArmSDK(self.robotarm_IP, self.robotarm_port2, 1)
        self.robotarm_func  = RobotArmFunction()
        self.robotarm6001.connect()
        self.robotarm7000.connect()

        # 关节角度根据实际来给，下面的仅为示例，以七轴举例
        self.q_zero = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q1     = [0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 0.0]
        self.q2     = [0.0, 0.0, 50.0, 0.0, 50.0, 0.0, 0.0]
        self.q3     = [0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q4     = [0.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q5     = [0.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q6     = [0.0, 60.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q7     = [0.0, 70.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.traj_test1 = [[0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                          [0.0, -20.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                          [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0],
                          [0.0, 10.0, 0.0, 0.0, 0.0, 3.0, 0.0],
                          [0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 0.0],
                          self.q_zero]
        
    def robot_move_test(self):
        print(f'robot_move 测试')
        self.robotarm_func.robot_init_repeat(self.robotarm6001, self.speed)
        self.robotarm_func.robot_move(self.robotarm6001, self.q1)
        # self.robotarm_func.robot_move(self.robotarm6001, self.traj_test1, movs_speed=300)
        # self.robotarm_func.robot_stop(self.robotarm6001)
    
    def robot_direction_move_test(self):
        print(f'robot_direction_move 测试')
        self.robotarm_func.robot_move(self.robotarm6001, self.q_zero)
        self.robotarm_func.robot_direction_move(self.robotarm6001, "x", -0.05)
        self.robotarm_func.robot_direction_move(self.robotarm6001, "x", 0.05)
        self.robotarm_func.robot_direction_move(self.robotarm6001, "y", -0.05)
        self.robotarm_func.robot_direction_move(self.robotarm6001, "y", 0.05)
        self.robotarm_func.robot_direction_move(self.robotarm6001, "z", -0.05)
        self.robotarm_func.robot_direction_move(self.robotarm6001, "z", 0.05)
        self.robotarm_func.robot_stop(self.robotarm6001)

    def robot_servo_move_test(self):
        print(f'robot_servo_move 测试')
        self.robotarm_func.robot_servo_move(self.robotarm6001, self.robotarm7000, self.traj_test1)
        self.robotarm_func.robot_servo_move(self.robotarm6001, self.robotarm7000, self.q7)
        self.robotarm_func.robot_servo_move(self.robotarm6001, self.robotarm7000, self.q_zero)
        self.robotarm7000.set_servo_point_motion_control(False)
        self.robotarm_func.robot_stop(self.robotarm6001)

    def robot_queue_move_test(self):
        print(f'robot_queue_move 测试') 
        self.robotarm_func.robot_queue_move(self.robotarm6001, self.traj_test1, speed=self.speed)
        # self.robotarm_func.robot_stop(self.robotarm6001)

    def motion_control_move_test(self):
        print(f'motion_control_move 测试')
        self.robotarm_func.motion_control_move(self.robotarm6001,
                                            self.robotarm7000,
                                            self.traj_test1,jobname="tlibot")
    def robot_disable_test(self):
        print(f'robot_disable 测试')
        # 指定关节下使能
        # self.robotarm_func.robot_disable(self.robotarm6001, 1)
        # 全部关节下使能
        self.robotarm_func.robot_disable(self.robotarm6001)

    def robot_enable_test(self):
        print(f'robot_disable 测试')
        # 指定关节上使能
        # self.robotarm_func.robot_enable(self.robotarm6001, 1)
        # 全部关节上使能
        self.robotarm_func.robot_enable(self.robotarm6001)

if __name__ == '__main__':
    arm_test = RobotArmTest()
    arm_test.robotarm_func.robot_init_repeat(arm_test.robotarm6001, arm_test.speed)
    # arm_test.robot_move_test()
    # arm_test.robot_direction_move_test()
    # arm_test.robot_servo_move_test()
    # arm_test.robot_queue_move_test()
    # arm_test.robot_disable_test()
    # arm_test.robot_enable_test()

    # arm_test.robotarm_func.robot_init_repeat(arm_test.robotarm6001, arm_test.speed)
    # arm_test.motion_control_move_test()

    # traj = arm_test.robotarm_func.robot_direction_move(arm_test.robotarm6001, "x", -0.05)
    
    # arm_test.robotarm_func.motion_control_move(arm_test.robotarm6001,
    #                                         arm_test.robotarm7000,
    #                                         traj, jobname="tlibot")
    
    arm_test.robotarm_func.robot_stop(arm_test.robotarm6001)

    arm_test.robotarm6001.disconnect()
    arm_test.robotarm7000.disconnect()