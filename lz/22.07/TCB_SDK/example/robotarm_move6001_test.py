#!/usr/bin/env python3
"""
robotarm_move6001_test.py

功能：
    本示例用于测试机器人机械臂的基础运动模式指令(6001端口)，包括：
    1. movj_test: 关节运动
    2. movl_test: 直线运动
    3. movc_test: 圆弧运动
    4. movs_test: 样条曲线运动

说明：
    - 各测试方法分别演示不同的运动轨迹控制；
    - movj_test 示例中强调避免目标位置与当前位置完全一致，以防控制器无响应；
    - movc_test 使用三点定义圆弧轨迹；
    - movs_test 执行多个点位构成的样条曲线轨迹；
    - 默认仅运行 movs_test, 其它函数可按需取消注释。

使用方式：
    python3 robotarm_move6001_test.py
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
        self.speed          = 15
        self.robotarm6001   = RobotArmSDK(self.robotarm_IP, self.robotarm_port1, 0)
        self.robotarm_func  = RobotArmFunction()
        self.robotarm6001.connect()
        self.robotarm_func.robot_init_repeat(self.robotarm6001, self.speed)
        
        # 关节角度根据实际来给，下面的仅为示例，以七轴举例
        self.q_zero = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q1     = [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q2     = [0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 0.0]
        self.q3     = [0.0, 40.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q4     = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        self.traj_test1 = [[0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                          [0.0, -20.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                          [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0],
                          [0.0, 10.0, 0.0, 0.0, 0.0, 3.0, 0.0],
                          [0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 0.0],
                          self.q_zero]
        # x, y, z, A, B, C
        self.traj_test2 = [[280, 10, 400, -3.14, 0.0, 0.0],
                          [280, 0, 409, 3.14, 0.0, 0.0],
                          [200, 10, 400, 3.14, 0.0, 0.0],
                          [375, 0, 4093, 3.14, 0.0, 0.0],
                          [280, 0, 409, 3.14, 0.0, 0.0]]
    
    def movj_test(self):
        """
        movj功能测试
        """
        # self.robotarm6001.movj(100, 0, self.q1)
        # time.sleep(5)
        # self.robotarm6001.movj(100, 0, self.q2)
        # time.sleep(5)
        # self.robotarm6001.movj(100, 0, self.q1)
        # time.sleep(5)
        # self.robotarm6001.movj(100, 0, self.q2)
        # time.sleep(5)
        # 直角坐标
        q = [279.4846, -0.0432, 421.9933, 3.1415, 0.0, 0.0] # x, y, z, A, B, C
        self.robotarm6001.movj(100, 1, q)
        time.sleep(2)
    
    def movl_test(self):
        """
        movl功能测试
        """
        # x, y, z, A, B, C
        q1 = [280, 0.0, 409.5, 3.141, 0.0, 0.0]
        q2 = [328.6, 0.0, 409, 3.141, -0.0, 0.0]
        self.robotarm6001.movj(100, 1, q1)
        time.sleep(2)
        self.robotarm6001.movl(300, 1, q2)

    
    def movc_test(self):
        """
        movc功能测试
        """
        # x, y, z, A, B, C
        posOne  = [279.4846, -0.0432, 421.9933, 3.1415, 0.0, 0.0]
        posTwo  = [279.4846, -100.0432, 421.9933, 3.1415, 0.0, 0.0]
        posThree = [379.4846, -0.0432, 421.9933, 3.1415, 0.0, 0.0]
        self.robotarm6001.movc(200, 1, False, posOne, posTwo, posThree)
    
    def movs_test(self):
        """
        movs功能测试
        """
        self.robotarm6001.movs(300, 0, 6, self.traj_test1)
        time.sleep(10)
        self.robotarm6001.movs(300, 1, 5, self.traj_test2)
    
if __name__ == '__main__':
    arm_test = RobotArmTest()
    # arm_test.movj_test()
    # arm_test.movl_test()
    arm_test.movc_test()
    # arm_test.movs_test()
    time.sleep(5)
    arm_test.robotarm_func.robot_stop(arm_test.robotarm6001)
    arm_test.robotarm6001.disconnect()