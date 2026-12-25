#!/usr/bin/env python3
"""
jog_operation_test.py

功能：
    本示例用于测试机械臂的点动操作与点动参数设置。
    包含两部分内容：
        1. jog_operation_move_test()：依次控制各个关节进行点动移动，并在短暂延迟后停止。
        2. jog_set_test()：读取并设置每个关节的点动参数（速度、加速度），以及点动灵敏度。

运行示例：
    python3 jog_operation_test.py
    （默认运行 jog_operation_move_test() 方法）

注意事项：
    - 修改点动参数前，请先记录原始参数以便恢复；
    - jog_sensitivity 也应注意恢复默认值；
    - 使用完成后建议将机械臂复位至 q_zero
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
        self.speed          = 15
        self.robotarm6001   = RobotArmSDK(self.robotarm_IP, self.robotarm_port1, log_level=0, color_log=True)
        self.robotarm_func  = RobotArmFunction()
        self.robotarm6001.connect()


        # 点动需要在示教模式下上电运行
        self.robotarm_func.robot_init_teach(self.robotarm6001, self.speed)
        time.sleep(1)

        # 关节角度根据实际来给，下面的仅为示例，以七轴举例 [0, 0, 0, -35, 0, 0, 0]
        self.q_zero = [0, 0, 0, -35, 0, 0, 0]

    def jog_operation_move_test(self):
        """
        点动操作测试
        """
        self.robotarm6001.jog_operation_move(axis=1, direction=1)
        time.sleep(1.5)

        self.robotarm6001.jog_operation_stop(axis=1)
        time.sleep(0.5)

        self.robotarm6001.movj(100, 0, self.q_zero)
        time.sleep(3)

    def jog_set_test(self):
        """
        点动设置测试
        """
        # for joint_id in range(1, 8): 
        #     self.robotarm6001.jog_jointparameter_inquire(joint_id)

        # self.robotarm6001.jog_sensitivity_inquire()
        # for joint_id in range(1, 8): 
        #     self.robotarm6001.jog_jointparameter_set(joint_id, 40, 800) # 修改之前记得读一下原来参数，之后测试好了再改回去

        # self.robotarm6001.jog_sensitivity_set(0.001) # 也是要记得改回去
        # self.robotarm6001.jog_rectparameter_set()
        self.robotarm6001.jog_rectparameter_inqure()


if __name__ == '__main__':
    arm_test = RobotArmTest()
    arm_test.jog_operation_move_test()
    arm_test.jog_set_test()
    arm_test.robotarm_func.robot_stop(arm_test.robotarm6001)
    arm_test.robotarm6001.disconnect()
