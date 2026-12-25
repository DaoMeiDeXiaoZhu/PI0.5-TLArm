#!/usr/bin/env python3
"""
queue_move_test.py

功能：
    使用队列模式，向机械臂发送多个轨迹点，实现连续平滑运动控制。

内容：
    - 启动队列模式；
    - 设置运动速度；
    - 依次插入多个指令向量（姿态点）；
    - 启动运行队列；
    - 插入更多轨迹点；
    - 停止队列模式。

使用方法：
    python3 queue_move_test.py

注意事项：
    - 队列速度与示教模式速度相互独立；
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
        self.speed          = 20
        self.robotarm6001   = RobotArmSDK(self.robotarm_IP, self.robotarm_port1, 1)
        self.robotarm_func  = RobotArmFunction()
        self.robotarm6001.connect()

        # 队列控制是要在运行模式下，进入队列模式
        self.robotarm_func.robot_init_repeat(self.robotarm6001, self.speed)
        open_status = self.robotarm6001.directmotion_mode_inquire()
        if open_status == False:
            self.robotarm6001.directmotion_mode_set(True)
        else:
            print(f'直接控制运动模式已经开启')

        # 关节角度根据实际来给，下面的仅为示例，以七轴举例
        self.q_zero = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q1     = [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q2     = [20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q3     = [0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q4     = [0.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q5     = [0.0, -20.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q6     = [0.0, -10.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.q7     = [10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.traj = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]

    def directmotion_insert_instrvec_test(self):
        print(f'开始发送队列')
        self.robotarm6001.directmotion_insert_instrvec([self.q1], acc=50, dec=50, pl=1) # 可设置也可以默认
        self.robotarm6001.directmotion_insert_instrvec([self.q2])
        self.robotarm6001.directmotion_insert_instrvec([self.q3])
        self.robotarm6001.directmotion_insert_instrvec([self.q4])
        self.robotarm6001.directmotion_insert_instrvec([self.q5])
        
        time.sleep(3)
        self.robotarm6001.directmotion_mode_suspend(1)

        self.robotarm6001.directmotion_mode_start(1)

        self.robotarm6001.directmotion_insert_instrvec([self.q6])
        self.robotarm6001.directmotion_insert_instrvec([self.q7])
        self.robotarm6001.directmotion_insert_instrvec([self.q_zero])
        time.sleep(8)

        self.robotarm6001.directmotion_insert_instrvec(self.traj)
        # self.robotarm6001.directmotion_mode_stop(1)
        self.robotarm6001.directmotion_mode_set(False)
        time.sleep(2)
        print(f'结束发送队列')
        
if __name__ == '__main__':
    arm_test = RobotArmTest()
    # arm_test.directmotion_insert_instrvec_test()
    arm_test.robotarm_func.robot_stop(arm_test.robotarm6001)
    arm_test.robotarm6001.disconnect()