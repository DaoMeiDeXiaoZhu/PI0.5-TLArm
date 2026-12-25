#!/usr/bin/env python3
"""
robotarm_move7000_test.py

功能：
    本示例用于测试机器人机械臂的基础运动模式指令(7000端口)，包括：
    1. motion_control_test:
        - 使用 7000 端口发送多点运动命令；
        - 使用双层列表格式执行一组或多个轨迹点；
        - 先设置运行模式及速度， 并运行作业文件(需要提前用示教器在控制器上面建立作业文件)。

    2. servo_point_motion_control_test:
        - 使用伺服点位控制接口执行轨迹点；
        - 依赖robotarm_function.py 中的 robot_servo_move 封装；
        - 实现一组或多个轨迹点运动；
        - 注意：使用前需开启伺服模式（已封装确保执行）。
说明：
    - 各测试方法分别演示不同的运动轨迹控制；
    - movj_test 示例中强调避免目标位置与当前位置完全一致，以防控制器无响应；
    - movc_test 使用三点定义圆弧轨迹；
    - movs_test 执行多个点位构成的样条曲线轨迹；
    - 默认仅运行 movs_test, 其它函数可按需取消注释。

使用方式：
    python3 robotarm_move7000_test.py

注意事项：
    - 多点控制使用的是 7000 端口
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
        self.speed          = 30
        self.robotarm6001   = RobotArmSDK(self.robotarm_IP, self.robotarm_port1, 0)
        self.robotarm7000   = RobotArmSDK(self.robotarm_IP, self.robotarm_port2, 0)
        self.robotarm_func  = RobotArmFunction()
        self.robotarm6001.connect()
        self.robotarm7000.connect()

        self.robotarm_func.robot_init_repeat(self.robotarm6001, self.speed)

        # 关节角度根据实际来给，下面的仅为示例，以七轴举例
        self.q_zero = [441.2849, -0.1111, 581.85, 3.0863, 1.5662, 0.0548]

        self.q1     = [441.2849, -40.1111, 581.85, 3.0863, 1.5662, 0.0548]
        self.q2     = [441.2849, -60.1111, 581.85, 3.0863, 1.5662, 0.0548]
        self.q3     = [441.2849, -80.1111, 581.85, 3.0863, 1.5662, 0.0548]
        self.q4     = [441.2849, -100.1111, 581.85, 3.0863, 1.5662, 0.0548]
        self.q5     = [-128.1984, -52.7811, 292.5635, 1.7679, -1.1271, 0.2172]
        self.q6     = [-128.1984, -52.7811, 292.5635, 1.7679, -1.1271, 0.2172]
        self.q7     = [-128.1984, -52.7811, 292.5635, 1.7679, -1.1271, 0.2172]

        self.traj_test1 = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                          [0.0, -20.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                          [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0],
                          [0.0, 10.0, 0.0, 0.0, 0.0, 3.0, 0.0],
                          [0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 10.0],
                          self.q_zero]
        
        # x, y, z, A, B, C
        self.traj_test = [
            [-10.0945, -3.594, -2.1849, 96.3542, 25.1491, 81.8699, 0.0], 
            [-10.1707, 2.6411, 0.3046, 90.4363, 24.2869, 74.7417, 0.0], 
            [-18.3593, 15.8374, 3.8554, 78.7215, 36.7085, 79.4938, 0.0], 
            [-15.124, 16.3555, 10.2525, 76.376, 22.4229, 62.9404, 0.0], 
            [-17.0366, 23.2073, 15.3679, 69.5378, 21.2092, 55.254, 0.0]
        ]

    def motion_control_test(self):
        print(f'7000端口运动控制')

        self.robotarm6001.jobsend_done("tlibot")
        # 注意, 发送单独一组关节移动也是要用双列表方式
        print(f"关节坐标下运动")
        self.robotarm7000.motion_control([self.q_zero], coord="MCS")
        time.sleep(2)
        self.robotarm7000.motion_control([self.q1, 
                                            self.q2], coord="MCS")
        time.sleep(2)
        self.robotarm6001.stop_job_run()
        self.robotarm6001.jobsend_done("tlibot")
        self.robotarm7000.motion_control([self.q3, 
                                            self.q4], coord="MCS")
        time.sleep(2)

        self.robotarm6001.stop_job_run()
        self.robotarm6001.jobsend_done("tlibot")

        # print(f"直线坐标下运动")
        # print(self.robotarm6001.currentpos_inquiry(1))
        # q_test = [279.4846, -0.0432, 421.9933, 3.1415, 0.0, 0.0]
        # traj_test = [[279.4846, -0.0432, 421.9933, 3.1415, 0.0, 0.0],
        #              [379.4846, -0.0432, 421.9933, 3.1415, 0.0, 0.0],
        #              [179.4846, -0.0432, 421.9933, 3.1415, 0.0, 0.0],
        #              [279.4846, -100.0432, 421.9933, 3.1415, 0.0, 0.0],
        #              [279.4846, -0.0432, 421.9933, 3.1415, 0.0, 0.0]]
        
        # self.robotarm7000.motion_control([q_test], coord="MCS")
        # time.sleep(2)
        # self.robotarm6001.jobsend_done("tlibot")
        # self.robotarm7000.motion_control(traj_test, coord="MCS")
        # time.sleep(3)
        # self.robotarm6001.stop_job_run()

    def servo_point_motion_control_test(self):
        """
        伺服点位运动控制不是单独使用的, 要通过计算每次步进的角度
        (已经封装好了, 采用的robotarm_function.py中的robot_servo_move)
        """
        print(f'伺服点位运动控制')
        self.robotarm7000.set_servo_point_motion_control(1, True) # robot_servo_move里面也开启了一次，确保开启成功
        time.sleep(2)
        self.robotarm_func.robot_servo_move(self.robotarm6001, self.robotarm7000, self.traj_test1)
        # self.robotarm_func.robot_servo_move(self.robotarm6001, self.robotarm7000, self.joint7)
        # self.robotarm_func.robot_servo_move(self.robotarm6001, self.robotarm7000, self.joint_zero)
        self.robotarm7000.set_servo_point_motion_control(1, False)

if __name__ == '__main__':
    arm_test = RobotArmTest()
    arm_test.motion_control_test()
    # arm_test.servo_point_motion_control_test()
    arm_test.robotarm_func.robot_stop(arm_test.robotarm6001)
    arm_test.robotarm6001.disconnect()
    arm_test.robotarm7000.disconnect()
