#!/usr/bin/env python3
"""
robotarm_set_inquire_test.py

功能: 
    本示例用于测试机械臂SDK的通用功能

功能包括：
    - fault_reset_test: 清除伺服错误
    - reboot_controller_test: 重启控制器
    - controller_init_finish_inquire_test: 控制器初始化成功查询
    - controller_ip_test: 控制器ip查询与设置
    - control_cycle_test: 通讯周期的查询与设置（修改后需重启控制器）
    - coord_mode_test: 坐标模式状态 查询与设置
    - deadman_status_test: 上下电状态查询与设置
    - servo_status_test: 伺服上电、运行状态控制与伺服连接状态查询
    - interpolation_mode_test: 运动参数 查询与设置
    - servo_inside_parm_test: 伺服参数查询与设置
    - slavetype_list_respond_test: 查询当前从站配置列表
    - operation_mode_test: 切换控制器操作模式
    - jointparameter_test: 关节参数查询与设置
    - decareparameter_test: 笛卡尔坐标参数 查询与设置
    - job_run_test: 运行或停止控制器上的文件
    - speed_test: 查询与设置当前运动速度
    - currentpos_inquiry_test: 获取当前位置坐标, 支持不同坐标系类型
    - currentvel_inquire_test: 查询电机速度
    - currenttorq_inquire_test: 查询电机扭矩
    - axis_actual_vel_inquire_test: 查询轴速度

使用方法：
    python3 robotarm_set_inquire_test.py

注意事项：
    - 控制器 IP 和端口必须设置正确，确保连通；
    - 某些设置如控制周期修改后需重启控制器；
    - 上下电、伺服状态等控制动作需谨慎操作；
    - 默认仅执行 `currentpos_inquiry_test()`，可按需启用其它测试方法。
"""
import os, sys
import time

current_dir = os.path.dirname(os.path.abspath(__file__))
lib_path = os.path.abspath(os.path.join(current_dir, f'..'))
sys.path.append(lib_path)
from robotarm_sdk import RobotArmSDK

class RobotArmTest:
    def __init__(self):
        self.robotarm_IP    = "198.51.100.13" # 根据实际情况填写
        self.robotarm_port1 = 6001
        self.robotarm_port2 = 7000
        self.robotarm6001   = RobotArmSDK(self.robotarm_IP, self.robotarm_port1, 1)
        self.robotarm6001.connect()

    def fault_reset_test(self):
        print(f'清除伺服错误')
        self.robotarm6001.fault_reset(1)
    
    def reboot_controller_test(self):
        print(f'重启控制器, 可以ping一下是否连通')
        self.robotarm6001.reboot_controller()

    def controller_init_finish_inquire_test(self):
        print(f'控制器初始化是否完成')
        self.robotarm6001.controller_init_finish_inquire()

    def controller_ip_test(self):
        print(f'控制器ip 查询与设置')
        self.robotarm6001.controller_ip_inquire()
        # self.robotarm6001.controller_ip_set("eth0", "198.51.100.13", "", "")

    def control_cycle_test(self):
        print(f'控制器通讯周期 查询与设置')
        self.robotarm6001.control_cycle_inquire()
        self.robotarm6001.control_cycle_set(1) # 设置之前要记住修改前参数，之后改回去
        # # 设置控制器的通讯周期之后要重启控制器才会生效
        # self.robotarm6001.reboot_controller()

    def coord_mode_test(self):
        print(f'坐标模式状态 查询与设置')
        self.robotarm6001.coord_mode_inquire()
        self.robotarm6001.coord_mode_set(0)
        self.robotarm6001.coord_mode_inquire()
        time.sleep(2)
        self.robotarm6001.coord_mode_inquire()
        self.robotarm6001.coord_mode_set(0)
        self.robotarm6001.coord_mode_inquire()

    def deadman_status_test(self):
        print(f'上下电状态 查询与设置')
        self.robotarm6001.deadman_status_inquire()
        self.robotarm6001.deadman_status_set(0)
        self.robotarm6001.deadman_status_inquire()
        self.robotarm6001.deadman_status_set(1)
        self.robotarm6001.deadman_status_inquire()
        time.sleep(2)
        self.robotarm6001.deadman_status_set(0)

    def servo_status_test(self):
        print(f'伺服状态 查询与设置, 以及伺服连接状态查询')
        # 伺服上电也是处于运行状态
        self.robotarm6001.servo_status_inquire()
        self.robotarm6001.servo_status_set(0)
        self.robotarm6001.servo_status_inquire()
        self.robotarm6001.servo_status_set(1)
        self.robotarm6001.servo_status_inquire()
        self.robotarm6001.deadman_status_set(0)
        self.robotarm6001.deadman_status_set(1)
        self.robotarm6001.servo_status_inquire()

        self.robotarm6001.servo_connect_inquire()
    
    def interpolation_mode_test(self):
        print(f'运动参数 查询与设置')
        self.robotarm6001.interpolation_mode_inquire()
        self.robotarm6001.interpolation_mode_set()

    def servo_inside_parm_test(self):
        print(f'伺服参数 查询与设置')
        self.robotarm6001.servo_inside_parm_inqure(1)
        # self.robotarm6001.servo_inside_parm_set(3, "抱闸手动控制", 0)
        # 写6写7然后再清错
        # self.robotarm6001.servo_inside_parm_set(1, "编码器命令", 6)
        # self.robotarm6001.servo_inside_parm_set(1, "编码器命令", 7)
        # self.robotarm6001.fault_reset()

    def slavetype_list_respond_test(self):
        print(f'从站列表 查询')
        self.robotarm6001.slavetype_list_respond()

    def operation_mode_test(self):
        print(f'操作模式状态 查询与设置')
        self.robotarm6001.operation_mode_inquire()
        self.robotarm6001.operation_mode_set(0)
        self.robotarm6001.operation_mode_inquire()
        time.sleep(2)
        self.robotarm6001.operation_mode_set(1)
        self.robotarm6001.operation_mode_inquire()
        time.sleep(2)
        self.robotarm6001.operation_mode_set(2)
        self.robotarm6001.operation_mode_inquire()

    def jointparameter_test(self):
        print(f'关节参数 查询与设置')
        # for joint in range(1, 8):
        #     print(f'查询关节 {joint}')
        #     self.robotarm6001.jointparameter_inquery(joint)
        # time.sleep(1)
        # # 设置示例
        # print(f'设置一号关节限位')
        # self.robotarm6001.jointparameter_set(1, 360, -360)
        # time.sleep(0.5)
        # print(f'查询一号关节设置后的参数')
        self.robotarm6001.jointparameter_inquery(7)

    def decareparameter_test(self):
        print(f'笛卡尔坐标参数 查询与设置')
        self.robotarm6001.decareparameter_inquire()
        self.robotarm6001.decareparameter_set()
        self.robotarm6001.decareparameter_inquire()

    def job_run_test(self):
        print(f'作业文件 运行与停止')
        self.robotarm6001.jobfile_list_inquire()
        self.robotarm6001.jobsend_done("TLROBOTARM", 1, 1)
        self.robotarm6001.stop_job_run()

    def speed_test(self):
        print(f'全局速度 查询与设置')
        self.robotarm6001.speed_inquire()
        self.robotarm6001.speed_set(30)
        self.robotarm6001.speed_inquire()

    def currentpos_inquiry_test(self):
        print(f'当前位置获取')
        for coord in range(-1, 4):
            position = self.robotarm6001.currentpos_inquiry(coord)
            print(f'coord= {coord}, position={position}')

    def currentvel_inquire_test(self):
        print(f'查询电机速度')
        self.robotarm6001.currentvel_inquire()

    def currenttorq_inquire_test(self):
        print(f'查询电机扭矩')
        self.robotarm6001.currenttorq_inquire()

    def axis_actual_vel_inquire_test(self):
        print(f'查询轴速度')
        self.robotarm6001.axis_actual_vel_inquire()

if __name__ == '__main__':
    arm_test = RobotArmTest()
    # arm_test.robotarm6001.heartbeat()
    arm_test.fault_reset_test() #  清除伺服错误
    # arm_test.reboot_controller_test() # 重启控制器
    # arm_test.controller_init_finish_inquire_test() # 控制器初始化是否完成
    # arm_test.controller_ip_test() # 控制器ip 查询与设置
    # arm_test.control_cycle_test() # 控制器通讯周期 查询与设置
    # arm_test.coord_mode_test() # 坐标模式状态 查询与设置
    # arm_test.deadman_status_test() # 上下电状态 查询与设置
    # arm_test.servo_status_test() # 伺服状态 查询与设置, 以及伺服连接状态查询
    # arm_test.interpolation_mode_test() # 运动参数 查询与设置
    # arm_test.servo_inside_parm_test() # 伺服参数 查询与设置
    # arm_test.slavetype_list_respond_test() # 从站列表 查询
    # arm_test.operation_mode_test() # 操作模式状态 查询与设置
    # arm_test.jointparameter_test() # 关节参数 查询与设置
    # arm_test.decareparameter_test() # 笛卡尔坐标参数 查询与设置
    # arm_test.job_run_test() # 作业文件 运行与停止
    # arm_test.speed_test() # 全局速度 查询与设置
    # arm_test.currentpos_inquiry_test() # 当前位置获取
    # arm_test.currentvel_inquire_test() # 查询电机速度
    # arm_test.currenttorq_inquire_test() # 查询电机扭矩
    # arm_test.axis_actual_vel_inquire_test() # 查询轴速度

    # arm_test.robotarm6001.servo_inside_parm_set(1, "抱闸手动控制", 0)

    # arm_test.robotarm6001.job_open_inquire()
    arm_test.robotarm6001.disconnect()