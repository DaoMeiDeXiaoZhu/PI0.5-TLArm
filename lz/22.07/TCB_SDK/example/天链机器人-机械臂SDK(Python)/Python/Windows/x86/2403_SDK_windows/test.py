#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import logging
import time
import os
import datetime
import glob
from typing import Optional, Any
import sys

# ===================== Windows环境适配=====================
# 自动把当前脚本所在目录加入Python路径，确保能找到nrc_interface.py和nrc_host.pyd
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
# ==========================================================================

import nrc_interface as nrc

"""
协作6自由度机械臂SDK(2403版本)
文件名: test.py 
测试项: 高度内聚的单项功能测试（新增：获取速度）
"""

class RobotArmTest:
    def __init__(self, ip="192.0.2.13", port="6001", port7000="7000", dof=6):
        """初始化配置与日志"""
        self.robotarm_IP = ip
        self.robotarm_port = port
        self.robotarm_port7000 = port7000
        self.dof = dof
        self.port = port 
        self.log_path = os.path.join(current_dir, "logs")
        
        # 句柄初始化
        self.socket_fd = None
        self.socket_fd_7000 = None
        self.robotarm6001 = None
        self.robotarm7000 = None
        
        # 保持静默模式，屏蔽控制台多余的过程输出
        self._setup_logger(logging.ERROR)

    def _setup_logger(self, log_level: int) -> None:
        """配置日志系统(Windows兼容版)"""
        os.makedirs(self.log_path, exist_ok=True)
        logger_name = f'TCB_{self.dof}dof_2403_{self.port}'
        today_str = datetime.datetime.now().strftime("%Y-%m-%d_%H")
        log_file_path = os.path.join(self.log_path, f"{today_str}.log")

        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        file_handler = logging.FileHandler(log_file_path, encoding='utf-8')
        file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_formatter)

        self.logger = logging.getLogger(logger_name)
        self.logger.setLevel(log_level)

        if not self.logger.handlers:
            self.logger.addHandler(console_handler)
            self.logger.addHandler(file_handler)
        else:
            self.logger.propagate = False

        # 自动清理旧日志
        log_files = sorted(glob.glob(os.path.join(self.log_path, "*.log")), key=os.path.getmtime)
        if len(log_files) > 50:
            for old_file in log_files[:-50]:
                try:
                    os.remove(old_file)
                except Exception as e:
                    pass

    # ==================== 核心测试模块（内置极简输出） ====================
    def get_library_version(self) -> str:
        """获取本地 SDK 软件库版本 """
        try:
            version = nrc.get_library_version()
            # 利用 Python 特性：若 version 为 None 或空字符串 ""，则直接触发 else
            if version:
                print(f"成功: SDK 版本 -> {version}")
                return version
            print("错误: 获取库版本失败，数据为空。")
            return ""
        except Exception as e:
            print(f"异常: 获取库版本失败: {e}")
            return ""
        
    def _connect_robot(self) -> int:
        try:
            self.socket_fd = nrc.connect_robot(self.robotarm_IP, self.robotarm_port)
            self.socket_fd_7000 = nrc.connect_robot(self.robotarm_IP, self.robotarm_port7000)
            
            if self.socket_fd > 0 and self.socket_fd_7000 > 0:
                self.robotarm6001 = self.socket_fd
                self.robotarm7000 = self.socket_fd_7000
                print("双端口连接成功")
                return 0
            else:
                print("双端口连接失败")
                # 如果 6001 端口失败了，就返回 6001 的错误状态；否则返回 7000 的
                if self.socket_fd < 0:
                    return self.socket_fd
                else:
                    return self.socket_fd_7000
        except Exception:
            print("连接异常失败")
            return -1  # 只有触发代码死机或未知异常时，才返回 -1

    def power_on(self) -> bool:
        """
        测试伺服使能上电 (状态监控通道专属)
        :return: 成功返回 True，失败返回 False
        """
        # 【统一拦截】严格对齐状态监控通道 (robotarm6001) 拦截流标准
        if not self.robotarm6001 or self.robotarm6001 <= 0:
            print("错误: 6001 端口未连接，无法上电。")
            return False

        try:
            # 1. 下发使能状态信号
            ret = nrc.set_servo_state(self.robotarm6001, 1)
            
            # 【统一日志】工业级标准化前缀输出与分支平铺
            if ret == 0:
                time.sleep(0.5)
                # 2. 触发底层硬件合闸上电核心原语
                nrc.set_servo_poweron(self.robotarm6001)
                time.sleep(1.0)  # 留出上电物理抱闸释放反应时间
                print("成功: 机械臂上电使能成功。")
                return True
                
            if ret == -4:  
                print("提示: 机械臂当前已处于上电状态，无需重复操作。")
                return True
                
            print(f"错误: 上电失败，底层返回码: {ret}")
            return False
        except Exception as e:
            print(f"异常: 上电过程中发生未知异常: {e}")
            return False

    def power_off(self) -> bool:
        """
        测试伺服使能下电 (状态监控通道专属)
        :return: 成功返回 True,失败返回 False
        """
        # 【统一拦截】严格对齐状态监控通道 (robotarm6001) 拦截流标准
        if not self.robotarm6001 or self.robotarm6001 <= 0:
            print("错误: 6001 端口未连接，无法下电。")
            return False

        try:
            # 1. 先触发底层硬件断电核心原语，切断主回路强电
            nrc.set_servo_poweroff(self.robotarm6001)
            
            # 2. 变更伺服状态机为下电去使能状态 (Servo OFF)
            ret = nrc.set_servo_state(self.robotarm6001, 0)
            
            # 【统一日志】工业级标准化前缀输出与分支平铺
            if ret == 0:
                print("成功: 机械臂下电成功。")
                return True
                
            if ret == -4:
                print("提示: 机械臂当前已处于下电状态，无需重复操作。")
                return True
                
            print(f"错误: 下电失败，底层返回码: {ret}")
            return False
        except Exception as e:
            print(f"异常: 下电过程中发生未知异常: {e}")
            return False

    def clear_error(self) -> bool:
        """
        清除机械臂当前的错误与报警状态 (复位)
        :return: 成功返回 True，失败返回 False
        """
        # 【统一拦截】严格对齐状态监控/维护通道 (robotarm6001) 拦截流标准
        if not self.robotarm6001 or self.robotarm6001 <= 0:
            print("错误: 6001 端口未连接，无法清除错误。")
            return False

        try:
            # 调用底层复位接口
            ret = nrc.clear_error(self.robotarm6001)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print("成功: 机械臂错误状态已成功清除。")
                return True
            else:
                print(f"错误: 清除错误失败，底层返回码: {ret}")
                return False
        except Exception as e:
            print(f"异常: 清除错误过程中发生未知异常: {e}")
            return 
        
    def set_speed(self, speed: int = 20) -> bool:
        """测试设置全局运行速度"""
        if self.socket_fd and self.socket_fd > 0:
            try:
                ret = nrc.set_speed(self.socket_fd, speed)
                if ret == 0:
                    print("设置速度成功")
                    return True
                else:
                    print("设置速度失败")
                    return False
            except Exception:
                print("设置速度失败")
                return False
        else:
            print("未连接，无法设置速度")
            return False

    def get_speed(self) -> int:
        """
        获取当前全局速度倍率 (状态监控通道专属)
        :return: 当前速度百分比 (1 ~ 100)，失败或断连返回 -1
        """
        # 【统一拦截】严格对齐状态监控通道 (robotarm6001) 拦截流标准与失败返回值 -1
        if not self.robotarm6001 or self.robotarm6001 <= 0:
            print("错误: 6001 端口未连接，无法获取速度。")
            return -1

        try:
            # 调用底层核心接口，第二个参数通常为预留类型代号（默认传 0）
            ret = nrc.get_speed(self.robotarm6001, 0)
            
            # 【双模兼容校验】分支 1：兼容底层返回 [状态码, 速度值] 列表/元组格式
            if isinstance(ret, (list, tuple)) and len(ret) >= 2 and ret[0] == 0:
                speed_val = int(ret[1])
                print(f"成功: 获取当前速度倍率成功 -> {speed_val}%")
                return speed_val
                
            # 【双模兼容校验】分支 2：兼容底层直接返回正整型速度值格式
            if isinstance(ret, int) and ret >= 0:
                print(f"成功: 获取当前速度倍率成功 -> {ret}%")
                return ret
                
            # 【统一日志】不符合预期的非法返回值或非零状态码
            print(f"错误: 获取速度失败，底层未返回有效数据: {ret}")
            return -1
        except Exception as e:
            print(f"异常: 获取速度过程中发生未知异常: {e}")
            return -1
        
    def get_joint_param(self, joint_id: int = 1) -> bool:
        """
        测试获取指定关节的参数
        :param joint_id: 轴号，通常为 1~6
        """
        if self.socket_fd and self.socket_fd > 0:
            try:
                # 实例化 SDK 专属的参数对象，让 C++ 底层把数据写进去
                param = nrc.RobotJointParam()
                
                # 调用获取关节参数的底层接口
                ret = nrc.get_robot_joint_param(self.socket_fd, joint_id, param)
                
                if ret == 0:
                    print(f"获取关节 {joint_id} 参数成功: "
                          f"减速比={param.reducRatio}, "
                          f"额定转速={param.ratedRotSpeed}, "
                          f"最大加速度={param.maxAcc}, "
                          f"电机方向={param.direction}")
                    return True
                else:
                    print(f"获取关节 {joint_id} 参数失败")
                    return False
            except Exception as e:
                print(f"获取关节 {joint_id} 参数失败")
                return False
        else:
            print("未连接，无法获取关节参数")
            return False
        
    def get_tool_hand_number(self) -> int:
        """获取当前使用的工具手编号 (精简规范版)"""
        # 1. 优先拦截未连接状态
        if not self.robotarm6001 or self.robotarm6001 <= 0:
            print("错误: 6001 端口未连接，无法获取工具手编号。")
            return -1
        try:
            # 2. 调用底层接口（传入 0 占位）
            ret = nrc.get_tool_hand_number(self.robotarm6001, 0)
            if isinstance(ret, (list, tuple)) and len(ret) >= 2:
                status, tool_num = ret[0], ret[1]
                if status == 0:
                    print(f"成功: 当前工具手编号 -> {tool_num}")
                    return int(tool_num)
                print(f"错误: 获取工具手编号失败，底层状态码: {status}")
                return -1
            # 非预期的数据格式拦截
            print(f"错误: 获取工具手编号失败，底层返回了非法格式: {ret}")
            return -1
        except Exception as e:
            print(f"异常: 获取工具手编号过程中发生未知异常: {e}")
            return -1
    
    def get_joint_temperature(self) -> list:
        """
        测试获取各关节电机温度 (完全采用官方文档的示例逻辑)
        """
        if self.socket_fd and self.socket_fd > 0:
            try:
                # 按照官方示例：使用 VectorDouble() 接收数据
                joint_temperature = nrc.VectorDouble()
                ret = nrc.get_joint_temperature(self.socket_fd, joint_temperature)
                
                if ret == 0:
                    # 将底层返回的 C++ 容器转化为 Python 列表，并做个简单的小数位数截断，让输出更清爽
                    temp_list = [round(t, 2) for t in list(joint_temperature)]
                    print(f"获取关节温度成功: {temp_list} ℃")
                    return temp_list
                else:
                    print(f"获取关节温度失败，返回值: {ret}")
                    return []
            except Exception as e:
                print(f"获取关节温度异常: {e}")
                return []
        print("未连接，无法获取关节温度")
        return []

    def get_robot_dh_param(self) -> dict:
        """测试获取机械臂 DH 参数"""
        if self.socket_fd and self.socket_fd > 0:
            try:
                # 实例化 DH 参数结构体
                dh_param = nrc.RobotDHParam()
                
                # 调用获取接口
                ret = nrc.get_robot_dh_param(self.socket_fd, dh_param)
                
                if ret == 0:
                    print("获取 DH 参数成功:")
                    print(f"  [连杆长度] L1={dh_param.L1}, L2={dh_param.L2}, L3={dh_param.L3}, L4={dh_param.L4}, L5={dh_param.L5}, L6={dh_param.L6}")
                    print(f"  [运行模式] 动态限制max={dh_param.dynamicLimit_max}, 3轴方向={dh_param.threeAxisDirection}, 正倒立模式={dh_param.upsideDown}")
                    
                    # 打包成字典返回，方便以后提取数据
                    return {
                        "L1": dh_param.L1, "L2": dh_param.L2, "L3": dh_param.L3,
                        "L4": dh_param.L4, "L5": dh_param.L5, "L6": dh_param.L6,
                        "dynamicLimit_max": dh_param.dynamicLimit_max,
                        "threeAxisDirection": dh_param.threeAxisDirection,
                        "upsideDown": dh_param.upsideDown
                    }
                else:
                    print(f"获取 DH 参数失败，返回值: {ret}")
                    return None
            except Exception as e:
                print(f"获取 DH 参数异常: {e}")
                return None
        print("未连接，无法获取 DH 参数")
        return None
    
    def get_joint_position(self) -> list:
        """
        测试获取当前各关节直角坐标 (Joint Position)
        严格按照官方内存分配逻辑，防止读取乱码
        """
        if self.socket_fd and self.socket_fd > 0:
            try:
                # 1. 严格采用官方示例的写法：借助 MoveCmd 对象作为安全的内存容器
                moveCmd = nrc.MoveCmd()
                
                # 2. 核心修正：必须先在底层分配好对应轴数（自由度）的空间！
                moveCmd.targetPosValue.resize(self.dof)
                
                # 3. 调用接口获取数据
                ret = nrc.get_joint_position(self.socket_fd, self.dof, moveCmd.targetPosValue)
                
                if ret == 0:
                    # 转化为列表并保留 3 位小数
                    angles = [round(a, 3) for a in list(moveCmd.targetPosValue)]
                    print(f"获取关节直角坐标成功: {angles}")
                    return angles
                else:
                    print(f"获取关节直角坐标失败，返回值: {ret}")
                    return []
            except Exception as e:
                print(f"获取关节直角坐标异常: {e}")
                return []
        print("未连接，无法获取关节直角坐标")
        return []
    
    def get_robot_running_state(self) -> int:
        """
        获取作业文件运行状态 (精简规范版)
        :return: 状态码 (通常 0:停止, 1:暂停, 2:运行等)，失败返回 -1
        """
        # 1. 优先拦截未连接状态
        if not self.robotarm6001 or self.robotarm6001 <= 0:
            print("错误: 6001 端口未连接，无法获取运行状态。")
            return -1
        try:
            # 2. 调用底层接口（传入 0 占位）
            ret = nrc.get_robot_running_state(self.robotarm6001, 0)
            if isinstance(ret, (list, tuple)) and len(ret) >= 2:
                status_code, run_state = ret[0], ret[1]
                if status_code == 0:
                    print(f"成功: 当前运行状态码 -> {run_state}")
                    return int(run_state)
                print(f"错误: 获取运行状态失败，底层错误码: {status_code}")
                return -1
            # 非预期的数据格式拦截
            print(f"错误: 获取运行状态失败，底层返回了非法格式: {ret}")
            return -1
        except Exception as e:
            print(f"异常: 获取运行状态过程中发生未知异常: {e}")
            return -1
    
    def download_logs(self, count: int = 100) -> int:
        if self.socket_fd and self.socket_fd > 0:
            try:
                save_path = "./robot_logs.txt"
                ret = nrc.log_download_by_quantity(self.socket_fd, count, save_path)
                
                if ret == 0:
                    print("日志下载成功")
                    return 0   # 成功返回 0
                else:
                    print("日志下载失败")
                    return ret # 失败直接透传底层的非0错误码
            except Exception:
                print("日志下载失败")
                return -1      # 触发未知异常返回 -1
        else:
            print("日志下载失败")
            return -1          # 句柄无效返回 -1
        
    def disconnect(self) -> int:
        if self.socket_fd and self.socket_fd > 0:
            try:
                nrc.set_servo_poweroff(self.socket_fd)
                nrc.set_servo_state(self.socket_fd, 0)
                nrc.disconnect_robot(self.socket_fd)
                
                self.socket_fd = None
                self.robotarm6001 = None
                print("断开成功")
                return 1
            except Exception:
                print("断开失败")
                return 0
        else:
            print("断开失败")
            return 0

    def create_job(self, job_name: str) -> bool:
        """
        新建一个空的作业文件 (自带防重名拦截机制 - 智能忽略后缀名)
        :param job_name: 作业文件名称 (比如 "TEST" 或 "TEST.JOB")
        :return: 成功返回 True,失败返回 False
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与日志
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return False

        try:
            # 1. 获取所有的包含后缀名的文件列表，例如 ['TEST2.JBR', 'DF.JBR']
            existing_jobs = self.get_all_jobfile_names()
            
            # 使用 .split('.')[0] 把 'TEST2.JBR' 变成 'TEST2'
            existing_pure_names = [name.split('.')[0] for name in existing_jobs]
            
            # 把传参名字也脱掉马甲（防止传的是 'TEST2.JOB' 或 'TEST2.JBR'）
            target_pure_name = job_name.split('.')[0]
            
            # 2. 严格比对主名字，防止底层重名报错
            if target_pure_name in existing_pure_names:
                print(f"错误: 已存在，创建失败: {job_name} (系统中已存在该作业文件)")
                return False
            
            # 3. 只有确实不存在，才调用底层去新建
            ret = nrc.job_create(self.socket_fd, job_name)
            
            # 【统一日志】对齐 “成功/错误” 的工业级日志前缀
            if ret == 0:
                print(f"成功: 新建作业文件成功 -> {job_name}")
                return True
            else:
                print(f"错误: 新建作业文件失败，底层错误码: {ret}")
                return False
        except Exception as e:
            print(f"异常: 新建作业文件异常: {e}")
            return False
    
    def open_job(self, job_name: str) -> bool:
        """
        打开指定的作业文件 (相当于在示教器上选中并打开某个程序)
        :param job_name: 作业文件的名称 (比如 "TEST" 或 "TEST.JOB")
        :return: 成功返回 True,失败返回 False
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与日志
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return False

        try:
            # 调用底层接口，告诉控制器我们要操作哪个文件
            ret = nrc.job_open(self.socket_fd, job_name)
            
            # 【统一日志】对齐 “成功/错误” 的工业级日志前缀
            if ret == 0:
                print(f"成功: 打开作业文件成功 -> {job_name}")
                return True
            else:
                print(f"错误: 打开作业文件失败，底层错误码: {ret}")
                return False
        except Exception as e:
            print(f"异常: 打开作业文件异常: {e}")
            return False
        
    def insert_job_moveJ(self, line: int = 1, target_angles: list = None, velocity: int = 5, acc: int = 20, dec: int = 20, pos_name: str = "P0001") -> bool:
        """
        在作业文件指定行插入 MoveJ (关节运动) 指令 - 官方指定 P变量 模式
        :param line: 插入的行号
        :param target_angles: 目标关节角度列表
        :param velocity: 运行速度
        :param acc: 加速度
        :param dec: 减速度
        :param pos_name: 点位变量名，例如 "P0001"
        :return: 成功返回 True，失败返回 False
        """
        if not self.socket_fd or self.socket_fd <= 0:
            print("未连接，无法插入指令")
            return False

        if target_angles is None:
            target_angles = [0.0] * self.dof  

        try:
            move_cmd = nrc.MoveCmd()
            
            # 1. 官方指定的数组赋值方式
            pos = nrc.VectorDouble(self.dof)
            for i in range(min(self.dof, len(target_angles))):
                pos[i] = target_angles[i]
            move_cmd.targetPosValue = pos
            
            # 2. 官方核心潜规则：使用点位变量 (P变量)
            move_cmd.targetPosType = 1               # 1 代表使用变量名
            move_cmd.targetPosName = pos_name        # 给这个点位起个名字，比如 "P0001"
            move_cmd.coord = 0                       # 0 代表关节坐标系
            
            # 3. 速度与平滑度设置
            move_cmd.velocity = velocity
            move_cmd.velocitySync = velocity         # 官方同步速度
            move_cmd.acc = acc
            move_cmd.dec = dec
            move_cmd.pl = 0                          # 精准到达先用 0
            
            # 4. 下发指令
            ret = nrc.job_insert_moveJ(self.socket_fd, line, move_cmd)
            
            if ret == 0:
                print(f"成功在第 {line} 行插入 MoveJ 指令！绑定点位: {pos_name}, 角度: {target_angles[:self.dof]}")
                return True
            else:
                print(f"插入 MoveJ 指令失败，错误码: {ret}")
                return False
        except Exception as e:
            print(f"插入 MoveJ 指令异常: {e}")
            return False
    
    def insert_job_moveL(self, line: int = 1, target_coords: list = None, velocity: int = 20, acc: int = 20, dec: int = 20, pos_name: str = "P0001") -> bool:
        """
        在作业文件指定行插入 MoveL (笛卡尔空间直线运动) 指令 - 官方 P变量 版
        :param pos_name: 点位变量名，例如 "P0002"
        """
        if target_coords is None:
            target_coords = [0.0] * 6  

        if self.socket_fd and self.socket_fd > 0:
            try:
                move_cmd = nrc.MoveCmd()
                
                # 1. 官方指定的数组赋值方式
                coord_len = len(target_coords)
                pos = nrc.VectorDouble(coord_len)
                for i in range(coord_len):
                    pos[i] = target_coords[i]
                move_cmd.targetPosValue = pos
                
                # 2. 官方核心潜规则
                move_cmd.targetPosType = 1               # 使用点位变量
                move_cmd.targetPosName = pos_name        # 分配变量名
                move_cmd.coord = 1                       # 【关键】1 代表直角坐标系(笛卡尔)
                
                # 3. 运动参数
                move_cmd.velocity = velocity
                move_cmd.velocitySync = velocity
                move_cmd.acc = acc
                move_cmd.dec = dec
                move_cmd.pl = 0
                
                # 4. 下发指令
                ret = nrc.job_insert_moveL(self.socket_fd, line, move_cmd)
                
                if ret == 0:
                    print(f"✅ 成功在第 {line} 行插入 MoveL 指令！绑定点位: {pos_name}, 坐标: {target_coords}")
                    return True
                else:
                    print(f"❌ 插入 MoveL 指令失败，错误码: {ret}")
                    return False
            except Exception as e:
                print(f"❌ 插入 MoveL 指令异常: {e}")
                return False
        print("未连接，无法插入指令")
        return False
    
    def insert_job_moveC(self, line: int = 1, target_coords: list = None, velocity: int = 20, acc: int = 20, dec: int = 20, pos_name: str = "P0003") -> bool:
        """
        在作业文件指定行插入 MoveC (笛卡尔空间圆弧运动) 指令 - 官方 P变量 版
        :param line: 插入的行号
        :param target_coords: 目标直角坐标列表
        :param velocity: 运行速度
        :param acc: 加速度
        :param dec: 减速度
        :param pos_name: 点位变量名，圆弧建议传入 "P0003" (中间点) 或 "P0004" (终点)
        :return: 成功返回 True，失败返回 False
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与日志
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return False

        if target_coords is None:
            target_coords = [0.0] * 6  

        try:
            move_cmd = nrc.MoveCmd()
            
            # 1. 官方指定的数组赋值方式
            coord_len = len(target_coords)
            pos = nrc.VectorDouble(coord_len)
            for i in range(coord_len):
                pos[i] = target_coords[i]
            move_cmd.targetPosValue = pos
            
            # 2. 官方核心潜规则
            move_cmd.targetPosType = 1               # 使用点位变量
            move_cmd.targetPosName = pos_name        # 分配变量名
            move_cmd.coord = 1                       # 1 代表直角/笛卡尔坐标系
            
            # 3. 运动参数
            move_cmd.velocity = velocity
            move_cmd.velocitySync = velocity
            move_cmd.acc = acc
            move_cmd.dec = dec
            move_cmd.pl = 0                          # 圆弧通常要求精准过点，设为 0
            
            # 4. 下发指令
            ret = nrc.job_insert_moveC(self.socket_fd, line, move_cmd)
            
            # 【统一日志】对齐 “成功/错误” 的工业级日志前缀
            if ret == 0:
                print(f"成功: 在第 {line} 行插入 MoveC 指令！绑定点位: {pos_name}, 坐标: {target_coords}")
                return True
            else:
                print(f"错误: 插入 MoveC 指令失败，底层错误码: {ret}")
                return False
        except Exception as e:
            print(f"异常: 插入 MoveC 指令异常: {e}")
            return False
    
    def get_all_jobfile_names(self) -> list:
        """
        获取控制器内所有的作业文件名称 (逻辑全恢复版)
        :return: 成功返回包含所有文件名的列表，失败返回空列表 []
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与日志
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return []

        try:
            # 按照官方示例，实例化 C++ 的二维字符串容器
            robots_file = nrc.VectorVectorString()
            
            # 调用底层接口读取
            ret = nrc.job_get_all_jobfile_name(self.socket_fd, robots_file)
            
            # 【统一日志】对齐 “成功/错误” 的工业级日志前缀
            if ret == 0:
                job_names = []
                
                # 100% 恢复你原本能打印所有名字的稳健双重循环逻辑
                for i in range(robots_file.size()):
                    for j in range(len(robots_file[i])):
                        job_names.append(robots_file[i][j])
                
                print(f"成功: 获取作业文件列表成功！共找到 {len(job_names)} 个文件")
                print(job_names)  # 恢复打印完整的名字列表，确保核心测试可见
                return job_names
            else:
                print(f"错误: 获取作业文件列表失败，底层错误码: {ret}")
                return []
        except Exception as e:
            print(f"异常: 获取作业文件列表异常: {e}")
            return []
        
    def run_job(self, job_name: str) -> bool:
        """
        启动指定的作业文件，让机械臂按照文件里的指令跑起来
        :param job_name: 作业文件名称 (例如 "TEST3")
        :return: 成功返回 True,失败返回 False
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与日志
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return False

        try:
            # 调用底层接口，启动运行
            ret = nrc.job_run(self.socket_fd, job_name)
            
            # 【统一日志】对齐 “成功/错误” 的工业级日志前缀
            if ret == 0:
                print(f"成功: 启动运行作业文件成功 -> {job_name}！(请注意观察机械臂动作)")
                return True
            else:
                print(f"错误: 启动作业失败，底层错误码: {ret}")
                return False
        except Exception as e:
            print(f"异常: 启动作业异常: {e}")
            return False
    
    def move_joint(self, target_angles: list, velocity: int = 20, acc: int = 50, dec: int = 50, pl: int = 0) -> bool:
        """
        实时运动控制：让机械臂立刻以关节运动(MoveJ)奔向目标角度！
        :param target_angles: 目标关节角度列表，如 [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        :param velocity: 实时运动速度 (1 ~ 100)
        :param pl: 实时到达平滑度
        :return: 成功返回 True，失败返回 False
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与日志
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return False

        try:
            move_cmd = nrc.MoveCmd()
            
            # 按照官方示例潜规则：实时指令通常固定开辟 7 个空间
            # 前 6 位为本体轴，第 7 位为外部轴（没有外部轴则填 0）
            cmd_len = 7
            move_cmd.targetPosValue.resize(cmd_len)
            
            # 逐个安全赋值，防止数组越界，不足 7 位的后面自动补 0.0
            for i in range(cmd_len):
                if i < len(target_angles):
                    move_cmd.targetPosValue[i] = target_angles[i]
                else:
                    move_cmd.targetPosValue[i] = 0.0
            
            # 设置实时运动必填参数
            move_cmd.coord = 0          # 0: 关节空间模式
            move_cmd.velocity = velocity
            move_cmd.acc = acc
            move_cmd.dec = dec
            move_cmd.pl = pl            # 实时到达平滑度
            
            # 核心底层知识：因为是直接发送裸数据给电机，不需要在示教器建表
            # 所以这里不需要像之前那样设置 targetPosType=1 和 targetPosName
            
            print("成功: 正在下发实时单步动作...")
            # 调用官方实时关节运动接口
            ret = nrc.robot_movej(self.socket_fd, move_cmd)
            
            # 【统一日志】对齐 “成功/错误” 的工业级日志前缀
            if ret == 0:
                print(f"成功: 机械臂正奔向 -> {target_angles}")
                return True
            else:
                print(f"错误: 实时运动指令下发失败，底层错误码: {ret} (提示: 请检查机械臂是否已正常上电)")
                return False
        except Exception as e:
            print(f"异常: 实时运动异常: {e}")
            return False
    
    def move_linear(self, target_coords: list, velocity: int = 20, acc: int = 50, dec: int = 50, pl: int = 0) -> bool:
        """
        实时直线运动控制：让机械臂末端立刻沿直线奔向目标直角坐标！
        :param target_coords: 目标直角坐标列表，如 [320.5, -45.0, 180.0, 3.14, 0.0, 0.0]
        :param velocity: 实时运动速度百分比 (1 ~ 100)
        :param pl: 轨迹平滑度等级 (0 代表精准到位)
        :return: 成功返回 True,失败返回 False
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return False

        try:
            move_cmd = nrc.MoveCmd()
            
            # 遵照官方实时指令潜规则：固定开辟 7 个空间
            # 前 6 位为直角坐标 [X, Y, Z, A, B, C]，第 7 位为外部轴（填 0.0）
            cmd_len = 7
            move_cmd.targetPosValue.resize(cmd_len)
            
            # 逐个安全赋值
            for i in range(cmd_len):
                if i < len(target_coords):
                    move_cmd.targetPosValue[i] = target_coords[i]
                else:
                    move_cmd.targetPosValue[i] = 0.0
            
            # 设置实时直线运动参数
            move_cmd.coord = 0                # 0: 官方示例指定的基坐标系
            move_cmd.velocity = velocity
            move_cmd.velocitySync = velocity  # 双保险控速参数
            move_cmd.acc = acc
            move_cmd.dec = dec
            move_cmd.pl = pl            
            
            print(f"成功: 正在下发实时直线动作，目标坐标: {target_coords[:6]}...")
            # 调用官方实时直线运动接口
            ret = nrc.robot_movel(self.socket_fd, move_cmd)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print("成功: 实时直线运动指令发送成功！")
                return True
            else:
                print(f"错误: 实时直线运动下发失败，底层错误码: {ret}")
                return False
        except Exception as e:
            print(f"异常: 实时直线运动异常: {e}")
            return False
    
    def set_tool_hand_parameters(self, tool_num: int, offsets: list) -> bool:
        """
        通过大写属性向 ToolParam 结构体写入工具手参数 
        :param tool_num: 工具手编号
        :param offsets: 长度为 6 的列表 [x, y, z, a, b, c]
        :return: 成功返回 True,失败返回 False
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return False

        if len(offsets) < 6:
            print("错误: 工具手参数坐标长度不足 6 位。")
            return False

        try:
            # 1. 实例化底层的工具参数专用结构体
            tool_data = nrc.ToolParam()
            
            # 2. 将传入的 6 个参数严格赋值给大写的结构体属性
            tool_data.X = float(offsets[0])
            tool_data.Y = float(offsets[1])
            tool_data.Z = float(offsets[2])
            tool_data.A = float(offsets[3])
            tool_data.B = float(offsets[4])
            tool_data.C = float(offsets[5])
                
            # 3. 调用底层标准接口，传入结构体对象
            ret = nrc.set_tool_hand_param(self.socket_fd, tool_num, tool_data)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: 工具手 {tool_num} 参数写入成功 -> {offsets}")
                return True
            else:
                print(f"错误: 工具手参数写入失败，底层错误码: {ret}")
                return False
        except Exception as e:
            print(f"异常: 工具手参数写入异常: {e}")
            return False
    
    def set_user_coordinate_parameters(self, coord_num: int = 1, origin_data: list = None) -> bool:
        """
        设置用户坐标系参数 
        :param coord_num: 用户坐标系编号 (通常为 1 ~ 9)
        :param origin_data: 长度为 6 的列表 [x, y, z, a, b, c]，即用户坐标系原点及姿态偏移
        :return: 成功返回 True,失败返回 False
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return False

        if origin_data is None:
            origin_data = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        if len(origin_data) < 6:
            print("错误: 用户坐标系数据长度不足 6 位。")
            return False

        try:
            # 1. 组装数据
            coord_len = len(origin_data)
            pos_data = nrc.VectorDouble(coord_len)
            for i in range(coord_len):
                pos_data[i] = origin_data[i]
            
            # 2. 调用底层接口
            ret = nrc.set_user_coordinate_data(self.socket_fd, coord_num, pos_data)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: 用户坐标系 {coord_num} 设置成功 -> {origin_data}")
                return True
            else:
                print(f"错误: 设置用户坐标系失败，底层错误码: {ret}")
                return False
        except Exception as e:
            print(f"异常: 设置用户坐标系异常: {e}")
            return False
    
    def set_user_coordinate_number(self, coord_num: int = 1) -> bool:
        """
        设置当前激活的用户坐标系编号 
        :param coord_num: 要激活的用户坐标系编号 (通常为 1 ~ 9)
        :return: 成功返回 True,失败返回 False
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return False

        try:
            # 调用底层接口
            ret = nrc.set_user_coord_number(self.socket_fd, coord_num)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: 用户坐标编号 {coord_num} 设置成功")
                return True
            else:
                print(f"错误: 设置用户坐标编号失败，底层错误码: {ret}")
                return False
        except Exception as e:
            print(f"异常: 设置用户坐标编号异常: {e}")
            return False
        
    def get_current_coordinate_system(self) -> int:
        """
        获取当前工作坐标系 
        :return: 成功返回当前坐标系编号/类型 (0:关节/基座, 1:直角, 2:工具, 3:用户)，失败返回 -1
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return -1

        try:
            # 1. 占位变量，虽然底层不会修改它，但根据接口定义仍需传入
            coord_placeholder = 0
            
            # 2. 调用底层接口，解包接收返回的列表/元组 [结果状态码, 坐标系实际值]
            ret_code, current_coord = nrc.get_current_coord(self.socket_fd, coord_placeholder)
            
            # 【统一日志】工业级标准化前缀输出
            if ret_code == 0:
                print(f"成功: 获取当前工作坐标系成功，当前坐标系为: {current_coord}")
                return current_coord
            else:
                print(f"错误: 获取当前工作坐标系失败，底层错误码: {ret_code}")
                return -1
        except Exception as e:
            print(f"异常: 获取当前工作坐标系异常: {e}")
            return -1
        
    def set_current_coordinate_system(self, coord: int = 0) -> bool:
        """
        切换示教运动坐标系
        :param coord: 坐标系类型 (0:关节, 1:直角, 2:工具, 3:用户)
        :return: 成功返回 True,失败返回 False
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return False

        try:
            # 调用底层接口
            ret = nrc.set_current_coord(self.socket_fd, coord)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: 切换示教运动坐标系为 {coord} 成功")
                return True
            else:
                print(f"错误: 切换示教运动坐标系失败，底层错误码: {ret}")
                return False
        except Exception as e:
            print(f"异常: 切换示教运动坐标系异常: {e}")
            return False

    def start_robot_jogging(self, axis: int, direction: int) -> bool:
        """
        启动机械臂点动连续运动
        :param axis: 轴号 (1~7 代表第 1~7 轴)
        :param direction: 方向 (1: 正向, 0 或 -1: 反向)
        :return: 成功返回True,失败返回False
        """
        try:
            # 方向转换：1→正向(True)，其他→反向(False)
            is_positive = direction == 1

            # 调用底层SDK接口
            ret = nrc.robot_start_jogging(self.socket_fd, axis, is_positive)

            if ret != 0:
                raise RuntimeError(f"SDK接口返回错误码 {ret}")

            print(f"成功：启动{axis}轴点动运动，方向：{'正向' if is_positive else '反向'}")
            return True

        except Exception as e:
            print(f"错误：启动点动连续运动失败，原因：{e}")
            return False

    def set_axis_calibration_zero(self, axis: int = 0) -> bool:
        """
        设定当前关节下的零位 
        :param axis: 轴号 (1~7代表第1~7轴,0表示全部轴)
        :return: 成功返回 , False
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return False

        try:
            # 调用底层接口
            ret = nrc.set_axis_zero_position(self.socket_fd, axis)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: 轴 {axis} 零位标定成功")
                return True
            else:
                print(f"错误: 零位标定失败，底层错误码: {ret}")
                return False
        except Exception as e:
            print(f"异常: 零位标定异常: {e}")
            return False

    def set_robot_operating_mode(self, mode: int = 0) -> bool:
        """
        设置机器人当前操作模式 
        :param mode: 模式 (0: 示教模式, 1: 远程模式, 2: 运行模式)
        :return: 成功返回 True,失败返回 False
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return False

        try:
            # 调用底层接口
            ret = nrc.set_current_mode(self.socket_fd, mode)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: 机器人模式切换为 {mode} 成功")
                return True
            else:
                print(f"错误: 切换机器人模式失败，底层错误码: {ret}")
                return False
        except Exception as e:
            print(f"异常: 切换机器人模式异常: {e}")
            return False
    
    def set_digital_io_output(self, port: int, value: int) -> bool:
        """
        设置数字 IO 输出状态
        :param port: 输出端口号 (通常为 1 ~ 64)
        :param value: 输出值 (1: ON/高电平, 0: OFF/低电平)
        :return: 成功返回 True,失败返回 False
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return False

        try:
            # 调用底层接口
            ret = nrc.set_digital_output(self.socket_fd, port, value)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: 设置数字输出端口 {port} 为 {value} 成功")
                return True
            else:
                print(f"错误: 设置数字输出失败，底层错误码: {ret}")
                return False
        except Exception as e:
            print(f"异常: 设置数字输出异常: {e}")
            return False    
        
    def get_all_digital_io_outputs(self, total_ports: int = 64) -> list:
        """
        获取所有数字 IO 输出状态 
        :param total_ports: 需要获取的总路数，默认 64 路
        :return: 包含所有端口状态的列表 (如 [1, 0, 0, ...])，失败则返回空列表 []
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与空返回值 []
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return []

        try:
            # 1. 显式初始化分配对应路数的输出接收向量，对齐底层 C++ 内存块分配机制
            out_vector = nrc.VectorInt()
            for _ in range(total_ports):
                out_vector.push_back(0)
            
            # 2. 调用底层接口，状态数据将写入 out_vector
            ret = nrc.get_digital_output(self.socket_fd, out_vector)
            
            # 【统一日志】工业级标准化前缀输出，扁平化替代原本的 raise RuntimeError
            if ret == 0:
                # 3. 将底层向量结构转换为 Python 列表并返回
                status_list = list(out_vector)
                print(f"成功: 获取全部 {total_ports} 路数字输出状态成功 -> {status_list}")
                return status_list
            else:
                print(f"错误: 获取全部数字输出状态失败，底层错误码: {ret}")
                return []
        except Exception as e:
            print(f"异常: 获取全部数字输出状态异常: {e}")
            return []
    
    def get_all_digital_io_inputs(self, total_ports: int = 64) -> list:
        """
        获取所有数字 IO 输入状态 
        :param total_ports: 需要获取的总路数，默认 64 路
        :return: 包含所有输入端口状态的列表 (如 [1, 0, 1, ...])，失败则返回空列表 []
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与空返回值 []
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return []

        try:
            # 1. 初始化分配对应路数的输入接收向量，对齐底层 C++ 内存块分配机制
            in_vector = nrc.VectorInt()
            for _ in range(total_ports):
                in_vector.push_back(0)
            
            # 2. 调用底层接口，状态数据将写入 in_vector
            ret = nrc.get_digital_input(self.socket_fd, in_vector)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                # 3. 将底层向量结构转换为 Python 列表并返回
                status_list = list(in_vector)
                print(f"成功: 获取全部 {total_ports} 路数字输入状态成功 -> {status_list}")
                return status_list
            else:
                print(f"错误: 获取全部数字输入状态失败，底层错误码: {ret}")
                return []
        except Exception as e:
            print(f"异常: 获取全部数字输入状态异常: {e}")
            return []

    def set_tool_hand_number(self, tool_num: int = 0) -> bool:
        """
        设置当前激活的工具手编号
        :param tool_num: 工具手编号 (如 0代表无工具, 1~15代表对应工具)
        """
        try:
            # 调用底层接口
            ret = nrc.set_tool_hand_number(self.socket_fd, tool_num)
            
            # 统一校验：如果接口返回非0，直接主动抛出异常进入统一错误处理
            if ret != 0:
                raise RuntimeError(f"SDK接口返回错误码 {ret}")
                
            print(f"成功: 切换当前工具手编号为 {tool_num} 成功")
            return True

        except Exception as e:
            # 无论是连接异常还是底层错误，统统在此处输出单点报错
            print(f"错误: 切换工具手编号失败。原因: {e}")
            return False

    def reg_error_callback(self) -> bool:
        """
        注册接收错误与警告的实时回调函数 (防销毁+兼容字符串独立版)
        :return: 成功返回 True,失败返回 False
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return False

        # 【常驻内存】把回调函数绑定在 self 上，防止被垃圾回收销毁导致底层 C++ 触发野指针崩溃
        self._error_warning_callback_ref = lambda messageType, message, messageCode: self._internal_error_callback(messageType, message, messageCode)

        try:
            # 调用底层接口
            ret = nrc.set_receive_error_or_warnning_message_callback(self.socket_fd, self._error_warning_callback_ref)
            
            # 【统一日志】工业级标准化前缀输出，兼容放行 None 和 0
            if ret is None or ret == 0:
                print("成功: 实时错误与警告消息回调函数注册成功！")
                return True
            else:
                print(f"错误: 注册错误警告回调失败，底层错误码: {ret}")
                return False
        except Exception as e:
            print(f"异常: 注册错误警告回调异常: {e}")
            return False

    def _internal_error_callback(self, messageType: int, message: any, messageCode: int):
        """实际负责解析接收数据的类方法 (完美解决 bytes/str 兼容问题)"""
        try:
            # 3. 核心修复：判断底层传过来的是 bytes 还是 str
            if isinstance(message, bytes):
                msg_str = message.decode('utf-8', 'ignore')
            else:
                msg_str = str(message) # 如果已经是 str，直接转成字符串打印
                
            print(f"\n⚡ [实时回调通知] 消息类型: {messageType}, 错误/警告代码: {messageCode}, 详情: {msg_str}\n")
        except Exception as ce:
            print(f"[实时回调解析异常]: {ce}")
    
    def set_modbus_tcp_master(self, master_id: int, ip: str, port: int = 502) -> bool:
        """
        新增/设置 ModbusTCP 主站参数 (精简测试修复版)
        :param master_id: 主站ID/从站ID (根据接口定义传入映射)
        :param ip: 目标 Modbus TCP 从站设备(如PLC、传感器)的IP地址
        :param port: Modbus TCP 端口号，默认 502
        """
        if not self.socket_fd or self.socket_fd <= 0:
            print("未连接，无法设置 ModbusTCP 参数")
            return False

        try:
            # 1. 严格按照官方示例，实例化参数结构体
            param = nrc.ModbusMasterParameter()
            
            # 2. 核心注入：配置为 TCP 模式
            param.type = "TCP"
            param.startAddress = True  # 地址从0还是1开始，通常默认True

            # 3. 关键点：为 param 内部嵌套的 TCP 结构体赋值
            # 注意：底层对应的属性通常必须是大写，或者直接通过内部对象的属性注入
            param.TCP.ip = ip
            param.TCP.port = port

            # 4. 调用底层接口
            ret = nrc.modbus_set_master_parameter(self.socket_fd, master_id, param)
            
            # 5. 严格验证返回值
            if ret != 0:
                raise RuntimeError(f"SDK接口返回错误码 {ret}")
                
            print(f"成功: ModbusTCP 主站配置成功！ID: {master_id}, 目标IP: {ip}:{port}")
            
            # 6. 打印配置后的内容以便核对
            print("==================== 验证 ModbusMasterParameter ====================")
            print(f"通讯类型 (type)       = {param.type}")
            print(f"起始地址 (startAddress)= {param.startAddress}")
            print(f"TCP 绑定目标 (TCP.ip)   = {param.TCP.ip}:{param.TCP.port}")
            print("====================================================================")
            return True

        except Exception as e:
            # 统一在此处输出单点报错
            print(f"错误: 设置 ModbusTCP 主站参数失败。原因: {e}")
            return False

    def transform_coordinate(self, origin_coord: int, origin_pos: list, target_coord: int) -> list:
        """
        跨坐标系空间坐标转换 (正逆解及坐标系变换通用版)
        :param origin_coord: 源坐标系类型 (0: 关节, 1: 直角, 2: 工具, 3: 用户)
        :param origin_pos: 源空间坐标数据列表 (关节为各轴度数，直角为X/Y/Z/RX/RY/RZ)
        :param target_coord: 目标坐标系类型 (0: 关节, 1: 直角, 2: 工具, 3: 用户)
        :return: 转换后的空间坐标列表，失败返回空列表 []
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与空返回值 []
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return []

        try:
            # 1. 初始化输入参数的 VectorDouble 容器并自动补齐 7 位空间数据
            input_vector = nrc.VectorDouble()
            cmd_len = 7
            for i in range(cmd_len):
                if i < len(origin_pos):
                    input_vector.push_back(float(origin_pos[i]))
                else:
                    input_vector.push_back(0.0)

            # 2. 初始化输出结果的 VectorDouble 容器
            output_vector = nrc.VectorDouble()
            for _ in range(cmd_len):
                output_vector.push_back(0.0)

            # 3. 调用底层核心接口 (硬编码 robot_id 为 1)
            ret = nrc.get_origin_coord_to_target_coord_robot(
                self.socket_fd,
                1,  # robot_id
                origin_coord,
                input_vector,
                target_coord,
                output_vector
            )

            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                # 4. 转换成清爽的 Python 列表并保留 4 位小数
                result_list = [round(num, 4) for num in list(output_vector)]
                
                # 【核心边界修复】如果输出的是直角坐标(target_coord=1)，且姿态接近 -3.1416，手动平移到 +3.1416
                if target_coord == 1:
                    for idx in [3, 4, 5]:  # 分别检查 RX, RY, RZ
                        if abs(result_list[idx] + 3.1416) < 0.01:
                            result_list[idx] = 3.1416
                
                coord_names = {0: "关节", 1: "直角(基座)", 2: "工具", 3: "用户"}
                print(f"成功: 坐标系转换计算完毕！[{coord_names.get(origin_coord, '未知')} -> {coord_names.get(target_coord, '未知')}]")
                return result_list
            else:
                print(f"错误: 坐标系转换失败，底层错误码: {ret}")
                return []
        except Exception as e:
            print(f"异常: 坐标系转换异常: {e}")
            return []

    def quat_to_rpy(self, quat: list) -> list:
        """
        四元数 转 欧拉角 (自带极简打印版)
        :param quat: 待转换的四元数列表，包含 4 个浮点数 [w, x, y, z]
        :return: 转换后的欧拉角列表 [RX, RY, RZ]，失败返回空列表 []
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与空返回值 []
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return []

        try:
            # 1. 初始化四元数输入参数的 VectorDouble 容器并严格截取前 4 位
            quat_vector = nrc.VectorDouble()
            for v in quat[:4]:
                quat_vector.push_back(float(v))
                
            # 2. 初始化欧拉角输出结果的 VectorDouble 容器并预分配 3 位空间
            rpy_res = nrc.VectorDouble()
            for _ in range(3):
                rpy_res.push_back(0.0)

            # 3. 调用底层核心姿态转换接口
            ret = nrc.get_quat2rpy(self.socket_fd, quat_vector, rpy_res)

            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                res_list = [round(num, 4) for num in list(rpy_res)]
                print(f"成功: 四元数 转 欧拉角 成功 -> {res_list}")
                return res_list
            else:
                print(f"错误: 四元数转欧拉角失败，底层错误码: {ret}")
                return []
        except Exception as e:
            print(f"异常: 四元数转欧拉角异常: {e}")
            return []

    def rpy_to_quat(self, rpy: list) -> list:
        """
        欧拉角 转 四元数 (自带极简打印版)
        :param rpy: 待转换的欧拉角列表，包含 3 个浮点数 [RX, RY, RZ]
        :return: 转换后的四元数列表 [w, x, y, z]，失败返回空列表 []
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与空返回值 []
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return []

        try:
            # 1. 初始化欧拉角输入参数的 VectorDouble 容器并严格截取前 3 位
            rpy_vector = nrc.VectorDouble()
            for v in rpy[:3]:
                rpy_vector.push_back(float(v))
                
            # 2. 初始化四元数输出结果的 VectorDouble 容器并预分配 4 位空间
            quat_res = nrc.VectorDouble()
            for _ in range(4):
                quat_res.push_back(0.0)

            # 3. 调用底层核心姿态逆向转换接口
            ret = nrc.get_rpy2quat(self.socket_fd, rpy_vector, quat_res)

            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                res_list = [round(num, 4) for num in list(quat_res)]
                print(f"成功: 欧拉角 转 四元数 成功 -> {res_list}")
                return res_list
            else:
                print(f"错误: 欧拉角转四元数失败，底层错误码: {ret}")
                return []
        except Exception as e:
            print(f"异常: 欧拉角转四元数异常: {e}")
            return []

    def rpy_to_matrix(self, rx: float, ry: float, rz: float) -> list:
        """
        欧拉角 转 旋转矩阵 (行主序 3x3)
        :param rx: 绕 X 轴旋转角度 (弧度 rad)
        :param ry: 绕 Y 轴旋转角度 (弧度 rad)
        :param rz: 绕 Z 轴旋转角度 (弧度 rad)
        :return: 包含 9 个矩阵分量的列表 [r00, r01, r02, r10, ...], 失败返回空列表 []
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与空返回值 []
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return []

        try:
            # 1. 使用长度初始化分配输入容器，对齐底层 C++ 显式内存分配
            rpy_vec = nrc.VectorDouble(3)
            rpy_vec[0] = float(rx)
            rpy_vec[1] = float(ry)
            rpy_vec[2] = float(rz)

            # 2. 初始化旋转矩阵输出结果的 VectorDouble 容器并预分配 9 个空间 (3x3 矩阵)
            r_vec = nrc.VectorDouble(9)

            # 3. 调用底层核心姿态逆向转换接口
            ret = nrc.get_rpy2r(self.socket_fd, rpy_vec, r_vec)

            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                # 4. 转换成清爽的 Python 列表并保留 4 位小数
                matrix_list = [round(num, 4) for num in list(r_vec)]
                print(f"成功: 欧拉角 转 旋转矩阵 成功 -> {matrix_list}")
                return matrix_list
            else:
                print(f"错误: 欧拉角转旋转矩阵失败，底层错误码: {ret}")
                return []
        except Exception as e:
            print(f"异常: 欧拉角转旋转矩阵异常: {e}")
            return []

    def tr_to_r(self, tr_matrix: list) -> list:
        """
        位姿矩阵 转 旋转矩阵 (4x4 齐次矩阵提取 3x3 姿态)
        :param tr_matrix: 包含 16 个元素的位姿矩阵列表 (4x4 行主序)
        :return: 包含 9 个元素的旋转矩阵列表 (3x3 行主序)，失败返回空列表 []
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与空返回值 []
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return []

        try:
            # 1. 初始化位姿矩阵输入参数的 VectorDouble 容器并严格截取前 16 位
            tr_vector = nrc.VectorDouble()
            for v in tr_matrix[:16]:
                tr_vector.push_back(float(v))
                
            # 2. 初始化旋转矩阵输出结果的 VectorDouble 容器并预分配 9 个空间
            r_res = nrc.VectorDouble()
            for _ in range(9):
                r_res.push_back(0.0)

            # 3. 调用底层核心矩阵剥离接口
            ret = nrc.get_tr2r(self.socket_fd, tr_vector, r_res)

            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                res_list = [round(num, 4) for num in list(r_res)]
                print(f"成功: 位姿矩阵 转 旋转矩阵 成功 -> {res_list}")
                return res_list
            else:
                print(f"错误: 位姿矩阵转旋转矩阵失败，底层错误码: {ret}")
                return []
        except Exception as e:
            print(f"异常: 位姿矩阵转旋转矩阵异常: {e}")
            return []

    def tr_to_r(self, tr_matrix: list) -> list:
        """
        位姿矩阵 转 旋转矩阵 (4x4 齐次矩阵提取 3x3 姿态)
        :param tr_matrix: 包含 16 个元素的位姿矩阵列表 (4x4 行主序)
        :return: 包含 9 个元素的旋转矩阵列表 (3x3 行主序)，失败返回空列表 []
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与空返回值 []
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return []

        try:
            # 1. 初始化位姿矩阵输入参数的 VectorDouble 容器并严格截取前 16 位
            tr_vector = nrc.VectorDouble()
            for v in tr_matrix[:16]:
                tr_vector.push_back(float(v))
                
            # 2. 初始化旋转矩阵输出结果的 VectorDouble 容器并预分配 9 个空间
            r_res = nrc.VectorDouble()
            for _ in range(9):
                r_res.push_back(0.0)

            # 3. 调用底层核心矩阵剥离接口
            ret = nrc.get_tr2r(self.socket_fd, tr_vector, r_res)

            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                res_list = [round(num, 4) for num in list(r_res)]
                print(f"成功: 位姿矩阵 转 旋转矩阵 成功 -> {res_list}")
                return res_list
            else:
                print(f"错误: 位姿矩阵转旋转矩阵失败，底层错误码: {ret}")
                return []
        except Exception as e:
            print(f"异常: 位姿矩阵转旋转矩阵异常: {e}")
            return []

    def set_global_position(self, pos_name: str, pos_list: list) -> int:
        """
        设置全局位置变量 (默认/单台机器人)
        :param pos_name: 全局路点名称 (如 "test_point")
        :param pos_list: 7维位置坐标列表 [X, Y, Z, RX, RY, RZ, Ext] 或 关节角度列表
        :return: 底层接口返回值 (0 代表成功，非 0 代表失败错误码，-1 代表断连异常)
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与失败返回值 -1
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 设置全局位置失败，未建立有效网络连接 (socket_fd 无效)。")
            return -1

        try:
            # 将 Python 列表转换为底层所需的 VectorDouble 类型
            pos_info = nrc.VectorDouble()
            for val in pos_list:
                pos_info.push_back(float(val))

            # 调用底层核心接口
            ret = nrc.set_global_position(self.socket_fd, pos_name, pos_info)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: 全局路点变量 [{pos_name}] 设置成功 -> 位置: {pos_list}")
            else:
                print(f"错误: 设置全局路点变量 [{pos_name}] 失败，底层错误码: {ret}")
            return ret
        except Exception as e:
            print(f"异常: 设置全局位置变量发生未知异常: {e}")
            return -1
        
    def get_global_position(self, pos_name: str) -> list:
        """
        获取全局位置变量 (默认/单台机器人)
        :param pos_name: 全局路点名称 (如 "test_point")
        :return: 成功返回 7 维位置坐标列表，失败或断连返回空列表 []
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与失败返回值 []
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 获取全局位置失败，未建立有效网络连接 (socket_fd 无效)。")
            return []

        try:
            # 实例化底层所需的 VectorDouble 接收容器
            pos_info = nrc.VectorDouble()
            
            # 调用底层核心 C API 接口
            ret = nrc.get_global_position(self.socket_fd, pos_name, pos_info)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                res_list = list(pos_info)
                print(f"成功: 全局路点变量 [{pos_name}] 获取成功 -> 位置: {res_list}")
                return res_list
            else:
                print(f"错误: 获取全局路点变量 [{pos_name}] 失败，底层错误码: {ret}")
                return []
        except Exception as e:
            print(f"异常: 获取全局位置变量发生未知异常: {e}")
            return []
        
    def set_servo(self, state: int) -> int:
        """
        设置伺服就绪状态/使能 
        :param state: 1 为上电使能 (Servo ON), 0 为下电去使能 (Servo OFF)
        :return: 底层接口返回值 (0 代表成功，非 0 代表失败错误码，-1 代表断连异常)
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与失败返回值 -1
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return -1

        try:
            # 调用底层核心接口
            ret = nrc.set_servo_state(self.socket_fd, state)
            
            state_name = "上电使能" if state == 1 else "下电"
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: 机械臂伺服 [{state_name}] 执行完毕。")
            else:
                print(f"错误: 机械臂伺服 [{state_name}] 失败，底层错误码: {ret}")
            return ret
        except Exception as e:
            print(f"异常: 伺服控制发生未知异常: {e}")
            return -1
    
    def modbus_set_master_parameter(self, master_id: int, param) -> int:
        """
        配置 Modbus 主站参数 (默认/单台机器人)
        :param master_id: 主站通道编号，取值范围 [0, 8]
        :param param: 实例化的 nrc.ModbusMasterParameter 对象
        :return: 底层接口返回值 (0 代表成功，非 0 代表失败错误码，-1 代表断连异常)
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与失败返回值 -1
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 配置 Modbus 参数失败，未建立有效网络连接 (socket_fd 无效)。")
            return -1

        try:
            # 调用底层核心 C API 接口
            ret = nrc.modbus_set_master_parameter(self.socket_fd, master_id, param)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: Modbus 主站 [ID: {master_id}] 参数配置已成功下发 -> type: {param.type}")
            else:
                print(f"错误: 配置 Modbus 主站参数失败，底层错误码: {ret}")
            return ret
        except Exception as e:
            print(f"异常: 配置 Modbus 主站参数发生未知异常: {e}")
            return -1
    
    def set_queue_motion_status(self, status: bool) -> int:
        """
        设置队列运动模式状态 
        :param status: True 为打开队列运动, False 为关闭队列运动
        :return: 底层接口返回值 (0 代表成功，非 0 代表失败错误码，-1 代表断连异常)
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与失败返回值 -1
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 机械臂未连接 (socket_fd 无效)。")
            return -1

        try:
            # 调用标准底层接口
            ret = nrc.queue_motion_set_status(self.socket_fd, status)
            
            status_name = "打开" if status else "关闭"
            # 【统一日志】工业级标准化前缀输出，扁平化分支逻辑
            if ret == 0:
                print(f"成功: 队列运动模式 [{status_name}] 执行完毕。")
            else:
                print(f"错误: 队列运动模式 [{status_name}] 失败，底层错误码: {ret}")
            return ret
        except Exception as e:
            print(f"异常: 设置队列运动模式状态发生未知异常: {e}")
            return -1
    
    def execute_queue(self, size: int, is_continue: bool = False) -> int:
        """
        将本地队列数据发送到控制器并执行 
        :param size: 要发送的队列大小, 0 代表发送全部指令，有效范围 [0, 31]
        :param is_continue: 是否继续执行未完成的队列，默认为 False
        :return: 底层接口返回值 (0 代表成功，非 0 代表失败错误码，-2 代表断连异常)
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与原代码返回值 -2
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 激活队列执行失败，未建立有效网络连接 (socket_fd 无效)。")
            return -2

        try:
            # 调用底层标准接口
            ret = nrc.queue_motion_send_to_controller(self.socket_fd, size, is_continue)
            
            # 【统一日志】工业级标准化前缀输出，扁平化逻辑分支
            if ret == 0:
                target_desc = "全部" if size == 0 else f"前 {size} 个"
                print(f"成功: 已将 {target_desc} 队列数据发送至控制器并开始执行。")
            else:
                print(f"错误: 队列下发失败，底层错误码: {ret}")
            return ret
        except Exception as e:
            print(f"异常: 激活队列执行发生未知异常: {e}")
            return -1
    
    def queue_moveJ(self, pos_list: list, velocity: int = 30, acc: int = 20, dec: int = 20, coord: int = 0) -> int:
        """
        向本地运动队列尾部插入一条 MoveJ 指令
        :param pos_list: 目标位置列表 (关节系为各轴度数，直角系为 X/Y/Z/RX/RY/RZ)
        :param coord: 坐标系类型 (0: 关节坐标系, 1: 直角坐标系)，默认 0
        :return: 底层接口返回值 (0 代表成功，非 0 代表失败错误码，-2 代表断连异常)
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与原代码返回值 -2
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 压入队列 MoveJ 指令失败，未建立有效网络连接 (socket_fd 无效)。")
            return -2

        try:
            # 1. 将 Python 列表转换为底层所需的 VectorDouble 类型
            pos = nrc.VectorDouble(len(pos_list))
            for i, val in enumerate(pos_list):
                pos[i] = float(val)

            # 2. 实例化并配置底层的运动命令结构体
            move_cmd = nrc.MoveCmd()
            move_cmd.coord = coord
            move_cmd.targetPosType = nrc.PosType_data  # 固定为数据点位模式
            move_cmd.targetPosValue = pos
            move_cmd.velocity = velocity
            move_cmd.acc = acc
            move_cmd.dec = dec
            move_cmd.pl = 0                            # 队列平滑过渡等级 (通常由队列机制自动融合)

            # 3. 调用底层接口压入本地队列尾部
            ret = nrc.queue_motion_push_back_moveJ(self.socket_fd, move_cmd)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: MoveJ 轨迹点已成功压入本地运动队列尾部 -> 目标点: {pos_list}")
            else:
                print(f"错误: 压入队列 MoveJ 指令失败，底层错误码: {ret}")
            return ret
        except Exception as e:
            print(f"异常: 压入队列 MoveJ 发生未知异常: {e}")
            return -1
    
    def queue_moveL(self, pos_list: list, velocity: int = 10, acc: int = 20, dec: int = 20, coord: int = 1) -> int:
        """
        向本地运动队列尾部插入一条 MoveL 直线指令
        :param pos_list: 目标直角坐标列表 [X, Y, Z, RX, RY, RZ]
        :param coord: 坐标系类型 (直线运动通常默认为 1: 基座直角坐标系)
        :return: 底层接口返回值 (0 代表成功，非 0 代表失败错误码，-2 代表断连异常)
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与原代码返回值 -2
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 压入队列 MoveL 指令失败，未建立有效网络连接 (socket_fd 无效)。")
            return -2

        try:
            # 1. 将 Python 列表转换为底层所需的 VectorDouble 类型
            pos = nrc.VectorDouble(len(pos_list))
            for i, val in enumerate(pos_list):
                pos[i] = float(val)

            # 2. 实例化并配置底层的运动命令结构体
            move_cmd = nrc.MoveCmd()
            move_cmd.coord = coord
            move_cmd.targetPosType = nrc.PosType_data  # 固定为数据点位模式
            move_cmd.targetPosValue = pos
            move_cmd.velocity = velocity
            move_cmd.acc = acc
            move_cmd.dec = dec
            move_cmd.pl = 0                            # 队列平滑过渡等级 (通常由队列机制自动融合)

            # 3. 调用底层 MoveL 接口压入本地队列尾部
            ret = nrc.queue_motion_push_back_moveL(self.socket_fd, move_cmd)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: MoveL 直线轨迹点已成功压入本地运动队列尾部 -> 目标点: {pos_list}")
            else:
                print(f"错误: 压入队列 MoveL 指令失败，底层错误码: {ret}")
            return ret
        except Exception as e:
            print(f"异常: 压入队列 MoveL 发生未知异常: {e}")
            return -1
        
    def queue_moveC(self, pos_list: list, velocity: int = 10, acc: int = 20, dec: int = 20, coord: int = 1) -> int:
        """
        向本地运动队列尾部插入一条 MoveC 三点圆弧指令
        :param pos_list: 包含中间点和终点的 12 维直角坐标列表 [中间点 X/Y/Z/RX/RY/RZ, 终点 X/Y/Z/RX/RY/RZ]
        :param coord: 坐标系类型 (圆弧运动通常默认为 1: 基座直角坐标系)
        :return: 底层接口返回值 (0 代表成功，非 0 代表失败错误码，-2 代表断连异常)
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与原代码返回值 -2
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 压入队列 MoveC 指令失败，未建立有效网络连接 (socket_fd 无效)。")
            return -2

        try:
            # 1. 将 12 维 Python 列表转换为底层所需的 VectorDouble 类型
            pos = nrc.VectorDouble(len(pos_list))
            for i, val in enumerate(pos_list):
                pos[i] = float(val)

            # 2. 实例化并配置底层的运动命令结构体
            move_cmd = nrc.MoveCmd()
            move_cmd.coord = coord
            move_cmd.targetPosType = nrc.PosType_data  # 固定为数据点位模式
            move_cmd.targetPosValue = pos
            move_cmd.velocity = velocity
            move_cmd.acc = acc
            move_cmd.dec = dec
            move_cmd.pl = 0                            # 队列平滑过渡等级 (通常由队列机制自动融合)

            # 3. 调用底层 MoveC 接口压入本地队列尾部
            ret = nrc.queue_motion_push_back_moveC(self.socket_fd, move_cmd)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: MoveC 圆弧轨迹点已成功压入本地运动队列尾部 -> 包含 12 维中间点与终点数据。")
            else:
                print(f"错误: 压入队列 MoveC 指令失败，底层错误码: {ret}")
            return ret
        except Exception as e:
            print(f"异常: 压入队列 MoveC 发生未知异常: {e}")
            return -1
        
    def queue_moveS(self, pos_list: list, velocity: int = 10, acc: int = 20, dec: int = 20, coord: int = 1) -> int:
        """
        向本地运动队列尾部插入一条 MoveS 样条曲线指令
        :param pos_list: 目标直角坐标列表 [X, Y, Z, RX, RY, RZ]
        :param coord: 坐标系类型 (曲线运动通常默认为 1: 基座直角坐标系)
        :return: 底层接口返回值 (0 代表成功，非 0 代表失败错误码，-2 代表断连异常)
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与原代码返回值 -2
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 压入队列 MoveS 指令失败，未建立有效网络连接 (socket_fd 无效)。")
            return -2

        try:
            # 1. 将 Python 列表转换为底层所需的 VectorDouble 类型
            pos = nrc.VectorDouble(len(pos_list))
            for i, val in enumerate(pos_list):
                pos[i] = float(val)

            # 2. 实例化并配置底层的运动命令结构体
            move_cmd = nrc.MoveCmd()
            move_cmd.coord = coord
            move_cmd.targetPosType = nrc.PosType_data  # 固定为数据点位模式
            move_cmd.targetPosValue = pos
            move_cmd.velocity = velocity
            move_cmd.acc = acc
            move_cmd.dec = dec
            move_cmd.pl = 0                            # 队列平滑过渡等级 (通常由队列机制自动融合)

            # 3. 调用底层 MoveS 接口压入本地队列尾部
            ret = nrc.queue_motion_push_back_moveS(self.socket_fd, move_cmd)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: MoveS 样条曲线路点已成功压入本地运动队列尾部 -> 目标点: {pos_list}")
            else:
                print(f"错误: 压入队列 MoveS 指令失败，底层错误码: {ret}")
            return ret
        except Exception as e:
            print(f"异常: 压入队列 MoveS 发生未知异常: {e}")
            return -1

    def open_servo_joint(self, max_v: float, max_a: float, max_j: float) -> int:
        """
        打开标准关节跟踪模式 (精简中文输出版)
        :param max_v: 所有关节统一的最大速度约束 (°/s)
        :param max_a: 所有关节统一的最大加速度约束 (°/s²)
        :param max_j: 所有关节统一的最大加加速度约束 (°/s³)
        :return: 底层接口返回值 (0 代表成功，非 0 代表失败错误码，-2 代表断连异常)
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与原代码返回值 -2
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 打开关节跟踪模式失败，未建立有效网络连接 (socket_fd 无效)。")
            return -2

        try:
            # 1. 实例化 C++ 向量容器，用以承载多轴独立的动力学约束
            vmax_vec = nrc.VectorDouble()
            amax_vec = nrc.VectorDouble()
            jmax_vec = nrc.VectorDouble()

            # 2. 根据机械臂自由度 (dof) 动态填充各个关节的限制边界
            for _ in range(self.dof):
                vmax_vec.push_back(float(max_v))
                amax_vec.push_back(float(max_a))
                jmax_vec.push_back(float(max_j))

            # 3. 调用底层核心控制原语，开启 ServoJ 通道
            ret = nrc.open_servoJ(self.socket_fd, vmax_vec, amax_vec, jmax_vec)
            
            # 【统一日志】工业级标准化前缀输出，扁平化分支
            if ret == 0:
                print("成功: 标准关节跟踪模式 (ServoJ) 已成功打开，系统进入高频流式监听状态。")
            else:
                print(f"错误: 打开标准关节跟踪模式失败，底层错误码: {ret}")
            return ret
        except Exception as e:
            print(f"异常: 打开标准关节跟踪模式发生未知异常: {e}")
            return -1

    def open_servo_joint(self, max_v: float, max_a: float, max_j: float) -> int:
        """
        在 7000 端口打开标准关节跟踪模式 
        """
        if not self.robotarm7000 or self.robotarm7000 <= 0:
            print("错误: 打开关节跟踪模式失败，7000 端口未建立有效连接。")
            return -2
        try:
            # 动态填充底层所需的 VectorDouble 约束向量
            vmax_vec = nrc.VectorDouble()
            amax_vec = nrc.VectorDouble()
            jmax_vec = nrc.VectorDouble()

            for _ in range(self.dof):
                vmax_vec.push_back(float(max_v))
                amax_vec.push_back(float(max_a))
                jmax_vec.push_back(float(max_j))

            # 严格限定传入 7000 端口句柄
            ret = nrc.open_servoJ(self.robotarm7000, vmax_vec, amax_vec, jmax_vec)
            if ret == 0:
                print("成功: 7000 端口标准关节跟踪模式 (ServoJ) 已打开。")
            else:
                print(f"错误: 7000 端口打开关节跟踪模式失败。错误码: {ret}")
            return ret
        except Exception as e:
            print(f"异常: 打开标准关节跟踪模式发生异常: {e}")
            return -1

    def close_servo_joint(self) -> int:
        """
        在 7000 端口关闭标准关节跟踪模式
        :return: 底层接口返回值 (0 代表成功，非 0 代表失败错误码，-2 代表断连异常)
        """
        # 【统一拦截】严格对齐特定高频实时通道 (robotarm7000) 拦截流标准与原代码返回值 -2
        if not self.robotarm7000 or self.robotarm7000 <= 0:
            print("错误: 关闭关节跟踪模式失败，7000 端口未建立有效连接 (robotarm7000 无效)。")
            return -2

        try:
            # 调用底层核心原语，显式传入 7000 端口句柄，注销 ServoJ 监听
            ret = nrc.close_servoJ(self.robotarm7000)
            
            # 【统一日志】工业级标准化前缀输出，扁平化分支
            if ret == 0:
                print("成功: 7000 端口标准关节跟踪模式已安全关闭，系统已恢复为常规轨迹就绪态。")
            else:
                print(f"错误: 关闭标准关节跟踪模式失败，底层错误码: {ret}")
            return ret
        except Exception as e:
            print(f"异常: 关闭标准关节跟踪模式发生未知异常: {e}")
            return -1

    def set_servo_joint_position(self, joint_angles: list) -> int:
        """
        在 7000 端口发送实时跟踪关节位置 
        :param joint_angles: 目标关节角度列表 (单位: °)
        :return: 底层接口返回值 (0代表成功, 非0代表失败)
        """
        if not self.robotarm7000 or self.robotarm7000 <= 0:
            print("错误: 发送实时关节位置失败，7000 端口未建立有效连接。")
            return -2
        try:
            # 1. 转换数据类型为底层所需的 VectorDouble
            q_vec = nrc.VectorDouble()
            for angle in joint_angles:
                q_vec.push_back(float(angle))
            
            # 2. 严谨处理特殊轴数补齐：如果是6轴机械臂且长度不足7，按照文档规范补0
            if self.dof == 6 and len(joint_angles) == 6:
                q_vec.push_back(0.0)

            # 3. 核心传参：严格限定传入 7000 端口句柄 self.robotarm7000
            ret = nrc.set_servoJ_pos(self.robotarm7000, q_vec)
            
            if ret != 0:
                print(f"错误: 发送实时关节位置失败。错误码: {ret}")
            return ret
        except Exception as e:
            print(f"异常: 发送实时关节位置发生异常: {e}")
            return -1       

    def set_modbus_master_parameter(self, master_id: int, param) -> int:
        """
        配置 Modbus 主站参数 (包含 RTU 串口/TCP 配置)
        :param master_id: 主站 ID，取值范围 [0, 8]
        :param param: 实例化的 nrc.ModbusMasterParameter 对象
        :return: 底层接口返回值 (0 代表成功，非 0 代表失败错误码，-1 代表断连异常)
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与失败返回值 -1
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 配置 Modbus 参数失败，未建立有效网络连接 (socket_fd 无效)。")
            return -1

        try:
            # 调用底层核心接口
            ret = nrc.modbus_set_master_parameter(self.socket_fd, master_id, param)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: Modbus 主站 [ID: {master_id}] 参数配置已成功下发。")
            else:
                print(f"错误: 配置 Modbus 主站参数失败，底层错误码: {ret}")
            return ret
        except Exception as e:
            print(f"异常: 配置 Modbus 主站参数发生未知异常: {e}")
            return -1
        
    def open_modbus_master(self, master_id: int) -> int:
        """
        打开指定的 Modbus 主站
        :param master_id: 主站 ID，取值范围 [0, 8]
        :return: 底层接口返回值 (0 代表成功，非 0 代表失败错误码，-1 代表断连异常)
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与失败返回值 -1
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 打开 Modbus 主站失败，未建立有效网络连接 (socket_fd 无效)。")
            return -1

        try:
            # 调用底层核心接口
            ret = nrc.modbus_open_master(self.socket_fd, master_id)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: Modbus 主站 [ID: {master_id}] 已成功打开。")
            else:
                print(f"错误: 打开 Modbus 主站失败，底层错误码: {ret}")
            return ret
        except Exception as e:
            print(f"异常: 打开 Modbus 主站发生未知异常: {e}")
            return -1

    def read_modbus_registers(self, master_id: int, address: int, quantity: int) -> list:
        """
        批量读取多个 Modbus 保持寄存器
        :param master_id: 主站 ID，取值范围 [0, 8]
        :param address: 读取的目标寄存器起始地址
        :param quantity: 需要连续读取的寄存器数量
        :return: 成功返回读取到的整型数据列表，失败或断连返回空列表 []
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与失败返回值 []
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 批量读取 Modbus 寄存器失败，未建立有效网络连接 (socket_fd 无效)。")
            return []

        try:
            # 实例化底层所需的 VectorInt 接收容器，并根据读取数量预分配缓冲空间
            read_back = nrc.VectorInt()
            for _ in range(quantity):
                read_back.push_back(0)

            # 调用底层核心接口
            ret = nrc.modbus_read_holding_registers(self.socket_fd, master_id, address, quantity, read_back)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                res_list = list(read_back)
                print(f"成功: Modbus 主站 [ID: {master_id}] 批量读取寄存器成功 -> 起始地址: {address}, 数量: {quantity}, 数据: {res_list}")
                return res_list
            else:
                print(f"错误: 批量读取 Modbus 寄存器失败，起始地址: {address}，底层错误码: {ret}")
                return []
        except Exception as e:
            print(f"异常: 批量读取 Modbus 寄存器发生未知异常: {e}")
            return []
        
    def write_modbus_registers(self, master_id: int, address: int, data_list: list) -> int:
        """
        批量写入多个 Modbus 保持寄存器
        :param master_id: 主站 ID，取值范围 [0, 8]
        :param address: 写入的目标寄存器起始地址
        :param data_list: 待写入的 16 位整型数据列表
        :return: 底层接口返回值 (0 代表成功，非 0 代表失败错误码，-1 代表断连异常)
        """
        # 【统一拦截】严格对齐常规指令通道 (socket_fd) 拦截流标准与失败返回值 -1
        if not self.socket_fd or self.socket_fd <= 0:
            print("错误: 批量写入 Modbus 寄存器失败，未建立有效网络连接 (socket_fd 无效)。")
            return -1

        try:
            # 转换数据类型为底层所需的 VectorInt 类型
            arm_data = nrc.VectorInt()
            for val in data_list:
                arm_data.push_back(int(val))

            # 调用底层核心接口
            ret = nrc.modbus_write_multiple_holding_registers(self.socket_fd, master_id, address, arm_data)
            
            # 【统一日志】工业级标准化前缀输出
            if ret == 0:
                print(f"成功: Modbus 主站 [ID: {master_id}] 批量写入寄存器成功 -> 起始地址: {address}, 数据: {data_list}")
            else:
                print(f"错误: 批量写入 Modbus 寄存器失败，起始地址: {address}，底层错误码: {ret}")
            return ret
        except Exception as e:
            print(f"异常: 批量写入 Modbus 寄存器发生未知异常: {e}")
            return -1
# ===================== 测试主程序 =====================
if __name__ == '__main__':

    # 1 地址通信
    arm_test = RobotArmTest(ip="192.0.2.13", dof=6)
    

    # 独立测试版本号，无需通信
    # arm_test.get_library_version()
    # print("-" * 30)
    
    # 测试关节角度
    #arm_test = RobotArmTest(ip="192.0.2.13", dof=6)
    
    # 2 调用测试（想测哪个，就把哪行的注释去掉）
    if arm_test._connect_robot() == 0:

        # 测试上电
        # arm_test.power_on()
        
        # 测试下电
        # arm_test.power_off()
        
        # 测试清除错误
        # arm_test.clear_error()
        
        # 测试设置运行速度 (例如设置为 30)
        # arm_test.set_speed(30)
        
        # 测试获取运行速度
        # arm_test.get_speed()
        
        # 测试获取指定关机的关节参数（例如获取 1 轴）
        # arm_test.get_joint_param(1)

        # 测试获取当前工具手编号 
        # arm_test.get_tool_hand_number()

        # 测试获取关节温度
        # arm_test.get_joint_temperature()

        # 测试获取DH参数
        # arm_test.get_robot_dh_param()

        # 测试获取当前角度直角坐标
        # arm_test.get_joint_position()

        # 测试获取作业文件运行状态
        # arm_test.get_robot_running_state()

        # 测试下载控制器日志，比如下载50条
        # arm_test.download_logs(count=50)
        
   # ====================== 测试新建、添加、插入、运行作业move指令 ======================
        # 建立新作业文件
        # test_new_job_name = "TEST2" 
        # arm_test.create_job(job_name=test_new_job_name)

        # 打开作业文件
        # target_open_name = "TEST2" 
        # arm_test.open_job(job_name=target_open_name)

        # 测试在作业文件中插入 MoveJ 运动指令，在第 1 行插入一个指令
        # my_target_angles = [10.0, 10.0, 0.0, 0.0, 0.0, 0.0]
        # arm_test.insert_job_moveJ(line=1, target_angles=my_target_angles, velocity=10) 

        # 测试在作业文件中插入 MoveL 直线运动指令，[X, Y, Z, A, B, C]，单位通常是 mm 和 rad(弧度)
        # my_coords = [320.5, -45.0, 0.0，0, 3.14, 0.0, 0.0]
        # arm_test.insert_job_moveL(line=1, target_coords=my_coords, velocity=20)

        # 测试在作业文件中插入 MoveC 圆弧运动指令，作为圆弧的途经点或终点
        # arc_target_coords = [350.0, 0.0, 200.0, 3.14, 0.0, 0.0]
        # arm_test.insert_job_moveC(line=2, target_coords=arc_target_coords, velocity=20)

        # 获取并打印所有的作业文件名
        # arm_test.get_all_jobfile_names()

        # 测试启动运行作业文件
        # target_run_name = "TEST2"
        # arm_test.run_job(job_name=target_run_name)
    # ========================================================================

        # 关节空间运动到目标位姿
        # safe_target = [20.0, 10.0, 0.0, 0.0, 0.0, 0.0]
        # arm_test.move_joint(target_angles=safe_target)

        # 笛卡尔空间直线运动到目标位姿
        # safe_cartesian_target = [220.0, -0.065, 143.139, 3.141, 0.0, 0.0]
        # arm_test.move_linear(target_coords=safe_cartesian_target)

        # 测试设置工具手参数 
        # arm_test.set_tool_hand_parameters(2, [0.0, 0.0, 50.0, 0.0, 0.0, 0.0])

        # 测试设置用户坐标
        # my_user_coord = [300.0, 50.0, 50.0, 0.0, 0.0, 0.0]
        # arm_test.set_user_coordinate_parameters(coord_num=22, origin_data=my_user_coord)
        
        # 测试设置用户坐标编号 (例如激活 1 号用户坐标系)
        # arm_test.set_user_coordinate_number(23)

        # 测试获取当前工作坐标系
        # arm_test.get_current_coordinate_system()

        # 测试机器人的全局路点设置
        # arm_pos_name = "test_point"
        # arm_target_pos = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] # 7维目标位置数据
        # arm_ret = arm_test.set_global_position(pos_name=arm_pos_name, pos_list=arm_target_pos)

        # 测试查询全局 GP 点位
        # 1. 准备需要获取的全局变量名称
        # arm_pos_name = "test_point"
        # 2. 调用新封装的接口获取全局路点数据并接收返回的列表
        # current_pos = arm_test.get_global_position(pos_name=arm_pos_name)
        
        # 测试新增 ModbusTCP 主站
        # 1. 实例化底层 Modbus 核心参数结构体
        # test_param = nrc.ModbusMasterParameter()
        
        # 2. 调用新封装的接口下发配置 (测试端保持极简，无多余延时与判断)
        # arm_test.modbus_set_master_parameter(master_id=1, param=test_param)

        # 测试切换示教运动坐标系
        # arm_test.set_current_coordinate_system(0)
        
        # 测试启动点动连续运动 （速度控制每次转的角度）
        # for _ in range(75):
            # arm_test.start_robot_jogging(axis=4, direction=0)
            # time.sleep(0.04)

        # 测试指定当前关节的位置为零位
        # arm_test.set_axis_calibration_zero(axis=2)

        # 测试设置机器人模式 (例如切换为 2:运行模式)
        # arm_test.set_robot_operating_mode(1)

        # 测试设置数字 IO 输出 (例如让 1 hon 端口输出高电平 ON)
        # arm_test.set_digital_io_output(port=1, value=1)

        # 测试获取所有数字 IO 输出状态 (默认获取 64 路)
        # arm_test.get_all_digital_io_outputs(total_ports=64)
        
        # 测试获取所有数字 IO 输入状态 (默认获取 64 路)
        # arm_test.get_all_digital_io_inputs(total_ports=64)

        # 测试切换当前工具手编号 (切换到刚才设置了参数的 1 号工具)
        # arm_test.set_tool_hand_number(2)

        # 测试错误警告回调
        # arm_test.reg_error_callback()

        #防止中断
        """
        if arm_test.reg_error_callback():
            print("\n" + "="*50)
            print("【进入监控状态】现在请去按下机械臂的物理急停按钮！")
            print("提示：主线程已阻塞，测试完毕后请在控制台按 Ctrl + C 结束程序。")
            print("="*50 + "\n")
            
            # 【核心处理：阻止退出】
            try:
                while True:
                    time.sleep(1)  # 让主线程一直活着，每秒休眠，不吃CPU
            except KeyboardInterrupt:
                print("\n收到退出指令，正在关闭安全监控...")
        """
        # 测试新增 ModbusTCP 主站
        # arm_test.set_modbus_tcp_master(master_id=1, ip="192.0.2.200", port=502)
        
        # 正解计算：关节角度 转换为 直角坐标
        # my_angles = [10.5, -20.3, 45.1, 12.8, 35.6, -18.4] 
        # arm_test.transform_coordinate(origin_coord=0, origin_pos=my_angles, target_coord=1)

        #  逆解计算：直角坐标 转换为 关节角度
        # my_xyz = [240.3692, 90.9017, 233.226, -2.9959, -0.2274, -0.6010]
        # arm_test.transform_coordinate(origin_coord=1, origin_pos=my_xyz, target_coord=0)

        #  欧拉角 转 四元数测试
        # my_rpy = [0.0, 0.0, 1.5708]  
        # my_quat = arm_test.rpy_to_quat(my_rpy)

        # 欧拉角 转 旋转矩阵测试 (最新封装)
        # my_matrix = arm_test.rpy_to_matrix(rx=3.1416, ry=0.0, rz=1.5708)

        # 四元数 转 欧拉角测试
        # 位姿矩阵 转 旋转矩阵 
        
        #custom_r = [
        #1.0, 0.0, 0.0, 0.0,
        #0.0, 1.0, 0.0, 0.0,
        #0.0, 0.0, 1.0, 0.0,
        #0.0, 0.0, 0.0, 1.0
        #]
        #arm_test.r_to_tr(custom_r)

        # 旋转矩阵 转 位姿矩阵 
        #custom_tr = [
        #1.0, 0.0, 0.0, 0.0,
        #.0, 1.0, 0.0, 0.0,
        #0.0, 0.0, 1.0, 0.0,
        #0.0, 0.0, 0.0, 1.0
        #]
        # arm_test.tr_to_r(custom_tr)
        
        # 伺服上电使能测试
        # arm_test.set_servo(state=1)

        # 独立执行：测试下发指令（此处不灌入点位，直接下发，验证错误拦截），size=0 代表发送全部空指令，可以观察控制器的反馈
        # arm_test.execute_queue(size=0, is_continue=False)

        # 独立执行：测试向队列压入一个 6 轴关节角度目标点
        # 此时仅做数据压入测试，机器人不会产生物理位移
        # test_pos = [10.0, -20.0, 30.0, 0.0, 45.0, 0.0]
        # arm_test.queue_moveJ(pos_list=test_pos, velocity=20)

        # 独立执行：测试向队列压入一个 6 维直角坐标目标点
        # 此时仅做数据压入测试，机器人不会产生物理位移
        # test_cartesian_pos = [240.0, 90.0, 230.0, -3.14, 0.0, 0.0]
        # arm_test.queue_moveL(pos_list=test_cartesian_pos, velocity=10)

        # 独立执行：测试向队列压入一个 12 维的圆弧目标点数据
        # 前6位代表圆弧中间点坐标，后6位代表圆弧终点坐标
        # test_arc_pos = [
            # 240.0, 90.0, 230.0, -3.14, 0.0, 0.0,  
            # 250.0, 100.0, 230.0, -3.14, 0.0, 0.0   ]
        # arm_test.queue_moveC(pos_list=test_arc_pos, velocity=10)

        #  独立执行：测试向队列压入一个 6 维的样条曲线轨迹点
        # test_spline_pos = [240.0, 90.0, 230.0, -3.14, 0.0, 0.0]
        # arm_test.queue_moveS(pos_list=test_spline_pos, velocity=10)

        # 打开队列运动模式测试
        # arm_test.set_queue_motion_status(status=True)
        # 关闭队列运动模式测试
        # arm_test.set_queue_motion_status(status=False)

   # ====================== 队列运动模式测试 ======================
   
        # 1. 设置全局运动运行速度（安全低速）
        # nrc.set_speed(arm_test.socket_fd, 20)
        # time.sleep(1.0)

        # 3. 步骤一：打开队列运动模式
        # 此时控制器开始建立 FIFO 缓存，机械臂保持静止
        # arm_test.set_queue_motion_status(status=True)
        # time.sleep(2.0)

        # 4. 步骤二：向本地队列不间断地“灌入”连续点位数据
        # 这里的点位以 6 轴机械臂为例（如果是 7 轴请自行补齐一位），控制 A1 轴进行来回摆动
        # point_start = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]   # 起点（初始回零位置）
        # point_left  = [30.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # 途经点A（A1轴转动30度）
        # point_right = [-30.0, 0.0, 0.0, 0.0, 0.0, 0.0] # 途经点B（A1轴转动-30度）
        # point_movel1=[197.0,-115.0, 140.0, -3.14, 0.0, 0]
        
        # 依次压入队列尾部，此时仅做数据写入，机械臂依然保持静止
        # arm_test.queue_moveJ(pos_list=point_start)
        # arm_test.queue_moveJ(pos_list=point_left)
        # arm_test.queue_moveJ(pos_list=point_right)
        # arm_test.queue_moveL(pos_list=point_movel1, velocity=20)
        # arm_test.queue_moveJ(pos_list=point_start) # 最终回到起点

        # 5. 步骤三：批量发送数据并激活执行
        # size=0 代表将当前写入缓冲区的 4 个点位指令全部一次性发送
        # arm_test.execute_queue(size=0, is_continue=False)

        # 6. 步骤四：物理运动保持延时
        # 队列下发后，Python 脚本会继续向下执行。为了防止脚本立刻关闭连接，
        # 必须主观挂起线程，预留充足的时间给机器人硬件跑完这段连续轨迹。
        # print("提示: 机械臂正在执行连续队列运动")
        # time.sleep(40.0)

        # 7. 步骤五：完成运动后清理并关闭队列模式
        # 恢复常规控制模式，确保安全
        # arm_test.set_queue_motion_status(status=False)

    # ========================================================================

        # 在 7000 端口上打开 ServoJ 跟踪模式
        # 设定安全硬约束：速度 30°/s，加速度 60°/s²，加加速度 120°/s³
        # arm_test.open_servo_joint(max_v=30.0, max_a=60.0, max_j=120.0)

        # 在 7000 端口安全关闭跟踪模式，退出实时控制
        # arm_test.close_servo_joint()

        # 7000端口跟踪角度测试：设置常规通道速度倍率
        # nrc.set_speed(arm_test.robotarm6001, 10)
        # time.sleep(0.1)

   # ====================== 7000端口跟踪模式测试 ======================

        # 步骤一：在 7000 端口打开跟踪模式
        # 官方的约束很大（300°/s），代表不限制轴速，完全听从点位的移动增量
        #arm_test.open_servo_joint(max_v=300.0, max_a=3000.0, max_j=50000.0)
        #time.sleep(0.2)

        # 步骤二：模拟官方的 while 递增发点逻辑，初始化
        # q = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        
        # print("提示: 正在高频发送实时点位 (1轴 0° -> 60°)...")
        
        # try:
            # while q[0] < 60.0:
            #    q[0] += 0.1  # 每次递增 1 度
                
                # 核心发点（函数内部已封装：自动用 7000 端口，且自动把 6 轴补齐为 7 轴）
                # arm_test.set_servo_joint_position(q)
                
                # time.sleep(0.01)  # 维持官方的 10ms (100Hz) 发送频率
                
        # except Exception as e:
            #print(f"警告: 发点循环中途发生异常: {e}")

        # 保持 5 秒（对齐官方示例）
        # time.sleep(5.0)

        # 6. 步骤三：安全关闭关节跟踪模式（严格锁定 7000 端口）
        # arm_test.close_servo_joint()
        # print("=== 跟踪测试结束 ===")

# ====================== modbus通信接口测试 ======================

        # =================================================================
        # 工具手 Modbus 操控标准四步时序测试
        # =================================================================
        
        # 【步骤 1】配置工具手的物理通信参数 (RTU 模式、串口 2、波特率 115200)
        arm_param = nrc.ModbusMasterParameter()
        arm_param.type = "RTU"
        arm_param.startAddress = True
        arm_param.RTU.slaveId = 2       # 工具手出厂默认站号 (根据实际说明书修改)
        arm_param.RTU.port = 2          # 纳博特控制器物理串口 2
        arm_param.RTU.baudrate = 115200  
        arm_param.RTU.checkBit = "None" 
        arm_param.RTU.dataBit = 8       
        arm_param.RTU.stopBit = 1       

        arm_master_id = 0

        # 下发参数配置到内存
        ret_config = nrc.modbus_set_master_parameter(arm_test.socket_fd, arm_master_id, arm_param)
        
        if ret_config == 0:
            
            # 【步骤 2】通电并打开 Modbus 主站通道
            ret_open = arm_test.open_modbus_master(master_id=arm_master_id)
            
            if ret_open == 0:
                time.sleep(1) # 延时 1 秒，等待工具手协议栈握手稳定
                
                # 【步骤 3】向 1135 地址写入控制指令 (例如: 驱使工具手闭合/张开)
                arm_write_address = 1135
                arm_control_data = [0, 0, 40000, 40000,0] # 动作目标参数
                ret_write = arm_test.write_modbus_registers(master_id=arm_master_id, address=arm_write_address, data_list=arm_control_data)
                
                if ret_write == 0:
                    time.sleep(1) # 延时 1 秒，留出工具手物理动作执行时间
                    
                    # 【步骤 4】从 1155 地址读取寄存器，验证工具手是否抓取成功或获取当前位置
                    arm_read_address = 1155
                    arm_quantity = 5
                    arm_test.read_modbus_registers(master_id=arm_master_id, address=arm_read_address, quantity=arm_quantity)

# ===============================================================
        
        # 延迟
        # time.sleep(5.0)

        # 测试断开连接
        # arm_test.disconnect()
        