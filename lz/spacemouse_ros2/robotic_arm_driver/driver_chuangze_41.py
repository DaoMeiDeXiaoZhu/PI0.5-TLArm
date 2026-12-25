import traceback
import time
import threading
import math
from typing import Any, List, Optional, Sequence

import sys
import os

import numpy as np

try:
    from scipy.spatial.transform import Rotation as _ScipyRotation
except ImportError:
    _ScipyRotation = None

# robotic_arm_driver 布局：本目录含 TCB710_SDK/（与 driver 同级），便于随 spacemouse_ros2 仓库分发
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)  # spacemouse_ros2 仓库根
tcb710_sdk_path = os.path.join(current_dir, 'TCB710_SDK')
if os.path.isdir(tcb710_sdk_path) and current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from control_msgs.action import FollowJointTrajectory
from std_msgs.msg import UInt16
from rcl_interfaces.srv import SetParameters
from rcl_interfaces.msg import SetParametersResult, ParameterType
from TCB710_SDK import nrc_interface


# ---------------------------------------------------------------------------
# FK：与 imitation_learning.../tl_delta_action_to_joints_ik_spacemouse.py 一致
# RobotKinematics + tcb710_ys.urdf，base tl_robot_link0 → end tl_robot_link7
# ---------------------------------------------------------------------------
_TCB710_FK_ROBOT: Any = None
_TCB710_FK_INIT_ERROR: Optional[str] = None
_TCB710_FK_INIT_LOGGED: bool = False
_TCB710_FK_RUNTIME_WARNED: bool = False


def _try_extend_tl_kinematics_sys_path() -> None:
    """将 tl_kinematics 包根目录加入 sys.path（与参考脚本 _pkg_root 用法一致）。"""
    candidates = [
        os.environ.get('TL_KINEMATICS_PKG_ROOT'),
        os.path.join(parent_dir, 'tl_kinematics'),
        os.path.join(os.path.dirname(parent_dir), 'tl_kinematics'),
    ]
    for root in candidates:
        if not root or not os.path.isdir(root):
            continue
        init_py = os.path.join(root, 'tl_kinematics', '__init__.py')
        if os.path.isfile(init_py) and root not in sys.path:
            sys.path.insert(0, root)
            return


def resolve_tcb710_urdf_for_fk() -> Optional[str]:
    """解析 tcb710_ys URDF：TL_TCB710_URDF → TL_KINEMATICS_PKG_ROOT/urdf → 仓库 tl_kinematics/urdf → robotic_arm_driver/urdf。"""
    env = os.environ.get('TL_TCB710_URDF')
    if env and os.path.isfile(env):
        return env
    kin_root = os.environ.get('TL_KINEMATICS_PKG_ROOT')
    if kin_root:
        p = os.path.join(kin_root, 'urdf', 'tcb710_ys.urdf')
        if os.path.isfile(p):
            return p
    p_repo = os.path.join(parent_dir, 'tl_kinematics', 'urdf', 'tcb710_ys.urdf')
    if os.path.isfile(p_repo):
        return p_repo
    p_local = os.path.join(current_dir, 'urdf', 'tcb710_ys.urdf')
    if os.path.isfile(p_local):
        return p_local
    return None


def fk_cartesian_pose_xyz_quat_wxyz(joint_degrees_7: Sequence[float]) -> Optional[List[float]]:
    """
    对 tcb710_ys 单链做 FK，返回末端在基座系下位姿。

    Args:
        joint_degrees_7: 7 个关节角，单位度，顺序与 tl_robot_joint1..7 一致。

    Returns:
        [x, y, z, w, qx, qy, qz]：位置米；四元数 wxyz（与 seven_dof_arm_ros2_sync_dual pose7 约定一致）。
        初始化或计算失败时返回 None。
    """
    global _TCB710_FK_ROBOT, _TCB710_FK_INIT_ERROR, _TCB710_FK_INIT_LOGGED, _TCB710_FK_RUNTIME_WARNED

    if len(joint_degrees_7) < 7:
        return None
    if _TCB710_FK_INIT_ERROR is not None:
        return None

    if _TCB710_FK_ROBOT is None:
        urdf = resolve_tcb710_urdf_for_fk()
        if not urdf:
            _TCB710_FK_INIT_ERROR = 'URDF not found (set TL_TCB710_URDF or TL_KINEMATICS_PKG_ROOT)'
            if not _TCB710_FK_INIT_LOGGED:
                print(f'[FK] {_TCB710_FK_INIT_ERROR}')
                _TCB710_FK_INIT_LOGGED = True
            return None
        if _ScipyRotation is None:
            _TCB710_FK_INIT_ERROR = 'scipy required for FK (pip install scipy)'
            if not _TCB710_FK_INIT_LOGGED:
                print(f'[FK] {_TCB710_FK_INIT_ERROR}')
                _TCB710_FK_INIT_LOGGED = True
            return None
        _try_extend_tl_kinematics_sys_path()
        try:
            from tl_kinematics import RobotKinematics

            _TCB710_FK_ROBOT = RobotKinematics(
                urdf_path=str(urdf),
                base_frame='tl_robot_link0',
                end_frame='tl_robot_link7',
            )
        except Exception as e:
            _TCB710_FK_INIT_ERROR = str(e)
            if not _TCB710_FK_INIT_LOGGED:
                print(f'[FK] RobotKinematics init failed: {e}')
                traceback.print_exc()
                _TCB710_FK_INIT_LOGGED = True
            return None

    try:
        q = np.asarray(list(joint_degrees_7)[:7], dtype=np.float64)
        T = _TCB710_FK_ROBOT.fkine(q, unit='degrees')
        pos = T[:3, 3].astype(np.float64)
        quat_xyzw = _ScipyRotation.from_matrix(T[:3, :3]).as_quat()
        qx, qy, qz, qw = (
            float(quat_xyzw[0]),
            float(quat_xyzw[1]),
            float(quat_xyzw[2]),
            float(quat_xyzw[3]),
        )
        return [
            float(pos[0]),
            float(pos[1]),
            float(pos[2]),
            qw,
            qx,
            qy,
            qz,
        ]
    except Exception as e:
        if not _TCB710_FK_RUNTIME_WARNED:
            print(f'[FK] fkine failed: {e}')
            traceback.print_exc()
            _TCB710_FK_RUNTIME_WARNED = True
        return None


def tcb710_ys_joint_names(joint_prefix: str = "") -> List[str]:
    """与 tl_driver（tcb710_ys）一致: tl_robot_joint1..7，双臂时为 left_/right_ 前缀。"""
    return [f"{joint_prefix}tl_robot_joint{i}" for i in range(1, 8)]


def tcb710_ys_joint_limits_deg() -> List[tuple]:
    """与 tl_robot_description/urdf/tcb710_ys.urdf 中 limit（弧度）一致。"""
    return [
        (-180.0, 180.0),  # ±3.14 rad
        (-90, 110.0),  # ±2.356 rad
        (-180.0, 180.0),
        (-130.0, 130.0),
        (-180.0, 180.0),
        (-120.0, 120.0),
        (-180.0, 180.0),
    ]


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        print(f"⚠ 环境变量 {name}={raw!r} 不是数字，使用默认值 {default}")
        return default


def _close_servo_j(socket_fd) -> None:
    close_fn = getattr(nrc_interface, "close_servoJ", None)
    if close_fn is not None:
        close_fn(socket_fd)
        return
    stop_fn = getattr(nrc_interface, "stop_servoJ", None)
    if stop_fn is not None:
        stop_fn(socket_fd)


class TLDriverConnection:
    """机械臂驱动连接类 - 仅包含连接功能"""
    
    def __init__(
        self,
        ip='192.0.2.15',
        node=None,
        publish_rate=50,
        arm_side='left',
        joint_prefix: str = '',
        follow_joint_trajectory_action: Optional[str] = None,
    ):
        """
        初始化连接
        
        Args:
            ip: 机器人IP地址，默认 '198.51.100.14'
            node: ROS2节点对象，用于发布消息
            publish_rate: 发布频率（Hz），默认50Hz
            arm_side: 手臂侧别，'left' 或 'right'（用于遥操作话题等）
            joint_prefix: 与 tl_driver 一致 — single 模式为 ''（tl_robot_joint*），dual 为 'left_' / 'right_'
            follow_joint_trajectory_action: MoveIt FollowJointTrajectory 全名；默认 single 用 tcb710_group_controller
        """
        self.ip = ip
        self.arm_side = arm_side
        self.joint_prefix = joint_prefix
        self.sdk_6001 = None
        self.sdk_7000 = None
        self.node = node
        self.publish_rate = publish_rate
        self.position_thread = None
        self.running = False
        self.joint_state_pub = None
        self.teleop_subscription = None
        self.action_server = None
        self.movej_service = None
        self.servoj_vmax_deg_s = _float_env("TCB710_SERVOJ_VMAX_DEG_S", 30.0)
        self.servoj_amax_deg_s2 = _float_env("TCB710_SERVOJ_AMAX_DEG_S2", 300.0)
        self.servoj_jmax_deg_s3 = _float_env("TCB710_SERVOJ_JMAX_DEG_S3", 50000.0)
        
        # 运动锁，用于防止并发执行轨迹
        self.move_lock = threading.Lock()
        
        self.joint_names = tcb710_ys_joint_names(joint_prefix)
        self.joint_limits = tcb710_ys_joint_limits_deg()

        # 如果提供了节点，创建订阅者和Action Server
        # 注意：joint_state_pub 由节点统一管理，不在这里创建
        if self.node is not None:
            # 订阅遥操作关节目标位置（根据手臂侧别订阅不同话题）
            topic_name = f'/teleop/joint_targets_single_{arm_side}'
            self.teleop_subscription = self.node.create_subscription(
                JointState,
                topic_name,
                self.teleop_callback,
                1
            )
            self.node.get_logger().info(f"已订阅话题: {topic_name}")
            
            if follow_joint_trajectory_action is not None:
                action_name = follow_joint_trajectory_action
            elif joint_prefix == '':
                # tcb710_ys_config/config/moveit_controllers.yaml
                action_name = '/tcb710_group_controller/follow_joint_trajectory'
            else:
                action_name = f'/{arm_side}_arm_group_controller/follow_joint_trajectory'
            self.action_server = ActionServer(
                self.node,
                FollowJointTrajectory,
                action_name,
                self.action_goal_cb
            )
            self.node.get_logger().info(f"已创建Action Server: {action_name}")
            service_name = f"/fd_robot/movej_service_{arm_side[0]}"
            self.movej_service = self.node.create_service(
                SetParameters,
                service_name,
                self.movej_service_callback,
            )
            self.node.get_logger().info(
                f"已创建服务: {service_name} (SetParameters，参数: target_deg(double[]), duration_sec(double))"
            )

        # ==================================================================
        # 定义归零位置（度）- 根据手臂侧别设置不同的归零姿态
        if arm_side == 'left':
            # X -> /fd_robot/reset_cmd_single_l
            # A -> /fd_robot/reset_cmd_start_status_left
            # Y -> /fd_robot/reset_cmd_end_status_left
            # B -> /fd_robot/reset_cmd_move_tgt_left
            self.zero_position_deg = [0, -30, 0, 0, 0, -30, 0] #[-25.0, 34.0, 0.0, 50.0, 5.0, 94.0, 176.0][0.0, 32.0, 0.0, 80.0, 0.0, 70.0, 90.0]
            self.zero_position_alt_deg = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] #[-15.0, 0.0, 0.0, 0.0, 0.0, 94.0, 89.0]
            # 第三组归零：只调整第7关节到 50.0，其余关节保持当前值
            self.zero_position_seven_joint7_deg = 50.0
            # 第四组归零
            self.zero_position_move_tgt_deg = [42.52, 29.87, -53.17, 71.01, 24.20, 90.82, 179.91]#[28.1, 22.1, -14.2, 71.1, 5.4, 86.5, 171.9]
        else:  # right
            self.zero_position_deg = [28.0, 0.0, 0.0, 0.0, 0.0, 95.0, 89.0]
            self.zero_position_alt_deg = None
            self.zero_position_seven_joint7_deg = None
            self.zero_position_move_tgt_deg = None
        self._reset_goal_deg = list(self.zero_position_deg)
        self._reset_mode = 'main'  # main / alt / seven
        # 归零状态标志
        self.is_resetting = False
        
        # 创建归零命令订阅者
        if self.node is not None:
            reset_topic = f'/fd_robot/reset_cmd_single_{arm_side[0]}'  # _l 或 _r
            self.reset_subscription = self.node.create_subscription(
                UInt16,
                reset_topic,
                self.reset_callback,
                1
            )
            self.node.get_logger().info(f"已订阅归零话题: {reset_topic}")
            self.node.get_logger().info(f"{arm_side}臂主归零位置: {self.zero_position_deg}")
            if arm_side == 'left' and self.zero_position_alt_deg is not None:
                self.reset_alt_subscription = self.node.create_subscription(
                    UInt16,
                    '/fd_robot/reset_cmd_start_status_left',
                    self.reset_alt_callback,
                    1
                )
                self.node.get_logger().info(
                    f"已订阅左臂第二套归零: /fd_robot/reset_cmd_start_status_left -> {self.zero_position_alt_deg}"
                )
            if arm_side == 'left' and self.zero_position_seven_joint7_deg is not None:
                self.reset_seven_subscription = self.node.create_subscription(
                    UInt16,
                    '/fd_robot/reset_cmd_end_status_left',
                    self.reset_seven_callback,
                    1
                )
                self.node.get_logger().info(
                    f"已订阅左臂第三套归零: /fd_robot/reset_cmd_end_status_left -> 仅设置第7关节到 {self.zero_position_seven_joint7_deg}°"
                )
            if arm_side == 'left' and self.zero_position_move_tgt_deg is not None:
                self.reset_move_tgt_subscription = self.node.create_subscription(
                    UInt16,
                    '/fd_robot/reset_cmd_move_tgt_left',
                    self.reset_move_tgt_callback,
                    1
                )
                self.node.get_logger().info(
                    f"已订阅左臂第四套归零: /fd_robot/reset_cmd_move_tgt_left -> {self.zero_position_move_tgt_deg}"
                )
        # ==================================================================

    def reset_callback(self, msg: UInt16):
        """主归零：左臂默认对应手柄 X（完整位姿）。"""
        if msg.data == 1 and not self.is_resetting:
            self._reset_goal_deg = list(self.zero_position_deg)
            self._reset_mode = 'main'
            self._start_reset_thread()

    def reset_alt_callback(self, msg: UInt16):
        """左臂第二套归零：手柄 A。"""
        if self.zero_position_alt_deg is None:
            return
        if msg.data == 1 and not self.is_resetting:
            self._reset_goal_deg = list(self.zero_position_alt_deg)
            self._reset_mode = 'alt'
            self._start_reset_thread()

    def reset_seven_callback(self, msg: UInt16):
        """左臂第三套归零：手柄 Y。"""
        if self.zero_position_seven_joint7_deg is None:
            return
        if msg.data == 1 and not self.is_resetting:
            self._reset_mode = 'seven'
            self._start_reset_thread()

    def reset_move_tgt_callback(self, msg: UInt16):
        """左臂第四套归零：手柄 B。"""
        if self.zero_position_move_tgt_deg is None:
            return
        if msg.data == 1 and not self.is_resetting:
            self._reset_goal_deg = list(self.zero_position_move_tgt_deg)
            self._reset_mode = 'move_tgt'
            self._start_reset_thread()

    def _start_reset_thread(self):
        if self.node:
            if self._reset_mode == 'seven':
                self.node.get_logger().info(
                    f"{self.arm_side}臂开始归零 -> 保持当前关节，仅把第7关节设置为 {self.zero_position_seven_joint7_deg}°"
                )
            else:
                self.node.get_logger().info(
                    f"{self.arm_side}臂开始归零 -> {self._reset_goal_deg}"
                )
        threading.Thread(target=self._execute_reset_trajectory, daemon=True).start()

    def _make_service_results(self, request, successful: bool, reason: str):
        """为 SetParameters 服务构造统一返回。"""
        count = max(1, len(request.parameters))
        return [SetParametersResult(successful=successful, reason=reason) for _ in range(count)]

    def _parse_movej_service_request(self, request):
        """
        从 SetParameters 请求中解析:
          - target_deg: double_array(7)
          - duration_sec: double
        """
        target_deg = None
        duration_sec = None

        for param in request.parameters:
            name = (param.name or "").strip().lower()
            value = param.value

            if name in ("target_deg", "target_position_deg", "target_positions_deg"):
                if value.type == ParameterType.PARAMETER_DOUBLE_ARRAY:
                    target_deg = [float(v) for v in value.double_array_value]
                elif value.type == ParameterType.PARAMETER_INTEGER_ARRAY:
                    target_deg = [float(v) for v in value.integer_array_value]
            elif name in ("duration_sec", "move_time_sec", "duration"):
                if value.type == ParameterType.PARAMETER_DOUBLE:
                    duration_sec = float(value.double_value)
                elif value.type == ParameterType.PARAMETER_INTEGER:
                    duration_sec = float(value.integer_value)

        return target_deg, duration_sec

    def _check_reached_target(self, target_deg, tol_deg=2.0):
        """检查当前是否到达目标点。"""
        current = self.get_current_position()
        if current is None:
            return False, None, None
        errs = [abs(c - t) for c, t in zip(current, target_deg)]
        max_err = max(errs) if errs else float("inf")
        return max_err <= tol_deg, max_err, current

    def movej_service_callback(self, request, response):
        """
        服务回调：接收目标关节位置和运动时间，执行并在到位后返回。

        请求示例:
          ros2 service call /fd_robot/movej_service_l rcl_interfaces/srv/SetParameters \
          "{parameters: [
             {name: target_deg, value: {type: 8, double_array_value: [0,0,0,0,0,0,0]}},
             {name: duration_sec, value: {type: 3, double_value: 3.0}}
          ]}"
        """
        if self.sdk_7000 is None:
            response.results = self._make_service_results(request, False, "未连接到机器人(sdk_7000 is None)")
            return response

        target_deg, duration_sec = self._parse_movej_service_request(request)
        if target_deg is None:
            response.results = self._make_service_results(request, False, "缺少 target_deg(double[])")
            return response
        if len(target_deg) != 7:
            response.results = self._make_service_results(request, False, f"target_deg 长度应为7，当前={len(target_deg)}")
            return response
        if duration_sec is None:
            response.results = self._make_service_results(request, False, "缺少 duration_sec(double)")
            return response
        duration_sec = max(0.1, float(duration_sec))

        # 与遥操作/归零共用互斥锁，防止并发运动命令
        if not self.move_lock.acquire(blocking=False):
            response.results = self._make_service_results(request, False, "机械臂忙(正在执行其它运动)")
            return response

        try:
            current_pos = self.get_current_position()
            if current_pos is None:
                response.results = self._make_service_results(request, False, "无法读取当前位置")
                return response

            # 目标限位保护
            target_limited, _ = self.check_and_limit_joint_positions(target_deg)

            # 沿用归零的轨迹方式：五次多项式 + 按时间戳执行
            num_points = max(20, int(duration_sec * 100))
            trajectory_points = self._plan_smooth_trajectory(
                current_pos,
                target_limited,
                duration=duration_sec,
                num_points=num_points,
            )

            start_time = time.time()
            for target_time, target_pos in trajectory_points:
                now = time.time()
                sleep_dt = start_time + target_time - now
                if sleep_dt > 0:
                    time.sleep(sleep_dt)

                limited_pos, _ = self.check_and_limit_joint_positions(target_pos)
                nrc_interface.set_servoJ_pos(self.sdk_7000, limited_pos)

            print("target_limited*************** ==", target_limited)
            reached, max_err, current_after = self._check_reached_target(target_limited, tol_deg=2.0)
            print("reached*************** ==", reached)
            if reached:
                response.results = self._make_service_results(
                    request,
                    True,
                    f"到达目标点，max_err={max_err:.3f}deg",
                )
            else:
                response.results = self._make_service_results(
                    request,
                    False,
                    f"未到达目标点，max_err={max_err:.3f}deg, current={current_after}",
                )
            return response
        except Exception as e:
            if self.node:
                self.node.get_logger().error(f"movej_service_callback 执行失败: {e}")
            traceback.print_exc()
            response.results = self._make_service_results(request, False, f"异常: {e}")
            return response
        finally:
            self.move_lock.release()

    def _execute_reset_trajectory(self):
        """执行归零轨迹（带规划）"""
        if not self.move_lock.acquire(blocking=False):
            if self.node:
                self.node.get_logger().warn(f"{self.arm_side}臂正在运动，无法执行归零")
            return
        
        try:
            self.is_resetting = True
            # 获取当前位置（度）
            current_pos = self.get_current_position()
            if current_pos is None:
                if self.node:
                    self.node.get_logger().error(f"{self.arm_side}臂无法获取当前位置")
                return

            # 根据归零模式计算目标点
            if self._reset_mode == 'seven':
                goal_deg = list(current_pos)
                goal_deg[6] = float(self.zero_position_seven_joint7_deg)
            else:
                goal_deg = list(self._reset_goal_deg)
            
            if self.node:
                self.node.get_logger().info(f"{self.arm_side}臂当前位置: {[round(p, 2) for p in current_pos]}")
                self.node.get_logger().info(f"{self.arm_side}臂目标位置: {[round(p, 2) for p in goal_deg]}")
            
            # 规划轨迹：从当前位置到归零位置
            trajectory_points = self._plan_smooth_trajectory(
                current_pos,
                goal_deg,
                duration=6.0  # 归零动作持续6秒
            )
            
            if self.node:
                self.node.get_logger().info(
                    f"{self.arm_side}臂归零轨迹规划完成，共 {len(trajectory_points)} 个点"
                )
            print(trajectory_points)

            # 执行轨迹
            start_time = time.time()
            for idx, (target_time, target_pos) in enumerate(trajectory_points):
                # 等待到目标时间
                now = time.time()
                sleep_dt = start_time + target_time - now
                if sleep_dt > 0:
                    time.sleep(sleep_dt)
                
                # 检查并限制关节位置
                limited_pos, has_violation = self.check_and_limit_joint_positions(target_pos)

                # 发送到伺服
                nrc_interface.set_servoJ_pos(self.sdk_7000, limited_pos)
            
            if self.node:
                self.node.get_logger().info(f"{self.arm_side}臂归零完成！")
            
        except Exception as e:
            if self.node:
                self.node.get_logger().error(f"{self.arm_side}臂归零失败: {e}")
            traceback.print_exc()
        finally:
            self.is_resetting = False
            self._reset_mode = 'main'
            self.move_lock.release()
    
    def _plan_smooth_trajectory(self, start_pos, end_pos, duration, num_points=100):
        """
        规划平滑轨迹（使用五次多项式插值）
        
        Args:
            start_pos: 起始位置（度）列表
            end_pos: 目标位置（度）列表
            duration: 运动持续时间（秒）
            num_points: 轨迹点数量
            
        Returns:
            list of (time, position): [(t0, pos0), (t1, pos1), ...]
        """
        trajectory = []
        
        for i in range(num_points + 1):
            # 时间进度 [0, 1]
            s = i / num_points
            t = s * duration
            
            # 五次多项式插值（平滑加减速）
            # s(t) = 10t^3 - 15t^4 + 6t^5
            s_smooth = 10 * s**3 - 15 * s**4 + 6 * s**5
            
            # 插值每个关节
            interpolated_pos = []
            for j in range(7):
                pos = start_pos[j] + (end_pos[j] - start_pos[j]) * s_smooth
                interpolated_pos.append(pos)
            
            trajectory.append((t, interpolated_pos))
        
        return trajectory
    
    def create_vector(self, values):
        """创建VectorDouble向量"""
        vec = nrc_interface.VectorDouble()
        for val in values:
            vec.push_back(float(val))
        return vec
    
    def create_position_vector(self):
        """创建7维位置向量"""
        vec = nrc_interface.VectorDouble()
        for _ in range(7):
            vec.push_back(0.0)
        return vec
    
    def check_and_limit_joint_positions(self, positions):
        """
        检查并限制关节位置在安全范围内
        
        Args:
            positions: 目标位置列表（度）
            
        Returns:
            tuple: (限制后的位置列表, 是否有超出限位的关节)
        """
        limited_positions = []
        has_limit_violation = False
        
        for i in range(7):
            min_limit, max_limit = self.joint_limits[i]
            original_pos = positions[i]
            
            # 限制在安全范围内
            if original_pos < min_limit:
                limited_pos = min_limit
                has_limit_violation = True
                if self.node:
                    self.node.get_logger().warn(
                        f"关节{i+1}目标位置 {original_pos:.2f}° 超出下限 {min_limit:.2f}°，已限制到 {min_limit:.2f}°"
                    )
            elif original_pos > max_limit:
                limited_pos = max_limit
                has_limit_violation = True
                if self.node:
                    self.node.get_logger().warn(
                        f"关节{i+1}目标位置 {original_pos:.2f}° 超出上限 {max_limit:.2f}°，已限制到 {max_limit:.2f}°"
                    )
            else:
                limited_pos = original_pos
            
            limited_positions.append(limited_pos)
        
        return limited_positions, has_limit_violation
    
    def connect(self):
        """连接机器人并初始化"""
        try:
            print("=" * 70)
            print(f"正在连接{self.arm_side}臂机器人: {self.ip}")
            print("=" * 70)
            
            # 连接机器人（6001和7000端口）
            # 注意：即使出现 "Connect error: No route to host"，connect_robot 可能仍返回非 None
            # 所以我们需要使用 get_connection_status 来验证连接是否真的成功
            try:
                self.sdk_6001 = nrc_interface.connect_robot(self.ip, "6001")
            except Exception as e:
                print(f"✗ {self.arm_side}臂连接端口6001时发生异常: {e}")
                self.sdk_6001 = None
                return False
            
            if self.sdk_6001 is None:
                print(f"✗ {self.arm_side}臂连接失败: 无法连接到端口6001")
                return False
            
            # 使用 get_connection_status 检查连接状态
            # try:
            #     status_6001 = nrc_interface.get_connection_status(self.sdk_6001)
            #     if not status_6001:
            #         print(f"✗ {self.arm_side}臂连接端口6001失败: 连接状态无效")
            #         try:
            #             nrc_interface.disconnect_robot(self.sdk_6001)
            #         except:
            #             pass
            #         self.sdk_6001 = None
            #         return False
            # except Exception as e:
            #     print(f"✗ {self.arm_side}臂检查端口6001连接状态失败: {e}")
            #     try:
            #         nrc_interface.disconnect_robot(self.sdk_6001)
            #     except:
            #         pass
            #     self.sdk_6001 = None
            #     return False
            
            try:
                self.sdk_7000 = nrc_interface.connect_robot(self.ip, "7000")
            except Exception as e:
                print(f"✗ {self.arm_side}臂连接端口7000时发生异常: {e}")
                # 清理已创建的连接
                if self.sdk_6001 is not None:
                    try:
                        nrc_interface.disconnect_robot(self.sdk_6001)
                    except:
                        pass
                self.sdk_6001 = None
                return False
            
            if self.sdk_7000 is None:
                print(f"✗ {self.arm_side}臂连接失败: 无法连接到端口7000")
                # 清理已创建的连接
                if self.sdk_6001 is not None:
                    try:
                        nrc_interface.disconnect_robot(self.sdk_6001)
                    except:
                        pass
                self.sdk_6001 = None
                return False
            
            # 使用 get_connection_status 检查连接状态
            # try:
            #     status_7000 = nrc_interface.get_connection_status(self.sdk_7000)
            #     if not status_7000:
            #         print(f"✗ {self.arm_side}臂连接端口7000失败: 连接状态无效")
            #         self._cleanup_connection()
            #         return False
            # except Exception as e:
            #     print(f"✗ {self.arm_side}臂检查端口7000连接状态失败: {e}")
            #     self._cleanup_connection()
            #     return False
            
            # 额外验证：尝试获取当前位置（双重验证）
            print(f"正在验证{self.arm_side}臂连接...")
            try:
                test_pos = self.create_position_vector()
                nrc_interface.get_current_position(self.sdk_6001, 0, test_pos)
                print(f"✓ {self.arm_side}臂机器人连接成功（已验证）")
            except Exception as e:
                print(f"✗ {self.arm_side}臂连接验证失败: 无法获取当前位置")
                print(f"  错误信息: {e}")
                print(f"  注意: 如果看到 'Connect error: No route to host'，说明网络连接失败")
                self._cleanup_connection()
                return False
            
            # 清除错误
            try:
                nrc_interface.clear_error(self.sdk_6001)
                print(f"✓ {self.arm_side}臂错误已清除")
            except Exception as e:
                print(f"⚠ {self.arm_side}臂清除错误失败: {e}")
                # 继续执行，可能没有错误需要清除
            
            # 设置伺服状态
            try:
                nrc_interface.set_servo_state(self.sdk_6001, 1)
                print(f"✓ {self.arm_side}臂伺服状态已设置")
            except Exception as e:
                print(f"✗ {self.arm_side}臂设置伺服状态失败: {e}")
                self._cleanup_connection()
                return False
            
            # 上电
            try:
                nrc_interface.set_servo_poweron(self.sdk_6001)
                print(f"✓ {self.arm_side}臂伺服已上电")
                time.sleep(1)
            except Exception as e:
                print(f"✗ {self.arm_side}臂伺服上电失败: {e}")
                self._cleanup_connection()
                return False
            
            # 获取当前位置（用于显示）
            try:
                pos = self.create_position_vector()
                nrc_interface.get_current_position(self.sdk_6001, 0, pos)
                current_pos = [round(pos[i], 4) for i in range(7)]
                print("=" * 70)
                print(f"{self.arm_side}臂当前关节位置:")
                print(f"{current_pos}")
                print("=" * 70)
            except Exception as e:
                print(f"✗ {self.arm_side}臂获取当前位置失败: {e}")
                # 如果获取位置失败，说明连接可能有问题，但我们已经验证过连接了
                # 这里可能是其他问题，继续执行
                
                print(f"⚠ 警告: 无法获取{self.arm_side}臂当前位置，但连接已验证")
            
            time.sleep(1)
            
            # 设置速度参数
            try:
                vMax = self.create_vector([self.servoj_vmax_deg_s]*7)
                avMax = self.create_vector([self.servoj_amax_deg_s2]*7)
                jMax = self.create_vector([self.servoj_jmax_deg_s3]*7)
                
                # 开启伺服模式
                nrc_interface.open_servoJ(self.sdk_7000, vMax, avMax, jMax)
                print(
                    f"✓ {self.arm_side}臂servoJ限速: "
                    f"v={self.servoj_vmax_deg_s:g}deg/s, "
                    f"a={self.servoj_amax_deg_s2:g}deg/s^2, "
                    f"j={self.servoj_jmax_deg_s3:g}deg/s^3"
                )
                print(f"✓ {self.arm_side}臂伺服模式已就绪")
                print("=" * 70)
            except Exception as e:
                print(f"✗ {self.arm_side}臂开启伺服模式失败: {e}")
                self._cleanup_connection()
                return False
            
            # 注意：位置发布线程由节点统一管理，不在这里启动
            
            return True
            
        except Exception as e:
            print(f"✗ {self.arm_side}臂连接失败: {e}")
            traceback.print_exc()
            self._cleanup_connection()
            return False
    
    def _cleanup_connection(self):
        """清理连接资源（连接失败时调用）"""
        try:
            if self.sdk_7000 is not None:
                try:
                    _close_servo_j(self.sdk_7000)
                except:
                    pass
                self.sdk_7000 = None
            
            if self.sdk_6001 is not None:
                try:
                    nrc_interface.set_servo_poweroff(self.sdk_6001)
                except:
                    pass
                try:
                    nrc_interface.disconnect_robot(self.sdk_6001)
                except:
                    pass
                self.sdk_6001 = None
        except:
            pass
    
    def get_current_position(self):
        """获取当前关节位置"""
        if self.sdk_6001 is None:
            print("错误: 未连接到机器人")
            return None
        
        try:
            pos = self.create_position_vector()
            nrc_interface.get_current_position(self.sdk_6001, 0, pos)
            current_pos = [round(pos[i], 4) for i in range(7)]
            return current_pos
        except Exception as e:
            print(f"获取位置失败: {e}")
            traceback.print_exc()
            return None
    
    def get_joint_state_data(self, positions):
        """获取关节状态数据（不直接发布，由节点统一发布）"""
        """
        返回关节状态数据，用于合并发布
        
        Returns:
            tuple: (joint_names, joint_positions_rad)
        """
        try:
            # 将角度从度转换为弧度
            joint_positions_rad = [math.radians(pos) for pos in positions]
            return self.joint_names, joint_positions_rad
        except Exception as e:
            if self.node:
                self.node.get_logger().error(f"获取关节状态数据失败: {e}")
            return None, None
    
    def _position_publish_thread(self, position_callback):
        """位置发布线程函数"""
        period = 1.0 / self.publish_rate
        while self.running:
            try:
                current_pos = self.get_current_position()
                if current_pos is not None:
                    # 调用回调函数，将位置数据传递给节点统一发布
                    position_callback(self.arm_side, current_pos)
                time.sleep(period)
            except Exception as e:
                if self.node:
                    self.node.get_logger().error(f"{self.arm_side}臂位置发布线程错误: {e}")
                time.sleep(period)
    
    def start_position_publishing(self, position_callback):
        """启动位置发布线程"""
        if self.node is None:
            print("警告: 未提供ROS2节点，无法发布关节状态")
            return False
        
        if self.position_thread is not None and self.position_thread.is_alive():
            print(f"{self.arm_side}臂位置发布线程已在运行")
            return True
        
        if self.sdk_6001 is None:
            print(f"错误: {self.arm_side}臂未连接到机器人，无法启动位置发布")
            return False
        
        self.running = True
        self.position_thread = threading.Thread(
            target=self._position_publish_thread, 
            args=(position_callback,),
            daemon=True
        )
        self.position_thread.start()
        print(f"✓ {self.arm_side}臂位置发布线程已启动 (频率: {self.publish_rate}Hz)")
        return True
    
    def stop_position_publishing(self):
        """停止位置发布线程"""
        if self.position_thread is None:
            return
        
        self.running = False
        if self.position_thread.is_alive():
            self.position_thread.join(timeout=2.0)
            if self.position_thread.is_alive():
                print("警告: 位置发布线程未能及时停止")
            else:
                print("✓ 位置发布线程已停止")
        self.position_thread = None
    
    def teleop_callback(self, msg: JointState):
        """接收遥操作关节目标位置的回调函数"""
        if self.sdk_7000 is None:
            if self.node:
                self.node.get_logger().warn("未连接到机器人，无法执行命令")
            return
        
        try:
            # 检查关节数量
            if len(msg.position) != 7:
                if self.node:
                    self.node.get_logger().warn(
                        f'关节数量不匹配！期望: 7, 收到: {len(msg.position)}'
                    )
                return
            
            # 将弧度转换为度
            target_positions_deg = [math.degrees(pos) for pos in msg.position]
            
            # 检查并限制关节位置在安全范围内
            limited_positions, has_violation = self.check_and_limit_joint_positions(target_positions_deg)
            
            if has_violation:
                if self.node:
                    self.node.get_logger().warn(f"遥操作命令中有关节超出限位，已限制到安全范围: {limited_positions}")
            
            # 与 movej / 归零 / MoveIt 轨迹共用锁，避免遥操作在规划运动期间覆盖 set_servoJ_pos
            if not self.move_lock.acquire(blocking=False):
                return
            try:
                nrc_interface.set_servoJ_pos(self.sdk_7000, limited_positions)
            finally:
                self.move_lock.release()
            
            # 可选：记录日志（可以注释掉以避免高频输出）
            # if self.node:
            #     self.node.get_logger().debug(f"发送目标位置: {target_positions_deg}")

            # === 打印目标关节角（带时间戳）===
            if self.node:
                now = self.node.get_clock().now()
                stamp = now.to_msg()
                self.node.get_logger().info(
                    f"[teleop] t={stamp.sec}.{stamp.nanosec:09d} "
                    f"target_positions_deg={target_positions_deg}"
                )
                
        except Exception as e:
            if self.node:
                self.node.get_logger().error(f"处理遥操作命令失败: {e}")
            traceback.print_exc()

    def action_goal_cb(self, goal_handle):
        """拦截MoveIt的action goal，获取完整轨迹"""
        if self.sdk_7000 is None:
            if self.node:
                self.node.get_logger().error("未连接到机器人，无法执行轨迹")
            goal_handle.abort()
            return FollowJointTrajectory.Result()
        
        try:
            trajectory = goal_handle.request.trajectory
            if self.node:
                self.node.get_logger().info(f"接收到MoveIt轨迹: {len(trajectory.points)} 个点")
            
            # 打印原始轨迹信息
            self.node.get_logger().info("========== MoveIt JointTrajectory (原始顺序) ==========")
            self.node.get_logger().info(f"Joint names ({len(trajectory.joint_names)}): {trajectory.joint_names}")
            self.node.get_logger().info(f"Total points: {len(trajectory.points)}")
            
            # 创建关节名称到索引的映射
            joint_name_to_index = {name: idx for idx, name in enumerate(trajectory.joint_names)}
            
            # 检查所有需要的关节是否都存在
            missing_joints = []
            for joint_name in self.joint_names:
                if joint_name not in joint_name_to_index:
                    missing_joints.append(joint_name)
            
            if missing_joints:
                self.node.get_logger().error(f"轨迹中缺少以下关节: {missing_joints}")
                goal_handle.abort()
                return FollowJointTrajectory.Result()
            
            # 创建索引映射：从 trajectory 的顺序映射到 self.joint_names 的顺序
            reorder_indices = [joint_name_to_index[name] for name in self.joint_names]
            
            # 重新排列每个轨迹点的位置
            reordered_points = []
            for pt in trajectory.points:
                reordered_positions = [pt.positions[idx] for idx in reorder_indices]
                
                # 创建新的轨迹点（保持其他属性不变）
                new_point = type(pt)()
                new_point.positions = reordered_positions
                new_point.time_from_start = pt.time_from_start
                
                # 如果有速度、加速度等信息，也需要重新排列
                if pt.velocities:
                    new_point.velocities = [pt.velocities[idx] for idx in reorder_indices]
                if pt.accelerations:
                    new_point.accelerations = [pt.accelerations[idx] for idx in reorder_indices]
                if pt.effort:
                    new_point.effort = [pt.effort[idx] for idx in reorder_indices]
                
                reordered_points.append(new_point)
            
            # 打印重新排列后的轨迹信息
            self.node.get_logger().info(f"========== 重新排列后的轨迹 ({self.arm_side}臂标准顺序) ==========")
            self.node.get_logger().info(f"目标关节顺序 ({len(self.joint_names)}): {self.joint_names}")
            self.node.get_logger().info(f"Total points: {len(reordered_points)}")
            for i, pt in enumerate(reordered_points):
                t = pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9
                self.node.get_logger().info(
                    f"[Point {i:02d}] t={t:.6f}s  "
                    f"positions={[round(p, 6) for p in pt.positions]}"
                )
            self.node.get_logger().info("========== Trajectory END ==========")
            
            # 创建重新排列后的轨迹对象
            reordered_trajectory = type(trajectory)()
            reordered_trajectory.joint_names = self.joint_names
            reordered_trajectory.points = reordered_points
            reordered_trajectory.header = trajectory.header
            
            # 在daemon线程中执行，立即返回
            thread = threading.Thread(
                target=self._execute_servo_trajectory,
                args=(reordered_trajectory, goal_handle),
                daemon=True  # daemon线程，不阻塞主进程
            )
            thread.start()
            
            # 直接返回成功（实际执行在后台线程）
            goal_handle.succeed()
            result = FollowJointTrajectory.Result()
            result.error_code = 0
            return result
            
        except Exception as e:
            if self.node:
                self.node.get_logger().error(f"Action执行错误: {e}")
            traceback.print_exc()
            goal_handle.abort()
            return FollowJointTrajectory.Result()
     
    # def action_goal_cb(self, goal_handle):
    #     """拦截MoveIt的action goal，获取完整轨迹"""
    #     if self.sdk_7000 is None:
    #         if self.node:
    #             self.node.get_logger().error("未连接到机器人，无法执行轨迹")
    #         goal_handle.abort()
    #         return FollowJointTrajectory.Result()
        
    #     try:
    #         trajectory = goal_handle.request.trajectory
    #         if self.node:
    #             self.node.get_logger().info(f"接收到MoveIt轨迹: {len(trajectory.points)} 个点")




    #         self.node.get_logger().info("========== MoveIt JointTrajectory (POSITIONS ONLY) ==========")
    #         self.node.get_logger().info(f"Joint names ({len(trajectory.joint_names)}): {trajectory.joint_names}")
    #         self.node.get_logger().info(f"Total points: {len(trajectory.points)}")
    #         for i, pt in enumerate(trajectory.points):
    #             t = pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9
    #             self.node.get_logger().info(
    #                 f"[Point {i:02d}] t={t:.6f}s  "
    #                 f"positions={[round(p, 6) for p in pt.positions]}"
    #             )
    #         self.node.get_logger().info("========== Trajectory END ==========")




    #         # 在daemon线程中执行，立即返回
    #         thread = threading.Thread(
    #             target=self._execute_servo_trajectory,
    #             args=(trajectory, goal_handle),
    #             daemon=True  # daemon线程，不阻塞主进程
    #         )
    #         thread.start()
            
    #         # 直接返回成功（实际执行在后台线程）
    #         goal_handle.succeed()
    #         result = FollowJointTrajectory.Result()
    #         result.error_code = 0
    #         return result
            
    #     except Exception as e:
    #         if self.node:
    #             self.node.get_logger().error(f"Action执行错误: {e}")
    #         traceback.print_exc()
    #         goal_handle.abort()
    #         return FollowJointTrajectory.Result()
    
    def _execute_servo_trajectory(self, trajectory, goal_handle=None):
        """严格按照 time_from_start 执行轨迹"""
        if not self.move_lock.acquire(blocking=False):
            if self.node:
                self.node.get_logger().warn("上一个运动正在执行，跳过此次轨迹...")
            return False
        
        try:
            points = trajectory.points
            if not points:
                if self.node:
                    self.node.get_logger().warn("轨迹为空，无法执行")
                return False
            
            if self.node:
                self.node.get_logger().info(f"开始执行轨迹: {len(points)} 个点（无插值）")
            
            start_time = time.time()
            
            for idx, p in enumerate(points):
                # 计算 MoveIt 给的绝对时间戳（以 start_time 为 0）
                target_t = p.time_from_start.sec + p.time_from_start.nanosec * 1e-9
                
                # 当前时间
                now = time.time()
                sleep_dt = start_time + target_t - now
                
                # 若 MoveIt 时间戳在未来，就 sleep 等待
                if sleep_dt > 0:
                    time.sleep(sleep_dt)
                
                # 发送此点（将弧度转换为度）
                pos_deg = [math.degrees(v) for v in p.positions]
                
                # 检查并限制关节位置在安全范围内
                limited_pos, has_violation = self.check_and_limit_joint_positions(pos_deg)
                
                if has_violation and self.node:
                    self.node.get_logger().warn(
                        f"轨迹点 {idx+1}/{len(points)} 中有关节超出限位，已限制到安全范围"
                    )
                
                # 通过7000端口发送到伺服执行（使用限制后的位置）
                nrc_interface.set_servoJ_pos(self.sdk_7000, limited_pos)
            
            if self.node:
                self.node.get_logger().info("轨迹执行完成")
            return True
            
        except Exception as e:
            if self.node:
                self.node.get_logger().error(f"伺服执行错误: {e}")
            traceback.print_exc()
            return False
        finally:
            self.move_lock.release()
    
    def disconnect(self):
        """断开连接并清理资源"""
        try:
            # 先停止位置发布线程
            self.stop_position_publishing()
            
            if self.sdk_7000 is not None:
                # 关闭伺服模式
                _close_servo_j(self.sdk_7000)
                print("✓ 伺服模式已关闭")
            
            if self.sdk_6001 is not None:
                # 下电
                nrc_interface.set_servo_poweroff(self.sdk_6001)
                print("✓ 伺服已下电")
                
                # 断开连接
                nrc_interface.disconnect_robot(self.sdk_6001)
                print("✓ 连接已断开")
            
            self.sdk_6001 = None
            self.sdk_7000 = None
            print("=" * 70)
            print("清理完成")
            print("=" * 70)
            
        except Exception as e:
            print(f"清理错误: {e}")
            traceback.print_exc()


class TLDriverNode(Node):
    """ROS2节点类，用于发布关节状态、接收遥操作命令和执行MoveIt轨迹（支持左右双臂）"""
    def __init__(self):
        super().__init__('tl_driver_connection')
        
        # 创建统一的关节状态发布者（左右臂合并发布）
        self.joint_state_pub = self.create_publisher(
            JointState, '/joint_states_single', 1
        )
        _cart_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._cartesian_pose_pub = self.create_publisher(
            Float64MultiArray,
            '/fd_robot/cartesian_pose_single_left',
            _cart_qos,
        )

        # 存储左右臂的当前位置
        self.left_arm_positions = None
        self.right_arm_positions = None
        self.position_lock = threading.Lock()
        
        # 创建定时器，定期发布合并的关节状态
        self.publish_rate = 100  # Hz
        self.create_timer(1.0 / self.publish_rate, self.publish_combined_joint_state)
        
        # 由 main 在创建 TLDriverConnection 后赋值，与 tl_driver 关节命名一致
        self.left_joint_names: List[str] = []
        self.right_joint_names: List[str] = []

        self.get_logger().info("TLDriver连接节点已启动")
        self.get_logger().info("功能：发布 /joint_states；订阅 /teleop/joint_targets_{left,right}；")
        self.get_logger().info("MoveIt: single 为 /tcb710_group_controller/follow_joint_trajectory")
    
    def update_arm_position(self, arm_side, positions):
        """更新手臂位置（由驱动连接类调用）"""
        with self.position_lock:
            if arm_side == 'left':
                self.left_arm_positions = positions
            else:
                self.right_arm_positions = positions
    
    def publish_combined_joint_state(self):
        """发布合并的关节状态（左右臂）"""
        with self.position_lock:
            # 检查是否有数据
            if self.left_arm_positions is None and self.right_arm_positions is None:
                return
            
            joint_state = JointState()
            joint_state.header.stamp = self.get_clock().now().to_msg()
            joint_state.header.frame_id = ''
            
            # 合并关节名称和位置
            joint_names = []
            joint_positions = []
            
            # 添加左臂关节
            if self.left_arm_positions is not None:
                joint_names.extend(self.left_joint_names)
                joint_positions.extend([math.radians(pos) for pos in self.left_arm_positions])
            
            # 添加右臂关节
            if self.right_arm_positions is not None:
                joint_names.extend(self.right_joint_names)
                joint_positions.extend([math.radians(pos) for pos in self.right_arm_positions])
            
            if len(joint_names) == 0:
                return
            
            joint_state.name = joint_names
            joint_state.position = joint_positions
            joint_state.velocity = []
            joint_state.effort = []
            
            self.joint_state_pub.publish(joint_state)

            # 与 /joint_states_single 同一定时器回调：左臂 7 轴度 → FK → 笛卡尔 wxyz
            if self.left_arm_positions is not None and len(self.left_arm_positions) >= 7:
                pose7 = fk_cartesian_pose_xyz_quat_wxyz(self.left_arm_positions[:7])
                if pose7 is not None:
                    cart = Float64MultiArray()
                    cart.data = pose7
                    self._cartesian_pose_pub.publish(cart)


def main(args=None):
    """主函数 — 默认与 tl_driver_config.yaml 的 arm_mode: single 一致（tcb710_06_bringup）。"""
    rclpy.init(args=args)

    # 与 tcb_ros2_ws tl_driver/config/tl_driver_config.yaml 中 arm_mode 对应
    arm_mode = os.environ.get('TL_ARM_MODE', 'single').lower()
    dual = arm_mode == 'dual'

    node = TLDriverNode()

    # single: joint_prefix '' -> tl_robot_joint1..7，MoveIt action tcb710_group_controller
    left_driver = TLDriverConnection(
        ip='192.0.2.14',
        node=node,
        publish_rate=100,
        arm_side='left',
        joint_prefix='' if not dual else 'left_',
    )
    node.left_joint_names = list(left_driver.joint_names)

    right_driver = None
    if dual:
        right_driver = TLDriverConnection(
            ip='192.0.2.13',
            node=node,
            publish_rate=100,
            arm_side='right',
            joint_prefix='right_',
        )
        node.right_joint_names = list(right_driver.joint_names)

    try:
        node.get_logger().info(f"TL_ARM_MODE={arm_mode}（环境变量可改为 dual）")
        node.get_logger().info("正在连接机械臂...")
        left_connected = left_driver.connect()
        if not left_connected:
            node.get_logger().error("左臂连接失败！")

        right_connected = False
        if dual and right_driver is not None:
            right_connected = right_driver.connect()
            if not right_connected:
                node.get_logger().error("右臂连接失败！")

        if left_connected:
            left_driver.start_position_publishing(node.update_arm_position)
            node.get_logger().info("左臂位置发布线程已启动")
        else:
            node.get_logger().warn("左臂未连接，跳过位置发布线程启动")

        if dual and right_connected and right_driver is not None:
            right_driver.start_position_publishing(node.update_arm_position)
            node.get_logger().info("右臂位置发布线程已启动")

        if left_connected or right_connected:
            node.get_logger().info("连接成功，/joint_states 与 tl_driver（tcb710_ys）关节名一致。")
        node.get_logger().info("按 Ctrl+C 退出...")

        rclpy.spin(node)

    except KeyboardInterrupt:
        node.get_logger().info("正在断开连接...")
    except Exception as e:
        node.get_logger().error(f"运行错误: {e}")
        traceback.print_exc()
    finally:
        left_driver.disconnect()
        if right_driver is not None:
            right_driver.disconnect()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
