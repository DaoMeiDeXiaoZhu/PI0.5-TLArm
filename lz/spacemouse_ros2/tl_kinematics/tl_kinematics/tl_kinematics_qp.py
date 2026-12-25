#!/usr/bin/env python3
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pinocchio as pin
import osqp
from scipy import sparse
from scipy.spatial.transform import Rotation
from itertools import product
from scipy.interpolate import make_interp_spline

np.set_printoptions(suppress=True, precision=4)


def _load_tracik_solver_class():
    source_dir = os.environ.get(
        "TRACIKPY_SOURCE",
        "/home/ubuntu/lz/22.07/TCB_SDK/example/tracikpy_source",
    )
    if source_dir:
        source_path = Path(source_dir)
        if source_path.is_dir():
            source_s = str(source_path)
            if source_s not in sys.path:
                sys.path.insert(0, source_s)

    try:
        from tracikpy import TracIKSolver
    except Exception as e:
        raise ImportError(
            "Failed to import tracikpy.TracIKSolver. "
            "Set TRACIKPY_SOURCE to the tracikpy_source directory, and make sure "
            "its native extension is built for the Python version running this node. "
            f"Original error: {e}"
        ) from e
    return TracIKSolver


class TracIKRobotKinematics:
    """
    tracikpy adapter with the same fkine/ikine surface used by RobotKinematics.

    Inputs/outputs stay in degrees for the teleop node, while tracikpy itself
    receives radians. FK/IK are calculated from base_frame to end_frame.
    """

    def __init__(self, urdf_path: str, base_frame: str = None, end_frame: str = None):
        self.base_frame = base_frame
        self.end_frame = end_frame
        timeout = float(os.environ.get("TRACIK_TIMEOUT_SEC", "0.005"))
        epsilon = float(os.environ.get("TRACIK_EPSILON", "1e-5"))
        solve_type = os.environ.get("TRACIK_SOLVE_TYPE", "Distance")

        TracIKSolver = _load_tracik_solver_class()
        self.solver = TracIKSolver(
            urdf_path,
            self.base_frame,
            self.end_frame,
            timeout=timeout,
            epsilon=epsilon,
            solve_type=solve_type,
        )
        self.n_joints = int(self.solver.number_of_joints)
        self.robot_joint_names = list(self.solver.joint_names)
        self.active_joints = list(range(self.n_joints))
        self.model = SimpleNamespace(names=list(self.robot_joint_names))

        lower, upper = self.solver.joint_limits
        self.joint_limits = {
            "lower": np.asarray(lower, dtype=np.float64),
            "upper": np.asarray(upper, dtype=np.float64),
        }

    def fkine(self, joint_angles: np.ndarray, unit: str = "degrees") -> np.ndarray:
        if len(joint_angles) != self.n_joints:
            raise ValueError(f"Expected {self.n_joints} joint angles, got {len(joint_angles)}")
        if unit == "degrees":
            q_rad = np.deg2rad(joint_angles)
        elif unit == "radians":
            q_rad = np.asarray(joint_angles, dtype=np.float64)
        else:
            raise ValueError("unit must be 'degrees' or 'radians'")

        T = self.solver.fk(np.asarray(q_rad, dtype=np.float64))
        if T is None:
            raise RuntimeError("tracikpy FK failed")
        return np.asarray(T, dtype=np.float64)

    def ikine(self, T_desire: np.ndarray, q_initial: np.ndarray) -> np.ndarray:
        if len(q_initial) != self.n_joints:
            raise ValueError(f"q_initial must be a {self.n_joints}-element array")
        if T_desire.shape != (4, 4):
            raise ValueError("T_desire must be a 4x4 matrix")

        q_seed = np.deg2rad(np.asarray(q_initial, dtype=np.float64))
        lower = self.joint_limits["lower"]
        upper = self.joint_limits["upper"]
        q_seed = np.clip(q_seed, lower, upper)

        bounds = {
            "bx": float(os.environ.get("TRACIK_BOUND_X", "1e-5")),
            "by": float(os.environ.get("TRACIK_BOUND_Y", "1e-5")),
            "bz": float(os.environ.get("TRACIK_BOUND_Z", "1e-5")),
            "brx": float(os.environ.get("TRACIK_BOUND_RX", "1e-3")),
            "bry": float(os.environ.get("TRACIK_BOUND_RY", "1e-3")),
            "brz": float(os.environ.get("TRACIK_BOUND_RZ", "1e-3")),
        }
        q_solve = self.solver.ik(
            np.asarray(T_desire, dtype=np.float64),
            qinit=q_seed,
            **bounds,
        )
        if q_solve is None:
            return None
        q_solve = np.asarray(q_solve, dtype=np.float64)
        q_solve = np.clip(q_solve, lower, upper)
        return np.rad2deg(q_solve)


class RobotKinematics:
    """
    RobotKinematics 封装了TCB机械臂的正向和逆向运动学计算。

    安装依赖：
    pinocchio库:
    pip install pin==3.7.0
    (https://stack-of-tasks.github.io/pinocchio/download.html)

    主要功能:
    - fkine(joint_angles, unit='degrees'): 计算末端执行器的正向运动学, 返回4x4齐次变换矩阵
    - ikine(T_desire, q_initial): 迭代求解逆运动学, 返回满足目标位姿的关节角度解
    - ikine_retry(T_desire, random_attempts=100, full_enum=True): 多次随机或全枚举初值尝试求逆解
    - jacobian(q): 根据关节角度计算雅可比矩阵
    - straightline(T_desire, q_initial): 提供基于正逆运动学的直线轨迹插值

    构造函数参数:
    - urdf_path (str): 机械臂URDF模型文件路径
    - base_frame (str): 机械臂基座参考系名称, 用于定义运动学计算的相对坐标系。
                    通常选择机械臂的固定基座或安装平台对应的frame。
                    例如："right_tl_robot_link0" 或 "base_link"
    - end_frame (str): 机械臂末端执行器参考系名称, 用于计算末端位姿和雅可比矩阵。
                    通常选择机械臂的末端连杆或工具中心点对应的frame。
                    例如："right_tl_robot_link7" 或 "tool0"

    使用示例:
    # 创建机械臂运动学对象
    robot_kines = RobotKinematics(
        urdf_path="/path/to/robot.urdf",
        base_frame="tl_robot_link0",  # 机械臂基座
        end_frame="tl_robot_link7"    # 机械臂末端
    )

    注意:
    1. 坐标系定义采用"基座到末端"的链式结构, 正向运动学计算的是end_frame相对于base_frame的位姿
    2. 输入输出关节角度默认单位为度, 可通过unit参数切换为弧度
    3. 关节链会自动从URDF模型中提取, 无需手动指定关节数量
    """
    def __init__(
        self,
        urdf_path: str,
        base_frame: str = None,
        end_frame: str = None,
        ros_node=None,
        publish_ik_values: bool = True,
        ik_value_topic: str = "/ik_value",
    ):
        self.interpolation_points = 6 # 直线轨迹插值生成的点数
        self.base_frame = base_frame
        self.end_frame = end_frame
        self._ros_node = ros_node
        self.publish_ik_values = publish_ik_values
        self.ik_value_topic = ik_value_topic
        self.q_nominal_deg = None
        self.ik_last_stats = {}

        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        self.frame_id = self.model.getFrameId(self.end_frame)
        
        try:
            self.base_frame_id = self.model.getFrameId(base_frame)
            self.end_frame_id = self.model.getFrameId(end_frame)
            
            self.active_joints = self._get_joint_chain()
            self.n_joints = len(self.active_joints)
            self.joint_limits = self._get_joint_limits()

            # print(f"base_frame_id:{self.base_frame_id}; end_frame_id:{self.end_frame_id}")
            # print(f"✓ FK: {base_frame} → {end_frame}")
            # print(f"  Active joints ({self.n_joints}): {[self.model.names[j] for j in self.active_joints]}")
            # print(f"\n  Joint limits (degrees):")
            # for i, joint_id in enumerate(self.active_joints):
            #     joint_name = self.model.names[joint_id]
            #     lower = np.rad2deg(self.joint_limits['lower'][i])
            #     upper = np.rad2deg(self.joint_limits['upper'][i])
            #     print(f"    {i}: {joint_name:20s} [{lower:7.2f}, {upper:7.2f}]")
            
        except Exception as e:
            # print(f"✗ Error: {e}")
            raise

    def _get_joint_chain(self) -> list:
        end_joint_id = self.model.frames[self.end_frame_id].parentJoint
        base_joint_id = self.model.frames[self.base_frame_id].parentJoint
        
        joint_chain = []
        current_joint = end_joint_id
        
        while current_joint >= 0:
            if current_joint <= base_joint_id:
                break
                
            joint = self.model.joints[current_joint]
            if joint.nq > 0:
                joint_chain.insert(0, current_joint)
            
            current_joint = self.model.parents[current_joint]
        
        return joint_chain

    def _get_joint_limits(self) -> dict:
        """从URDF模型中获取活动关节的限位"""
        lower_limits = np.zeros(self.n_joints)
        upper_limits = np.zeros(self.n_joints)
        
        for i, joint_id in enumerate(self.active_joints):
            joint = self.model.joints[joint_id]
            q_idx = joint.idx_q

            if joint.nq == 2 and joint.nv == 1:
                continuous_limit_rad = np.deg2rad(
                    float(os.environ.get("TL_QP_CONTINUOUS_LIMIT_DEG", "360.0"))
                )
                lower_limits[i] = -continuous_limit_rad
                upper_limits[i] = continuous_limit_rad
            elif joint.nq == 1 and joint.nv == 1:
                lower_limits[i] = self.model.lowerPositionLimit[q_idx]
                upper_limits[i] = self.model.upperPositionLimit[q_idx]
            else:
                joint_name = self.model.names[joint_id]
                raise ValueError(
                    f"Unsupported active joint model for {joint_name}: "
                    f"nq={joint.nq}, nv={joint.nv}"
                )

            if self.n_joints == 7 and i in (0, 2, 4, 6):
                continuous_limit_rad = np.deg2rad(
                    float(os.environ.get("TL_QP_CONTINUOUS_LIMIT_DEG", "360.0"))
                )
                lower_limits[i] = min(lower_limits[i], -continuous_limit_rad)
                upper_limits[i] = max(upper_limits[i], continuous_limit_rad)
        
        return {
            'lower': lower_limits,
            'upper': upper_limits
        }

    def _apply_active_joint_limits(self, q_active: np.ndarray) -> np.ndarray:
        """将所有活动关节角（弧度）限制在 URDF 上下限内。"""
        q = np.asarray(q_active, dtype=np.float64).copy()
        lower = self.joint_limits["lower"]
        upper = self.joint_limits["upper"]
        for i in range(self.n_joints):
            q[i] = np.clip(q[i], lower[i], upper[i])
        return q

    def _constrain_delta_q_at_joint_limits(
        self,
        q_active: np.ndarray,
        delta_q: np.ndarray,
        tol: float = 1e-6,
    ) -> np.ndarray:
        """
        关节已在限位时，禁止继续朝越界方向运动；仅允许朝限位内回退。

        - 在上限且 delta_q > 0 → delta_q = 0
        - 在下限且 delta_q < 0 → delta_q = 0
        """
        dq = np.asarray(delta_q, dtype=np.float64).copy()
        lower = self.joint_limits["lower"]
        upper = self.joint_limits["upper"]
        for j in range(self.n_joints):
            if q_active[j] >= upper[j] - tol and dq[j] > 0.0:
                dq[j] = 0.0
            elif q_active[j] <= lower[j] + tol and dq[j] < 0.0:
                dq[j] = 0.0
        return dq

    def set_nominal_joints(self, q_nominal_deg):
        q_nominal_deg = np.asarray(q_nominal_deg, dtype=np.float64)
        if len(q_nominal_deg) != self.n_joints:
            raise ValueError(f"q_nominal_deg must be a {self.n_joints}-element array")
        self.q_nominal_deg = q_nominal_deg.copy()

    def _nominal_joints_rad(self, q_seed_rad: np.ndarray) -> np.ndarray:
        if self.q_nominal_deg is None:
            q_nominal_rad = np.asarray(q_seed_rad, dtype=np.float64)
        else:
            q_nominal_rad = np.deg2rad(np.asarray(self.q_nominal_deg, dtype=np.float64))
        return self._apply_active_joint_limits(q_nominal_rad)

    def _nearest_equivalent_solution(
        self,
        q_rad: np.ndarray,
        q_reference_rad: np.ndarray,
    ) -> np.ndarray:
        """Pick the equivalent +/-2pi branch closest to the reference joint state."""
        q_nearest = np.asarray(q_rad, dtype=np.float64).copy()
        q_reference_rad = np.asarray(q_reference_rad, dtype=np.float64)
        lower = self.joint_limits["lower"]
        upper = self.joint_limits["upper"]

        for j in range(self.n_joints):
            candidates = []
            for offset in (-4.0 * np.pi, -2.0 * np.pi, 0.0, 2.0 * np.pi, 4.0 * np.pi):
                value = q_nearest[j] + offset
                if lower[j] - 1e-9 <= value <= upper[j] + 1e-9:
                    candidates.append(float(np.clip(value, lower[j], upper[j])))
            if candidates:
                q_nearest[j] = min(candidates, key=lambda value: abs(value - q_reference_rad[j]))

        return q_nearest

    def _build_q_full_from_active(self, joint_angles: np.ndarray) -> np.ndarray:
        """Build a valid Pinocchio configuration from active joint angles in radians."""
        q_full = pin.neutral(self.model)

        for i, joint_id in enumerate(self.active_joints):
            joint = self.model.joints[joint_id]
            q_idx = joint.idx_q
            angle = joint_angles[i]

            if joint.nq == 2 and joint.nv == 1:
                q_full[q_idx] = np.cos(angle)
                q_full[q_idx + 1] = np.sin(angle)
            elif joint.nq == 1 and joint.nv == 1:
                q_full[q_idx] = angle
            else:
                joint_name = self.model.names[joint_id]
                raise ValueError(
                    f"Unsupported active joint model for {joint_name}: "
                    f"nq={joint.nq}, nv={joint.nv}"
                )

        return q_full

    def fkine(self, joint_angles: np.ndarray, unit: str = 'degrees') -> np.ndarray:
        """
        计算末端执行器的正向运动学

        Args:
            joint_angles(numpy.ndarray): 7个关节角度, 单位为度或弧度
            unit(str): 角度单位, 默认 'degrees'
                - 'degrees': 度
                - 'radians': 弧度
        Returns:
            4x4 numpy.ndarray, 表示末端执行器当前位姿
        """
        if len(joint_angles) != self.n_joints:
            raise ValueError(
                f"Expected {self.n_joints} joint angles for "
                f"{[self.model.names[j] for j in self.active_joints]}, "
                f"but got {len(joint_angles)}"
            )
        
        if unit == 'degrees':
            joint_angles = np.deg2rad(joint_angles)
        elif unit != 'radians':
            raise ValueError("unit must be 'degrees' or 'radians'")
        
        q_full = self._build_q_full_from_active(joint_angles)
        
        pin.forwardKinematics(self.model, self.data, q_full)
        pin.updateFramePlacements(self.model, self.data)
        
        T_world_base = self.data.oMf[self.base_frame_id]
        T_world_end = self.data.oMf[self.end_frame_id]
        
        return (T_world_base.inverse() * T_world_end).homogeneous

    def ikine(self, T_desire: np.ndarray, q_initial: np.ndarray) -> np.ndarray:
        """
        使用二次规划(QP)求解逆运动学
        
        Args:
            T_desire: 4x4 目标位姿矩阵
            q_initial: 初始关节角 (单位: 度)
            
        Returns:
            np.ndarray: 关节角数组 (单位: 度)，若无解则返回 None
        """
        # 1. 初始化参数
        q_seed = np.deg2rad(np.asarray(q_initial, dtype=np.float64))
        q_active = self._apply_active_joint_limits(q_seed)
        q_min = self.joint_limits['lower']
        q_max = self.joint_limits['upper']
        q_nominal = self._nominal_joints_rad(q_seed)
        
        max_iter = int(os.environ.get("TL_QP_IK_MAX_ITER", "120"))
        tol = float(os.environ.get("TL_QP_IK_POS_TOL", "1e-4"))
        rot_tol = float(os.environ.get("TL_QP_IK_ROT_TOL", "1e-4"))
        lambd = float(os.environ.get("TL_QP_IK_DAMPING", "1e-8"))
        seed_weight = float(os.environ.get("TL_QP_IK_SEED_WEIGHT", "1e-5"))
        nominal_weight = float(os.environ.get("TL_QP_IK_NOMINAL_WEIGHT", "0.0"))
        max_step = np.deg2rad(float(os.environ.get("TL_QP_IK_MAX_STEP_DEG", "20.0")))
        
        A = sparse.eye(self.n_joints, format='csc')
        
        # 用于记录最终是否成功的标志
        success = False
        last_pos_err = float("inf")
        last_rot_err = float("inf")
        last_sigma_min = float("nan")
        last_sigma_max = float("nan")

        for i in range(max_iter):
            # 2. 正向运动学获取当前末端位姿
            T_current = self.fkine(q_active, 'radians')
            Pe = T_current[:3, 3]
            Re = T_current[:3, :3]
            Pd = T_desire[:3, 3]
            Rd = T_desire[:3, :3]

            # 3. 计算位姿误差 (Cartesian Error)
            delta_p = Pd - Pe
            R_err = Rd @ Re.T
            delta_theta = self.rotation_matrix_to_vector(R_err)
            
            # 姿态误差缩放 (采用类似轴角误差的表示)
            if np.linalg.norm(delta_theta) < 1e-9:
                delta_r = np.zeros(3)
            else:
                delta_r = delta_theta / np.linalg.norm(delta_theta) * 2 * np.arctan(np.linalg.norm(delta_theta))
            
            # 转换到参考坐标系 (通常是 base)
            R_world_base = self.data.oMf[self.base_frame_id].rotation
            dx = np.hstack((R_world_base @ delta_p, R_world_base @ delta_r))

            # 4. 精度判定：如果当前误差已小于阈值，标记成功并跳出
            last_pos_err = float(np.linalg.norm(delta_p))
            last_rot_err = float(np.linalg.norm(delta_r))
            if last_pos_err < tol and last_rot_err < rot_tol:
                success = True
                break

            # 5. 构建 QP 矩阵
            # Objective: min 0.5 * dq^T * (J^T*J + lambda*I) * dq - (dx^T * J) * dq
            J = self.jacobian(q_active, 'radians')
            singular_values = np.linalg.svd(J, compute_uv=False)
            last_sigma_min = float(np.min(singular_values)) if singular_values.size else 0.0
            last_sigma_max = float(np.max(singular_values)) if singular_values.size else 0.0

            P_dense = (
                J.T @ J
                + (lambd + seed_weight + nominal_weight) * np.eye(self.n_joints)
            )
            c = (
                -J.T @ dx
                + seed_weight * (q_active - q_seed)
                + nominal_weight * (q_active - q_nominal)
            )
            P = sparse.triu(sparse.csc_matrix(P_dense), format="csc")

            # 约束条件: q_min - q_curr <= dq <= q_max - q_curr
            # 限制单步步长 max_step，防止迭代震荡
            lb = np.maximum(q_min - q_active, -max_step)
            ub = np.minimum(q_max - q_active, max_step)

            # 6. 求解 QP
            prob = osqp.OSQP()
            prob.setup(P, c, A, lb, ub, verbose=False, warm_start=False)
            res = prob.solve()

            if res.info.status == 'solved':
                q_active += res.x
                q_active = self._apply_active_joint_limits(q_active)
            else:
                # 如果某一步 QP 无法求解，直接判定失败
                self.ik_last_stats = {
                    "success": False,
                    "status": res.info.status,
                    "iterations": i + 1,
                    "pos_err": last_pos_err,
                    "rot_err": last_rot_err,
                    "sigma_min": last_sigma_min,
                    "sigma_max": last_sigma_max,
                    "damping": lambd,
                }
                return None

        # 7. 最终校验
        # 即使迭代完成，也必须验证最后的位姿是否真的达到了目标
        q_active = self._nearest_equivalent_solution(q_active, q_seed)
        T_final = self.fkine(q_active, 'radians')
        final_p_err = np.linalg.norm(T_desire[:3, 3] - T_final[:3, 3])
        final_r_err = np.arccos(
            np.clip((np.trace(T_desire[:3, :3] @ T_final[:3, :3].T) - 1) / 2, -1.0, 1.0)
        )

        self.ik_last_stats = {
            "success": bool(success or (final_p_err <= 0.001 and final_r_err <= 0.002)),
            "iterations": i + 1 if max_iter > 0 else 0,
            "pos_err": float(final_p_err),
            "rot_err": float(final_r_err),
            "sigma_min": last_sigma_min,
            "sigma_max": last_sigma_max,
            "damping": lambd,
        }

        # 如果位置误差 > 1mm 或 角度误差 > 0.1度 (约0.0017rad)，认为无解
        if final_p_err > 0.001 or final_r_err > 0.002:
            return None

        return np.rad2deg(q_active)

    def ikine_retry(self, T_desire: np.ndarray, random_attempts=100, full_enum=True) -> np.ndarray:
        """
        多次随机或全枚举初值尝试求逆解

        Args:
            T_desire(numpy.ndarray): 4x4目标位姿的齐次变换矩阵
            random_attempts(int): 随机尝试次数, 默认100
            full_enum(bool): 若随机失败, 是否进行全枚举尝试
        
        Returns:
            关节角数组(单位度)或 None(无解)
        """
        for _ in range(random_attempts):
            # 在每个关节的限位范围内随机生成初值
            q_init = np.zeros(self.n_joints)
            for j in range(self.n_joints):
                lower = np.rad2deg(self.joint_limits['lower'][j])
                upper = np.rad2deg(self.joint_limits['upper'][j])
                # 在限位范围的中间80%区域内随机
                margin = (upper - lower) * 0.1
                q_init[j] = np.random.uniform(lower + margin, upper - margin)
            
            q_solve = self.ikine(T_desire, q_init)
            if q_solve is not None:
                return q_solve
        
        if full_enum:
            # 枚举策略：在关节限位的几个特征点组合
            # 为每个关节生成特征点：下限、中点、上限
            feature_points = []
            for j in range(self.n_joints):
                lower = np.rad2deg(self.joint_limits['lower'][j])
                upper = np.rad2deg(self.joint_limits['upper'][j])
                mid = (lower + upper) / 2
                feature_points.append([lower, mid, upper])
            
            # 只枚举部分组合以避免计算爆炸（3^7 = 2187种）
            # 可以根据需要调整枚举策略
            all_combos = product(*feature_points)
            for q_init in all_combos:
                q_solve = self.ikine(T_desire, np.array(q_init))
                if q_solve is not None:
                    return q_solve
        
        return None

    def straightline(self, T_desire, q_initial):
        """
        生成从初始关节角度到目标位姿的直线轨迹，并返回对应的关节空间轨迹

        参数:
            T_desire (numpy.ndarray): 4x4 齐次变换矩阵，表示期望的末端位姿
            q_initial (list[float]): 初始关节角度（角度）

        返回:
            list[list[float]]: 插值后的关节角度轨迹，每个元素是 self.n_joints 个关节角度的列表

        异常:
            ValueError: 当 IK 求解失败，或关节角度超出范围时抛出。
        """
        T_start = self.fkine(q_initial)
        p_start = T_start[:3, 3]
        p_desire = T_desire[:3, 3]

        R_start = T_start[:3, :3]
        R_desire = T_desire[:3, :3]
        quat_start = Rotation.from_matrix(R_start).as_quat()
        quat_desire = Rotation.from_matrix(R_desire).as_quat()

        alpha = np.linspace(0, 1, self.interpolation_points)
        T_list = []

        for a in alpha:
            pos = (1 - a) * p_start + a * p_desire
            quat = self.slerp(quat_start, quat_desire, a)
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat(quat).as_matrix()
            T[:3, 3] = pos
            T_list.append(T)

        q_list = []
        q_current = q_initial.copy()
        for T in T_list:
            q = self.ikine(T, q_current)

            if q is None:
                raise ValueError(f"IK failed at T = \n{T}")
            q_list.append([round(val, 4) for val in q])
            q_current = q

        q_array = np.array(q_list)
        for i in range(self.n_joints):
            lower = np.rad2deg(self.joint_limits['lower'][i])
            upper = np.rad2deg(self.joint_limits['upper'][i])
            q_array[:, i] = self.unwrap_angles(q_array[:, i])
            if np.any(q_array[:, i] < lower) or np.any(q_array[:, i] > upper):
                raise ValueError(f"Joint {i+1} out of range: {lower}° to {upper}°")

        return [[round(val, 4) for val in q] for q in q_array.tolist()]
    
    def spline(self, T_list, q_initial, method='cubic'):
        if method == 'quintic':
            if len(T_list) < 6:
                raise ValueError("Quintic requires ≥6 points.")
            spline_args = {"k": 5, "bc_type": ([(1, 0.0), (2, 0.0)], [(1, 0.0), (2, 0.0)])}
        elif method == 'cubic':
            spline_args = {"k": 3, "bc_type": ([(1, 0.0)], [(1, 0.0)])}
        else:
            raise ValueError(f"Unknown method: {method}")

        positions = [T[:3, 3] for T in T_list]
        rotations = [T[:3, :3] for T in T_list]
        t = np.linspace(0, 1, len(T_list))
        cs_x = make_interp_spline(t, [p[0] for p in positions], **spline_args)
        cs_y = make_interp_spline(t, [p[1] for p in positions], **spline_args)
        cs_z = make_interp_spline(t, [p[2] for p in positions], **spline_args)

        quat_start = Rotation.from_matrix(rotations[0]).as_quat()
        quat_end = Rotation.from_matrix(rotations[-1]).as_quat()

        alpha = np.linspace(0, 1, len(T_list) * 10)
        quats_interp = [self.slerp(quat_start, quat_end, a) for a in alpha]

        T_interp = []
        for i, a in enumerate(alpha):
            pos = np.array([cs_x(a), cs_y(a), cs_z(a)])
            R_mat = Rotation.from_quat(quats_interp[i]).as_matrix()
            T = np.eye(4)
            T[:3, :3] = R_mat
            T[:3, 3] = pos
            T_interp.append(T)

        q_list = []
        q_current = q_initial.copy()
        for T in T_interp:
            q = self.ikine(T, q_current)
            if q is None:
                raise ValueError(f"IK failed at T = \n{T}")
            q_list.append([round(val, 4) for val in q])
            q_current = q

        return q_list
    
    def jacobian(self, q: np.ndarray, unit: str = 'degrees') -> np.ndarray:
        """
        求解雅可比矩阵

        Args:
            q(numpy.ndarray): 7个关节角度, 单位为度或弧度
            unit(str): 角度单位, 默认 'degrees'
                - 'degrees': 度
                - 'radians': 弧度

        Returns:
            雅可比矩阵
        """
        if unit == 'degrees':
            q = np.deg2rad(q)
        elif unit != 'radians':
            raise ValueError("unit must be 'degrees' or 'radians'")
        
        q_full = self._build_q_full_from_active(q)

        pin.forwardKinematics(self.model, self.data, q_full)
        pin.updateFramePlacements(self.model, self.data)
        
        J_full = pin.computeFrameJacobian(
            self.model, 
            self.data, 
            q_full, 
            self.frame_id, 
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )

        J_active = np.zeros((6, self.n_joints))
        for j, joint_id in enumerate(self.active_joints):
            v_idx = self.model.joints[joint_id].idx_v
            J_active[:, j] = J_full[:, v_idx]
        return J_active

    @staticmethod
    def rotation_matrix_to_vector(R, eps=1e-4):
        tr = np.trace(R)
        tr = max(min(tr, 3), -1)
        theta = np.arccos((tr - 1) / 2)

        if np.abs(theta) < np.finfo(float).eps:
            return np.zeros(3)
        elif np.abs(theta - np.pi) < eps:
            v = np.zeros(3)
            v[0] = np.sqrt(max(R[0, 0] + 1, 0)) / 2.0
            v[1] = np.sqrt(max(R[1, 1] + 1, 0)) / 2.0
            v[2] = np.sqrt(max(R[2, 2] + 1, 0)) / 2.0
            if R[2, 1] - R[1, 2] < 0:
                v[0] = -v[0]
            if R[0, 2] - R[2, 0] < 0:
                v[1] = -v[1]
            if R[1, 0] - R[0, 1] < 0:
                v[2] = -v[2]
            norm_v = np.linalg.norm(v)
            return theta * v / norm_v if norm_v > np.finfo(float).eps else np.zeros(3)
        else:
            return (theta / (2 * np.sin(theta))) * np.array([
                R[2, 1] - R[1, 2],
                R[0, 2] - R[2, 0],
                R[1, 0] - R[0, 1]
            ])

    @staticmethod
    def normalize_angle(theta):
        return (theta + np.pi) % (2 * np.pi) - np.pi

    @staticmethod
    def saturate_angle(theta, min_val, max_val):
        return np.clip(theta, min_val, max_val)

    @staticmethod
    def adaptive_lambda(lamda0, segmal_min, segmal_max):
        if segmal_min == 0:
            min_max = 1000
        else:
            min_max = segmal_max / segmal_min
        if segmal_min < min_max:
            return -lamda0 * np.sin(2 * segmal_max ** 2 / np.pi * segmal_min) + lamda0
        else:
            return 0

    @staticmethod
    def svd_pinv_set(segmal, lamda_val):
        return 0 if segmal < 1e-3 else segmal / (segmal ** 2 + lamda_val ** 2)

    def svd_pinv(self, J):
        U, S, Vt = np.linalg.svd(J)
        V = Vt.T
        Ut = U.T
        segmal_min = np.min(S)
        segmal_max = np.max(S)
        lamda0 = 0.01
        lamdas = self.adaptive_lambda(lamda0, segmal_min, segmal_max)

        Sk = np.zeros((V.shape[1], U.shape[0]))
        for i in range(len(S)):
            Sk[i, i] = self.svd_pinv_set(S[i], lamdas)
        return V @ Sk @ Ut

    @staticmethod
    def slerp(q0, q1, t):
        q0 = np.array(q0, dtype=np.float64)
        q1 = np.array(q1, dtype=np.float64)
        dot = np.dot(q0, q1)
        if dot < 0.0:
            q1 = -q1
            dot = -dot
        if dot > 0.9995:
            return (q0 + t * (q1 - q0)) / np.linalg.norm(q0 + t * (q1 - q0))
        theta_0 = np.arccos(dot)
        sin_theta_0 = np.sin(theta_0)
        theta = theta_0 * t
        sin_theta = np.sin(theta)
        s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
        s1 = sin_theta / sin_theta_0
        return (s0 * q0 + s1 * q1) / np.linalg.norm(s0 * q0 + s1 * q1)

    @staticmethod
    def unwrap_angles(angles):
        angles = np.array(angles)
        return np.unwrap(angles * np.pi / 180) * 180 / np.pi
