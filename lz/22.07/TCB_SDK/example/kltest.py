#!/usr/bin/env python3
"""
kltest.py

IK 求解器质量综合测试，分两部分：

  [离线] 不连机械臂，纯数学验证
    1. FK→IK 往返误差测试   —— 随机采样关节角，看逆解后再正解的位姿偏差
    2. IK 成功率 vs 初始值   —— 相同目标、不同初始值，统计收敛率
    3. ikine vs ikine_retry  —— 成功率与耗时对比
    4. 奇异/边界附近可靠性    —— 在关节限位附近采样

  [在线] 需连接机械臂 (192.0.2.13)
    5. 从当前位姿出发，IK 解算后发到机械臂执行，确认是否抖动/偏移
"""

import os, sys, time
import numpy as np
from scipy.spatial.transform import Rotation

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(current_dir, '..')))
sys.path.append(os.path.abspath(os.path.join(current_dir, '..', 'utils')))

import tl_kinematics
from robotarm_sdk import RobotArmSDK
from utils.robotarm_function import RobotArmFunction

# ─── 配置 ────────────────────────────────────────────────────────────────
URDF_PATH  = os.path.join(current_dir, '../models/TCB710_06N_urdf/urdf/TCB710_06N_urdf.urdf')
BASE_FRAME = "tl_robot_link0"
END_FRAME  = "tl_robot_link_end"

ROBOT_IP   = "192.0.2.13"
PORT_6001  = 6001
PORT_7000  = 7000
SPEED      = 30
# ─────────────────────────────────────────────────────────────────────────


def pose_error(T1: np.ndarray, T2: np.ndarray):
    """返回 (位置误差mm, 旋转误差deg)"""
    pos_err = np.linalg.norm(T1[:3, 3] - T2[:3, 3]) * 1000.0
    dR = T1[:3, :3].T @ T2[:3, :3]
    angle_err = np.degrees(np.arccos(
        np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)
    ))
    return pos_err, angle_err


def sep(title=""):
    width = 60
    if title:
        pad = (width - len(title) - 2) // 2
        print("=" * pad + f" {title} " + "=" * (width - pad - len(title) - 2))
    else:
        print("=" * width)


# ═══════════════════════════════════════════════════════════════
#  离线测试
# ═══════════════════════════════════════════════════════════════

class OfflineIKTest:
    def __init__(self):
        self.robot = tl_kinematics.RobotKinematics(URDF_PATH, BASE_FRAME, END_FRAME)
        n = self.robot.n_joints
        self.n_joints = n
        self.lower = np.degrees(self.robot.joint_limits['lower'])
        self.upper = np.degrees(self.robot.joint_limits['upper'])
        self.q_zero = np.zeros(n)
        print(f"已加载 URDF，关节数: {n}")
        print(f"关节限位 (度):")
        for i in range(n):
            print(f"  J{i+1}: [{self.lower[i]:8.2f}, {self.upper[i]:8.2f}]")
        print()

    def _random_q(self, rng=None):
        if rng is None:
            rng = np.random
        return np.array([
            rng.uniform(self.lower[i], self.upper[i])
            for i in range(self.n_joints)
        ])

    # ── Test 1: FK→IK 往返误差 ──────────────────────────────────
    def test_roundtrip(self, n_samples=50, seed=42):
        sep("Test 1: FK→IK 往返误差")
        rng = np.random.default_rng(seed)
        pos_errs, rot_errs, failures = [], [], 0
        t_total = 0.0

        for i in range(n_samples):
            q_gt = self._random_q(rng)
            T_target = self.robot.fkine(q_gt)

            t0 = time.perf_counter()
            q_ik = self.robot.ikine(T_target, self.q_zero)
            t_total += time.perf_counter() - t0

            if q_ik is None:
                failures += 1
                continue

            T_back = self.robot.fkine(q_ik)
            pe, re = pose_error(T_target, T_back)
            pos_errs.append(pe)
            rot_errs.append(re)

        success = n_samples - failures
        print(f"采样数: {n_samples}  成功: {success}  失败: {failures}  "
              f"成功率: {success/n_samples*100:.1f}%")
        if pos_errs:
            print(f"位置误差 (mm): mean={np.mean(pos_errs):.4f}  "
                  f"max={np.max(pos_errs):.4f}  std={np.std(pos_errs):.4f}")
            print(f"旋转误差 (deg): mean={np.mean(rot_errs):.4f}  "
                  f"max={np.max(rot_errs):.4f}  std={np.std(rot_errs):.4f}")
        print(f"平均IK耗时: {t_total/n_samples*1000:.2f} ms/次")
        print()

    # ── Test 2: 不同初始值对同一目标的IK稳定性 ─────────────────────
    def test_init_sensitivity(self, n_trials=30, seed=7):
        sep("Test 2: 初始值敏感性 (固定目标，随机初始)")
        rng = np.random.default_rng(seed)

        q_target = np.array([10., -20., 15., 30., -10., 5., 0.])[:self.n_joints]
        T_target = self.robot.fkine(q_target)
        print(f"目标关节角 (度): {np.round(q_target, 2)}")
        print(f"目标位置   (mm): x={T_target[0,3]*1000:.2f}  "
              f"y={T_target[1,3]*1000:.2f}  z={T_target[2,3]*1000:.2f}")

        solutions, failures = [], 0
        for _ in range(n_trials):
            q_init = self._random_q(rng)
            q_ik = self.robot.ikine(T_target, q_init)
            if q_ik is None:
                failures += 1
            else:
                pe, re = pose_error(T_target, self.robot.fkine(q_ik))
                solutions.append((q_ik, pe, re))

        success = len(solutions)
        print(f"尝试次数: {n_trials}  成功: {success}  失败: {failures}  "
              f"成功率: {success/n_trials*100:.1f}%")
        if solutions:
            pos_errs = [s[1] for s in solutions]
            rot_errs = [s[2] for s in solutions]
            all_q = np.array([s[0] for s in solutions])
            print(f"位置误差 (mm): mean={np.mean(pos_errs):.4f}  max={np.max(pos_errs):.4f}")
            print(f"旋转误差 (deg): mean={np.mean(rot_errs):.4f}  max={np.max(rot_errs):.4f}")
            print(f"解的关节角标准差 (deg，越大表示多解越分散):")
            for i in range(self.n_joints):
                print(f"  J{i+1}: std={np.std(all_q[:, i]):.3f}")
        print()

    # ── Test 3: ikine vs ikine_retry 对比 ───────────────────────
    def test_ikine_vs_retry(self, n_samples=30, seed=21):
        sep("Test 3: ikine vs ikine_retry 对比")
        rng = np.random.default_rng(seed)

        r_ikine = {"ok": 0, "fail": 0, "pos_err": [], "time": 0.0}
        r_retry  = {"ok": 0, "fail": 0, "pos_err": [], "time": 0.0}

        for _ in range(n_samples):
            q_gt = self._random_q(rng)
            T_target = self.robot.fkine(q_gt)

            t0 = time.perf_counter()
            q1 = self.robot.ikine(T_target, self.q_zero)
            r_ikine["time"] += time.perf_counter() - t0
            if q1 is not None:
                r_ikine["ok"] += 1
                pe, _ = pose_error(T_target, self.robot.fkine(q1))
                r_ikine["pos_err"].append(pe)
            else:
                r_ikine["fail"] += 1

            t0 = time.perf_counter()
            q2 = self.robot.ikine_retry(T_target)
            r_retry["time"] += time.perf_counter() - t0
            if q2 is not None:
                r_retry["ok"] += 1
                pe, _ = pose_error(T_target, self.robot.fkine(q2))
                r_retry["pos_err"].append(pe)
            else:
                r_retry["fail"] += 1

        for name, r in [("ikine      ", r_ikine), ("ikine_retry", r_retry)]:
            avg_pe = np.mean(r["pos_err"]) if r["pos_err"] else float('nan')
            avg_t  = r["time"] / n_samples * 1000
            print(f"{name}: 成功率={r['ok']/n_samples*100:.1f}%  "
                  f"平均位置误差={avg_pe:.4f} mm  平均耗时={avg_t:.1f} ms")
        print()

    # ── Test 4: 关节限位附近可靠性 ──────────────────────────────
    def test_near_limits(self, margin_ratio=0.05):
        sep("Test 4: 关节限位边界附近可靠性")
        margin = (self.upper - self.lower) * margin_ratio
        cases = {
            "全零位": self.q_zero,
            "接近下限": self.lower + margin,
            "接近上限": self.upper - margin,
            "交替上下限": np.where(
                np.arange(self.n_joints) % 2 == 0,
                self.lower + margin,
                self.upper - margin
            ),
        }
        for name, q in cases.items():
            T = self.robot.fkine(q)
            q_ik = self.robot.ikine(T, self.q_zero)
            if q_ik is None:
                result = "IK 失败"
            else:
                pe, re = pose_error(T, self.robot.fkine(q_ik))
                result = f"位置误差={pe:.4f}mm  旋转误差={re:.4f}°"
            print(f"  [{name}]  {result}")
        print()

    def run_all(self):
        sep("离线 IK 质量测试")
        print()
        self.test_roundtrip()
        self.test_init_sensitivity()
        self.test_ikine_vs_retry()
        self.test_near_limits()


# ═══════════════════════════════════════════════════════════════
#  在线测试（需连接机械臂）
# ═══════════════════════════════════════════════════════════════

class OnlineIKTest:
    def __init__(self):
        self.robot = tl_kinematics.RobotKinematics(URDF_PATH, BASE_FRAME, END_FRAME)
        self.arm6001 = RobotArmSDK(ROBOT_IP, PORT_6001, 0)
        self.arm7000 = RobotArmSDK(ROBOT_IP, PORT_7000, 0)
        self.func    = RobotArmFunction()
        self.arm6001.connect()
        self.arm7000.connect()
        self.func.robot_init_repeat(self.arm6001, SPEED)

    # ── Test 5: 读取当前位姿，用IK验算，发回机械臂 ─────────────────
    def test_current_pose_roundtrip(self):
        sep("Test 5: 在线 FK→IK 往返（发送验证）")

        q_current_deg = self.arm6001.currentpos_inquiry(0)
        print(f"当前关节角 (deg): {[round(v,3) for v in q_current_deg]}")

        T_fk = self.robot.fkine(np.array(q_current_deg))
        pos = T_fk[:3, 3] * 1000
        rz, ry, rx = Rotation.from_matrix(T_fk[:3, :3]).as_euler('zyx', degrees=True)
        print(f"FK 末端位置 (mm): x={pos[0]:.2f}  y={pos[1]:.2f}  z={pos[2]:.2f}")
        print(f"FK 末端姿态 (deg): rx={rx:.3f}  ry={ry:.3f}  rz={rz:.3f}")

        q_ik = self.robot.ikine(T_fk, np.array(q_current_deg))
        if q_ik is None:
            print("[FAIL] IK 无解，跳过发送")
            return
        pe, re = pose_error(T_fk, self.robot.fkine(q_ik))
        print(f"IK 解算误差: 位置={pe:.4f}mm  旋转={re:.4f}°")
        print(f"IK 关节角 (deg): {[round(v,3) for v in q_ik]}")

        # 往返偏差较大则拒绝发送
        if pe > 1.0 or re > 0.5:
            print(f"[WARN] 误差超阈值，不发送到机械臂")
            return

        print("发送 IK 结果到机械臂（应几乎原地不动）...")
        self.arm6001.jobsend_done("tlibot")
        self.arm7000.motion_control([q_ik.tolist()], coord="ACS")
        time.sleep(3)

        q_after_deg = self.arm6001.currentpos_inquiry(0)
        diff = np.array(q_after_deg) - np.array(q_current_deg)
        print(f"执行前后关节角差 (deg): {[round(v,3) for v in diff]}")
        print(f"最大偏移: {np.max(np.abs(diff)):.3f}°")
        print()

    # ── Test 6: 微小笛卡尔偏移，IK解算后执行 ──────────────────────
    def test_small_cartesian_offset(self):
        sep("Test 6: 微小笛卡尔偏移执行验证 (+20mm Z)")

        q_current_deg = self.arm6001.currentpos_inquiry(0)
        T_start = self.robot.fkine(np.array(q_current_deg))

        T_target = T_start.copy()
        T_target[2, 3] += 0.020  # Z 方向 +20 mm

        q_ik = self.robot.ikine(T_target, np.array(q_current_deg))
        if q_ik is None:
            q_ik = self.robot.ikine_retry(T_target)
        if q_ik is None:
            print("[FAIL] IK 无解")
            return

        pe, re = pose_error(T_target, self.robot.fkine(q_ik))
        print(f"IK 解算误差: 位置={pe:.4f}mm  旋转={re:.4f}°")
        print(f"IK 关节角 (deg): {[round(v,3) for v in q_ik]}")

        if pe > 2.0:
            print("[WARN] 误差过大，不发送")
            return

        print("执行 +20mm Z 偏移...")
        self.arm6001.jobsend_done("tlibot")
        self.arm7000.motion_control([q_ik.tolist()], coord="ACS")
        time.sleep(3)

        print("返回原始位置...")
        self.arm6001.jobsend_done("tlibot")
        self.arm7000.motion_control([q_current_deg], coord="ACS")
        time.sleep(3)
        print()

    def shutdown(self):
        try:
            self.func.robot_stop(self.arm6001)
        except Exception:
            pass
        self.arm6001.disconnect()
        self.arm7000.disconnect()

    def run_all(self):
        sep("在线 IK 质量测试")
        print()
        try:
            self.test_current_pose_roundtrip()
            self.test_small_cartesian_offset()
        finally:
            self.shutdown()


# ═══════════════════════════════════════════════════════════════
#  main
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="IK 求解器质量测试")
    parser.add_argument('--online', action='store_true',
                        help="同时运行在线测试（需连接 192.0.2.13）")
    args = parser.parse_args()

    # 离线测试（无需机械臂）
    offline = OfflineIKTest()
    offline.run_all()

    # 在线测试（可选）
    if args.online:
        online = OnlineIKTest()
        online.run_all()
    else:
        sep()
        print("提示: 加 --online 参数可连接机械臂做在线验证")
        sep()
