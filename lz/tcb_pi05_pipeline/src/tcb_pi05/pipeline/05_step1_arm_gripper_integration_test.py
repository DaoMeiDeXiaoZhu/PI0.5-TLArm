#!/usr/bin/env python3
"""
第一步联合测试：

1. 机械臂回到当前起始位（HOME 记录）
2. 夹爪打开
3. 机械臂执行一次“小幅前进”关节动作
4. 夹爪闭合
5. 机械臂执行一次“小幅抬起”关节动作
6. 夹爪打开
7. 机械臂返回本次脚本启动时记录的 HOME 姿态

说明：
- 机械臂控制继续走 Python SDK；
- 夹爪控制继续复用已跑通的 ROS2 脚本；
- “前进 / 抬起”不直接写死成笛卡尔运动，而是让操作者在启动时指定
  两个小关节增量。这样更符合当前现场条件，也更安全。
"""

import math
import os
import re
import shlex
import subprocess
import sys
import time
from typing import List, Optional, Tuple


def ensure_python310_runtime() -> None:
    required = "libpython3.10.so.1.0"
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")

    if required in current_ld:
        return

    candidate_dirs = [
        "/home/ubuntu/miniconda3/envs/tcb705/lib",
        "/home/ubuntu/miniconda3/pkgs/python-3.10.20-h3c07f61_0_cpython/lib",
    ]

    for lib_dir in candidate_dirs:
        if os.path.exists(os.path.join(lib_dir, required)):
            new_ld = f"{lib_dir}:{current_ld}" if current_ld else lib_dir
            os.environ["LD_LIBRARY_PATH"] = new_ld

            if os.environ.get("_TCB705_PY310_BOOTSTRAPPED") != "1":
                os.environ["_TCB705_PY310_BOOTSTRAPPED"] = "1"
                os.execvpe(sys.executable, [sys.executable, *sys.argv], os.environ)
            return


ensure_python310_runtime()

import nrc_interface as nrc


ROBOT_IP = "198.51.100.15"
CONTROL_PORT = "6001"

GLOBAL_SPEED_PERCENT = 60
MOVE_VELOCITY = 60
MOVE_ACC = 20
MOVE_DEC = 20
MOVE_PL = 0

MAX_ABS_DELTA_DEG = 30.0
POSE_TOLERANCE_DEG = 0.5
POLL_INTERVAL_SEC = 0.2
MOVE_TIMEOUT_SEC = 120.0

GRIPPER_HAND = "single"
GRIPPER_ID = 1
GRIPPER_SPEED = 300
GRIPPER_POWER = 300
GRIPPER_SETTLE_SEC = 1.5

ROS_SETUP = "/opt/ros/jazzy/setup.bash"
GRIPPER_WS_SETUP = "/home/ubuntu/lz/gripper/gripper_single/install/setup.bash"
GRIPPER_SCRIPT = "/home/ubuntu/lz/gripper/ros2_gripper_control.py"


ERROR_TEXT = {
    getattr(nrc, "SUCCESS", 0): "SUCCESS",
    getattr(nrc, "RECEIVE_FAILED", -1): "RECEIVE_FAILED",
    getattr(nrc, "DISCONNECT", -2): "DISCONNECT",
    getattr(nrc, "PARAM_ERR", -3): "PARAM_ERR",
    getattr(nrc, "OPERATION_NOT_ALLOWED", -4): "OPERATION_NOT_ALLOWED",
    getattr(nrc, "EXCEPTION", -5): "EXCEPTION",
    getattr(nrc, "TIMEOUT", -6): "TIMEOUT",
}


def require_success(ret: int, step: str) -> None:
    if ret != nrc.SUCCESS:
        meaning = ERROR_TEXT.get(ret, "UNKNOWN_ERROR")
        raise RuntimeError(f"{step}失败: ret={ret} ({meaning})")


def is_success_or_allowed_nonfatal(ret: int) -> bool:
    return ret in (
        getattr(nrc, "SUCCESS", 0),
        getattr(nrc, "OPERATION_NOT_ALLOWED", -4),
    )


def vector_to_list(vec) -> List[float]:
    return [float(v) for v in vec]


def read_scalar_state(func_name: str, socket_fd: int, seed):
    func = getattr(nrc, func_name)
    result = func(socket_fd, seed)

    if not isinstance(result, list) or len(result) < 2:
        raise RuntimeError(f"{func_name} 返回格式异常: {result}")

    ret, value = result[0], result[1]
    require_success(ret, f"读取 {func_name}")
    return value


def read_current_position(socket_fd: int, coord: int, label: str) -> List[float]:
    vec = nrc.VectorDouble()
    ret = nrc.get_current_position(socket_fd, coord, vec)
    require_success(ret, f"读取{label}")

    values = vector_to_list(vec)
    if not values:
        raise RuntimeError(f"{label}为空，禁止继续。")
    if not all(math.isfinite(v) for v in values):
        raise RuntimeError(f"{label}包含非法数值: {values}")

    return values


def print_values(title: str, values: List[float], prefix: str) -> None:
    print(title)
    for idx, value in enumerate(values, start=1):
        print(f"  {prefix}{idx}: {value:.6f}")


def read_joint_soft_limits(socket_fd: int, joint_id: int) -> Optional[Tuple[float, float]]:
    param = nrc.RobotJointParam()
    ret = nrc.get_robot_joint_param(socket_fd, joint_id, param)

    if ret != nrc.SUCCESS:
        print(f"警告：读取 J{joint_id} 软件限位失败 ret={ret}")
        return None

    low = float(param.negSWLimit)
    high = float(param.posSWLimit)

    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        print(f"警告：J{joint_id} 软件限位无效 [{low}, {high}]")
        return None

    return low, high


def validate_target_pose_limits(socket_fd: int, target: List[float]) -> bool:
    all_valid = True
    for joint_id, target_value in enumerate(target, start=1):
        limits = read_joint_soft_limits(socket_fd, joint_id)
        if limits is None:
            return False

        low, high = limits
        if not (low <= target_value <= high):
            print(
                f"目标 J{joint_id}={target_value:.6f}° 超出软件限位 "
                f"[{low:.6f}, {high:.6f}]"
            )
            all_valid = False

    return all_valid


def build_movej(target: List[float]):
    cmd = nrc.MoveCmd()
    cmd.targetPosType = nrc.PosType_data
    cmd.targetPosValue.resize(len(target))

    for i, value in enumerate(target):
        cmd.targetPosValue[i] = value

    cmd.coord = 0
    cmd.velocity = MOVE_VELOCITY
    cmd.acc = MOVE_ACC
    cmd.dec = MOVE_DEC
    cmd.pl = MOVE_PL
    return cmd


def send_movej(socket_fd: int, target: List[float], name: str) -> None:
    ret = nrc.robot_movej(socket_fd, build_movej(target))
    require_success(ret, name)


def wait_until_pose_reached(
    socket_fd: int,
    target_pose: List[float],
    movement_name: str,
    tolerance_deg: float = POSE_TOLERANCE_DEG,
    timeout_sec: float = MOVE_TIMEOUT_SEC,
) -> bool:
    start_time = time.time()
    last_print_time = -1.0

    print(f"\n开始等待{movement_name}完成：")
    print(f"  整体到位容差：所有关节误差均不超过 ±{tolerance_deg:.3f}°")

    while True:
        current_pose = read_current_position(socket_fd, 0, "当前关节坐标")

        if len(current_pose) != len(target_pose):
            raise RuntimeError(
                f"当前关节数量 {len(current_pose)} 与目标关节数量 "
                f"{len(target_pose)} 不一致"
            )

        errors = [
            target_value - current_value
            for current_value, target_value in zip(current_pose, target_pose)
        ]
        max_error = max(abs(error) for error in errors)
        max_joint_id = max(
            range(len(errors)),
            key=lambda index: abs(errors[index]),
        ) + 1
        elapsed = time.time() - start_time

        if elapsed - last_print_time >= 0.4 or max_error <= tolerance_deg:
            print(
                f"\r  最大误差: J{max_joint_id} {max_error:8.4f}° | "
                f"耗时: {elapsed:6.1f}s",
                end="",
                flush=True,
            )
            last_print_time = elapsed

        if max_error <= tolerance_deg:
            print(f"\n{movement_name}已到位。")
            return True

        if elapsed >= timeout_sec:
            print(f"\n{movement_name}等待超时，当前未确认到位。")
            return False

        time.sleep(POLL_INTERVAL_SEC)


def parse_joint_delta(joint_count: int, label: str) -> Tuple[int, float]:
    print(f"\n配置“{label}”动作。")
    print(f"只允许单关节小幅动作，建议绝对值不超过 {MAX_ABS_DELTA_DEG:.1f}°。")

    raw_joint = input(f"请输入 {label} 使用的关节编号 [1-{joint_count}]: ").strip()
    if not raw_joint.isdigit():
        raise RuntimeError(f"{label}关节编号无效。")

    joint_id = int(raw_joint)
    if not 1 <= joint_id <= joint_count:
        raise RuntimeError(f"{label}关节编号超出范围。")

    raw_delta = input(
        f"请输入 {label} 的关节增量（单位度，建议范围 -{MAX_ABS_DELTA_DEG:.1f} 到 "
        f"{MAX_ABS_DELTA_DEG:.1f}）: "
    ).strip()

    try:
        delta = float(raw_delta)
    except ValueError as exc:
        raise RuntimeError(f"{label}关节增量不是数字。") from exc

    if not math.isfinite(delta) or delta == 0.0:
        raise RuntimeError(f"{label}关节增量无效。")

    if abs(delta) > MAX_ABS_DELTA_DEG:
        raise RuntimeError(
            f"{label}关节增量过大：{delta:.3f}°，超过限制 {MAX_ABS_DELTA_DEG:.1f}°。"
        )

    return joint_id, delta


def build_relative_target(
    socket_fd: int,
    base_pose: List[float],
    joint_id: int,
    delta_deg: float,
) -> List[float]:
    target = base_pose.copy()
    target[joint_id - 1] += delta_deg

    limits = read_joint_soft_limits(socket_fd, joint_id)
    if limits is None:
        raise RuntimeError(f"无法读取 J{joint_id} 软件限位。")

    low, high = limits
    if not (low <= target[joint_id - 1] <= high):
        raise RuntimeError(
            f"目标 J{joint_id}={target[joint_id - 1]:.6f}° 超出软件限位 "
            f"[{low:.6f}, {high:.6f}]"
        )

    return target


def confirm_or_abort(token: str, prompt: str) -> None:
    value = input(prompt).strip()
    if value != token:
        raise RuntimeError(f"确认字符串不匹配，期望 {token}。")


def run_gripper_command(args: List[str], step: str) -> str:
    quoted_args = " ".join(shlex.quote(arg) for arg in args)
    shell_cmd = (
        f"source {shlex.quote(ROS_SETUP)} && "
        f"source {shlex.quote(GRIPPER_WS_SETUP)} && "
        f"/usr/bin/python3 {shlex.quote(GRIPPER_SCRIPT)} {quoted_args}"
    )
    result = subprocess.run(
        ["bash", "-lc", shell_cmd],
        text=True,
        capture_output=True,
    )

    stdout = result.stdout.strip()
    stderr = result.stderr.strip()

    if stdout:
        print(stdout)
    if result.returncode != 0:
        detail = stderr or stdout or "无额外输出"
        raise RuntimeError(f"{step}失败: {detail}")

    return stdout


def gripper_get_status() -> None:
    run_gripper_command(
        [
            "--hand",
            GRIPPER_HAND,
            "--gripper-id",
            str(GRIPPER_ID),
            "--get-status",
        ],
        "读取夹爪状态",
    )


def gripper_get_opening_value() -> float:
    output = run_gripper_command(
        [
            "--hand",
            GRIPPER_HAND,
            "--gripper-id",
            str(GRIPPER_ID),
            "--get-opening",
        ],
        "读取夹爪开度",
    )
    match = re.search(r"opening=([-+]?[0-9]*\.?[0-9]+)", output)
    if match is None:
        raise RuntimeError(f"无法解析夹爪开度: {output or '无输出'}")
    opening = float(match.group(1))
    if not 0.0 <= opening <= 1000.0:
        raise RuntimeError(f"夹爪开度超出有效范围: {opening}")
    return opening


def gripper_set_position(position: int) -> None:
    if not 0 <= position <= 1000:
        raise ValueError(f"夹爪目标开度必须在 0..1000，当前为 {position}")
    output = run_gripper_command(
        [
            "--hand",
            GRIPPER_HAND,
            "--gripper-id",
            str(GRIPPER_ID),
            "--position",
            str(position),
        ],
        "设置夹爪目标开度",
    )
    if "accepted=True" not in output:
        raise RuntimeError(f"夹爪目标开度未被接受: {output or '无输出'}")


def gripper_set_position_and_get_opening(position: int) -> float:
    gripper_set_position(position)
    time.sleep(0.15)
    return gripper_get_opening_value()


def gripper_open() -> None:
    output = run_gripper_command(
        [
            "--hand",
            GRIPPER_HAND,
            "--gripper-id",
            str(GRIPPER_ID),
            "--open",
            "--speed",
            str(GRIPPER_SPEED),
        ],
        "夹爪打开",
    )
    if "accepted=True" not in output:
        raise RuntimeError(f"夹爪打开未被接受: {output or '无输出'}")
    time.sleep(GRIPPER_SETTLE_SEC)


def gripper_close() -> None:
    output = run_gripper_command(
        [
            "--hand",
            GRIPPER_HAND,
            "--gripper-id",
            str(GRIPPER_ID),
            "--close",
            "--speed",
            str(GRIPPER_SPEED),
            "--power",
            str(GRIPPER_POWER),
        ],
        "夹爪闭合",
    )
    if "accepted=True" not in output:
        raise RuntimeError(f"夹爪闭合未被接受: {output or '无输出'}")
    time.sleep(GRIPPER_SETTLE_SEC)


def gripper_wait_until_opening_stable(
    timeout_sec: float = 4.0,
    interval_sec: float = 0.2,
    tolerance: float = 3.0,
    required_stable_samples: int = 3,
) -> float:
    deadline = time.monotonic() + timeout_sec
    previous: Optional[float] = None
    stable_samples = 0
    latest = gripper_get_opening_value()

    while time.monotonic() < deadline:
        time.sleep(interval_sec)
        latest = gripper_get_opening_value()
        if previous is not None and abs(latest - previous) <= tolerance:
            stable_samples += 1
            if stable_samples >= required_stable_samples:
                return latest
        else:
            stable_samples = 0
        previous = latest

    return latest


def gripper_open_and_get_opening() -> float:
    gripper_open()
    return gripper_wait_until_opening_stable()


def gripper_close_hold_and_get_opening() -> float:
    gripper_close()
    return gripper_wait_until_opening_stable()


def clear_error_with_log(socket_fd: int, label: str) -> int:
    ret = nrc.clear_error(socket_fd)
    meaning = ERROR_TEXT.get(ret, "UNKNOWN_ERROR")
    print(f"{label}: clear_error ret={ret} ({meaning})")
    time.sleep(0.5)
    return ret


def ensure_robot_ready(socket_fd: int) -> Tuple[bool, bool]:
    servo_enabled = False
    powered_on = False

    print("")
    clear_error_with_log(socket_fd, "上电前第一次清错")

    servo_state = read_scalar_state("get_servo_state", socket_fd, 0)
    print(f"伺服当前状态: {servo_state}  (0=停止, 1=就绪, 2=报警, 3=运行)")
    if servo_state == 2:
        clear_error_with_log(socket_fd, "伺服报警后再次清错")
        servo_state = read_scalar_state("get_servo_state", socket_fd, 0)
        print(f"清错后伺服状态: {servo_state}")
        if servo_state == 2:
            raise RuntimeError("伺服仍处于报警状态，无法上电。")

    if servo_state == 0:
        require_success(nrc.set_servo_state(socket_fd, 1), "伺服置就绪")
        servo_enabled = True
        print("伺服已置为就绪状态")
        time.sleep(1.0)
        servo_state = read_scalar_state("get_servo_state", socket_fd, 0)
        print(f"伺服置就绪后状态: {servo_state}")
    elif servo_state in (1, 3):
        print(f"伺服已处于就绪/运行状态，跳过重复使能。servo_state={servo_state}")
    else:
        raise RuntimeError(f"伺服状态异常，servo_state={servo_state}")

    if servo_state not in (1, 3):
        raise RuntimeError(f"伺服未进入就绪/运行状态，当前 servo_state={servo_state}")

    require_success(nrc.set_current_mode(socket_fd, 2), "设置运行模式")
    time.sleep(0.5)

    current_mode = read_scalar_state("get_current_mode", socket_fd, 0)
    print(f"当前模式: {current_mode}  (0=示教, 1=远程, 2=运行)")
    if current_mode != 2:
        raise RuntimeError(f"控制器未进入运行模式，当前 mode={current_mode}")

    require_success(nrc.set_speed(socket_fd, GLOBAL_SPEED_PERCENT), "设置全局速度")
    print(f"全局速度已设置为 {GLOBAL_SPEED_PERCENT}%")

    if servo_state != 3:
        poweron_ret = nrc.set_servo_poweron(socket_fd)
        servo_status_text = {
            1: "SERVO_READY",
            2: "SERVO_ALARM",
            3: "SERVO_RUNNING",
        }
        meaning = ERROR_TEXT.get(poweron_ret, servo_status_text.get(poweron_ret, "UNKNOWN_ERROR"))
        print(f"伺服上电 ret={poweron_ret} ({meaning})")
        time.sleep(1.0)
        servo_state = read_scalar_state("get_servo_state", socket_fd, 0)
        print(f"上电后伺服状态: {servo_state}")
        if servo_state != 3:
            raise RuntimeError(f"伺服上电失败: ret={poweron_ret} ({meaning}), servo_state={servo_state}")
        powered_on = True
        print("伺服已上电")
    else:
        print("伺服已处于运行状态，跳过重复上电。")

    if servo_state != 3:
        raise RuntimeError(f"伺服未进入运行状态，当前 servo_state={servo_state}")

    return servo_enabled, powered_on


def execute_relative_move(
    socket_fd: int,
    joint_id: int,
    delta_deg: float,
    label: str,
    confirm_token: str,
) -> None:
    current_pose = read_current_position(socket_fd, 0, f"{label}前当前关节坐标")
    target_pose = build_relative_target(socket_fd, current_pose, joint_id, delta_deg)

    print_values(f"\n{label}前当前关节坐标:", current_pose, "J")
    print_values(
        f"\n{label}目标关节坐标（J{joint_id} 相对 {delta_deg:+.3f}°）:",
        target_pose,
        "J",
    )

    confirm_or_abort(
        confirm_token,
        f"\n确认 {label} 安全后，输入 {confirm_token} 才执行: ",
    )

    send_movej(socket_fd, target_pose, f"发送 {label} MoveJ")
    reached = wait_until_pose_reached(socket_fd, target_pose, label)
    if not reached:
        raise RuntimeError(f"{label}未确认到位。")


def return_home(socket_fd: int, home_pose: List[float]) -> None:
    print_values("\n返回 HOME 目标姿态:", home_pose, "J")
    confirm_or_abort(
        "RETURN_HOME",
        "\n确认可以返回 HOME 后，输入 RETURN_HOME 才执行: ",
    )
    send_movej(socket_fd, home_pose, "发送 HOME MoveJ")
    reached = wait_until_pose_reached(socket_fd, home_pose, "返回 HOME")
    if not reached:
        raise RuntimeError("HOME 返回未确认到位。")


def main() -> int:
    socket_fd = -1
    servo_enabled = False
    powered_on = False

    try:
        print("=" * 72)
        print("第一步联合测试：机械臂 + 夹爪")
        print("流程：开夹爪 -> 小幅前进 -> 闭夹爪 -> 小幅抬起 -> 开夹爪 -> 回 HOME")
        print("注意：这里的“前进 / 抬起”由你指定两个小关节增量，不直接做笛卡尔硬编码。")
        print("=" * 72)

        print("\n先检查夹爪 ROS2 服务是否在线。")
        gripper_get_status()

        socket_fd = nrc.connect_robot(ROBOT_IP, CONTROL_PORT)
        if socket_fd <= 0:
            raise RuntimeError(f"连接失败，socket_fd={socket_fd}")

        print(f"\n控制器连接成功: socket_fd={socket_fd}")
        print(f"SDK 版本: {nrc.get_library_version()}")

        home_pose = read_current_position(socket_fd, 0, "初始关节坐标")
        tcp_pose = read_current_position(socket_fd, 1, "初始直角坐标")

        print_values("\n本次脚本启动时的 HOME 关节坐标:", home_pose, "J")
        print_values("\n本次脚本启动时的末端直角坐标:", tcp_pose, "P")

        suspicious = [value for value in home_pose if abs(value) > 360.0]
        if suspicious:
            raise RuntimeError("关节坐标存在绝对值超过 360° 的数值，禁止继续。")

        joint_count = len(home_pose)
        if not validate_target_pose_limits(socket_fd, home_pose):
            raise RuntimeError("HOME 姿态未通过软件限位检查，禁止继续。")

        print("\n请先把机械臂放在一个安全的起始姿态。")
        print("建议：当前姿态附近留足空间，两个测试动作都不会碰桌、碰线、碰相机。")

        approach_joint_id, approach_delta = parse_joint_delta(joint_count, "前进")
        lift_joint_id, lift_delta = parse_joint_delta(joint_count, "抬起")

        print("\n本次联合测试将执行：")
        print(f"  前进动作: J{approach_joint_id} {approach_delta:+.3f}°")
        print(f"  抬起动作: J{lift_joint_id} {lift_delta:+.3f}°")
        print(f"  机械臂速度: {GLOBAL_SPEED_PERCENT}%")
        print(f"  夹爪速度/力度: speed={GRIPPER_SPEED}, power={GRIPPER_POWER}")

        print("\n上电前检查：")
        print("  - 急停按钮在手边；")
        print("  - 机械臂周围无人、无障碍；")
        print("  - 夹爪、相机、线缆已整理好；")
        print("  - 夹爪驱动节点已启动；")

        confirm_or_abort(
            "POWER_ON_STEP1",
            "\n确认进入第一步联合测试，输入 POWER_ON_STEP1 才上电: ",
        )

        servo_enabled, powered_on = ensure_robot_ready(socket_fd)

        confirm_or_abort(
            "RUN_STEP1_SEQUENCE",
            "\n确认开始整套联合测试，输入 RUN_STEP1_SEQUENCE 才执行: ",
        )

        print("\n[1/6] 打开夹爪")
        gripper_open()

        print("\n[2/6] 执行“小幅前进”动作")
        execute_relative_move(
            socket_fd,
            approach_joint_id,
            approach_delta,
            "前进",
            "RUN_APPROACH",
        )

        print("\n[3/6] 闭合夹爪")
        gripper_close()

        print("\n[4/6] 执行“小幅抬起”动作")
        execute_relative_move(
            socket_fd,
            lift_joint_id,
            lift_delta,
            "抬起",
            "RUN_LIFT",
        )

        print("\n[5/6] 再次打开夹爪")
        gripper_open()

        print("\n[6/6] 返回 HOME")
        return_home(socket_fd, home_pose)

        final_pose = read_current_position(socket_fd, 0, "最终关节坐标")
        print_values("\n最终关节坐标:", final_pose, "J")

        print("\n第一步联合测试流程执行完成。")
        print("请你现场确认三件事：")
        print("  1. 机械臂全程无报警、无异常停顿")
        print("  2. 夹爪每次开合都执行正确")
        print("  3. 顺序是对的：开 -> 前进 -> 闭 -> 抬起 -> 开 -> 回 HOME")
        return 0

    except KeyboardInterrupt:
        print("\n收到键盘中断。若机械臂仍有异常运动趋势，请立即按物理急停。")
        return 1

    except Exception as exc:
        print(f"\n测试中止: {exc}")
        print("若发生异常运动、报警或碰撞趋势，请立即按物理急停。")
        return 1

    finally:
        if socket_fd > 0:
            if powered_on:
                try:
                    nrc.set_servo_poweroff(socket_fd)
                    print("伺服已下电。")
                except Exception as exc:
                    print(f"伺服下电调用异常: {exc}")

            if servo_enabled:
                try:
                    nrc.set_servo_state(socket_fd, 0)
                    print("伺服已取消使能。")
                except Exception as exc:
                    print(f"取消伺服使能调用异常: {exc}")

            try:
                nrc.disconnect_robot(socket_fd)
                print("已断开控制器连接。")
            except Exception as exc:
                print(f"断开连接调用异常: {exc}")


if __name__ == "__main__":
    sys.exit(main())
