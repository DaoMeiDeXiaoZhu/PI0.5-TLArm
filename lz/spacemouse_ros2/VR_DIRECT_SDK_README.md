# TCB705 双臂 VR direct-SDK 遥操

本说明对应当前 VR 双臂遥操入口：

```bash
cd /home/ubuntu/lz/spacemouse_ros2
./start_tlibot_tcb705_dual_vr_direct_sdk.sh
```

该链路通过天链 22.07 Python SDK 直接连接两台 TCB705 的 `6001`/`7000` 端口并发送 `servoJ`。它**不能与 `tl_driver` 同时运行**。根目录 `README.md` 中的 SpaceMouse 节点是另一条输入链路，不是本流程的前置条件。

## 控制架构

```text
左/右 VR 控制器
  -> XRoboToolkit PC Service / Pybind（不是浏览器 WebXR）
  -> tl_vr_xr_to_udp_delta_dual.py       Python 3.10
  -> 本机 UDP JSON，默认 127.0.0.1:17051
  -> tl_vr_udp_to_cartesian_delta_dual.py  ROS 2 Jazzy
  -> /left|right/rollout/vr_controller_pose_raw
  -> tl_vr_direct_sdk_teleop_dual.py
  -> RobotKinematics FK/IK + 限幅
  -> tl_reference_nrc_servoj_worker.py    SDK Python 3.10
  -> nrc_interface.py + _nrc_host.so -> TCB705 servoJ
```

这条链路还发布真实双臂状态，供采集或回放使用：

```text
/tlibot_vr_direct_sdk/current_joint_states
/tlibot_vr_direct_sdk/arm_pose_left
/tlibot_vr_direct_sdk/arm_pose_right
```

## 代码与依赖

| 位置 | 职责 |
| --- | --- |
| `start_tlibot_tcb705_dual_vr_direct_sdk.sh` | 唯一编排入口：校验环境、启动三个进程、退出时清理子进程。 |
| `tl_kinematics/tl_vr_xr_to_udp_delta_dual.py` | 从 XRoboToolkit 读取左右控制器的位姿、扳机、夹爪触发、复位按键，发送 UDP。 |
| `tl_kinematics/tl_vr_udp_to_cartesian_delta_dual.py` | 接收 UDP 并发布 ROS VR 输入、复位 topic。 |
| `tl_kinematics/tl_vr_direct_sdk_teleop_dual.py` | 相对位姿映射、FK/IK、滤波、限幅、复位轨迹、状态发布。 |
| `tl_kinematics/tl_reference_nrc_servoj_worker.py` | 隔离 SDK Python ABI，以行分隔 JSON 调用天链 SDK。 |
| `tl_robot_description/urdf/dual_tcb705.urdf` | 双臂 URDF、左右 base/end frame 与关节范围。 |
| `tl_kinematics/config/reset_pose_left.json` | 左 HOME：`[0, 0, 0, 0, 0, -15, -90]` 度。 |
| `tl_kinematics/config/reset_pose_right.json` | 右 HOME：`[0, 0, 0, 0, 0, -15, 90]` 度。 |
| `/home/ubuntu/lz/tl_kinematics/tl_kinematics.py` | 当前默认实际加载的 `RobotKinematics`，基于 Pinocchio FK/IK。 |
| `/home/ubuntu/lz/22.07/TCB_SDK/` | 天链 22.07 SDK；x86 `2403_SDK_x86` 下提供 `nrc_interface.py` 和 `_nrc_host.so`。 |
| `/home/ubuntu/lz/xrobotoolkit_ws/XRoboToolkit-Teleop-Sample-Python/` | VR 输入、PC Service Pybind 依赖。 |
| `/home/ubuntu/lz/gripper/gripper_fh/fd_manipulator_cpp_pkg_double_hands/` | 外部双夹爪驱动；本流程只发布夹爪命令。 |

> 公开发布前请核对天链 SDK、XRoboToolkit 及其二进制依赖的许可证。未获授权时只提交安装说明和版本号，不上传厂商二进制。

## Python/ROS 环境

当前通过进程隔离 Python ABI，避免 ROS Jazzy `rclpy` 和 SDK 二进制扩展冲突：

| 环境 | 默认名 | 用途 |
| --- | --- | --- |
| VR 输入环境 | `xrobotoolkit310` | 运行 XRoboToolkit 控制器读取程序。 |
| ROS/IK 环境 | `tl_lerobot` | 运行 ROS UDP 桥和 direct-SDK 节点；应含 `rclpy`、NumPy、SciPy、Pinocchio。 |
| SDK worker Python | `xrobotoolkit310/bin/python` | 导入 SDK 的 `nrc_interface.py` 与 `_nrc_host.so`。 |

启动器从 `CONDA_SH` 或常见 conda 路径加载环境。机器目录/环境名不同，应设置环境变量覆盖，不要直接修改控制代码。

## ROS topic 合同

### VR 输入

| topic | 类型 | 内容 |
| --- | --- | --- |
| `/left/rollout/vr_controller_pose_raw` | `Float64MultiArray` | `[x, y, z, qx, qy, qz, qw, gripper, active]` |
| `/right/rollout/vr_controller_pose_raw` | `Float64MultiArray` | 同左侧，来自右控制器。 |
| `/fd_robot/reset_cmd_single_left` | `UInt16` | 左臂复位。 |
| `/fd_robot/reset_cmd_single_right` | `UInt16` | 右臂复位。 |

- 左/右 `grip` 大于 `VR_ACTIVE_THRESHOLD`（默认 `0.9`）时，对应机械臂允许跟随。
- 左/右 `trigger` 作为夹爪输入，分别发布到 `/fd_robot/fd_gripper_left`、`/fd_robot/fd_gripper_right`。
- 默认左 `X`、右 `A` 键触发一次复位。
- UDP 仅在本机监听，默认 `127.0.0.1:17051`；不是 WebXR，也不需要浏览器。

### 状态输出

| topic | 类型 | 内容 |
| --- | --- | --- |
| `/tlibot_vr_direct_sdk/current_joint_states` | `sensor_msgs/msg/JointState` | 左右共 14 个关节，单位 rad。 |
| `/tlibot_vr_direct_sdk/arm_pose_left` | `Float64MultiArray` | 左臂 `[x, y, z, qx, qy, qz, qw]`。 |
| `/tlibot_vr_direct_sdk/arm_pose_right` | `Float64MultiArray` | 右臂 `[x, y, z, qx, qy, qz, qw]`。 |

状态按 `DIRECT_STATE_PUBLISH_HZ` 发布，默认 30 Hz。双臂采集应订阅这些 topic，而不是 `tl_driver` 状态 topic。

### 可选回放输入

正常 VR 遥操默认关闭回放订阅。仅在 `DIRECT_ENABLE_REPLAY_INPUTS=1` 时，才订阅：

```text
/left|right/rollout/eef_pose_absolute_raw
/left|right/rollout/joint_position_absolute_raw
```

`DIRECT_REPLAY_INPUT_ONLY=1` 会跳过 VR 输入，仅启动 direct-SDK 后端，适用于回放，不是日常 VR 遥操模式。

## 控制逻辑

每侧机械臂独立执行以下流程：

1. 启动时通过 SDK 读取当前 7 维关节角，用 FK 得到真实末端位姿。
2. 第一次按住该侧 `grip` 时，将控制器当前位姿和真实末端位姿同时设为参考点。因此机器人不会跳到 VR 的绝对坐标。
3. 后续控制器相对参考点的变化，经平移/旋转缩放映射成末端目标。
4. 目标依次经过低通滤波、可选的因果三次 Hermite 插值、末端单步限幅。
5. `RobotKinematics` 以当前关节角为 IK 初值求解；控制层再检查关节范围与关节单步。
6. 合法关节目标由 SDK `servoJ` 下发。松开 `grip` 后保留 `DIRECT_ACTIVE_RELEASE_GRACE_SEC`（默认 0.25 秒）再停止跟随。

复位时会清空 VR 参考并阻塞遥操，按 `reset_pose_*.json` 在 `DIRECT_RESET_DURATION_SEC`（默认 5 秒）内插补发送 `servoJ`。复位完成后必须重新按住 `grip` 建立参考点。

## 前置条件

- ROS 2 Jazzy：`/opt/ros/jazzy/setup.bash` 存在。
- 已构建本目录，存在 `spacemouse_ros2/.install/setup.bash`。
- 两台网络可达的 TCB705；默认左 `192.0.2.14`、右 `192.0.2.13`。
- XRoboToolkit 能读到左右 VR 控制器。
- `tl_lerobot` 环境具备 ROS/IK 依赖；SDK Python 与 x86 SDK ABI 匹配。
- `XROBOTKIT_ROOT`、`TL_REFERENCE_IK_FILE`、`TL_REFERENCE_NRC_SDK_DIR` 指向真实目录。
- 若要控制夹爪，双夹爪驱动已经启动并订阅对应夹爪命令 topic。
- 机器人周边安全、急停可用、初始姿态合法。

## 构建与启动

首次构建或源码改动后：

```bash
cd /home/ubuntu/lz/spacemouse_ros2
source /opt/ros/jazzy/setup.bash
colcon build --base-paths . --symlink-install --merge-install --install-base .install
```

启动前检查：

```bash
test -f /opt/ros/jazzy/setup.bash
test -f /home/ubuntu/lz/spacemouse_ros2/.install/setup.bash
test -d /home/ubuntu/lz/xrobotoolkit_ws/XRoboToolkit-Teleop-Sample-Python
test -f /home/ubuntu/lz/tl_kinematics/tl_kinematics.py
```

按当前机器覆盖配置并启动：

```bash
cd /home/ubuntu/lz/spacemouse_ros2

export TLIBOT_LEFT_IP=<左臂IP>
export TLIBOT_RIGHT_IP=<右臂IP>
export XROBOTKIT_ROOT=<XRoboToolkit根目录>
export TL_REFERENCE_IK_FILE=<tl_kinematics.py绝对路径>
export TL_REFERENCE_NRC_SDK_DIR=<包含nrc_interface.py的SDK目录>
export TL_REFERENCE_SDK_PYTHON=<可导入SDK的Python3.10路径>

./start_tlibot_tcb705_dual_vr_direct_sdk.sh
```

启动器会打印实际 IP、IK 文件、SDK 目录和限幅参数；先核对打印值，再按住 VR `grip` 控制机械臂。

## 常用调参

| 变量 | 默认值 | 作用 |
| --- | ---: | --- |
| `DIRECT_CONTROL_HZ` | `30.0` | 控制循环频率。 |
| `DIRECT_STATE_PUBLISH_HZ` | `30.0` | 状态发布频率。 |
| `DIRECT_VR_TRANSLATION_SCALE` | `1.0` | VR 平移缩放。 |
| `DIRECT_VR_ROTATION_SCALE` | `0.5` | VR 旋转缩放。 |
| `DIRECT_VR_POSE_LOWPASS_ALPHA` | `0.45` | 越小越平滑、也越滞后。 |
| `DIRECT_VR_SPLINE_ENABLED` | `0` | 是否开启因果三次插值。 |
| `DIRECT_VR_TARGET_MAX_STEP_M` | `0.015` | 末端最大单步平移，m。 |
| `DIRECT_VR_TARGET_MAX_ROT_STEP_RAD` | `0.10` | 末端最大单步旋转，rad。 |
| `DIRECT_VR_JOINT_MAX_STEP_DEG` | `5.0` | IK 后关节最大单步，deg。 |
| `DIRECT_RESET_DURATION_SEC` | `5.0` | 回 HOME 时长。 |

例如降低手感倍率：

```bash
DIRECT_VR_TRANSLATION_SCALE=0.5 \
DIRECT_VR_ROTATION_SCALE=0.3 \
./start_tlibot_tcb705_dual_vr_direct_sdk.sh
```

只在空旷安全区域做小范围调试；不要先增大单步限制。

## 运行检查与排错

另开终端：

```bash
source /opt/ros/jazzy/setup.bash
source /home/ubuntu/lz/spacemouse_ros2/.install/setup.bash

ros2 topic echo /left/rollout/vr_controller_pose_raw --once
ros2 topic echo /right/rollout/vr_controller_pose_raw --once
ros2 topic hz /tlibot_vr_direct_sdk/current_joint_states
ros2 topic hz /tlibot_vr_direct_sdk/arm_pose_left
ros2 topic hz /tlibot_vr_direct_sdk/arm_pose_right
```

| 现象 | 优先检查 |
| --- | --- |
| 缺少 `.install/setup.bash` | 按上文重新构建。 |
| 一直等待 UDP 包 | XRoboToolkit PC Service、控制器、`xrobotoolkit310`、UDP host/port。 |
| 有 VR 输入但机械臂不动 | 是否按住 `grip`；两臂 SDK 连接、IK/关节限制告警。 |
| SDK 导入或 `_nrc_host.so` 失败 | SDK 路径与 `TL_REFERENCE_SDK_PYTHON` 的 ABI 必须匹配。 |
| 动作异常或跳变 | 立即松开 `grip`；检查左右 IP、URDF/IK 文件、缩放和单步限制。 |
| 复位无效 | 检查 `X`/`A`、复位 topic 和 `reset_pose_*.json`。 |
| 夹爪不动 | 本流程只发命令；确认外部夹爪驱动已启动且 topic 一致。 |

## 与数据采集的关系

VR 遥操本身不录制数据。双臂采集位于：

```text
/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi
```

推荐启动顺序：

```text
VR direct-SDK 遥操 -> 双夹爪驱动 -> RealSense 相机 -> TL_record.sh double
```

采集器订阅本流程的三个状态 topic、双夹爪真实开度和相机 topic。采集细节见 `tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/README.md`。
