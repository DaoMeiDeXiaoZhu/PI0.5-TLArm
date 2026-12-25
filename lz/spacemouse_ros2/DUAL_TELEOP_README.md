# TLIBOT TCB705 双 3D 鼠标双臂遥操

目标系统：

- 机器人：TLIBOT TCB705 双臂
- 左臂 IP：`192.0.2.14`
- 右臂 IP：`192.0.2.13`
- 控制方式：两只 SpaceMouse 同时工作，左鼠标控制左臂，右鼠标控制右臂

说明：当前 SpaceMouse 只是用于先跑通双臂采集链路的临时输入设备，不是最终遥操形态。后期可以用 VR 设备替代 SpaceMouse。替换原则是保持后端接口稳定：VR 节点输出 `/left/rollout/cartesian_delta_action_raw` 和 `/right/rollout/cartesian_delta_action_raw`，或输出等价的 `/teleop/joint_targets_left`、`/teleop/joint_targets_right`，后面的双臂 IK、relay、driver 和采集链路尽量不改。

当前工程路径：

```bash
/home/ubuntu/lz/spacemouse_ros2
```

## 1. 编译 SpaceMouse 遥操工程

```bash
cd /home/ubuntu/lz/spacemouse_ros2
source /opt/ros/jazzy/setup.bash
colcon build --base-paths . tl_robot_description --symlink-install --merge-install --install-base .install
```

## 2. 启动 TLIBOT 双臂驱动

SpaceMouse 脚本不直接连接机械臂 IP，它只消费/发布 ROS 话题。真实双臂驱动需要先启动，并满足下面的话题契约：

- 发布：`/tl_driver/current_joint_states`
- 订阅：`/tl_driver/joint_trajectory`

本机可参考的驱动源码在：

```bash
/home/ubuntu/tl_pkg/src/test/home/user/fd_ws/src/standard/fd_arm/tcb_ros2_ws
```

该驱动参数名是 `ip1` / `ip2`，其中 `ip1` 对应左臂，`ip2` 对应右臂。当前不要在外部旧目录里启动 driver，使用已经复制并适配到 lz 下的工作空间：

```bash
cd /home/ubuntu/lz/tlibot_tcb705_driver_ws
./start_tcb705_dual_driver.sh
```

启动后先确认：

```bash
ros2 topic echo /tl_driver/current_joint_states --once
ros2 topic info /tl_driver/joint_trajectory
```

确认 `/tl_driver/current_joint_states` 有左右 14 个关节的 `name` 和 `position` 后，打开 driver 内部 `servo_j` 控制通道：

```bash
ros2 topic pub --once /tl_driver/cmd std_msgs/msg/String "{data: arm_power_on}"
```

看到 driver 终端输出双臂上电完成后，再启动 SpaceMouse 遥操。结束时可发送：

```bash
ros2 topic pub --once /tl_driver/cmd std_msgs/msg/String "{data: arm_power_off}"
```

## 3. 确认两只 SpaceMouse 的 HID 顺序

```bash
cd /home/ubuntu/lz/spacemouse_ros2
source /opt/ros/jazzy/setup.bash
source .install/setup.bash

python3 - <<'PY'
from spacemouse_ros2.spacemouse_input import list_spacemouse_hid_devices
for i, dev in enumerate(list_spacemouse_hid_devices()):
    print(i, dev)
PY
```

默认绑定：

- `SPACEMOUSE_HID_INDEX_LEFT=0`
- `SPACEMOUSE_HID_INDEX_RIGHT=1`

如果左右反了，启动时把两个索引调换。

## 4. 启动双 3D 鼠标遥操

```bash
cd /home/ubuntu/lz/spacemouse_ros2
./start_tlibot_tcb705_dual_spacemouse.sh
```

左右鼠标反了时：

```bash
SPACEMOUSE_HID_INDEX_LEFT=1 SPACEMOUSE_HID_INDEX_RIGHT=0 \
  ./start_tlibot_tcb705_dual_spacemouse.sh
```

## 5. 启动双 Pico 手柄遥操

新 Pico 入口和 3D 鼠标入口并存，3D 鼠标脚本不需要改。当前推荐用 Pico 入口，不再用旧的 `start_tlibot_tcb705_dual_vr.sh` 做主路径。

新 Pico 版本复用 `/home/ubuntu/lz/pico_` 的手柄读取和坐标变换语义，但接入 TCB705 已验证的 IK/driver 后半段：

```text
Pico/XRoboToolkit controllers -> UDP absolute pose bridge -> /left|right/rollout/vr_controller_pose_raw
-> dual-arm IK -> /teleop/joint_targets_left|right -> /tl_driver/joint_trajectory
```

这里仍然拆成两个进程：当前 Pico/XRoboToolkit SDK 扩展是 Python 3.10，而 ROS Jazzy `rclpy` 通常是 Python 3.12，不能稳定放在同一个 Python 进程里。和旧 VR 入口不同，新入口不再使用旧 delta/平滑算法，只发送 Pico 手柄绝对位姿；IK 节点按 Pico 的方式在按住 grip 的第一帧建立参考位姿。

启动前同样要先启动双臂 driver，并发送：

```bash
ros2 topic pub --once /tl_driver/cmd std_msgs/msg/String "{data: arm_power_on}"
```

然后启动 Pico 遥操：

```bash
cd /home/ubuntu/lz/spacemouse_ros2
./start_tlibot_tcb705_dual_pico.sh
```

默认控制：

- 左/右手柄 `grip`：按住才驱动对应机械臂运动，松开后停止并重置 VR 参考帧。
- 左/右手柄 `trigger`：控制对应夹爪开合信号。
- 左手柄 `X`：左臂复位。
- 右手柄 `A`：右臂复位。

常用可调参数：

```bash
PICO_TRANSLATION_SCALE=0.5 ./start_tlibot_tcb705_dual_pico.sh
PICO_ROTATION_SCALE=0.5 ./start_tlibot_tcb705_dual_pico.sh
PICO_LEFT_RESET_BUTTON=Y PICO_RIGHT_RESET_BUTTON=B ./start_tlibot_tcb705_dual_pico.sh
PICO_PUBLISH_HZ=100.0 DUAL_IK_PUBLISH_HZ=100.0 PICO_DRIVER_TRAJECTORY_HZ=100.0 ./start_tlibot_tcb705_dual_pico.sh
PICO_DRIVER_POINT_TIME_SEC=0.01 ./start_tlibot_tcb705_dual_pico.sh
```

如果 Pico service 没有单独启动，可以让脚本顺带启动：

```bash
PICO_START_SERVICE=1 ./start_tlibot_tcb705_dual_pico.sh
```

参考 3D 鼠标当前尺度：SpaceMouse HID 轴会归一化到 `[-1, 1]`，默认每帧输出约 `axes * 1.0 mm` 和 `axes * 0.003 rad`。3D 鼠标脚本默认 50Hz，最大量级约 `50 mm/s`。Pico 入口默认 100Hz，对齐 TCB705 driver 的 `servo_j_frequency=100`；Pico SDK 进程只发送手柄绝对位姿，IK 节点在按住 grip 的第一帧记录机械臂末端参考位姿和手柄参考位姿，之后直接用手柄相对参考的位姿偏移生成机械臂末端目标。旋转使用 rotvec/angle-axis 进入 IK，避免先转欧拉角造成左右旋转耦合。

默认环境：

- Pico SDK 读取进程：`PICO_CONDA_ENV=xrobotoolkit310`
- ROS/IK 进程：`IK_CONDA_ENV=tl_lerobot`
- Pico sample 根目录：`PICO_XROBOTKIT_ROOT=/home/ubuntu/lz/pico_/pico_fh_x86_new/src-12-11/src/changhong_pkg/XRoboToolkit-Teleop-Sample-Python`
- 本机 UDP：`127.0.0.1:17061`
- Pico 控制主频：`PICO_PUBLISH_HZ=100.0`、`DUAL_IK_PUBLISH_HZ=100.0`、`PICO_DRIVER_TRAJECTORY_HZ=100.0`
- Pico 输入默认：`PICO_TRANSLATION_SCALE=1.0`、`PICO_ROTATION_SCALE=0.5`
- Pico 轨迹默认：`PICO_DRIVER_POINT_TIME_SEC=0.01`、`PICO_DRIVER_TARGET_HOLD_SEC=0.15`

如果某个环境名不同，可以覆盖：

```bash
PICO_CONDA_ENV=你的Pico环境 IK_CONDA_ENV=tl_lerobot ./start_tlibot_tcb705_dual_pico.sh
```

## 5.5 启动普通 VR 的 tl_driver 后端测试入口

如果 direct-SDK VR 链路出现卡顿或抖动，可以保留 direct-SDK 版本不动，改用下面这个入口测试另一种发送方式：

```bash
cd /home/ubuntu/lz/spacemouse_ros2
./start_tlibot_tcb705_dual_vr_driver_backend.sh
```

这条链路是：

```text
XRoboToolkit VR -> UDP -> ROS cartesian delta -> dual-arm IK
  -> /teleop/joint_targets_left|right
  -> /tl_driver/joint_trajectory
```

启动前先启动双臂 driver；脚本会等待 `/tl_driver/current_joint_states`，默认自动向 `/tl_driver/cmd` 发送一次 `arm_power_on`：

```bash
cd /home/ubuntu/lz/tlibot_tcb705_driver_ws
./start_tcb705_dual_driver.sh
```

如果不想让脚本自动发送 `arm_power_on`，可以这样启动：

```bash
VR_DRIVER_POWER_ON=0 ./start_tlibot_tcb705_dual_vr_driver_backend.sh
```

注意：这条链路使用 `/tl_driver`，不能和 `start_tlibot_tcb705_dual_vr_direct_sdk.sh` 同时运行。

## 5.6 启动同事 PXREA VR 遥操适配入口

`/home/ubuntu/lz/tl_robot_ros2_cpp_tl_teleop/src/tl_teleop` 是同事提供的 PXREA VR 遥操包。原始 `tl_teleop` executable 会直接调用另一套 `tl_driver` ServoJ 服务和 `/tl_driver/set_servoj_pos`，不要直接用于当前双臂 TCB705 链路。

当前已新增安全适配入口：

```text
PXREA SDK -> tl_teleop_tcb705_pose_bridge
  -> /left/rollout/vr_controller_pose_raw
  -> /right/rollout/vr_controller_pose_raw
  -> 当前 dual-arm IK
  -> /teleop/joint_targets_left|right
  -> /tl_driver/joint_trajectory
```

先编译同事包：

```bash
cd /home/ubuntu/lz/tl_robot_ros2_cpp_tl_teleop
source /opt/ros/jazzy/setup.bash
source /home/ubuntu/lz/tl_robot_ros2_ascii/install/setup.bash
colcon build --packages-select tl_teleop --symlink-install
```

启动前同样先启动双臂 driver，并发送：

```bash
ros2 topic pub --once /tl_driver/cmd std_msgs/msg/String "{data: arm_power_on}"
```

然后启动 PXREA VR 适配链路：

```bash
cd /home/ubuntu/lz/spacemouse_ros2
./start_tlibot_tcb705_dual_pxrea_vr.sh
```

如果 PXREA PC service 没有单独启动，可以让脚本顺带启动：

```bash
PXREA_START_SERVICE=1 ./start_tlibot_tcb705_dual_pxrea_vr.sh
```

常用可调参数：

```bash
PXREA_TRANSLATION_SCALE=0.5 ./start_tlibot_tcb705_dual_pxrea_vr.sh
PXREA_ROTATION_SCALE=0.5 ./start_tlibot_tcb705_dual_pxrea_vr.sh
PXREA_SMOOTHING_ALPHA=0.2 ./start_tlibot_tcb705_dual_pxrea_vr.sh
PXREA_PUBLISH_HZ=100.0 DUAL_IK_PUBLISH_HZ=100.0 PXREA_DRIVER_TRAJECTORY_HZ=100.0 ./start_tlibot_tcb705_dual_pxrea_vr.sh
```

默认控制语义：

- 左/右手柄 `grip`：按住才驱动对应机械臂运动，松开后停止并重置参考帧。
- 手柄 JSON 中的 `trigger` 字段：作为夹爪开合信号；如果同事设备字段名不同，用 `PXREA_GRIPPER_FIELD=字段名` 覆盖。
- 左/右手柄 `primaryButton`：发布对应复位 topic；如果字段名不同，用 `PXREA_LEFT_RESET_BUTTON_FIELD` 和 `PXREA_RIGHT_RESET_BUTTON_FIELD` 覆盖。

## 5.7 完全复用同事原生 PXREA 遥操

如果要完全复用同事 `tl_teleop` 的控制环，不经过当前 Python IK 和 `/tl_driver/joint_trajectory`，使用下面这个入口：

```bash
cd /home/ubuntu/lz/spacemouse_ros2
./start_tlibot_tcb705_pxrea_native.sh
```

这条链路是：

```text
tl_robot_ros2_ascii/tl_driver
  -> /tcp_pose, /tl_driver/coord_transform, /tl_driver/open_servoj
  -> 同事原始 tl_teleop
  -> /tl_driver/set_servoj_pos
```

注意：

- 这条链路会自己启动 `tl_robot_ros2_ascii` 的 `/tl_driver`，使用前必须停掉当前 3D 鼠标/Pico/dual driver 那套 `/tl_driver`。
- 这条链路按同事原始代码一次控制一个单臂 `/tl_driver`，默认 `PXREA_ARM_IP=192.0.2.13`。
- 如果要控制另一只臂，可改 IP 启动：`PXREA_ARM_IP=192.0.2.14 ./start_tlibot_tcb705_pxrea_native.sh`。
- 如果 PXREA service 没单独启动，可用：`PXREA_START_SERVICE=1 ./start_tlibot_tcb705_pxrea_native.sh`。

常用参数：

```bash
PXREA_POS_SCALE=0.3 ./start_tlibot_tcb705_pxrea_native.sh
PXREA_POS_DEADZONE=0.003 ./start_tlibot_tcb705_pxrea_native.sh
PXREA_MAX_POS_DELTA_MM=150.0 ./start_tlibot_tcb705_pxrea_native.sh
PXREA_SERVO_SPEED=20.0 ./start_tlibot_tcb705_pxrea_native.sh
```

## 6. 关键话题

SpaceMouse 输入：

- 左鼠标 raw：`/left/spacemouse/raw`
- 右鼠标 raw：`/right/spacemouse/raw`

笛卡尔 delta：

- 左臂：`/left/rollout/cartesian_delta_action_raw`
- 右臂：`/right/rollout/cartesian_delta_action_raw`

VR/Pico/PXREA 绝对手柄位姿：

- 左手柄：`/left/rollout/vr_controller_pose_raw`
- 右手柄：`/right/rollout/vr_controller_pose_raw`
- 数据格式：`[x, y, z, qx, qy, qz, qw, gripper_signal, active]`

双臂 IK 输出：

- 左臂 IK 目标：`/teleop/joint_targets_left`
- 右臂 IK 目标：`/teleop/joint_targets_right`

relay 到驱动：

- 关节反馈输入：`/tl_driver/current_joint_states`
- 14 关节轨迹下发：`/tl_driver/joint_trajectory`

复位：

- 左臂：`/fd_robot/reset_cmd_single_left`
- 右臂：`/fd_robot/reset_cmd_single_right`

Pico 内部桥接：

- Pico SDK UDP 输出：`127.0.0.1:17061`
- Pico 输入进程：`tl_pico_xr_to_udp_pose_dual.py`
- ROS2 UDP 桥接节点：`tl_pico_udp_to_controller_pose_dual.py`

## 7. 可调参数

```bash
SPACEMOUSE_DELTA_SCALE=1.5 ./start_tlibot_tcb705_dual_spacemouse.sh
SPACEMOUSE_DELTA_RPY_SCALE=0.005 ./start_tlibot_tcb705_dual_spacemouse.sh
DUAL_IK_PUBLISH_HZ=30 ./start_tlibot_tcb705_dual_spacemouse.sh
```

脚本默认值当前为 `SPACEMOUSE_DELTA_SCALE=1.0`、`SPACEMOUSE_DELTA_RPY_SCALE=0.003`。
平移满量程速度约等于 `SPACEMOUSE_DELTA_SCALE * 发布频率` mm/s，默认约 `50 mm/s`。

如果某个方向仍持续出现 `IK failed or missing state`，先用更小的平移比例确认是否是在往机械臂工作空间外推：

```bash
SPACEMOUSE_DELTA_SCALE=0.3 ./start_tlibot_tcb705_dual_spacemouse.sh
```

默认 IK 使用：

```bash
/home/ubuntu/lz/spacemouse_ros2/tl_robot_description/urdf/dual_tcb705.urdf
```

当前 TCB705 配置统一为 `ORIGIN_TYPE: default`，IK 末端帧使用 `left_tl_robot_link_end` / `right_tl_robot_link_end`。该 `link_end` 是按控制器 `currentpos_inquiry(1)` 标定的 TCP：相对 link7 平移约 `[-0.447, 0.199, 57.675] mm`，绕 Z 旋转约 `-pi`。如果又出现 `IK failed or missing state`，先确认没有把 `TLIBOT_TELEOP_URDF` 指到旧的 straight/link7 或 TCB710 模型。

如需换 URDF：

```bash
TLIBOT_TELEOP_URDF=/absolute/path/to/your.urdf ./start_tlibot_tcb705_dual_spacemouse.sh
```
