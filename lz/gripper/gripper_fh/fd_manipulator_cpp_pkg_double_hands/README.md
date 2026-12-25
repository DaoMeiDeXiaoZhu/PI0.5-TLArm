# fd_manipulator_cpp_pkg_double_hands

本项目在 `fd_manipulator_cpp_pkg` 的 `FDManipulatorNode`（见 `fd_manipulator_node.cpp/.h`）基础上，补充了**夹爪控制相关的话题发布/订阅**与**控制参数**说明，便于在双手（left/right）场景下接入上层控制。

## 启动

先 build overlay：

```bash
cd /home/ubuntu/lz/gripper/gripper_fh/fd_manipulator_cpp_pkg_double_hands
source /opt/ros/jazzy/setup.bash
source /home/ubuntu/lz/gripper/gripper_single/install/setup.bash
colcon build --symlink-install --allow-overriding fd_manipulator_cpp_pkg
```

启动双夹爪：

```bash
./start_dual_grippers.sh
```

当前驱动按串口设备路径打开夹爪，没有读取夹爪本体 S/N 自动区分左右。默认串口为左 `/dev/ttyUSB0`、右 `/dev/ttyUSB1`。如果实际左右反了，可以在命令行临时对调：

```bash
LEFT_GRIPPER_DEV=/dev/ttyUSB1 RIGHT_GRIPPER_DEV=/dev/ttyUSB0 ./start_dual_grippers.sh
```

启动后服务名应包含：

```bash
/fd_robot/manipulator/left_Setmovemax
/fd_robot/manipulator/right_Setmovemax
```

右夹爪单独测试：

```bash
./test_right_gripper.sh
```

如果左夹爪正常、右夹爪不动，优先验证两件事：

```bash
# 1. 左右串口可能反了，临时换回旧映射验证
LEFT_GRIPPER_DEV=/dev/ttyUSB1 RIGHT_GRIPPER_DEV=/dev/ttyUSB0 ./start_dual_grippers.sh

# 2. 这里的 id 是当前串口协议地址；实测 0 会导致两侧都不响应，默认保持 1
RIGHT_GRIPPER_ID=1 ./start_dual_grippers.sh
```

启动后也可以直接用服务测右夹爪：

```bash
source /opt/ros/jazzy/setup.bash
source /home/ubuntu/lz/gripper/gripper_single/install/setup.bash
source /home/ubuntu/lz/gripper/gripper_fh/fd_manipulator_cpp_pkg_double_hands/install/setup.bash

/usr/bin/python3 /home/ubuntu/lz/gripper/ros2_gripper_control.py --hand right --gripper-id 1 --get-status
/usr/bin/python3 /home/ubuntu/lz/gripper/ros2_gripper_control.py --hand right --gripper-id 1 --clear-error
/usr/bin/python3 /home/ubuntu/lz/gripper/ros2_gripper_control.py --hand right --gripper-id 1 --open
/usr/bin/python3 /home/ubuntu/lz/gripper/ros2_gripper_control.py --hand right --gripper-id 1 --close
```

## 话题（Topics）

### 订阅（Subscribe）

- **`/fd_robot/manipulator/receive_movetgt_left`** (`std_msgs/msg/Float32`)
  - **作用**：左手夹爪“目标开口度”指令输入。
  - **行为**：在节点名不包含 `right` 时生效（用于避免左右手节点互相处理同一条指令）。
  - **执行**：调用驱动 `driver.setMovetGt(target)`。

- **`/fd_robot/manipulator/receive_movetgt_right`** (`std_msgs/msg/Float32`)
  - **作用**：右手夹爪“目标开口度”指令输入。
  - **行为**：在节点名不包含 `left` 时生效。
  - **执行**：调用驱动 `driver.setMovetGt(target)`。

- **`/fd_robot/fd_gripper_left`** (`std_msgs/msg/UInt16`)
  - **作用**：左手夹爪“开/合(0/1)”控制指令。
  - **取值**：
    - `1`：闭合并持续给力（调用 `driver.setMoveMinHold(close_speed_, close_power_)`）
    - `0`：打开并停止持续给力（调用 `driver.setMoveMax(open_speed_)`）
  - **说明**：仅当节点名包含 `left` 时生效。

- **`/fd_robot/fd_gripper_right`** (`std_msgs/msg/UInt16`)
  - **作用**：右手夹爪“开/合(0/1)”控制指令。
  - **取值**：同 `/fd_robot/fd_gripper_left`
  - **说明**：仅当节点名包含 `right` 时生效。

### 发布（Publish）

> 节点内部通过两个独立线程以固定周期发布（周期约 100ms）。

- **`/fd_robot/manipulator/<prefix>current_opening_left`** (`std_msgs/msg/Float32`)
  - **作用**：发布左夹爪当前开口度。
  - **数据来源**：`driver.getCopen()` 成功后，发布 `driver.getCopenValue()`。

- **`/fd_robot/manipulator/<prefix>current_opening_right`** (`std_msgs/msg/Float32`)
  - **作用**：发布右夹爪当前开口度。
  - **数据来源**：同上。

其中 `<prefix>` 来自 ROS2 参数 `prefix`（见下文），用于支持同一套节点在不同命名空间/前缀下复用。

## 服务（Services）

服务名统一按如下规则拼接：

- **服务前缀**：`fd_robot/manipulator/`
- **可配置前缀**：`<prefix>`（ROS2 参数）
- **服务名**：`SetID` / `Setopenlimit` / `Setclearerror` / `Setmovetgt` / `Setmovemax` / `Setmovemin` / `Setmoveminhold` / `Setestop` / `Setparam` / `Getopenlimit` / `Getcopen` / `Getstatus`

最终形式为：

- `fd_robot/manipulator/<prefix>SetID`
- `fd_robot/manipulator/<prefix>Setopenlimit`
- `...`
- `fd_robot/manipulator/<prefix>Getstatus`

> 这些服务回调分别对应驱动的 ID 设置、开口限位设置、清故障、目标开度、松开/夹取、急停、参数固化、读取限位/当前开口/状态等能力。

## 参数（Parameters）及作用

以下参数在构造函数中声明/读取（参考 `fd_manipulator_node.cpp` 与 `fd_manipulator_node.h`）。

- **`dev`** (`string`)
  - **作用**：串口设备路径（例如 `/dev/ttyUSB0`）。
  - **使用点**：`driver.setSerialPortParameters(dev, baudrate)`。

- **`baudrate`** (`int`)
  - **作用**：串口波特率。
  - **使用点**：`driver.setSerialPortParameters(dev, baudrate)`。

- **`id`** (`string`)
  - **作用**：夹爪设备 ID。
  - **使用点**：`driver.setDevId(id)`。

- **`prefix`** (`string`)
  - **作用**：用于拼接服务名与发布话题名的前缀（区分 left/right 或不同实例）。
  - **使用点**：
    - 服务：`fd_robot/manipulator/<prefix><ServiceName>`
    - 发布话题：`/fd_robot/manipulator/<prefix>current_opening_left/right`

- **`close_speed`** (`int32`)
  - **作用**：闭合速度，用于“持续给力闭合”命令。
  - **使用点**：`driver.setMoveMinHold(close_speed_, close_power_)`。

- **`close_power`** (`int32`)
  - **作用**：闭合力度参数。
  - **使用点**：`driver.setMoveMinHold(close_speed_, close_power_)`。

- **`open_speed`** (`int32`)
  - **作用**：打开速度，用于“打开并停止持续给力”命令。
  - **使用点**：`driver.setMoveMax(open_speed_)`。
