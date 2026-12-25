# fd_manipulator_cpp_pkg

本包提供 `FDManipulatorNode`（夹爪/机械手驱动节点），通过串口连接硬件，并对外提供：

- **Service**：沿用既有服务接口（见下方“服务接口”）。
- **Topic**：新增/使用话题发布与接收（见下方“话题接口”）。
- **Parameter**：串口与夹爪开合控制参数（见下方“参数”）。

---

## 话题接口（新增/使用）

### 发布（Publisher）

- **`/fd_robot/manipulator/current_opening_single`**
  - **类型**：`std_msgs/msg/Float32`
  - **方向**：节点发布
  - **含义**：夹爪当前开口度（来自 `driver.getCopenValue()`，浮点数形式，范围取决于硬件/驱动实现）
  - **频率**：约 10Hz（代码中 `period_ = 100ms` 的发布线程）

### 订阅（Subscription）

- **`/fd_robot/manipulator/receive_movetgt_single`**
  - **类型**：`std_msgs/msg/Float32`
  - **方向**：节点订阅
  - **含义**：外部下发目标开口度（收到后调用 `driver.setMovetGt(int32_t(target))`）

- **`/fd_robot/fd_gripper_single`**
  - **类型**：`std_msgs/msg/UInt16`
  - **方向**：节点订阅
  - **含义**：外部 0/1 控制夹爪开合
    - `1`：闭合并持续给力（调用 `driver.setMoveMinHold(close_speed, close_power)`）
    - `0`：打开并停止持续给力（调用 `driver.setMoveMax(open_speed)`）

---

## 参数（Parameter）

节点在构造函数中声明并读取以下参数：

| 参数名 | 类型 | 默认值 | 作用 |
|---|---:|---:|---|
| `dev` | string | `/dev/ttyUSB0` | 串口设备路径，用于 `driver.setSerialPortParameters(dev, baudrate)` |
| `baudrate` | int | `115200` | 串口波特率，用于 `driver.setSerialPortParameters(dev, baudrate)` |
| `id` | string | `1` | 设备 ID，用于 `driver.setDevId(id)` |
| `close_speed` | int32 | `500` | 0/1 控制中，闭合速度（用于 `setMoveMinHold` 的 speed） |
| `close_power` | int32 | `100` | 0/1 控制中，闭合力度/力控阈值（用于 `setMoveMinHold` 的 power） |
| `open_speed` | int32 | `500` | 0/1 控制中，打开速度（用于 `setMoveMax` 的 speed） |

---

## 服务接口（Service）

服务名前缀在代码中定义为：

- **`fd_robot/manipulator/`**

该节点创建的服务（服务名 = 前缀 + 服务名后缀）：

- `fd_robot/manipulator/SetID`（`fd_msgs/srv/SetID`）
- `fd_robot/manipulator/Setopenlimit`（`fd_msgs/srv/Setopenlimit`）
- `fd_robot/manipulator/Setclearerror`（`fd_msgs/srv/Setclearerror`）
- `fd_robot/manipulator/Setmovetgt`（`fd_msgs/srv/Setmovetgt`）
- `fd_robot/manipulator/Setmovemax`（`fd_msgs/srv/Setmovemax`）
- `fd_robot/manipulator/Setmovemin`（`fd_msgs/srv/Setmovemin`）
- `fd_robot/manipulator/Setmoveminhold`（`fd_msgs/srv/Setmoveminhold`）
- `fd_robot/manipulator/Setestop`（`fd_msgs/srv/Setestop`）
- `fd_robot/manipulator/Setparam`（`fd_msgs/srv/Setparam`）
- `fd_robot/manipulator/Getopenlimit`（`fd_msgs/srv/Getopenlimit`）
- `fd_robot/manipulator/Getcopen`（`fd_msgs/srv/Getcopen`）
- `fd_robot/manipulator/Getstatus`（`fd_msgs/srv/Getstatus`）

---

## 使用示例

### 启动节点（示例）

根据你的工程启动方式（`ros2 run` / launch）选择其一。下面给出 `ros2 run` 的示例形式（节点名以实际可执行文件为准）：

```bash
# 示例：通过参数指定串口与 0/1 开合控制参数
ros2 run fd_manipulator_cpp_pkg fd_manipulator_node \
  --ros-args \
  -p dev:=/dev/ttyUSB0 \
  -p baudrate:=115200 \
  -p id:=1 \
  -p close_speed:=500 \
  -p close_power:=100 \
  -p open_speed:=500
```

### 查看当前开口度

```bash
ros2 topic echo /fd_robot/manipulator/current_opening_single
```

### 下发目标开口度（Float32）

```bash
ros2 topic pub --once /fd_robot/manipulator/receive_movetgt_single std_msgs/msg/Float32 "{data: 500.0}"
```

### 0/1 开合控制（UInt16）

```bash
# 闭合并持续给力
ros2 topic pub --once /fd_robot/fd_gripper_single std_msgs/msg/UInt16 "{data: 1}"

# 打开并停止持续给力
ros2 topic pub --once /fd_robot/fd_gripper_single std_msgs/msg/UInt16 "{data: 0}"
```

