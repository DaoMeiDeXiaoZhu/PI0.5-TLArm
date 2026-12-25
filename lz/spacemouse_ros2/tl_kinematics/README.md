# Spacemouse → 笛卡尔增量 → 关节 IK（ROS 2）

本目录从 `imitation_learning_lerobot_02/tl_kinematics` 抽取，用于 **SpaceMouse 遥操作**：把 `sensor_msgs/Joy` 转成末端笛卡尔增量话题，再由 **Pinocchio 逆解** 发布关节目标与夹爪指令。

## 目录结构

| 路径 | 说明 |
|------|------|
| `tl_kinematics/tl_spacemouse_raw_to_cartesian_delta.py` | Joy → `/rollout/cartesian_delta_action_raw` |
| `tl_kinematics/tl_delta_action_to_joints_ik_spacemouse.py` | 订阅关节状态 + 增量 → IK → 关节目标 / 夹爪 / 末端位姿 |
| `tl_kinematics/reset_trajectory_util.py` | 复位：100Hz 线性插值、14 关节单点 `JointTrajectory`、从 JSON 读目标角 |
| `config/reset_pose_left.json` / `reset_pose_right.json` | 左右臂复位目标关节（弧度），供 `*_left/right.py` 使用 |
| `tl_kinematics/tl_kinematics.py` | `RobotKinematics`：FK / IK（依赖 Pinocchio） |
| `tl_kinematics/__init__.py` | 包入口：`from tl_kinematics import RobotKinematics` |
| `urdf/tcb710_ys.urdf` | 七轴臂模型（`tl_robot_link0` … `tl_robot_link7`） |
| `urdf/tcb710_meshes/*.STL` | URDF 引用的网格（Pinocchio 加载 URDF 时需要路径存在） |
| `pyproject.toml` | 可选：`pip install -e .` 安装本包（不含 ROS 2 Python 绑定） |

## 功能说明

### 1. `tl_spacemouse_raw_to_cartesian_delta.py`

- **订阅**：`sensor_msgs/Joy`（默认 `/spacemouse/raw`）。
- **发布**：`std_msgs/Float64MultiArray`（默认 `/rollout/cartesian_delta_action_raw`）。
- **数组含义**：`[dx, dy, dz, droll, dpitch, dyaw, gripper]`  
  - `dx,dy,dz`：单位 **毫米 (mm)**，经 `--scale` 缩放。  
  - `droll, dpitch, dyaw`：单位 **弧度 (rad)**，经 `--scale_rpy` 缩放。  
  - 第 7 维：`buttons[1]` 按下为 `1.0`，否则 `0.0`（不随平移/旋转 scale）。  
- **其它**：`buttons[0]` 上升沿会向 `/fd_robot/reset_cmd_single_l` 发布 `UInt16(data=1)`（与现场复位话题绑定，可按需改代码或不用该键）。

### 2. `tl_delta_action_to_joints_ik_spacemouse.py`

- **订阅**  
  - `sensor_msgs/JointState`：关节角（弧度），关节名需与 `NodeConfig.teleop_joint_names` 一致（默认 `tl_robot_joint1` … `tl_robot_joint7`）。话题默认 `/joint_states_single`。  
  - `std_msgs/Float64MultiArray`：笛卡尔增量，默认话题 `/rollout/cartesian_delta_action_raw`，长度 ≥ 6（建议 7 维含夹爪）。  
    - 平移：`dx,dy,dz` 默认按 **mm** 读入，内部乘 `1e-3` 与 FK 位姿（米）相加（`cartesian_delta_xyz_unit_mm=True`）。  
    - 姿态：`drx,dry,drz` 为固定轴 **欧拉 xyz（弧度）**；合成方式为 \(R_\text{new} = R_\Delta R_\text{curr}\)（pre-multiply）。  
- **内部**：用 `tl_kinematics/urdf/tcb710_ys.urdf` 与 `RobotKinematics` 做 FK（由关节状态）与 IK；首帧用 FK 初始化内部积分位姿，后续按增量更新；小位移时可按配置把内部位姿与最新 FK 测量对齐（见 `NodeConfig.delta_realign_xyz_thresh_mm`）。  
- **发布**  
  - `Float64MultiArray`：`/joint_command`（弧度，与 teleop 关节顺序一致）。  
  - `sensor_msgs/JointState`：默认 `/teleop/joint_targets_single_left`（`position` 为弧度）。  
  - `std_msgs/Float64MultiArray`：默认 `/fd_robot/arm_pose_single_left`，格式 `[x,y,z,qw,qx,qy,qz]`（米，四元数 **wxyz**），QoS **RELIABLE**。  
  - `std_msgs/UInt16`：默认 `/fd_robot/fd_gripper_single`，`0/1`（由第 7 维经阈值或离散值逻辑得到）。

默认话题名、阈值、基座/末端 frame 均在 `NodeConfig` 中，可按机器人侧话题修改后运行。

### 3. 左右分臂 `tl_delta_action_to_joints_ik_spacemouse_left.py` / `*_right.py`

- 除增量 IK 外，订阅 **`/fd_robot/reset_cmd_single_left|right`**（`UInt16`，非 0 触发），向  
  **`/tl_driver/joint_trajectory`** 以 **100Hz** 发布 **14 关节**（左 7 + 右 7）单点 `JointTrajectory`  
  （当前 `/joint_states` → JSON 目标角线性插值，每点 `time_from_start` 默认 **0.2s**；总时长默认 **10s**）。
- 单臂复位时仅该臂 7 关节插值到目标，另一臂保持复位起点关节角不变。
- 目标角文件（默认）：`tl_kinematics/config/reset_pose_left.json`、`reset_pose_right.json`  
  字段：`joint_names`、`positions_rad`（与控制器关节顺序一致，单位弧度）。
- 复位执行期间会 **跳过** `apply_delta_action` 的遥操作增量（避免与轨迹打架）。
- `teleop_joint_relay` 默认 **`handle_reset_cmd:=false`**，不再订阅复位话题，避免与 IK 重复发轨迹；若仍要用 relay 发复位，启动 relay 时设 `handle_reset_cmd:=true`。

## 依赖

- **ROS 2**：`rclpy`、`sensor_msgs`、`std_msgs`（通过发行版安装，例如 `ros-jazzy-*` / `ros-humble-*`）。  
- **Python**：`numpy`、`scipy`。  
- **Pinocchio**：`tl_kinematics.py` 使用 `import pinocchio as pin`。常见安装方式：发行版包、conda，或参考 [Pinocchio 安装文档](https://stack-of-tasks.github.io/pinocchio/download.html)（与系统 Eigen / Boost 版本需匹配）。

## 运行方式

将本目录加入 `PYTHONPATH`（使 `tl_kinematics` 作为包被解析），并先 `source` 你的 ROS 2 环境：

```bash
cd /home/ubuntu/tl_xh/spacemouse_ros2/tl_kinematics
source /opt/ros/<DISTRO>/setup.bash   # 替换为你的 ROS 2 发行版
export PYTHONPATH="$(pwd):${PYTHONPATH}"

# 终端 1：Joy → 笛卡尔增量
python3 tl_kinematics/tl_spacemouse_raw_to_cartesian_delta.py \
  --input /spacemouse/raw \
  --output /rollout/cartesian_delta_action_raw \
  --scale 1.0 --scale_rpy 0.001

# 终端 2：增量 + 关节状态 → IK
python3 tl_kinematics/tl_delta_action_to_joints_ik_spacemouse.py
# 单次测试（需已有 joint_states 等）：加 --test 或 --test --test-no-publish
```

可选：在本目录执行 `pip install -e .` 安装包后，仍须保证工作目录或 `PYTHONPATH` 能找到 `urdf/`（节点通过相对路径 `.../urdf/tcb710_ys.urdf` 加载模型）。

## 与上游仓库的对应关系

抽取自：`imitation_learning_lerobot_02/tl_kinematics`  
仅包含上述脚本、运动学核心、`tcb710_ys` URDF 及 `tcb710_meshes`，不包含 Lerobot 训练或其它 IK 节点。
